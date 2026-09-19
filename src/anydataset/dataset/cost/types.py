"""Public cost protocol types and immutable identity declarations."""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_left
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import FrozenInstanceError, dataclass, field
from enum import Enum
from itertools import islice
from types import MappingProxyType
from typing import Any, Iterator, Literal, cast

from ..._immutable import Immutable
from ..._runtime.logging import write_warning
from ._cost_limits import (
    _active_cost_diagnostic_writer,
    _DEFAULT_FAILURE_DETAIL_LIMIT,
    _MAX_BUCKET_CAUSE_MESSAGE_LENGTH,
    _MAX_BUCKET_INDEX_PREVIEW,
    _MAX_COST_CONFIG_ENTRIES,
    _MAX_COST_SCOPE_LOOKUP_ENTRIES,
    _MAX_METADATA_ENTRIES,
    _MAX_METADATA_STRING_BYTES,
    _SCOPE_DIGEST_INDEX_CHUNK,
    _bounded_cost_integer,
    _bounded_cost_string,
    _bounded_error_message,
    _bounded_error_type_name,
    _bounded_world_size,
    _cost_limit_diagnostic,
    _detach_exception,
    _materialize_cost_batch,
    _non_negative_int,
    _nonempty_string,
    _normalize_string_metadata,
    _safe_process_max_rss_bytes,
    _scope_tracking_bytes,
)


def _write_cost_diagnostic(
    writer: Callable[..., None],
    message: str,
    *,
    event: str,
    fields: Mapping[str, object],
) -> None:
    _active_cost_diagnostic_writer()(writer, message, event=event, fields=fields)


# These fields describe the local shard/session and must not be written into
# the manifest-wide ``metadata.json`` context. The manifest root is shared by
# all DDP ranks; rank-specific identity is persisted separately by CostManifest.
_RANK_LOCAL_IDENTITY_FIELDS = frozenset(
    {
        "rank_id",
        "world_size",
        "scope_digest",
    }
)


def _local_shard_scope_digest(
    indexes: Sequence[int],
    *,
    dataset_revision: str,
    rank_id: int,
    world_size: int,
    sharding_version: str,
    metadata: Mapping[str, str],
) -> str:
    """Hash the canonical JSON identity without materializing its index list."""

    metadata = _normalize_string_metadata(metadata)
    digest = hashlib.sha256()
    digest.update(b'{"dataset_revision":')
    digest.update(json.dumps(dataset_revision).encode("utf-8"))
    digest.update(b',"indexes":[')
    for start in range(0, len(indexes), _SCOPE_DIGEST_INDEX_CHUNK):
        if start:
            digest.update(b",")
        digest.update(
            ",".join(
                str(index)
                for index in indexes[start : start + _SCOPE_DIGEST_INDEX_CHUNK]
            ).encode("ascii")
        )
    digest.update(b'],"metadata":')
    digest.update(
        json.dumps(
            dict(metadata),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    digest.update(b',"rank_id":')
    digest.update(str(rank_id).encode("ascii"))
    digest.update(b',"sharding_version":')
    digest.update(json.dumps(sharding_version).encode("utf-8"))
    digest.update(b',"world_size":')
    digest.update(str(world_size).encode("ascii"))
    digest.update(b"}")
    return digest.hexdigest()


class CostProducerPhase(str, Enum):
    """Lifecycle phase of an explicit whole-shard cost producer.

    The values intentionally remain plain strings so status snapshots can be
    serialized by training orchestration code without a custom encoder.
    """

    IDLE = "IDLE"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"


_PRODUCER_SESSION_PHASES = frozenset(
    {
        CostProducerPhase.STARTING.value,
        CostProducerPhase.RUNNING.value,
        CostProducerPhase.COMPLETED.value,
        CostProducerPhase.CANCELLED.value,
        CostProducerPhase.FAILED.value,
    }
)


class CostReuse(str, Enum):
    """How strictly a manifest binds a reader/producer to persisted identity.

    ``STRICT`` (the default) rejects any identity drift, including a changed
    cost-function version or dataset revision. ``SAMPLE_IDENTITY`` keeps only
    the sample-identity contract hard: cost rows are reused by stable
    ``sample_id`` while the soft provenance fields (``dataset_revision``,
    ``scope_digest``, ``cost_row_version``, ``cost_fn_version``) may drift.
    Drift is recorded as a warning instead of raising, so an approximate
    planning cost can be reused across a cost-function edit or an append-only
    revision extension.
    """

    STRICT = "strict"
    SAMPLE_IDENTITY = "sample-identity"


def cost_reuse(value: object) -> CostReuse:
    """Coerce one explicit reuse policy value."""

    if isinstance(value, CostReuse):
        return value
    if isinstance(value, str):
        try:
            return CostReuse(value)
        except ValueError:
            pass
    raise ValueError(
        "reuse must be CostReuse or one of "
        f"{sorted(member.value for member in CostReuse)!r}."
    )


# Every identity decision in this package is one key/value comparison over the
# field set below. A field is either hard (any mismatch rejects) or soft (a
# both-present mismatch rejects under ``STRICT`` and is accepted drift under
# ``SAMPLE_IDENTITY``); a soft field omitted on either side is merged.
_IDENTITY_HARD_FIELDS: tuple[str, ...] = (
    "signature",
    "universe_id",
    "rank_id",
    "world_size",
    "sharding_version",
    "metadata",
)
_IDENTITY_SOFT_FIELDS: tuple[str, ...] = (
    "dataset_revision",
    "scope_digest",
    "cost_row_version",
    "cost_fn_version",
)
_IDENTITY_FIELDS: tuple[str, ...] = _IDENTITY_HARD_FIELDS + _IDENTITY_SOFT_FIELDS


@dataclass(frozen=True)
class IdentityComparison:
    """Per-field outcome of comparing two identity declarations."""

    conflicts: tuple[str, ...] = ()
    drift: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.conflicts or self.drift)


def identity_fields(
    value: CostIdentity | CostContext | Mapping[str, object],
) -> dict[str, object]:
    """Flatten one identity/context into the canonical comparison mapping.

    A ``CostContext`` keeps its rank-local and version fields inside
    ``metadata``; they are lifted to the top level here so every comparison
    path sees one shape.
    """

    if isinstance(value, CostIdentity):
        return {name: getattr(value, name) for name in _IDENTITY_FIELDS}
    if isinstance(value, CostContext):
        context_metadata: Mapping[str, object] = value.metadata
        fields: dict[str, object] = {
            "signature": value.signature,
            "universe_id": value.universe_id,
            "metadata": dict(context_metadata),
        }
        for name in _IDENTITY_FIELDS:
            if name not in fields:
                fields[name] = context_metadata.get(name)
        return fields
    if isinstance(value, Mapping):
        mapping_metadata = value.get("metadata", {})
        if not isinstance(mapping_metadata, Mapping):
            raise TypeError("identity metadata must be a mapping.")
        mapping_fields = dict(value)
        for name in _IDENTITY_FIELDS:
            if name not in mapping_fields:
                mapping_fields[name] = mapping_metadata.get(name)
        return mapping_fields
    raise TypeError("identity must be CostIdentity, CostContext, or a mapping.")


def compare_identity_fields(
    expected: Mapping[str, object],
    actual: Mapping[str, object],
    *,
    reuse: CostReuse = CostReuse.STRICT,
    fields: Sequence[str] = _IDENTITY_FIELDS,
    missing_ok: bool = False,
) -> IdentityComparison:
    """Compare key/value identity fields under the declared strictness policy.

    A soft field omitted on either side is always a merge, never a conflict.
    ``missing_ok`` extends that to hard fields; it is the right mode when one
    side is a partial declaration (a root ``CostContext`` or a
    ``LocalShardScope``) rather than a full ``CostIdentity``.
    """

    conflicts: list[str] = []
    drift: list[str] = []
    for name in fields:
        left = expected.get(name)
        right = actual.get(name)
        if name in _IDENTITY_SOFT_FIELDS:
            if left is None or right is None or left == right:
                continue
            if reuse is CostReuse.SAMPLE_IDENTITY:
                drift.append(name)
            else:
                conflicts.append(name)
        elif left != right:
            if missing_ok and (left is None or right is None):
                continue
            conflicts.append(name)
    return IdentityComparison(tuple(conflicts), tuple(drift))


class CostProducerError(RuntimeError):
    """Base error raised by the explicit cost producer/reader protocol."""


class CostProducerCancelled(CostProducerError):
    """Raised when a reader is interrupted by producer cancellation."""


class CostProductionError(CostProducerError):
    """A sticky per-index producer failure surfaced by a reader."""

    def __init__(self, failure: CostFailure) -> None:
        if not isinstance(failure, CostFailure):
            raise TypeError("failure must be a CostFailure.")
        self.failure = failure
        super().__init__(
            "cost production failed for "
            f"index={failure.index!r}, sample_id={failure.sample_id!r}, "
            f"stage={failure.stage!r}: {failure.error_type}: {failure.message}"
        )

    @classmethod
    def from_failure(cls, failure: CostFailure) -> CostProductionError:
        return cls(failure)


class CostScopeError(CostProducerError, ValueError):
    """Raised when an index is outside the declared rank-local scope."""


@dataclass(init=False)
class LocalShardScope:
    """A replayable, immutable sequence of indexes owned by one rank.

    ``indexes`` is deliberately the complete local shard.  It must not be an
    epoch sampler subset: shuffling and bucket membership are read-side
    concerns.  The constructor accepts any iterable and snapshots it once so
    a producer can be restarted from the same declaration.
    """

    indexes: Sequence[int]
    dataset_revision: str = "default"
    rank_id: int = 0
    world_size: int = 1
    sharding_version: str = "v1"
    metadata: Mapping[str, str] = field(default_factory=dict)
    _digest: str = field(init=False, repr=False, compare=False)
    _strictly_increasing: bool = field(init=False, repr=False, compare=False)
    _index_lookup: frozenset[int] | None = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __init__(
        self,
        indexes: Iterable[int] | None = None,
        dataset_revision: str = "default",
        rank_id: int = 0,
        world_size: int = 1,
        sharding_version: str = "v1",
        metadata: Mapping[str, str] | None = None,
        *,
        indices: Iterable[int] | None = None,
    ) -> None:
        """Create a scope, accepting ``indexes`` or the common ``indices`` alias."""

        if indexes is not None and indices is not None:
            raise TypeError("pass only one of indexes and indices.")
        selected = indexes if indexes is not None else indices
        if selected is None:
            raise TypeError("LocalShardScope requires indexes (or indices).")
        # ``range`` and ``tuple`` are already replayable and immutable, and
        # keep canonical whole-shard declarations available without an extra
        # copy.  A normal Sequence is snapshotted for mutation isolation.  An
        # arbitrary one-pass iterable is probed through the shared hard cap so
        # an accidental/infinite scope declaration cannot build an unbounded
        # tuple before validation gets a chance to run.
        if isinstance(selected, (range, tuple)):
            self.indexes = selected
        elif isinstance(selected, Sequence):
            try:
                self.indexes = tuple(
                    _materialize_cost_batch(
                        selected,
                        label="local shard scope indexes",
                        limit=_MAX_COST_CONFIG_ENTRIES,
                    )
                )
            except ValueError as error:
                _cost_limit_diagnostic(
                    "local shard scope sequence exceeded its bounded materialization limit",
                    event="cost_scope_materialization_truncated",
                    fields={
                        "scope_index_limit": _MAX_COST_CONFIG_ENTRIES,
                        "retention_bounded": True,
                        "disk_retention_bounded": False,
                        "memory_retention_bounded": True,
                        "error_type": _bounded_error_type_name(error),
                        "error": _bounded_error_message(error, limit=500),
                        "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                    },
                )
                raise
        else:
            try:
                self.indexes = tuple(
                    _materialize_cost_batch(
                        selected,
                        label="local shard scope indexes",
                        limit=_MAX_COST_CONFIG_ENTRIES,
                    )
                )
            except ValueError as error:
                _write_cost_diagnostic(
                    write_warning,
                    "local shard scope iterable exceeded its bounded materialization limit",
                    event="cost_scope_materialization_truncated",
                    fields={
                        "scope_index_limit": _MAX_COST_CONFIG_ENTRIES,
                        "retention_bounded": True,
                        "disk_retention_bounded": False,
                        "memory_retention_bounded": True,
                        "error_type": _bounded_error_type_name(error),
                        "error": _bounded_error_message(error, limit=500),
                        "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                    },
                )
                raise
        self.dataset_revision = dataset_revision
        self.rank_id = rank_id
        self.world_size = world_size
        self.sharding_version = sharding_version
        self.metadata = {} if metadata is None else metadata
        self.__post_init__()
        # Keep the public scope immutable after normalisation without using
        # ``object.__setattr__`` to bypass a frozen dataclass.  The sentinel is
        # deliberately not a dataclass field, so it does not leak into
        # equality, repr, or serialisation helpers.
        self._sealed = True

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_sealed", False):
            raise FrozenInstanceError(
                f"cannot assign to field '{name}' on LocalShardScope"
            )
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if getattr(self, "_sealed", False):
            raise FrozenInstanceError(
                f"cannot delete field '{name}' on LocalShardScope"
            )
        super().__delattr__(name)

    def __post_init__(self) -> None:
        indexes = self.indexes
        # ``range`` can represent an astronomically large shard without
        # allocating it, but ``len(range(...))`` raises ``OverflowError`` and
        # later digest/serialization code would otherwise attempt unbounded
        # integer formatting.  Reject that declaration before any such path.
        try:
            index_count = len(indexes)
        except (TypeError, OverflowError) as error:
            raise ValueError(
                "local shard scope index count exceeds the bounded integer "
                "range supported by the cost manifest."
            ) from error
        # Validate the eventual fixed-size consumer bitmap before walking the
        # declaration or computing its digest.  In particular, a compact
        # ``range`` can otherwise represent billions of entries while the
        # digest loop keeps advancing until the process is effectively stuck.
        _scope_tracking_bytes(indexes, label="local shard scope")
        strictly_increasing = True
        previous = -1
        if isinstance(indexes, range):
            # ``range`` is a compact, replayable declaration. Validate only
            # its extrema instead of walking a potentially billion-row scope;
            # every value lies between them because range steps are monotonic.
            if index_count:
                first = _bounded_cost_integer(
                    indexes.start,
                    name="local shard index",
                    require_non_negative=True,
                )
                last = _bounded_cost_integer(
                    indexes[-1],
                    name="local shard index",
                    require_non_negative=True,
                )
                if first < 0 or last < 0:  # pragma: no cover - guarded above
                    raise ValueError("local shard indexes must be non-negative.")
                strictly_increasing = indexes.step > 0
        else:
            for index in indexes:
                _non_negative_int(index, "local shard index")
                _bounded_cost_integer(
                    index,
                    name="local shard index",
                    require_non_negative=True,
                )
                if index <= previous:
                    strictly_increasing = False
                previous = index
        # Canonical whole-shard scopes are increasing, so avoid an additional
        # O(N) set in the common multi-million-row path. Arbitrary caller-owned
        # order remains supported and receives the same strict uniqueness check.
        index_lookup: frozenset[int] | None = None
        if not strictly_increasing and not isinstance(indexes, range):
            if index_count > _MAX_COST_SCOPE_LOOKUP_ENTRIES:
                _cost_limit_diagnostic(
                    "unordered local shard scope exceeds its membership limit",
                    event="cost_scope_membership_limit_rejected",
                    fields={
                        "scope_membership_entry_limit": (
                            _MAX_COST_SCOPE_LOOKUP_ENTRIES
                        ),
                        "observed_scope_entry_count": index_count,
                        "retention_bounded": True,
                        "memory_retention_bounded": True,
                        "disk_retention_bounded": True,
                        "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                    },
                )
                raise ValueError(
                    "unordered local shard scope exceeds the bounded membership "
                    f"limit of {_MAX_COST_SCOPE_LOOKUP_ENTRIES} entries."
                )
            index_lookup = frozenset(indexes)
            if len(index_lookup) != len(indexes):
                raise ValueError("local shard scope indexes must be unique.")
        _nonempty_string(self.dataset_revision, "dataset_revision")
        _nonempty_string(self.sharding_version, "sharding_version")
        rank_id = _non_negative_int(self.rank_id, "rank_id")
        world_size = _bounded_world_size(self.world_size, name="world_size")
        if rank_id >= world_size:
            raise ValueError("rank_id must be smaller than world_size.")
        metadata = _normalize_string_metadata(self.metadata)
        self.indexes = indexes
        self.rank_id = rank_id
        self.world_size = world_size
        self.metadata = MappingProxyType(metadata)
        self._strictly_increasing = strictly_increasing
        self._index_lookup = index_lookup
        self._digest = _local_shard_scope_digest(
            indexes,
            dataset_revision=self.dataset_revision,
            rank_id=rank_id,
            world_size=world_size,
            sharding_version=self.sharding_version,
            metadata=metadata,
        )

    @classmethod
    def contiguous(
        cls,
        sample_count: int,
        *,
        rank_id: int = 0,
        world_size: int = 1,
        dataset_revision: str = "default",
        sharding_version: str = "v1",
        metadata: Mapping[str, str] | None = None,
    ) -> LocalShardScope:
        """Build the canonical contiguous scope for one DDP rank.

        DataLoader ownership and cost production must use the same canonical
        prefix partition.  Keeping the partitioning helper here gives callers
        one public construction path instead of manually reproducing the
        ``ceil(N / world_size)`` boundary rules.
        """

        sample_count = _non_negative_int(sample_count, "sample_count")
        from .._shuffle import contiguous_rank_range

        return cls(
            contiguous_rank_range(sample_count, world_size, rank_id),
            dataset_revision=dataset_revision,
            rank_id=rank_id,
            world_size=world_size,
            sharding_version=sharding_version,
            metadata=metadata,
        )

    @property
    def indices(self) -> Sequence[int]:
        """Alias used by callers that spell the sequence ``indices``."""

        return self.indexes

    @property
    def digest(self) -> str:
        """Return a stable digest of the complete scope declaration."""

        return self._digest

    @property
    def scope_digest(self) -> str:
        return self.digest

    def to_dict(self, *, include_digest: bool = True) -> dict[str, object]:
        try:
            index_count = len(self.indexes)
        except (TypeError, OverflowError) as error:
            _cost_limit_diagnostic(
                "local shard scope index count cannot be serialized safely",
                event="cost_scope_serialization_rejected",
                fields={
                    "scope_index_limit": _MAX_COST_CONFIG_ENTRIES,
                    "retention_bounded": True,
                    "memory_retention_bounded": True,
                    "disk_retention_bounded": True,
                    "error_type": _bounded_error_type_name(error),
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                },
            )
            raise ValueError(
                "local shard scope index count cannot be serialized safely."
            ) from error
        if index_count <= _MAX_COST_CONFIG_ENTRIES:
            serialized_indexes: list[int] = list(self.indexes)
            indexes_truncated = False
        else:
            # Keep the historical complete-list shape for ordinary scopes, but
            # never duplicate a large range/tuple merely to construct a
            # diagnostic or identity dictionary.  The digest remains the
            # authoritative complete-scope identity.
            serialized_indexes = list(
                islice(iter(self.indexes), _MAX_BUCKET_INDEX_PREVIEW)
            )
            indexes_truncated = True
            _cost_limit_diagnostic(
                "local shard scope serialization returned a bounded preview",
                event="cost_scope_serialization_truncated",
                fields={
                    "scope_index_limit": _MAX_COST_CONFIG_ENTRIES,
                    "scope_index_count": index_count,
                    "scope_index_preview_limit": _MAX_BUCKET_INDEX_PREVIEW,
                    "indexes_truncated": True,
                    "retention_bounded": True,
                    "memory_retention_bounded": True,
                    "disk_retention_bounded": True,
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                },
            )
        result: dict[str, object] = {
            "indexes": serialized_indexes,
            "dataset_revision": self.dataset_revision,
            "rank_id": self.rank_id,
            "world_size": self.world_size,
            "sharding_version": self.sharding_version,
            "metadata": dict(sorted(self.metadata.items())),
        }
        if indexes_truncated:
            result["index_count"] = index_count
            result["indexes_truncated"] = True
        if include_digest:
            result["scope_digest"] = self.digest
        return result

    def __len__(self) -> int:
        return len(self.indexes)

    def __iter__(self) -> Iterator[int]:
        return iter(self.indexes)

    def __contains__(self, index: object) -> bool:
        if isinstance(index, bool) or not isinstance(index, int):
            return False
        if self._strictly_increasing:
            position = bisect_left(self.indexes, index)
            return position < len(self.indexes) and self.indexes[position] == index
        if isinstance(self.indexes, range):
            # Descending ranges are compact and provide constant-time native
            # membership; do not expand them into a Python set.
            return index in self.indexes
        lookup = self._index_lookup
        return lookup is not None and index in lookup

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        """Rebuild through validation because ``mappingproxy`` is not picklable."""

        return (
            type(self),
            (
                self.indexes,
                self.dataset_revision,
                self.rank_id,
                self.world_size,
                self.sharding_version,
                dict(self.metadata),
            ),
        )


@dataclass
class CostIdentity:
    """Full identity of a rank-local cost universe.

    ``signature`` and ``universe_id`` retain the original :class:`CostContext`
    semantics.  Rank/sharding fields are mandatory in the target protocol so
    a row from another local shard cannot be reused accidentally.
    """

    signature: str
    universe_id: str | None = None
    rank_id: int = 0
    world_size: int = 1
    dataset_revision: str | None = None
    sharding_version: str = "v1"
    scope_digest: str | None = None
    cost_row_version: str | None = None
    cost_fn_version: str | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_sealed", False):
            raise FrozenInstanceError(
                f"cannot assign to field '{name}' on CostIdentity"
            )
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if getattr(self, "_sealed", False):
            raise FrozenInstanceError(f"cannot delete field '{name}' on CostIdentity")
        super().__delattr__(name)

    def __post_init__(self) -> None:
        _nonempty_string(self.signature, "cost identity signature")
        if self.universe_id is not None:
            _nonempty_string(self.universe_id, "cost identity universe_id")
        rank_id = _non_negative_int(self.rank_id, "rank_id")
        world_size = _bounded_world_size(self.world_size, name="world_size")
        if rank_id >= world_size:
            raise ValueError("rank_id must be smaller than world_size.")
        _nonempty_string(self.sharding_version, "sharding_version")
        for value, name in (
            (self.dataset_revision, "dataset_revision"),
            (self.scope_digest, "scope_digest"),
            (self.cost_row_version, "cost_row_version"),
            (self.cost_fn_version, "cost_fn_version"),
        ):
            if value is not None:
                _nonempty_string(value, name)
        metadata = _normalize_string_metadata(self.metadata)
        self.rank_id = rank_id
        self.world_size = world_size
        self.metadata = MappingProxyType(metadata)
        self._sealed = True

    @classmethod
    def from_context(
        cls,
        context: CostContext,
        *,
        rank_id: int = 0,
        world_size: int = 1,
        dataset_revision: str | None = None,
        sharding_version: str = "v1",
        scope_digest: str | None = None,
    ) -> CostIdentity:
        if not isinstance(context, CostContext):
            raise TypeError("context must be a CostContext.")
        return cls(
            signature=context.signature,
            universe_id=context.universe_id,
            rank_id=rank_id,
            world_size=world_size,
            dataset_revision=dataset_revision,
            sharding_version=sharding_version,
            scope_digest=scope_digest,
            metadata=context.metadata,
        )

    def to_context(self) -> CostContext:
        """Return the rank-invariant context for a shared manifest root.

        ``CostManifest`` stores one ``metadata.json`` per root while each
        rank owns a separate JSONL shard.  Putting ``rank_id`` or
        ``scope_digest`` in that root-wide context makes rank 1 reject a
        perfectly valid manifest initialized by rank 0.  Those fields are
        carried by ``CostIdentity`` and checked in the per-rank identity file;
        only values that must agree across ranks are projected here.
        """

        metadata = {
            key: value
            for key, value in self.metadata.items()
            if key not in _RANK_LOCAL_IDENTITY_FIELDS
        }
        # These values are identity inputs too, but are invariant for every
        # rank in one shared root and therefore belong in the root context.
        if self.dataset_revision is not None:
            metadata["dataset_revision"] = self.dataset_revision
        metadata["sharding_version"] = self.sharding_version
        if self.cost_row_version is not None:
            metadata["cost_row_version"] = self.cost_row_version
        if self.cost_fn_version is not None:
            metadata["cost_fn_version"] = self.cost_fn_version
        return CostContext(
            signature=self.signature,
            universe_id=self.universe_id,
            metadata=metadata,
        )

    def to_rank_context(self) -> CostContext:
        """Return a diagnostic context including local rank fields.

        This is intentionally not used for ``CostManifest`` root metadata;
        it is useful when a caller needs a self-contained serialized context
        for a rank-local worker or log record.
        """

        metadata = dict(self.to_context().metadata)
        metadata.update(
            {
                "rank_id": str(self.rank_id),
                "world_size": str(self.world_size),
            }
        )
        if self.scope_digest is not None:
            metadata["scope_digest"] = self.scope_digest
        return CostContext(
            signature=self.signature,
            universe_id=self.universe_id,
            metadata=metadata,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "signature": self.signature,
            "universe_id": self.universe_id,
            "rank_id": self.rank_id,
            "world_size": self.world_size,
            "dataset_revision": self.dataset_revision,
            "sharding_version": self.sharding_version,
            "scope_digest": self.scope_digest,
            "cost_row_version": self.cost_row_version,
            "cost_fn_version": self.cost_fn_version,
            "metadata": dict(sorted(self.metadata.items())),
        }

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        """Rebuild through validation because ``mappingproxy`` is not picklable."""

        return (
            type(self),
            (
                self.signature,
                self.universe_id,
                self.rank_id,
                self.world_size,
                self.dataset_revision,
                self.sharding_version,
                self.scope_digest,
                self.cost_row_version,
                self.cost_fn_version,
                dict(self.metadata),
            ),
        )


@dataclass(frozen=True)
class CostFailure:
    """Durable terminal failure for one sample identity."""

    sample_id: str
    stage: str
    error_type: str
    message: str
    attempts: int = 1
    index: int | None = None
    created_at: float | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)


class CostBucketError(RuntimeError):
    """A sticky failure while joining or sorting one length-bucket pool.

    Bucket work is a read-side derivation of published costs.  Keeping its
    context separate from per-index :class:`CostFailure` records prevents a
    pool timeout or sort error from being mistaken for a missing producer row.
    The original exception is exposed as ``cause`` and is also chained when
    the error is raised from the bucket worker.
    """

    def __init__(
        self,
        *,
        pool_id: str,
        epoch: int,
        indexes: Iterable[int],
        stage: str,
        cause: BaseException,
        seed: int | None = None,
        rank_id: int | None = None,
        world_size: int | None = None,
        scope_digest: str | None = None,
    ) -> None:
        pool_id = _nonempty_string(pool_id, "pool_id")
        epoch = _non_negative_int(epoch, "epoch")
        stage = _nonempty_string(stage, "bucket stage")
        if not isinstance(cause, BaseException):
            raise TypeError("cause must be an exception.")
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise TypeError("seed must be an integer or None.")
            seed = _bounded_cost_integer(seed, name="bucket seed")
        if rank_id is not None:
            rank_id = _non_negative_int(rank_id, "rank_id")
        if world_size is not None:
            world_size = _bounded_world_size(world_size, name="world_size")
            if rank_id is not None and rank_id >= world_size:
                raise ValueError("rank_id must be smaller than world_size.")
        if scope_digest is not None:
            scope_digest = _nonempty_string(scope_digest, "scope_digest")
        try:
            bounded_indexes = _materialize_cost_batch(
                indexes,
                label="cost bucket error indexes",
                limit=_MAX_COST_CONFIG_ENTRIES,
            )
        except ValueError as error:
            _write_cost_diagnostic(
                write_warning,
                "cost bucket error indexes exceeded the bounded materialization limit",
                event="cost_bucket_error_index_retention_truncated",
                fields={
                    "index_limit": _MAX_COST_CONFIG_ENTRIES,
                    "retention_bounded": True,
                    "disk_retention_bounded": False,
                    "memory_retention_bounded": True,
                    "error_type": _bounded_error_type_name(error),
                    "error": _bounded_error_message(error, limit=500),
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                },
            )
            raise
        normalized_preview: list[int] = []
        index_count = 0
        for index in bounded_indexes:
            normalized = _non_negative_int(index, "bucket index")
            index_count += 1
            if len(normalized_preview) < _MAX_BUCKET_INDEX_PREVIEW:
                normalized_preview.append(normalized)
        normalized_indexes = tuple(normalized_preview)
        indexes_truncated = index_count > len(normalized_indexes)
        cause_text = _bounded_error_message(
            cause,
            limit=_MAX_BUCKET_CAUSE_MESSAGE_LENGTH,
        )
        if indexes_truncated:
            index_text = (
                f"indexes_preview={normalized_indexes!r}, index_count={index_count}"
            )
        else:
            index_text = f"indexes={normalized_indexes!r}"
        message = (
            "cost bucket failed: "
            f"pool_id={pool_id!r}, epoch={epoch}, stage={stage!r}, "
            f"{index_text}: {cause_text}"
        )
        failure = CostFailure(
            sample_id=f"<bucket:{pool_id}>",
            stage=f"bucket.{stage}",
            error_type=_bounded_error_type_name(cause),
            message=message,
            attempts=1,
            metadata={
                "pool_id": pool_id,
                "epoch": str(epoch),
                "stage": stage,
                "index_count": str(index_count),
                "indexes_truncated": str(indexes_truncated).lower(),
                **({} if seed is None else {"seed": str(seed)}),
                **({} if rank_id is None else {"rank_id": str(rank_id)}),
                **({} if world_size is None else {"world_size": str(world_size)}),
                **({} if scope_digest is None else {"scope_digest": scope_digest}),
            },
        )
        # Keep the synthetic failure for structured inspection, but expose a
        # bucket-specific exception type so callers do not confuse a pool
        # derivation error with a per-index producer failure.
        self.failure = failure
        self.pool_id = pool_id
        self.epoch = epoch
        self.indexes = normalized_indexes
        self.index_count = index_count
        self.indexes_truncated = indexes_truncated
        self.stage = stage
        self.cause = cause
        self.seed = seed
        self.rank_id = rank_id
        self.world_size = world_size
        self.scope_digest = scope_digest
        RuntimeError.__init__(self, message)
        # Retaining a traceback here can retain the callback's full local
        # object graph.  Keep the original exception object for API/chaining
        # compatibility but detach links that make it a long-lived root.
        _detach_exception(cause)


@dataclass(frozen=True)
class CostStageStats:
    """Aggregate timing counters for one producer stage."""

    count: int = 0
    total_seconds: float = 0.0
    last_seconds: float = 0.0

    @property
    def average_seconds(self) -> float:
        return 0.0 if self.count == 0 else self.total_seconds / self.count


@dataclass(frozen=True)
class CostProducerStatus:
    """Non-blocking snapshot of a whole-shard producer."""

    phase: CostProducerPhase
    scope: LocalShardScope | None = None
    identity: CostIdentity | None = None
    total_count: int = 0
    processed_count: int = 0
    published_count: int = 0
    failed_count: int = 0
    next_position: int = 0
    current_index: int | None = None
    current_stage: str | None = None
    queue_depth: int = 0
    consumer_watermark: int = -1
    first_published_at: float | None = None
    started_at: float | None = None
    completed_at: float | None = None
    last_error: CostFailure | None = None
    errors: tuple[CostFailure, ...] = ()
    stage_metrics: Mapping[str, CostStageStats] = field(default_factory=dict)
    degraded: bool = False
    # ``cancel()`` can be requested while an arbitrary user callback is
    # running and therefore cannot always interrupt the worker immediately.
    # Keep that request observable independently from the terminal phase.
    cancel_requested: bool = False
    # Distinct rank-local indexes reported as consumed. Exact reporting is
    # used for shuffled/bucketed plans; legacy watermark callers retain the
    # conservative positional-prefix translation.
    consumer_coverage: int | None = None
    # ``errors`` is an in-memory diagnostic preview.  Durable per-index
    # failures remain queryable from the manifest even after this preview is
    # truncated.
    retained_error_count: int = 0
    error_detail_limit: int = _DEFAULT_FAILURE_DETAIL_LIMIT
    errors_truncated: bool = False

    @property
    def state(self) -> CostProducerPhase:
        return self.phase

    @property
    def done(self) -> bool:
        return self.phase in {
            CostProducerPhase.COMPLETED,
            CostProducerPhase.CANCELLED,
            CostProducerPhase.FAILED,
        }

    @property
    def coverage(self) -> int:
        return self.published_count

    @property
    def scope_digest(self) -> str | None:
        return None if self.scope is None else self.scope.digest

    @property
    def rank_id(self) -> int | None:
        return None if self.scope is None else self.scope.rank_id

    # Small aliases keep diagnostics readable for callers that use the
    # terminology from the producer design document.
    @property
    def total(self) -> int:
        return self.total_count

    @property
    def processed(self) -> int:
        return self.processed_count

    @property
    def published(self) -> int:
        return self.published_count

    @property
    def failed(self) -> int:
        return self.failed_count

    @property
    def coverage_watermark(self) -> int:
        return self.published_count

    @property
    def published_frontier(self) -> int:
        """Number of local-shard rows durably covered by this producer.

        ``next_position`` is the cursor frontier, while this value is the
        publication frontier.  Keeping both names available in the status
        object makes it harder for a consumer to accidentally compare a raw
        sample index with the producer's cursor position.
        """

        return self.published_count

    @property
    def published_coverage(self) -> int:
        """Alias for :attr:`published_frontier` used by diagnostics."""

        return self.published_count

    @property
    def consumer_frontier(self) -> int:
        """Raw high-water mark last reported by the rank-local consumer."""

        return self.consumer_watermark

    @property
    def frontier_lag(self) -> int:
        """Rows by which reported consumption is ahead of publication."""

        return max(0, self.frontier_delta)

    @property
    def frontier_delta(self) -> int:
        """Signed consumer-minus-published coverage delta."""

        coverage = getattr(self, "consumer_coverage", None)
        if coverage is None:
            coverage = max(0, self.consumer_watermark)
        return coverage - self.published_count

    @property
    def coverage_lag(self) -> int:
        """Alias for :attr:`frontier_lag`."""

        return self.frontier_lag

    @property
    def consumer_lag(self) -> int:
        """Alias for :attr:`frontier_lag`."""

        return self.frontier_lag

    @property
    def last_stage_error(self) -> CostFailure | None:
        return self.last_error

    @property
    def failure_detail_count(self) -> int:
        """Total per-index failures observed by this producer."""

        return self.failed_count

    @property
    def failure_details_truncated(self) -> bool:
        """Whether ``errors`` contains only a bounded preview."""

        return self.errors_truncated


@dataclass(frozen=True)
class CostReaderWaitEvent:
    """Bounded request-time snapshot captured after a waited miss resolves.

    ``position_gap`` is ``scope_position + 1 - producer_position``. A positive
    value is the number of canonical local-shard rows the producer cursor had
    yet to cover through the requested row. Zero or a negative value means the
    cursor had covered that position, so the miss was instead in publication,
    identity visibility, or failure handling. Unlike a request-count delta,
    this definition remains meaningful for shuffled and prefetched reads.
    """

    index: int
    scope_position: int | None
    request_number: int
    elapsed_seconds: float
    published_count_at_miss: int | None
    published_count_at_resolve: int | None
    published_count_delta: int | None
    producer_position_at_miss: int | None
    producer_position_at_resolve: int | None
    position_gap_at_miss: int | None
    position_gap_at_resolve: int | None
    publication_buffer_count_at_miss: int | None
    producer_stage_at_miss: str | None


@dataclass(frozen=True)
class CostReaderStatus:
    """Reader-side wait counters plus the attached producer snapshot."""

    producer: CostProducerStatus | None
    wait_count: int = 0
    wait_total_seconds: float = 0.0
    last_wait_seconds: float = 0.0
    consumer_watermark: int = -1
    request_count: int = 0
    immediate_hit_count: int = 0
    waited_miss_count: int = 0
    max_wait_seconds: float = 0.0
    first_wait_request: int | None = None
    first_immediate_hit_request: int | None = None
    wait_events: tuple[CostReaderWaitEvent, ...] = ()
    wait_events_dropped: int = 0

    @property
    def phase(self) -> CostProducerPhase | None:
        return None if self.producer is None else self.producer.phase

    @property
    def state(self) -> CostProducerPhase | None:
        return self.phase

    @property
    def producer_phase(self) -> CostProducerPhase | None:
        return self.phase

    @property
    def published_frontier(self) -> int | None:
        """Published producer frontier, if a producer is attached."""

        return None if self.producer is None else self.producer.published_frontier

    @property
    def published_coverage(self) -> int | None:
        """Published producer coverage, if a producer is attached."""

        return None if self.producer is None else self.producer.published_coverage

    @property
    def frontier_lag(self) -> int:
        """Rank-local consumer-ahead-of-producer lag."""

        return 0 if self.producer is None else self.producer.frontier_lag

    @property
    def frontier_delta(self) -> int:
        """Signed consumer-minus-published coverage delta."""

        return 0 if self.producer is None else self.producer.frontier_delta

    @property
    def coverage_lag(self) -> int:
        """Alias for :attr:`frontier_lag`."""

        return self.frontier_lag

    @property
    def consumer_coverage(self) -> int | None:
        """Positional local-shard coverage represented by the watermark."""

        return None if self.producer is None else self.producer.consumer_coverage


@dataclass(init=False)
class CostContext:
    """Identity of one cost calculation universe.

    signature must change whenever the cost function or any input that can
    affect its result changes. universe_id separates different dataset
    revisions that happen to use the same cost function version.
    """

    signature: str
    universe_id: str | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __init__(
        self,
        signature: str,
        universe_id: str | None = None,
        metadata: Mapping[str, str] | None = None,
    ) -> None:
        """Create an immutable context without bypassing dataclass freezing.

        ``metadata`` is normalised during construction.  The previous
        implementation used ``object.__setattr__`` from ``__post_init__`` to
        mutate a frozen dataclass; that bypasses the repository's immutability
        rule and makes it too easy for a future constructor path to mutate a
        published identity.  A sealed dataclass gives us the same public
        immutable behaviour while allowing normal assignment during
        initialisation.
        """

        self.signature = signature
        self.universe_id = universe_id
        self.metadata = {} if metadata is None else metadata
        self.__post_init__()
        self._sealed = True

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_sealed", False):
            raise FrozenInstanceError(f"cannot assign to field '{name}' on CostContext")
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if getattr(self, "_sealed", False):
            raise FrozenInstanceError(f"cannot delete field '{name}' on CostContext")
        super().__delattr__(name)

    def __post_init__(self) -> None:
        _nonempty_string(self.signature, "cost context signature")
        if self.universe_id is not None:
            _nonempty_string(self.universe_id, "cost context universe_id")
        normalized = _normalize_string_metadata(self.metadata)
        self.metadata = MappingProxyType(normalized)

    def to_dict(self) -> dict[str, object]:
        return {
            "signature": self.signature,
            "universe_id": self.universe_id,
            "metadata": dict(sorted(self.metadata.items())),
        }

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        """Rebuild through validation because ``mappingproxy`` is not picklable."""

        return (
            type(self),
            (self.signature, self.universe_id, dict(self.metadata)),
        )


@dataclass(init=False)
class CostSpec(Immutable):
    """Explicit declaration of the input domain of a cost callback.

    A row-domain callback consumes the lightweight metadata returned by
    ``cost_row``. A sample-domain callback consumes a decoded payload. Both
    domains are producer-only; loaders accept read-only cost sources.  Keeping the
    domain on the capability prevents a wrapper from silently substituting
    ``__getitem__`` when a row accessor is unavailable.

    ``version`` and ``metadata`` are descriptive identity inputs.  Callers
    should include every implementation/model version that can change the
    returned integer in the enclosing :class:`CostIdentity` as well.
    ``dependencies`` names read-side values that the callback observes;
    epoch/order/pool dependencies are forbidden because a durable manifest is
    reusable across epochs.
    """

    provider: Callable[[Any], int]
    domain: Literal["row", "sample"]
    version: str = "v1"
    metadata: Mapping[str, str] = field(default_factory=dict)
    dependencies: tuple[str, ...] = ()

    def __init__(
        self,
        provider: Callable[[Any], int],
        domain: Literal["row", "sample"],
        version: str = "v1",
        metadata: Mapping[str, str] | None = None,
        dependencies: Iterable[str] = (),
    ) -> None:
        self.provider = provider
        self.domain = domain
        self.version = version
        self.metadata = {} if metadata is None else metadata
        if isinstance(dependencies, (str, bytes)):
            raise TypeError("cost spec dependencies must be an iterable of strings.")
        try:
            normalized_dependencies = _materialize_cost_batch(
                dependencies,
                label="cost spec dependencies",
                limit=_MAX_METADATA_ENTRIES,
            )
        except TypeError as error:
            raise TypeError(
                "cost spec dependencies must be an iterable of strings."
            ) from error
        self.dependencies = cast(tuple[str, ...], tuple(normalized_dependencies))
        self.__post_init__()
        self.seal()

    def __post_init__(self) -> None:
        if not callable(self.provider):
            raise TypeError("cost spec provider must be callable.")
        if self.domain not in {"row", "sample"}:
            raise ValueError("cost spec domain must be 'row' or 'sample'.")
        _nonempty_string(self.version, "cost spec version")
        metadata = _normalize_string_metadata(self.metadata)
        try:
            dependencies = tuple(
                _bounded_cost_string(
                    value,
                    "cost spec dependency",
                    maximum=_MAX_METADATA_STRING_BYTES,
                )
                for value in _materialize_cost_batch(
                    self.dependencies,
                    label="cost spec dependencies",
                    limit=_MAX_METADATA_ENTRIES,
                )
            )
        except (TypeError, ValueError):
            raise
        self.metadata = MappingProxyType(metadata)
        self.dependencies = dependencies
        forbidden = {
            value
            for value in dependencies
            if value in {"epoch", "seed", "shuffle", "order", "pool", "pool_id"}
        }
        if forbidden:
            raise ValueError(
                "cost spec depends on read-side ordering values; create a new "
                f"versioned identity instead: {sorted(forbidden)!r}"
            )

    @classmethod
    def from_row(
        cls,
        row_cost_fn: Callable[[Any], int],
        *,
        version: str = "v1",
        metadata: Mapping[str, str] | None = None,
        dependencies: Iterable[str] = (),
    ) -> CostSpec:
        """Declare a callback that consumes a lightweight cost row."""

        # Pass the caller-owned iterable through the bounded constructor once;
        # never eagerly tuple() an infinite dependency stream before the
        # object can enforce its entry limit.
        return cls(
            provider=row_cost_fn,
            domain="row",
            version=version,
            metadata={} if metadata is None else metadata,
            dependencies=dependencies,
        )

    @classmethod
    def from_sample(
        cls,
        sample_cost_fn: Callable[[Any], int],
        *,
        version: str = "v1",
        metadata: Mapping[str, str] | None = None,
        dependencies: Iterable[str] = (),
    ) -> CostSpec:
        """Declare a producer-only callback that consumes a decoded sample."""

        return cls(
            provider=sample_cost_fn,
            domain="sample",
            version=version,
            metadata={} if metadata is None else metadata,
            dependencies=dependencies,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "domain": self.domain,
            "version": self.version,
            "metadata": dict(sorted(self.metadata.items())),
            "dependencies": list(self.dependencies),
        }

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        """Rebuild through validation because ``mappingproxy`` is not picklable."""

        return (
            type(self),
            (
                self.provider,
                self.domain,
                self.version,
                dict(self.metadata),
                self.dependencies,
            ),
        )


class CostManifestMismatch(ValueError):
    """Raised when a manifest is opened with a different cost context."""


__all__ = [
    "CostBucketError",
    "CostContext",
    "CostFailure",
    "CostIdentity",
    "CostManifestMismatch",
    "CostProducerCancelled",
    "CostProducerError",
    "CostProducerPhase",
    "CostProducerStatus",
    "CostProductionError",
    "CostReaderStatus",
    "CostReaderWaitEvent",
    "CostScopeError",
    "CostSpec",
    "CostStageStats",
    "LocalShardScope",
]
