"""Shared cost storage and identity primitives.

This layer owns persisted records, identity comparison and bounded index/log
utilities. It never imports manifests, readers, producers or package facades.
"""

from __future__ import annotations
import json
import os
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    cast,
)
import torch.distributed as dist
from ..._io.files import StatFingerprint, stat_fingerprint
from ..._io.locking import FileLockError
from ._cost_limits import (
    _GROUP_IDENTITY_SCHEMA_VERSION,
    _MAX_COST_ARTIFACT_FILES,
    _MAX_FAILURE_MESSAGE_LENGTH,
    _MAX_METADATA_TOTAL_BYTES,
    _MAX_TAIL_REPAIR_BYTES,
    _bounded_cost_integer,
    _bounded_cost_string,
    _bounded_error_message,
    _bounded_mapping_copy,
    _bounded_stored_text,
    _bounded_world_size,
    _cost_limit_diagnostic,
    _non_negative_int,
    _nonempty_string,
    _normalize_string_metadata,
    _positive_int,
    _safe_process_max_rss_bytes,
)
from .types import (
    CostContext,
    CostFailure,
    CostIdentity,
    CostManifestMismatch,
    CostReuse,
    CostScopeError,
    LocalShardScope,
    _RANK_LOCAL_IDENTITY_FIELDS,
    compare_identity_fields,
    identity_fields,
)

# These fields describe the local shard/session and must not be written into
# the manifest-wide ``metadata.json`` context.  The manifest root is shared by
# all DDP ranks; rank-specific identity is persisted in one file per shard
# instead (see ``CostManifest._ensure_identity``).
_ROOT_OPTIONAL_IDENTITY_FIELDS = frozenset(
    {
        "dataset_revision",
        "sharding_version",
        "cost_row_version",
        "cost_fn_version",
    }
)


def _cost_failure_from_row(
    row: Sequence[object],
    *,
    label: str,
) -> CostFailure:
    """Build a failure snapshot from one bounded SQLite row.

    The sidecar is a recovery artifact and can outlive the process that wrote
    it.  Do not let a corrupt/hand-edited TEXT value bypass the in-memory
    diagnostic limits on the read path.
    """

    sample_id = _nonempty_string(row[0], f"{label} sample_id")
    stage = _nonempty_string(row[1], f"{label} stage")
    error_type = _nonempty_string(row[2], f"{label} error_type")
    message = _bounded_stored_text(
        row[3],
        f"{label} message",
        maximum=_MAX_FAILURE_MESSAGE_LENGTH,
    )
    attempts = _positive_int(row[4], f"{label} attempts")
    index = None if row[5] is None else _non_negative_int(row[5], f"{label} index")
    try:
        created_at = float(cast(float | int | str, row[6]))
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{label} created_at must be numeric.") from error
    return CostFailure(
        sample_id=sample_id,
        stage=stage,
        error_type=error_type,
        message=message,
        attempts=attempts,
        index=index,
        created_at=created_at,
        metadata=_decode_failure_metadata(row[7]),
    )


@dataclass(frozen=True)
class _CostGroupIdentity:
    """Rank-invariant identity committed once for one shared DDP root."""

    signature: str
    universe_id: str | None
    world_size: int
    dataset_revision: str
    sharding_version: str
    cost_row_version: str | None
    cost_fn_version: str | None
    metadata: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": _GROUP_IDENTITY_SCHEMA_VERSION,
            "signature": self.signature,
            "universe_id": self.universe_id,
            "world_size": self.world_size,
            "dataset_revision": self.dataset_revision,
            "sharding_version": self.sharding_version,
            "cost_row_version": self.cost_row_version,
            "cost_fn_version": self.cost_fn_version,
            "metadata": dict(self.metadata),
        }


class _CostManifestBusy(TimeoutError, RuntimeError):
    """Internal signal for a bounded manifest lock acquisition failure.

    ``RuntimeError`` is retained as a compatibility base for older private
    callers, while ``TimeoutError`` lets generic bounded-I/O handling classify
    the signal without inspecting its message.
    """


@dataclass
class _ShardState:
    """Read cursor for one append-only JSONL shard."""

    fingerprint: StatFingerprint
    offset: int
    line_number: int


@dataclass(frozen=True)
class _CoverageGap:
    """Bounded preview and total count for missing local coverage."""

    preview: tuple[str, ...]
    count: int

    def __bool__(self) -> bool:
        return self.count > 0


def _manifest_call(operation: Callable[[], Any]) -> Any:
    """Convert bounded lock contention into a source-local busy signal."""

    try:
        return operation()
    except (FileLockError, TimeoutError) as error:
        raise _CostManifestBusy("cost manifest is busy") from error
    except sqlite3.OperationalError as error:
        if "locked" in _bounded_error_message(error).lower():
            raise _CostManifestBusy("cost manifest index is busy") from error
        raise


def _file_state(path: Path) -> StatFingerprint | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat_fingerprint(stat)


def _bounded_artifact_paths(
    root: Path,
    pattern: str,
    *,
    label: str,
    limit: int = _MAX_COST_ARTIFACT_FILES,
) -> tuple[Path, ...]:
    """Enumerate manifest artifacts without retaining an unbounded listing."""

    paths: list[Path] = []
    iterator = iter(root.glob(pattern))
    for _ in range(limit):
        try:
            paths.append(next(iterator))
        except StopIteration:
            return tuple(sorted(paths))
    try:
        next(iterator)
    except StopIteration:
        return tuple(sorted(paths))
    _cost_limit_diagnostic(
        f"{label} exceeds the bounded artifact count of {limit}",
        event="cost_artifact_count_limit_rejected",
        fields={
            "artifact_pattern": pattern,
            "artifact_count_limit": limit,
            "observed_artifact_count": limit + 1,
            "retention_bounded": True,
            "memory_retention_bounded": True,
            "disk_retention_bounded": False,
            "process_max_rss_bytes": _safe_process_max_rss_bytes(),
        },
    )
    raise ValueError(f"{label} exceeds the bounded artifact count of {limit}.")


def _bounded_sqlite_text_set(
    cursor: Any,
    *,
    label: str,
    limit: int = _MAX_COST_ARTIFACT_FILES,
) -> set[str]:
    """Consume a SQLite text column without retaining an unbounded set."""

    values: set[str] = set()
    for _ in range(limit):
        row = cursor.fetchone()
        if row is None:
            return values
        if not row:
            continue
        values.add(_bounded_cost_string(row[0], label))
    if cursor.fetchone() is not None:
        _cost_limit_diagnostic(
            f"{label} exceeds the bounded artifact count of {limit}",
            event="cost_artifact_count_limit_rejected",
            fields={
                "artifact_count_limit": limit,
                "observed_artifact_count": limit + 1,
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": False,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            },
        )
        raise ValueError(f"{label} exceeds the bounded artifact count of {limit}.")
    return values


def _repair_incomplete_tail(path: Path) -> None:
    """Drop an unterminated JSONL suffix before appending a new row.

    A malformed tail with no newline can otherwise make repair scan the whole
    append-only log backwards.  Keep this write-side recovery bounded; a
    larger tail belongs in an explicit maintenance repair rather than a
    foreground planner call.
    """

    try:
        with path.open("r+b") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            if size == 0:
                return
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) == b"\n":
                return
            search_end = size
            scanned = 0
            while search_end > 0 and scanned < _MAX_TAIL_REPAIR_BYTES:
                chunk_start = max(
                    0,
                    search_end - min(64 * 1024, _MAX_TAIL_REPAIR_BYTES - scanned),
                )
                handle.seek(chunk_start)
                chunk = handle.read(search_end - chunk_start)
                newline = chunk.rfind(b"\n")
                if newline >= 0:
                    handle.truncate(chunk_start + newline + 1)
                    return
                scanned += search_end - chunk_start
                search_end = chunk_start
            if search_end > 0:
                raise _CostManifestBusy(
                    "incomplete cost-manifest tail exceeds the bounded "
                    f"repair window of {_MAX_TAIL_REPAIR_BYTES} bytes"
                )
            handle.truncate(0)
    except FileNotFoundError:
        return


def _requires_shard_reload(
    previous: _ShardState,
    fingerprint: StatFingerprint,
    *,
    path: Path,
) -> bool:
    """Return whether an append-only cursor can no longer be trusted.

    A file rewritten in place can grow beyond the old cursor, which is
    indistinguishable from an append using stat metadata alone.  Verify that
    the cursor still lands between complete JSONL records before accepting a
    growing file as an append; otherwise rebuild the shard index from zero.
    """

    _device, inode, size, mtime_ns, ctime_ns = fingerprint
    (
        _previous_device,
        previous_inode,
        previous_size,
        previous_mtime_ns,
        previous_ctime_ns,
    ) = previous.fingerprint
    if inode != previous_inode or size < previous.offset:
        return True
    metadata_changed = (mtime_ns, ctime_ns) != (
        previous_mtime_ns,
        previous_ctime_ns,
    )
    if not metadata_changed:
        return False
    if size <= previous_size:
        return True
    return not _jsonl_cursor_boundary(path, previous.offset, size)


def _jsonl_cursor_boundary(path: Path, offset: int, size: int) -> bool:
    """Return whether ``offset`` is a complete JSONL record boundary."""

    if offset < 0 or offset > size:
        return False
    if offset == 0:
        return True
    try:
        with path.open("rb") as handle:
            handle.seek(offset - 1)
            if handle.read(1) != b"\n":
                return False
            if offset == size:
                return True
            return handle.read(1) == b"{"
    except (FileNotFoundError, OSError):
        return False


def _same_file_version(
    left: StatFingerprint,
    right: StatFingerprint,
) -> bool:
    """Compare a shared file without its host-local device identifier."""

    return left[1:] == right[1:]


def _cursor_matches(
    previous: _ShardState | None,
    fingerprint: StatFingerprint | None,
) -> bool:
    """Return whether a durable cursor reaches the current file boundary."""

    if previous is None or fingerprint is None:
        return previous is None and fingerprint is None
    return previous.offset == fingerprint[2] and _same_file_version(
        previous.fingerprint,
        fingerprint,
    )


def _rank() -> int:
    try:
        if dist.is_available() and dist.is_initialized():
            return _bounded_cost_integer(
                dist.get_rank(),
                name="DDP rank",
                require_non_negative=True,
            )
    except RuntimeError:
        # A process group can be torn down while a child is starting. The
        # launcher environment remains the next reliable identity source.
        pass
    value = os.environ.get("RANK", "0")
    try:
        value = _bounded_cost_string(value, "RANK", maximum=32)
        return _bounded_cost_integer(
            int(value),
            name="RANK",
            require_non_negative=True,
        )
    except (TypeError, ValueError) as error:
        raise ValueError("RANK must be an integer.") from error


def _world_size() -> int:
    """Return the launcher world size, defaulting to a single rank."""

    try:
        if dist.is_available() and dist.is_initialized():
            return _bounded_world_size(
                dist.get_world_size(),
                name="DDP world size",
            )
    except RuntimeError:
        pass
    value = os.environ.get("WORLD_SIZE", "1")
    try:
        value = _bounded_cost_string(value, "WORLD_SIZE", maximum=32)
        return _bounded_world_size(int(value), name="WORLD_SIZE")
    except (TypeError, ValueError) as error:
        raise ValueError("WORLD_SIZE must be a positive integer.") from error


def _group_identity(identity: CostIdentity) -> _CostGroupIdentity:
    """Project one rank identity onto its immutable DDP-wide fields."""

    if not isinstance(identity, CostIdentity):
        raise TypeError("identity must be a CostIdentity.")
    metadata = dict(identity.metadata)

    def committed_field(name: str, value: str | None) -> str | None:
        metadata_value = metadata.pop(name, None)
        if metadata_value is not None and value is not None and metadata_value != value:
            raise CostManifestMismatch(
                f"cost identity field {name!r} conflicts with identity metadata: "
                f"field={value!r}, metadata={metadata_value!r}."
            )
        return value if value is not None else metadata_value

    metadata_world_size = metadata.pop("world_size", None)
    if metadata_world_size is not None and metadata_world_size != str(
        identity.world_size
    ):
        raise CostManifestMismatch(
            "cost identity world_size conflicts with identity metadata: "
            f"field={identity.world_size}, metadata={metadata_world_size!r}."
        )
    metadata.pop("rank_id", None)
    metadata.pop("scope_digest", None)
    dataset_revision = committed_field(
        "dataset_revision",
        identity.dataset_revision,
    )
    if dataset_revision is None:
        raise CostManifestMismatch(
            "a complete cost group identity requires dataset_revision."
        )
    sharding_version = committed_field(
        "sharding_version",
        identity.sharding_version,
    )
    assert sharding_version is not None
    cost_row_version = committed_field(
        "cost_row_version",
        identity.cost_row_version,
    )
    cost_fn_version = committed_field(
        "cost_fn_version",
        identity.cost_fn_version,
    )
    return _CostGroupIdentity(
        signature=identity.signature,
        universe_id=identity.universe_id,
        world_size=identity.world_size,
        dataset_revision=dataset_revision,
        sharding_version=sharding_version,
        cost_row_version=cost_row_version,
        cost_fn_version=cost_fn_version,
        metadata=tuple(sorted(metadata.items())),
    )


def _planner_group_identity(
    identity: CostIdentity | CostContext | None,
    *,
    world_size: int | None = None,
    dataset_revision: str | None = None,
    sharding_version: str | None = None,
    cost_row_version: str | None = None,
    cost_fn_version: str | None = None,
) -> dict[str, object] | None:
    """Project a cost declaration onto the rank-invariant planner identity.

    The persisted group header and the DDP planner handshake must use the same
    field rules.  In particular, rank and scope digest are deliberately
    excluded while topology and all result-affecting versions remain part of
    the projection.  A declaration can be partial before producer startup;
    the planner keeps the explicit ``None`` values in that case and fills
    fields supplied by the live scope when available.

    This helper is intentionally private: it is a serialization primitive for
    the dataset planner, not a second public manifest identity API.
    """

    if identity is None:
        return None
    if not isinstance(identity, (CostIdentity, CostContext)):
        raise TypeError("identity must be CostIdentity, CostContext, or None.")
    if world_size is not None:
        world_size = _bounded_world_size(world_size, name="planner world_size")

    metadata = dict(identity.metadata)

    def selected(
        name: str,
        value: str | None,
        fallback: str | None = None,
    ) -> str | None:
        metadata_value = metadata.pop(name, None)
        if metadata_value is not None and value is not None and metadata_value != value:
            raise CostManifestMismatch(
                f"cost identity field {name!r} conflicts with identity metadata: "
                f"field={value!r}, metadata={metadata_value!r}."
            )
        if value is not None:
            return value
        if metadata_value is not None:
            return metadata_value
        return fallback

    if isinstance(identity, CostIdentity):
        declared_world_size: int | None = identity.world_size
        declared_sharding = identity.sharding_version
        declared_revision = identity.dataset_revision
        declared_row_version = identity.cost_row_version
        declared_fn_version = identity.cost_fn_version
    else:
        declared_world_size = None
        declared_sharding = None
        declared_revision = None
        declared_row_version = None
        declared_fn_version = None

    metadata_world_size = metadata.pop("world_size", None)
    if metadata_world_size is not None:
        try:
            parsed_world_size = _bounded_world_size(
                int(metadata_world_size),
                name="cost identity metadata world_size",
            )
        except (TypeError, ValueError) as error:
            raise CostManifestMismatch(
                "cost identity metadata world_size must be an integer."
            ) from error
        if declared_world_size is not None and parsed_world_size != declared_world_size:
            raise CostManifestMismatch(
                "cost identity world_size conflicts with identity metadata: "
                f"field={declared_world_size}, metadata={metadata_world_size!r}."
            )
        declared_world_size = parsed_world_size
    # ``CostIdentity.to_rank_context()`` is useful for diagnostics and may be
    # carried through a generic CostContext declaration.  Its rank and local
    # scope fields must never become part of the DDP-wide planner identity;
    # world size is handled above as the shared topology field.
    metadata.pop("rank_id", None)
    metadata.pop("scope_digest", None)
    if world_size is not None:
        if declared_world_size is not None and declared_world_size != world_size:
            raise CostManifestMismatch(
                "cost identity world_size does not match planner world_size: "
                f"identity={declared_world_size}, planner={world_size}."
            )
        declared_world_size = world_size

    selected_revision = selected(
        "dataset_revision",
        declared_revision,
        dataset_revision,
    )
    selected_sharding = selected(
        "sharding_version",
        declared_sharding,
        sharding_version or "v1",
    )
    selected_row_version = selected(
        "cost_row_version",
        declared_row_version,
        cost_row_version,
    )
    selected_fn_version = selected(
        "cost_fn_version",
        declared_fn_version,
        cost_fn_version,
    )

    # ``_group_identity`` is the authority for complete declarations.  Use it
    # whenever the required revision is known, so metadata ordering and
    # reserved-field handling cannot drift from manifest validation.
    if selected_revision is not None and declared_world_size is not None:
        normalized = CostIdentity(
            signature=identity.signature,
            universe_id=identity.universe_id,
            rank_id=(identity.rank_id if isinstance(identity, CostIdentity) else 0),
            world_size=declared_world_size,
            dataset_revision=selected_revision,
            sharding_version=selected_sharding or "v1",
            scope_digest=(
                identity.scope_digest if isinstance(identity, CostIdentity) else None
            ),
            cost_row_version=selected_row_version,
            cost_fn_version=selected_fn_version,
            metadata=metadata,
        )
        return _group_identity(normalized).to_dict()

    # A partial context is valid before a producer has attached its concrete
    # scope. Keep the same key shape as a group header but do not pretend it is
    # persistable: ``dataset_revision`` remains explicitly ``None``.
    return {
        "schema_version": _GROUP_IDENTITY_SCHEMA_VERSION,
        "signature": identity.signature,
        "universe_id": identity.universe_id,
        "world_size": declared_world_size,
        "dataset_revision": selected_revision,
        "sharding_version": selected_sharding or "v1",
        "cost_row_version": selected_row_version,
        "cost_fn_version": selected_fn_version,
        "metadata": dict(sorted(metadata.items())),
    }


def _parse_group_identity(value: object) -> _CostGroupIdentity:
    """Parse one versioned group header without accepting implicit upgrades."""

    if not isinstance(value, Mapping):
        raise TypeError("group identity must be an object")
    required_fields = {
        "schema_version",
        "signature",
        "universe_id",
        "world_size",
        "dataset_revision",
        "sharding_version",
        "cost_row_version",
        "cost_fn_version",
        "metadata",
    }
    try:
        bounded_value = _bounded_mapping_copy(
            cast(Mapping[object, object], value),
            label="group identity",
        )
    except (TypeError, ValueError):
        raise
    if set(bounded_value) != required_fields:
        raise ValueError(
            "group identity fields do not match schema: "
            f"expected={sorted(required_fields)!r}, found={sorted(value)!r}"
        )
    schema_version = value.get("schema_version")
    if (
        type(schema_version) is not int
        or schema_version != _GROUP_IDENTITY_SCHEMA_VERSION
    ):
        raise ValueError(
            f"unsupported group identity schema_version: {schema_version!r}"
        )
    value = bounded_value
    signature = _nonempty_string(value.get("signature"), "group signature")
    universe_id = value.get("universe_id")
    if universe_id is not None:
        universe_id = _nonempty_string(universe_id, "group universe_id")
    world_size = _bounded_world_size(value.get("world_size"), name="group world_size")
    dataset_revision = _nonempty_string(
        value.get("dataset_revision"),
        "group dataset_revision",
    )
    sharding_version = _nonempty_string(
        value.get("sharding_version"),
        "group sharding_version",
    )

    def optional_string(name: str) -> str | None:
        item = value.get(name)
        return None if item is None else _nonempty_string(item, f"group {name}")

    metadata_value = value.get("metadata")
    if not isinstance(metadata_value, Mapping):
        raise TypeError("group identity metadata must be a mapping")
    metadata = _normalize_string_metadata(metadata_value)
    reserved = (
        _RANK_LOCAL_IDENTITY_FIELDS | _ROOT_OPTIONAL_IDENTITY_FIELDS
    ).intersection(metadata)
    if reserved:
        raise ValueError(
            f"group identity metadata duplicates reserved fields: {sorted(reserved)!r}"
        )
    return _CostGroupIdentity(
        signature=signature,
        universe_id=universe_id,
        world_size=world_size,
        dataset_revision=dataset_revision,
        sharding_version=sharding_version,
        cost_row_version=optional_string("cost_row_version"),
        cost_fn_version=optional_string("cost_fn_version"),
        metadata=tuple(sorted(metadata.items())),
    )


def _group_context(group: _CostGroupIdentity) -> CostContext:
    """Reconstruct the rank-invariant context represented by a group header."""

    metadata = dict(group.metadata)
    metadata["dataset_revision"] = group.dataset_revision
    metadata["sharding_version"] = group.sharding_version
    if group.cost_row_version is not None:
        metadata["cost_row_version"] = group.cost_row_version
    if group.cost_fn_version is not None:
        metadata["cost_fn_version"] = group.cost_fn_version
    return CostContext(group.signature, group.universe_id, metadata)


def _group_identity_fields(group: _CostGroupIdentity) -> dict[str, object]:
    """Flatten one committed group header into the shared comparison shape."""

    return {
        "signature": group.signature,
        "universe_id": group.universe_id,
        "world_size": group.world_size,
        "dataset_revision": group.dataset_revision,
        "sharding_version": group.sharding_version,
        "cost_row_version": group.cost_row_version,
        "cost_fn_version": group.cost_fn_version,
        "metadata": dict(group.metadata),
    }


def _validate_group_identity(
    committed: _CostGroupIdentity,
    requested: _CostGroupIdentity,
    *,
    reuse: CostReuse = CostReuse.STRICT,
) -> None:
    """Reject a conflicting rank while allowing omitted optional versions."""

    comparison = compare_identity_fields(
        _group_identity_fields(committed),
        _group_identity_fields(requested),
        reuse=reuse,
        fields=(
            "signature",
            "universe_id",
            "world_size",
            "sharding_version",
            "dataset_revision",
            "cost_row_version",
            "cost_fn_version",
            "metadata",
        ),
    )
    if comparison.conflicts:
        raise CostManifestMismatch(
            "cost group identity does not match the committed DDP root: "
            f"fields={sorted(comparison.conflicts)!r}, "
            f"requested={requested.to_dict()!r}, "
            f"committed={committed.to_dict()!r}."
        )


def _identity_with_group(
    identity: CostIdentity,
    group: _CostGroupIdentity,
    *,
    reuse: CostReuse = CostReuse.STRICT,
) -> CostIdentity:
    """Validate and complete omitted versions from one committed group."""

    if not isinstance(identity, CostIdentity):
        raise TypeError("identity must be a CostIdentity.")
    metadata = dict(identity.metadata)

    def requested_field(name: str, value: str | None) -> str | None:
        metadata_value = metadata.pop(name, None)
        if metadata_value is not None and value is not None and metadata_value != value:
            if reuse is not CostReuse.SAMPLE_IDENTITY:
                raise CostManifestMismatch(
                    f"cost identity field {name!r} conflicts with identity metadata: "
                    f"field={value!r}, metadata={metadata_value!r}."
                )
            return value
        return value if value is not None else metadata_value

    metadata_world_size = metadata.pop("world_size", None)
    if metadata_world_size is not None and metadata_world_size != str(
        identity.world_size
    ):
        raise CostManifestMismatch(
            "cost identity world_size conflicts with identity metadata: "
            f"field={identity.world_size}, metadata={metadata_world_size!r}."
        )
    metadata.pop("rank_id", None)
    metadata.pop("scope_digest", None)
    dataset_revision = requested_field(
        "dataset_revision",
        identity.dataset_revision,
    )
    cost_row_version = requested_field(
        "cost_row_version",
        identity.cost_row_version,
    )
    cost_fn_version = requested_field(
        "cost_fn_version",
        identity.cost_fn_version,
    )
    identity_for_compare = identity_fields(identity)
    identity_for_compare["metadata"] = dict(metadata)
    comparison = compare_identity_fields(
        identity_for_compare,
        _group_identity_fields(group),
        reuse=reuse,
        fields=(
            "signature",
            "universe_id",
            "world_size",
            "sharding_version",
            "dataset_revision",
            "cost_row_version",
            "cost_fn_version",
            "metadata",
        ),
    )
    if comparison.conflicts:
        raise CostManifestMismatch(
            "cost group identity does not match the committed DDP root: "
            f"fields={sorted(comparison.conflicts)!r}, "
            f"requested={identity.to_dict()!r}, "
            f"committed={group.to_dict()!r}."
        )
    return CostIdentity(
        signature=identity.signature,
        universe_id=identity.universe_id,
        rank_id=identity.rank_id,
        world_size=group.world_size,
        dataset_revision=(
            dataset_revision if dataset_revision is not None else group.dataset_revision
        ),
        sharding_version=group.sharding_version,
        scope_digest=identity.scope_digest,
        cost_row_version=(
            group.cost_row_version if cost_row_version is None else cost_row_version
        ),
        cost_fn_version=(
            group.cost_fn_version if cost_fn_version is None else cost_fn_version
        ),
        metadata=identity.metadata,
    )


def _merge_legacy_group_identities(
    requested: _CostGroupIdentity,
    legacy: tuple[_CostGroupIdentity, ...],
) -> _CostGroupIdentity:
    """Build one header after explicitly validating every legacy rank."""

    if not legacy:
        raise CostManifestMismatch("legacy group migration found no rank identities")
    for identity in legacy:
        comparison = compare_identity_fields(
            _group_identity_fields(identity),
            _group_identity_fields(requested),
            fields=(
                "signature",
                "universe_id",
                "world_size",
                "dataset_revision",
                "sharding_version",
                "metadata",
            ),
        )
        if comparison.conflicts:
            raise CostManifestMismatch(
                "legacy rank identities disagree with the requested group: "
                f"fields={sorted(comparison.conflicts)!r}."
            )

    selected_versions: dict[str, str | None] = {}
    for name in ("cost_row_version", "cost_fn_version"):
        values = {
            value
            for value in (
                getattr(requested, name),
                *(getattr(identity, name) for identity in legacy),
            )
            if value is not None
        }
        if len(values) > 1:
            raise CostManifestMismatch(
                "legacy rank identities disagree on group identity field "
                f"{name!r}: {sorted(values)!r}."
            )
        selected_versions[name] = next(iter(values), None)
    return _CostGroupIdentity(
        signature=requested.signature,
        universe_id=requested.universe_id,
        world_size=requested.world_size,
        dataset_revision=requested.dataset_revision,
        sharding_version=requested.sharding_version,
        cost_row_version=selected_versions["cost_row_version"],
        cost_fn_version=selected_versions["cost_fn_version"],
        metadata=requested.metadata,
    )


def _rank_from_artifact_name(
    name: str,
    *,
    prefix: str,
    suffix: str,
    label: str,
) -> int:
    if not name.startswith(prefix) or not name.endswith(suffix):
        raise CostManifestMismatch(f"invalid {label} filename: {name!r}")
    raw_rank = name[len(prefix) : len(name) - len(suffix)]
    if (
        not raw_rank
        or len(raw_rank) > 32
        or not raw_rank.isascii()
        or not raw_rank.isdigit()
    ):
        raise CostManifestMismatch(f"invalid {label} filename: {name!r}")
    try:
        return _bounded_cost_integer(
            int(raw_rank),
            name=f"{label} rank",
            require_non_negative=True,
        )
    except (TypeError, ValueError) as error:
        raise CostManifestMismatch(f"invalid {label} filename: {name!r}") from error


def _contexts_compatible(
    expected: object,
    actual: object,
    *,
    reuse: CostReuse = CostReuse.STRICT,
) -> bool:
    """Compare root contexts while allowing omitted identity extensions.

    ``CostContext`` predates the rank-local producer and callers are allowed
    to initialize a manifest with only a signature.  A later explicit
    producer adds revision/version fields through ``CostIdentity``; requiring
    exact dictionary equality would make that valid upgrade look like a cache
    conflict.  Ordinary user metadata remains exact; the identity fields use
    the shared strict/soft comparison.
    """

    if not isinstance(expected, Mapping) or not isinstance(actual, Mapping):
        return False
    expected_fields = identity_fields(expected)
    actual_fields = identity_fields(actual)
    comparison = compare_identity_fields(
        expected_fields,
        actual_fields,
        reuse=reuse,
        fields=(
            "signature",
            "universe_id",
            "sharding_version",
            "dataset_revision",
            "cost_row_version",
            "cost_fn_version",
        ),
        missing_ok=True,
    )
    if comparison.conflicts:
        return False
    expected_metadata = expected_fields["metadata"]
    actual_metadata = actual_fields["metadata"]
    if not isinstance(expected_metadata, Mapping) or not isinstance(
        actual_metadata, Mapping
    ):
        return False
    try:
        expected_metadata = _normalize_string_metadata(expected_metadata)
        actual_metadata = _normalize_string_metadata(actual_metadata)
    except (TypeError, ValueError):
        return False
    ordinary_keys = (
        set(expected_metadata) | set(actual_metadata)
    ) - _ROOT_OPTIONAL_IDENTITY_FIELDS
    for key in ordinary_keys:
        if expected_metadata.get(key) != actual_metadata.get(key):
            return False
    return True


def _complete_identity(
    existing: CostIdentity,
    requested: CostIdentity,
    *,
    reuse: CostReuse = CostReuse.STRICT,
) -> CostIdentity:
    """Merge omitted optional identity fields without changing commitments.

    Identity files can be created by a context-only opener before a producer
    has a concrete scope or cost implementation version.  In that case the
    first producer may fill ``None`` fields.  Any two non-empty values must
    still agree; rank, world size, signature, sharding version, and metadata
    are never mergeable.  Under ``CostReuse.SAMPLE_IDENTITY`` the soft
    provenance fields may also differ, and the requested (newer) value wins so
    the manifest records the latest producer's provenance.
    """

    if not isinstance(existing, CostIdentity) or not isinstance(
        requested, CostIdentity
    ):
        raise TypeError("identity values must be CostIdentity instances.")
    comparison = compare_identity_fields(
        identity_fields(existing),
        identity_fields(requested),
        reuse=reuse,
    )
    if comparison.conflicts:
        raise CostManifestMismatch(
            f"cost identity fields differ: {sorted(comparison.conflicts)!r}"
        )

    def choose_optional(name: str) -> str | None:
        old = getattr(existing, name)
        new = getattr(requested, name)
        return new if new is not None else old

    return CostIdentity(
        signature=existing.signature,
        universe_id=existing.universe_id,
        rank_id=existing.rank_id,
        world_size=existing.world_size,
        dataset_revision=choose_optional("dataset_revision"),
        sharding_version=existing.sharding_version,
        scope_digest=choose_optional("scope_digest"),
        cost_row_version=choose_optional("cost_row_version"),
        cost_fn_version=choose_optional("cost_fn_version"),
        metadata=existing.metadata,
    )


def _assert_identity_match(
    left: CostIdentity | CostContext,
    right: CostIdentity | CostContext,
    *,
    scope: LocalShardScope | None = None,
    label: str = "cost identities",
    reuse: CostReuse = CostReuse.STRICT,
) -> None:
    """Require two identity declarations to describe the same universe.

    ``CostContext`` is the legacy/root-only form, while ``CostIdentity`` also
    carries rank-local fields.  When a scope is available, project contexts
    into that scope and use the same optional-field merge rules as manifest
    initialization.  Without a scope, compare the root contexts and any
    local fields present on both full identities. Under
    ``CostReuse.SAMPLE_IDENTITY`` the soft provenance fields are ignored.
    """

    if not isinstance(left, (CostIdentity, CostContext)):
        raise TypeError("identity values must be CostIdentity or CostContext.")
    if not isinstance(right, (CostIdentity, CostContext)):
        raise TypeError("identity values must be CostIdentity or CostContext.")

    if scope is not None:

        def project(value: CostIdentity | CostContext) -> CostIdentity:
            if isinstance(value, CostIdentity):
                return value
            return CostIdentity.from_context(
                value,
                rank_id=scope.rank_id,
                world_size=scope.world_size,
                dataset_revision=scope.dataset_revision,
                sharding_version=scope.sharding_version,
                scope_digest=scope.digest,
            )

        try:
            _complete_identity(project(left), project(right), reuse=reuse)
        except (CostManifestMismatch, CostScopeError, TypeError):
            raise CostManifestMismatch(f"{label} do not match.") from None
        return

    def root_context(value: CostIdentity | CostContext) -> dict[str, object]:
        # ``CostIdentity`` projects to the rank-invariant root context;
        # ``CostContext`` is already in that form and has no ``to_context``
        # method of its own.
        return (
            value.to_context().to_dict()
            if isinstance(value, CostIdentity)
            else value.to_dict()
        )

    if not _contexts_compatible(root_context(left), root_context(right), reuse=reuse):
        raise CostManifestMismatch(f"{label} do not match.")
    if isinstance(left, CostIdentity) and isinstance(right, CostIdentity):
        comparison = compare_identity_fields(
            identity_fields(left),
            identity_fields(right),
            reuse=reuse,
            fields=(
                "rank_id",
                "world_size",
                "sharding_version",
                "dataset_revision",
                "scope_digest",
                "cost_row_version",
                "cost_fn_version",
            ),
        )
        if comparison.conflicts:
            raise CostManifestMismatch(f"{label} do not match.")


def _scope_extends(declared: LocalShardScope, wider: LocalShardScope) -> bool:
    """Whether ``wider`` is ``declared`` plus an appended suffix (same shard)."""

    if declared.rank_id != wider.rank_id or declared.world_size != wider.world_size:
        return False
    declared_indexes = declared.indexes
    wider_indexes = wider.indexes
    if len(wider_indexes) < len(declared_indexes):
        return False
    return tuple(wider_indexes[: len(declared_indexes)]) == tuple(declared_indexes)


def _decode_failure_metadata(value: object) -> dict[str, str]:
    if not isinstance(value, str) or not value:
        return {}
    try:
        if str.__len__(value) > _MAX_METADATA_TOTAL_BYTES:
            _cost_limit_diagnostic(
                "durable failure metadata exceeds the bounded decode limit",
                event="cost_failure_metadata_limit_rejected",
                fields={
                    "metadata_total_byte_limit": _MAX_METADATA_TOTAL_BYTES,
                    "retention_bounded": True,
                    "memory_retention_bounded": True,
                    "disk_retention_bounded": True,
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                },
            )
            return {}
        if len(str.encode(value, "utf-8")) > _MAX_METADATA_TOTAL_BYTES:
            return {}
    except (UnicodeError, TypeError):
        return {}
    try:
        decoded = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return {}
    try:
        return _normalize_string_metadata(decoded)
    except (TypeError, ValueError):
        return {}
