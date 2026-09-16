"""Persistent, signature-scoped cost metadata for lazy batch planning.

The manifest is deliberately independent from the planner. An explicit
whole-shard :class:`CostProducer` advances independently, while readers only
wait for and consume durable publications. Reader misses never run ``cost_fn``
as a contention fallback; waits and producer stages remain observable through
structured diagnostics.
"""

from __future__ import annotations

import json
import os
import random
import sqlite3
import threading
import time
import uuid
import weakref
from bisect import bisect_left
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import (
    Any,
    Iterator,
    NoReturn,
    cast,
)

import torch.distributed as dist

from ..._io.files import StatFingerprint, stat_fingerprint
from ..._io.locking import FileLease, FileLockError
from ..._runtime.logging import write_info, write_warning
from ..._validation import positive_float
from ._cost_limits import (
    _CONSUMER_REPORT_BATCH_SIZE,
    _CONSUMER_REPORT_RECENT_ENTRIES,
    _DEFAULT_FAILURE_DETAIL_LIMIT,
    _DEFAULT_PUBLISH_BATCH_SIZE,
    _DEFAULT_PUBLISH_INTERVAL_SECONDS,
    _DEFAULT_WAIT_TIMEOUT,
    _GROUP_IDENTITY_SCHEMA_VERSION,
    _INDEX_BATCH_ROWS,
    _MAX_CONSUMER_REPORT_NO_PROGRESS_CHUNKS,
    _MAX_CONSUMER_REPORT_SCAN_ENTRIES,
    _MAX_COST_ARTIFACT_FILES,
    _MAX_COST_BATCH_ENTRIES,
    _MAX_COST_COMPUTE_WORKERS,
    _MAX_COST_CONFIG_ENTRIES,
    _MAX_FAILURE_MESSAGE_LENGTH,
    _MAX_METADATA_TOTAL_BYTES,
    _MAX_PRESTART_CONSUMED_INDEXES,
    _MAX_TAIL_REPAIR_BYTES,
    _PRODUCER_QUEUE_POLL_SECONDS,
    _PRODUCER_SESSION_SCHEMA_VERSION,
    _READER_CANCEL_POLL_SECONDS,
    _READER_WAIT_EVENT_CAPACITY,
    _bounded_cost_integer,
    _bounded_cost_string,
    _bounded_error_message,
    _bounded_error_type_name,
    _bounded_mapping_copy,
    _bounded_positive_int,
    _bounded_stored_text,
    _bounded_world_size,
    _close_consumed_index_iterator,
    _cost_limit_diagnostic,
    _finite_non_negative_float,
    _materialize_cost_batch,
    _non_negative_int,
    _nonempty_string,
    _normalize_string_metadata,
    _positive_int,
    _safe_process_max_rss_bytes,
    _scope_tracking_bytes,
    _timeout,
    _write_cost_diagnostic,
)
from .types import (
    CostBucketError,
    CostContext,
    CostFailure,
    CostIdentity,
    CostManifestMismatch,
    CostProducerCancelled,
    CostProducerError,
    CostProducerPhase,
    CostProducerStatus,
    CostProductionError,
    CostReaderStatus,
    CostReaderWaitEvent,
    CostScopeError,
    CostSpec,
    CostStageStats,
    LocalShardScope,
    _RANK_LOCAL_IDENTITY_FIELDS,
)


# Manifest owns the durable storage implementation and imports this module's
# shared producer/reader helpers. The package initializer injects the concrete
# class after both modules load; these placeholders keep direct implementation
# imports acyclic while the public package performs the final wiring.
class CostManifest:
    """Runtime placeholder replaced by the package initializer."""

    def __getattr__(self, name: str) -> Any:
        # The concrete manifest is injected by ``cost.__init__``.  This hook
        # keeps static analysis aware that implementation modules may use
        # methods and attributes owned by that concrete class without an
        # import cycle.
        raise AttributeError(name)


CostSource: Any = None
ManifestCostSource: Any = None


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


class CostReader:
    """Read-only view over durable costs and an optional producer session.

    A reader performs bounded point lookups and condition/poll waits only.  It
    never owns a row callback, claims a sample, starts a producer, or changes
    epoch ordering.  A producer may live in another process; in that case the
    reader simply polls the shared SQLite sidecar until the requested deadline.
    """

    def __init__(
        self,
        manifest: Any,
        sample_id: Callable[[int], str],
        *,
        producer: CostProducer | None = None,
        scope: LocalShardScope | None = None,
        identity: CostIdentity | CostContext | None = None,
        wait_timeout: float = _DEFAULT_WAIT_TIMEOUT,
        poll_interval: float = 0.05,
    ) -> None:
        if not isinstance(manifest, CostManifest):
            raise TypeError("manifest must be a CostManifest.")
        if not callable(sample_id):
            raise TypeError("sample_id must be callable.")
        if producer is not None and not isinstance(producer, CostProducer):
            raise TypeError("producer must be a CostProducer or None.")
        if scope is not None and not isinstance(scope, LocalShardScope):
            raise TypeError("scope must be a LocalShardScope or None.")
        # A reader's scope selects the rank-local manifest namespace.  Do this
        # check at construction time as well as in ``declare_scope`` so a
        # caller cannot accidentally pair rank ``r``'s bounds with another
        # rank's manifest shard and wait on an impossible publication.
        if scope is not None and scope.rank_id != manifest.rank:
            raise CostScopeError(
                "cost reader scope rank does not match manifest rank: "
                f"scope_rank={scope.rank_id}, manifest_rank={manifest.rank}."
            )
        if identity is not None and not isinstance(
            identity, (CostIdentity, CostContext)
        ):
            raise TypeError("identity must be CostIdentity, CostContext, or None.")
        producer_scope: LocalShardScope | None = None
        producer_identity: CostIdentity | CostContext | None = None
        if producer is not None:
            if producer.manifest.path.resolve() != manifest.path.resolve():
                raise CostScopeError(
                    "cost reader producer and manifest must use the same path."
                )
            if producer.manifest.rank != manifest.rank:
                raise CostScopeError(
                    "cost reader producer rank does not match manifest rank: "
                    f"producer_rank={producer.manifest.rank}, "
                    f"manifest_rank={manifest.rank}."
                )
            producer_scope = producer.scope
            if producer_scope is None:
                producer_scope = producer._initial_scope
            if producer_scope is not None:
                if producer_scope.rank_id != manifest.rank:
                    raise CostScopeError(
                        "cost reader producer scope rank does not match manifest rank: "
                        f"scope_rank={producer_scope.rank_id}, "
                        f"manifest_rank={manifest.rank}."
                    )
                if scope is not None and producer_scope.digest != scope.digest:
                    raise CostScopeError(
                        "cost reader producer and reader scopes must have the "
                        "same scope_digest."
                    )
            producer_identity = producer.identity or producer._initial_identity
            if identity is not None and producer_identity is not None:
                _assert_identity_match(
                    identity,
                    producer_identity,
                    scope=(scope if scope is not None else producer_scope),
                    label="cost reader identity",
                )
            if identity is None:
                identity = producer_identity
        effective_scope = scope if scope is not None else producer_scope
        if effective_scope is not None:
            # This is a read-only validation.  It accepts a not-yet-started
            # producer (no identity file yet), but rejects a persisted row
            # universe whose rank-local declaration belongs to another scope.
            identity = manifest._validate_scope_identity(effective_scope, identity)
        elif identity is not None:
            # Validate an explicitly supplied identity even for a legacy
            # manifest-wide reader.  Without this check a mismatched identity
            # would be ignored until a cached hit happened to be returned.
            manifest._validate_identity_context(
                identity,
                label="requested cost identity",
            )
        else:
            # A context-only opener may have loaded a persisted rank identity;
            # validate its root context/rank before exposing global lookup.
            persisted = manifest.identity
            if isinstance(persisted, CostIdentity):
                manifest._validate_identity_context(
                    persisted,
                    label="persisted cost identity",
                )
        self.manifest = manifest
        self.sample_id = sample_id
        self.producer = producer
        # ``producer.scope`` is intentionally ``None`` until ``start`` has
        # published the selected scope.  A producer can nevertheless carry a
        # deferred ``_initial_scope``; dropping that declaration here would
        # make this reader select the manifest-wide lookup namespace and could
        # satisfy a cache miss with another rank's row.  Preserve the same
        # effective scope used by the validation above.
        producer_scope = None if producer is None else producer.scope
        if producer is not None and producer_scope is None:
            producer_scope = producer._initial_scope
        self.scope = scope if scope is not None else producer_scope
        self.identity = identity
        self.wait_timeout = positive_float("wait_timeout", wait_timeout)
        self.poll_interval = positive_float("poll_interval", poll_interval)
        # Persisted rank identity is a startup handshake.  Once one read has
        # validated it successfully, avoid re-reading the identity JSON for
        # every point lookup; marker validation remains per-session below.
        self._persisted_identity_validated = bool(
            self.scope is None or isinstance(manifest.identity, CostIdentity)
        )
        self._lock = threading.RLock()
        self._closed = False
        # A reader can be closed while another thread is blocked in ``get``.
        # Use an event rather than relying solely on the producer condition so
        # closing the view wakes that wait promptly without stopping the
        # externally-owned producer.
        self._closed_event = threading.Event()
        self._wait_count = 0
        self._wait_total_seconds = 0.0
        self._last_wait_seconds = 0.0
        self._request_count = 0
        self._immediate_hit_count = 0
        self._waited_miss_count = 0
        self._max_wait_seconds = 0.0
        self._first_wait_request: int | None = None
        self._first_immediate_hit_request: int | None = None
        self._wait_events: deque[CostReaderWaitEvent] = deque(
            maxlen=_READER_WAIT_EVENT_CAPACITY
        )
        self._wait_events_dropped = 0
        self._steady_state_warning_emitted = False
        self._consumer_watermark = -1
        self._epoch = -1
        self._order_id: str | None = None
        self._seed: int | None = None
        if producer is not None:
            producer._register_reader(self)

    def declare_scope(
        self,
        scope: LocalShardScope,
        *,
        identity: CostIdentity | CostContext | None = None,
    ) -> None:
        """Declare (or verify) the immutable rank-local read scope.

        This is a consistency handshake, not a production request.  It is
        safe to call once per epoch; repeated declarations must be identical
        and therefore cannot accidentally retarget a reader at another rank's
        shard.
        """

        self._validate_open()
        if not isinstance(scope, LocalShardScope):
            raise TypeError("scope must be a LocalShardScope.")
        if scope.rank_id != self.manifest.rank:
            raise CostScopeError(
                "cost reader scope rank does not match manifest rank: "
                f"scope_rank={scope.rank_id}, manifest_rank={self.manifest.rank}."
            )
        if identity is not None and not isinstance(
            identity, (CostIdentity, CostContext)
        ):
            raise TypeError("identity must be CostIdentity, CostContext, or None.")
        # ``declare_scope`` may be the first handshake on a reader created
        # before ``CostProducer.start``.  If the producer already carries an
        # initial/deferred scope, reject a different declaration now instead
        # of allowing the reader to wait forever on indexes that producer will
        # never publish.
        producer = self.producer
        producer_lock = nullcontext() if producer is None else producer._lock
        # Scope declarations and producer startup use the same producer ->
        # reader lock order. This makes a deferred reader either adopt the
        # final started scope or fail immediately on a conflicting declaration.
        with producer_lock:
            producer_scope: LocalShardScope | None = None
            producer_identity: CostIdentity | CostContext | None = None
            if producer is not None:
                producer_scope = producer._scope
                if producer_scope is None and producer._phase is CostProducerPhase.IDLE:
                    producer_scope = producer._initial_scope
                if producer_scope is not None and producer_scope.digest != scope.digest:
                    raise CostScopeError(
                        "cost reader scope does not match the attached producer "
                        "scope_digest."
                    )
                producer_identity = producer._identity
                if (
                    producer_identity is None
                    and producer._phase is CostProducerPhase.IDLE
                ):
                    producer_identity = producer._initial_identity
            with self._lock:
                if self._closed:
                    raise RuntimeError("CostReader is closed.")
                declared_scope = self.scope
                declared_identity = self.identity
                if declared_scope is not None and declared_scope.digest != scope.digest:
                    raise CostScopeError(
                        "cost reader scope cannot change after declaration."
                    )
                if identity is not None and declared_identity is not None:
                    _assert_identity_match(
                        identity,
                        declared_identity,
                        scope=scope,
                        label="cost reader identity declaration",
                    )
                selected_identity = identity
                if selected_identity is None:
                    selected_identity = declared_identity
                if selected_identity is None:
                    selected_identity = producer_identity
                if selected_identity is not None and producer_identity is not None:
                    _assert_identity_match(
                        selected_identity,
                        producer_identity,
                        scope=scope,
                        label="cost reader identity",
                    )
                validated_identity = self.manifest._validate_scope_identity(
                    scope,
                    selected_identity,
                )
                self.scope = scope
                self._persisted_identity_validated = False
                self.identity = validated_identity

    def _validate_open(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("CostReader is closed.")

    def _validate_index(self, index: int) -> int:
        resolved = _non_negative_int(index, "index")
        # A reader can be obtained before ``CostProducer.start``. Synchronize
        # its deferred declaration under producer -> reader locks before every
        # lookup, so a start racing the first read cannot leave this operation
        # on the manifest-wide namespace.
        self._sync_producer_declaration()
        # Snapshot the immutable scope once. ``declare_scope`` may run
        # concurrently with a detached reader; choosing bounds and namespace
        # from one reader-lock snapshot prevents a local/global mix. Membership
        # uses the scope's shared binary-search/set representation rather than
        # copying an O(N) frozenset into every reader.
        with self._lock:
            declared_scope = self.scope
            producer = self.producer
        if producer is not None and declared_scope is None:
            # A reader attached to an explicit producer must never fall back
            # to the manifest-wide namespace while that producer is still
            # waiting for its rank-local scope.  Another rank may already
            # have published the same sample_id there, and serving that row
            # would silently mix shards.  The producer can still be started
            # later with ``start(scope=...)``; the next lookup will adopt the
            # declaration through ``_sync_producer_declaration``.
            raise CostScopeError(
                "producer-bound cost reader has no declared rank-local scope; "
                "start the producer with a LocalShardScope before reading."
            )
        if declared_scope is not None and resolved not in declared_scope:
            raise CostScopeError(
                "cost index is outside the declared rank-local scope: "
                f"index={resolved}, rank={self.manifest.rank}, "
                f"scope_digest={declared_scope.digest}."
            )
        return resolved

    def _scope_position(self, index: int) -> int | None:
        """Return the canonical cursor position without adding an O(N) index."""

        with self._lock:
            scope = self.scope
        if scope is None or not scope._strictly_increasing:
            return None
        position = bisect_left(scope.indexes, index)
        if position >= len(scope) or scope.indexes[position] != index:
            return None
        return position

    def _sync_producer_declaration(self) -> CostProducer | None:
        """Adopt a producer's final scope/identity under the canonical lock order."""

        with self._lock:
            producer = self.producer
        if producer is None:
            return None
        with producer._lock:
            with self._lock:
                if self._closed:
                    raise RuntimeError("CostReader is closed.")
                # A source attachment may have rebound this reader while we
                # waited for the producer lock. The new binding will be
                # synchronized by its own handshake; use the current pointer
                # for this read rather than applying stale state.
                if self.producer is not producer:
                    return self.producer
                current_scope = producer._scope
                if current_scope is None and producer._phase is CostProducerPhase.IDLE:
                    current_scope = producer._initial_scope
                if current_scope is None:
                    return producer
                declared_scope = self.scope
                if declared_scope is not None:
                    if (
                        current_scope.rank_id != declared_scope.rank_id
                        or current_scope.world_size != declared_scope.world_size
                        or current_scope.digest != declared_scope.digest
                    ):
                        raise CostScopeError(
                            "cost reader producer scope does not match its "
                            "declared scope: "
                            f"reader_scope_digest={declared_scope.digest}, "
                            f"producer_scope_digest={current_scope.digest}."
                        )
                current_identity = producer._identity
                if (
                    current_identity is None
                    and producer._phase is CostProducerPhase.IDLE
                ):
                    current_identity = producer._initial_identity
                if current_identity is not None and self.identity is not None:
                    _assert_identity_match(
                        self.identity,
                        current_identity,
                        scope=current_scope,
                        label="cost reader and producer identities",
                    )
                validated_identity = self.manifest._validate_scope_identity(
                    current_scope,
                    current_identity if current_identity is not None else self.identity,
                )
                if self.scope is None:
                    self.scope = current_scope
                    self._persisted_identity_validated = False
                if self.identity is None and validated_identity is not None:
                    self.identity = validated_identity
                return producer

    def _sample_id(self, index: int) -> str:
        return _nonempty_string(self.sample_id(index), "sample_id")

    def _identity_ready_for_read(
        self,
        producer_status: CostProducerStatus | None,
    ) -> bool:
        """Ensure a scoped reader never serves rows without its identity.

        A rank shard can outlive the process that produced it.  Looking up a
        row before the per-rank identity file is present would therefore make
        a context-only/legacy row look valid and silently reuse data from an
        unrelated scope.  The producer writes the identity before entering
        ``STARTING``; while that startup write is still in flight we simply
        poll.  Detached readers have no safe way to establish ownership and
        fail explicitly instead of serving a stale hit.
        """

        with self._lock:
            if self._persisted_identity_validated:
                return True
            scope = self.scope
        if scope is None:
            return True
        with self._lock:
            if self._persisted_identity_validated:
                return True
        persisted = self.manifest._read_identity_file()
        if persisted is None:
            # An attached producer may be created before ``start`` and an
            # external producer may be launched after this reader.  In both
            # cases the identity file is the readiness handshake.  Returning
            # False keeps ``try_get`` non-blocking and makes ``get`` poll
            # until the bounded deadline; importantly, a legacy row is never
            # served merely because its sample ID happens to match.
            del producer_status
            return False
        # Validate every persisted field, including cost implementation
        # versions projected into the root context.  Do not rely solely on
        # the identity object captured at reader construction: another
        # process may have started the producer after this reader was made.
        validated = self.manifest._validate_scope_identity(
            scope,
            self.identity,
            require_persisted=True,
            persisted_identity=persisted,
        )
        if validated is not None:
            with self._lock:
                self.identity = validated
                self._persisted_identity_validated = True
        return True

    def _lookup_method(self) -> Callable[..., Any]:
        """Select the rank-local or legacy manifest lookup namespace."""

        with self._lock:
            scoped = self.scope is not None
        return self.manifest._lookup_local if scoped else self.manifest._lookup

    def _failure_lookup_method(self) -> Callable[..., Any]:
        """Select the rank-local or legacy failure namespace."""

        with self._lock:
            scoped = self.scope is not None
        return (
            self.manifest._lookup_failure_local
            if scoped
            else self.manifest._lookup_failure
        )

    def _lookup_cached(
        self,
        sample_id: str,
        producer_status: CostProducerStatus | None,
    ) -> tuple[int | None, bool]:
        """Atomically choose the reader namespace and perform one lookup."""

        with self._lock:
            if self._closed:
                raise RuntimeError("CostReader is closed.")
            identity_ready = self._identity_ready_for_read(producer_status)
            if not identity_ready:
                return None, False
            method = (
                self.manifest._lookup_local
                if self.scope is not None
                else self.manifest._lookup
            )
            try:
                value = _manifest_call(
                    lambda: _call_manifest_method(
                        method,
                        sample_id,
                        blocking=False,
                    )
                )
            except _CostManifestBusy:
                return None, True
            return value, True

    def _producer_snapshot(
        self,
    ) -> tuple[CostProducer | None, int | None]:
        """Capture the attached producer and its change generation together.

        Producer binding follows the producer -> reader lock order.  Read the
        pointer first, then acquire that producer's condition and recheck the
        pointer under the same order so a concurrent attachment cannot pair a
        generation from one producer with a different producer handle.
        """

        while True:
            with self._lock:
                producer = self.producer
            if producer is None:
                return None, None
            with producer._condition:
                with self._lock:
                    if self.producer is producer:
                        return producer, producer._change_generation

    def _binding_snapshot(self) -> tuple[CostProducer | None, str | None]:
        """Capture the producer and rank-local namespace used by one lookup.

        Reader binding is committed while holding ``self._lock``.  Taking the
        producer pointer and scope digest in the same critical section keeps a
        batch probe from pairing a pre-attachment producer with a post-
        attachment namespace (or vice versa).
        """

        with self._lock:
            scope = self.scope
            return (
                self.producer,
                None if scope is None else scope.digest,
            )

    def _binding_matches(
        self,
        producer: CostProducer | None,
        scope_digest: str | None,
    ) -> bool:
        """Return whether a lookup snapshot still describes this reader."""

        with self._lock:
            return self._binding_matches_locked(producer, scope_digest)

    def _binding_matches_locked(
        self,
        producer: CostProducer | None,
        scope_digest: str | None,
    ) -> bool:
        """Check a binding snapshot while ``self._lock`` is already held."""

        scope = self.scope
        return self.producer is producer and (
            (scope is None and scope_digest is None)
            or (scope is not None and scope.digest == scope_digest)
        )

    def try_get(self, index: int) -> int | None:
        """Return a published cost immediately, or ``None`` on a miss."""

        self._validate_open()
        resolved = self._validate_index(index)
        producer = self.producer
        producer_status = None if producer is None else producer.status()
        sample_id = self._sample_id(resolved)
        value, identity_ready = self._lookup_cached(sample_id, producer_status)
        if not identity_ready:
            return None
        if value is not None:
            self._record_request(waited=False, elapsed=0.0)
            return value
        failure = self._lookup_failure(sample_id)
        if failure is not None:
            raise CostProductionError.from_failure(failure)
        detached_result = self._check_detached_session(resolved, sample_id)
        if type(detached_result) is int:
            self._record_request(waited=False, elapsed=0.0)
            return detached_result
        return None

    def get(
        self,
        index: int,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
        # ``wait_for`` uses these private hints after a successful batched
        # lookup has already established that this index was absent.  Keeping
        # the hint on the original implementation preserves the public
        # ``get`` signature for callers that replace/override it, while
        # closing the publication race between the batch probe and this
        # point-query.
        _initial_miss: bool = False,
        _initial_miss_producer_status: CostProducerStatus | None = None,
        _initial_miss_scope_position: int | None = None,
    ) -> int:
        """Return a durable cost, waiting only up to ``timeout`` seconds."""

        if cancel_event is not None and not isinstance(cancel_event, threading.Event):
            raise TypeError("cancel_event must be a threading.Event or None.")
        if type(_initial_miss) is not bool:
            raise TypeError("_initial_miss must be a boolean.")
        self._validate_open()
        resolved = self._validate_index(index)
        sample_id = self._sample_id(resolved)
        wait_timeout = self.wait_timeout if timeout is None else _timeout(timeout)
        deadline = time.monotonic() + wait_timeout
        started = time.monotonic()
        waited = _initial_miss
        miss_producer_status: CostProducerStatus | None = (
            _initial_miss_producer_status if _initial_miss else None
        )
        miss_scope_position: int | None = (
            _initial_miss_scope_position if _initial_miss else None
        )
        # A successful batch lookup has already taken the first miss snapshot.
        # Do not overwrite it with a post-publication hit's producer status.
        miss_snapshot_taken = _initial_miss
        wait_warning_emitted = False
        completed_missing_since: float | None = None
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise CostProducerCancelled("cost reader wait was cancelled")
            self._validate_open()
            producer, producer_generation = self._producer_snapshot()
            # Capture the producer generation before taking the first
            # read-side snapshot.  A publication or terminal transition can
            # happen while ``status``/the manifest lookup is in progress;
            # carrying this generation into ``_wait_once`` lets it observe
            # that notification instead of taking a full polling interval.
            producer_status = None if producer is None else producer.status()
            cached, identity_ready = self._lookup_cached(sample_id, producer_status)
            if cached is not None:
                elapsed = time.monotonic() - started
                if waited:
                    completed_status = self._record_wait(elapsed, index=resolved)
                    self._record_request(
                        waited=True,
                        elapsed=elapsed,
                        index=resolved,
                        scope_position=miss_scope_position,
                        producer_status_at_miss=miss_producer_status,
                        producer_status_at_resolve=completed_status,
                    )
                else:
                    self._record_request(waited=False, elapsed=0.0)
                return cached
            if not miss_snapshot_taken:
                miss_producer_status = producer_status
                miss_scope_position = self._scope_position(resolved)
                miss_snapshot_taken = True
            failure = None if not identity_ready else self._lookup_failure(sample_id)
            if failure is not None:
                raise CostProductionError.from_failure(failure)

            if producer is None and self.scope is not None:
                detached_result = self._check_detached_session(
                    resolved,
                    sample_id,
                    deadline=deadline,
                    cancel_event=cancel_event,
                )
                if type(detached_result) is int:
                    elapsed = time.monotonic() - started
                    if waited:
                        completed_status = self._record_wait(elapsed, index=resolved)
                        self._record_request(
                            waited=True,
                            elapsed=elapsed,
                            index=resolved,
                            scope_position=miss_scope_position,
                            producer_status_at_miss=miss_producer_status,
                            producer_status_at_resolve=completed_status,
                        )
                    else:
                        self._record_request(waited=False, elapsed=0.0)
                    return detached_result

            if producer is None and self.scope is None:
                raise RuntimeError(
                    "cost manifest miss has no producer; start the standalone "
                    "rank-local whole-shard cost producer before reading costs."
                )
            if producer_status is not None:
                if producer_status.cancel_requested:
                    raise CostProducerCancelled(
                        "cost producer cancellation was requested while waiting "
                        f"for index={resolved}, sample_id={sample_id!r}."
                    )
                if producer_status.phase is CostProducerPhase.IDLE:
                    raise CostProducerError(
                        "cost producer has not been started while waiting for "
                        f"index={resolved}, sample_id={sample_id!r}."
                    )
                if producer_status.phase is CostProducerPhase.CANCELLED:
                    raise CostProducerCancelled(
                        "cost producer was cancelled while waiting for "
                        f"index={resolved}, sample_id={sample_id!r}."
                    )
                if producer_status.phase is CostProducerPhase.FAILED:
                    detail = producer_status.last_error
                    suffix = "" if detail is None else f": {detail.message}"
                    raise CostProducerError(
                        "cost producer failed while waiting for "
                        f"index={resolved}, sample_id={sample_id!r}{suffix}"
                    )
                if producer_status.phase is CostProducerPhase.COMPLETED:
                    # The producer marks COMPLETED only after its final
                    # publication returns.  A reader on another manifest
                    # handle may need one or two non-blocking probes for that
                    # SQLite commit to become visible; after that short grace
                    # period a missing row is a structural scope/identity
                    # error, not an indefinitely waiting cache miss.
                    if completed_missing_since is None:
                        completed_missing_since = time.monotonic()
                    elif time.monotonic() - completed_missing_since >= max(
                        2.0 * self.poll_interval, 0.05
                    ):
                        raise CostProducerError(
                            "cost producer completed without publishing or "
                            "marking the requested index: "
                            f"index={resolved}, sample_id={sample_id!r}, "
                            f"coverage={producer_status.published_count}/"
                            f"{producer_status.total_count}, "
                            f"scope_digest={producer_status.scope_digest}."
                        )
                else:
                    completed_missing_since = None
            # A slow producer must be visible while the reader is blocked,
            # including the case where no consumer watermark has been
            # reported yet (for example during the first planning window).
            # Keep this local guard so a polling loop emits at most one
            # reader-wait warning for this indexed request; the producer has a
            # separate throttle for persistent frontier lag.
            elapsed = time.monotonic() - started
            if not wait_warning_emitted:
                wait_warning_emitted = self._maybe_report_slow_wait(
                    elapsed,
                    index=resolved,
                    wait_timeout=wait_timeout,
                    producer=producer,
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                elapsed = time.monotonic() - started
                if not wait_warning_emitted:
                    wait_warning_emitted = self._maybe_report_slow_wait(
                        elapsed,
                        index=resolved,
                        wait_timeout=wait_timeout,
                        producer=producer,
                    )
                # A detached reader has no in-process producer status to
                # report. Probe the durable liveness authority (the rank-local
                # producer lease) once so the timeout distinguishes a slow
                # live producer from a misconfigured deployment where no
                # producer was ever started. The probe is advisory only.
                detached_lease_active: bool | None = None
                detached_session_phase: str | None = None
                if producer is None:
                    try:
                        detached_lease_active = self.manifest._producer_lease_active()
                    except BaseException:
                        detached_lease_active = None
                    try:
                        session = self.manifest._read_producer_session()
                        if session is not None:
                            detached_session_phase = str(session[0].get("phase"))
                    except BaseException:
                        detached_session_phase = None
                _write_cost_diagnostic(
                    write_warning,
                    "timed out waiting for a producer-published cost",
                    event="cost_wait_timeout",
                    fields={
                        "index": resolved,
                        "sample_id": sample_id,
                        "wait_seconds": elapsed,
                        "wait_timeout_seconds": wait_timeout,
                        "manifest_path": self.manifest.path,
                        "rank": self.manifest.rank,
                        "rank_id": self.manifest.rank,
                        "scope_digest": (
                            None if self.scope is None else self.scope.digest
                        ),
                        "identity_ready": identity_ready,
                        "identity_missing": (
                            self.scope is not None and not identity_ready
                        ),
                        "reader_mode": ("detached" if producer is None else "attached"),
                        "execution_scope": "background_or_foreground_reader",
                        "blocks_train_loop": None,
                        "producer_phase": (
                            None
                            if producer_status is None
                            else producer_status.phase.value
                        ),
                        "producer_lease_active": detached_lease_active,
                        "producer_session_phase": detached_session_phase,
                        "published_frontier": (
                            None
                            if producer_status is None
                            else producer_status.published_frontier
                        ),
                        "published_coverage": (
                            None
                            if producer_status is None
                            else producer_status.published_coverage
                        ),
                        "consumer_watermark": (
                            None
                            if producer_status is None
                            else producer_status.consumer_watermark
                        ),
                        "consumer_coverage": (
                            None
                            if producer_status is None
                            else producer_status.consumer_coverage
                        ),
                        "frontier_lag": (
                            None
                            if producer_status is None
                            else producer_status.frontier_lag
                        ),
                        "frontier_delta": (
                            None
                            if producer_status is None
                            else producer_status.frontier_delta
                        ),
                        "current_index": (
                            None
                            if producer_status is None
                            else producer_status.current_index
                        ),
                        "current_stage": (
                            None
                            if producer_status is None
                            else producer_status.current_stage
                        ),
                        "last_error": (
                            None
                            if producer_status is None
                            or producer_status.last_error is None
                            else producer_status.last_error.message
                        ),
                    },
                )
                if producer is None:
                    if detached_lease_active:
                        timeout_hint = (
                            "; a live producer owns this rank manifest but has "
                            "not published this row"
                        )
                    else:
                        timeout_hint = (
                            "; no live producer owns this rank manifest; start "
                            "the standalone 'anydataset-cost-producer' process "
                            "(or 'python -m anydataset.dataset.cost.produce') "
                            "before training reads costs"
                        )
                else:
                    timeout_hint = ""
                raise TimeoutError(
                    "timed out waiting for a producer-published cost: "
                    f"index={resolved}, sample_id={sample_id!r}, "
                    f"wait_seconds={elapsed:.3f}{timeout_hint}."
                )
            waited = True
            self._wait_once(
                min(self.poll_interval, remaining),
                producer,
                generation=producer_generation,
                cancel_event=cancel_event,
            )

    def wait_for(
        self,
        indexes: Iterable[int],
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[int, int]:
        """Return every requested cost under one group deadline.

        The request iterable is probed through the shared bounded batch
        helper before any sample-id conversion or manifest lookup.  This
        keeps accidental/infinite caller streams from retaining an
        unbounded request set in the reader.
        """

        if cancel_event is not None and not isinstance(cancel_event, threading.Event):
            raise TypeError("cancel_event must be a threading.Event or None.")
        self._validate_open()
        if cancel_event is not None and cancel_event.is_set():
            raise CostProducerCancelled("cost reader wait was cancelled")
        wait_timeout = self.wait_timeout if timeout is None else _timeout(timeout)
        deadline = time.monotonic() + wait_timeout
        normalized = tuple(
            self._validate_index(index)
            for index in _materialize_cost_batch(
                indexes,
                label="cost reader wait_for indexes",
                limit=_MAX_COST_BATCH_ENTRIES,
            )
        )
        if len(set(normalized)) != len(normalized):
            raise ValueError("cost reader wait_for requires unique indexes.")
        if not normalized:
            return {}
        # Warm manifests are the steady-state training path. Resolve a whole
        # planning window under one lock and bounded SQL IN queries before
        # falling back to the existing per-index wait state machine. The
        # fallback keeps cold publication, terminal failures, cancellation,
        # and deadline diagnostics byte-for-byte on their established path.
        # Synchronize a deferred attachment before selecting the namespace for
        # the warm batch probe. A source may bind its producer concurrently
        # with this call; the probe must never pair a pre-bind ``local=False``
        # decision with a post-bind rank-local reader.
        self._sync_producer_declaration()
        producer, binding_scope_digest = self._binding_snapshot()
        producer_status = None if producer is None else producer.status()
        sample_ids = tuple(self._sample_id(index) for index in normalized)
        if cancel_event is not None and cancel_event.is_set():
            raise CostProducerCancelled("cost reader wait was cancelled")
        self._validate_open()
        cached: dict[str, int] = {}
        batch_lookup_succeeded = False
        # Binding is immutable after the first successful attachment, but a
        # reader can race that one transition (or a deferred scope handshake).
        # Retry the bounded batch probe once when its namespace changes while
        # SQLite is being queried; never return rows from the stale namespace.
        for _binding_attempt in range(2):
            if not self._identity_ready_for_read(producer_status):
                break
            producer, binding_scope_digest = self._binding_snapshot()
            producer_status = None if producer is None else producer.status()
            with self._lock:
                local = self.scope is not None
            try:
                cached = _manifest_call(
                    lambda: self.manifest._lookup_many(
                        sample_ids,
                        blocking=False,
                        local=local,
                    )
                )
                batch_lookup_succeeded = True
            except _CostManifestBusy:
                cached = {}
                break
            if self._binding_matches(producer, binding_scope_digest):
                break
            # The result was queried against a namespace that is no longer
            # attached to this reader.  Discard it before any hit accounting
            # or fallback use; a second attempt observes the committed bind.
            cached = {}
            batch_lookup_succeeded = False
            if _binding_attempt == 0:
                self._sync_producer_declaration()
                producer, binding_scope_digest = self._binding_snapshot()
                producer_status = None if producer is None else producer.status()
        if cancel_event is not None and cancel_event.is_set():
            raise CostProducerCancelled("cost reader wait was cancelled")
        self._validate_open()
        with self._lock:
            stable_batch = self._binding_matches_locked(producer, binding_scope_digest)
            complete_batch = len(cached) == len(sample_ids) and all(
                sample_id in cached for sample_id in sample_ids
            )
            if batch_lookup_succeeded and stable_batch and complete_batch:
                self._record_request_batch(len(normalized))
                result = {
                    index: cached[sample_id]
                    for index, sample_id in zip(normalized, sample_ids, strict=True)
                }
            else:
                result = None
        if result is not None:
            if cancel_event is not None and cancel_event.is_set():
                raise CostProducerCancelled("cost reader wait was cancelled")
            self._validate_open()
            return result
        published: dict[int, int] = {}
        for index, sample_id in zip(normalized, sample_ids, strict=True):
            with self._lock:
                stable_binding = self._binding_matches_locked(
                    producer, binding_scope_digest
                )
                value = cached.get(sample_id) if stable_binding else None
            if value is None and not stable_binding:
                # A bind that happened after the stable-probe check invalidates
                # every remaining cached value.  Point ``get`` calls below
                # re-snapshot the current producer/namespace independently.
                cached = {}
                batch_lookup_succeeded = False
            if value is not None:
                published[index] = value
                self._record_request(waited=False, elapsed=0.0)
                continue
            remaining = max(0.0, deadline - time.monotonic())
            # If the bounded batch probe completed successfully, absence from
            # its result is an observed miss even when a producer publishes the
            # row before the fallback point lookup starts.  Pass that fact to
            # the built-in implementation so telemetry remains deterministic.
            # An instance/subclass override may intentionally expose the old
            # narrower ``get`` signature; call it without private hints rather
            # than changing its dispatch contract.
            known_miss = batch_lookup_succeeded and sample_id not in cached
            get_method = self.get
            is_builtin_get = (
                getattr(get_method, "__self__", None) is self
                and getattr(get_method, "__func__", None) is CostReader.get
            )
            if known_miss and is_builtin_get:
                published[index] = get_method(
                    index,
                    timeout=remaining,
                    cancel_event=cancel_event,
                    _initial_miss=True,
                    _initial_miss_producer_status=producer_status,
                    _initial_miss_scope_position=self._scope_position(index),
                )
            else:
                published[index] = get_method(
                    index,
                    timeout=remaining,
                    cancel_event=cancel_event,
                )
        return published

    def _wait_for_cancelable(
        self,
        indexes: Iterable[int],
        *,
        timeout: float | None = None,
        cancel_event: threading.Event,
    ) -> dict[int, int]:
        """Private bucket-runtime hook for interruptible pool waits."""

        return self.wait_for(indexes, timeout=timeout, cancel_event=cancel_event)

    def report_consumed(self, watermark: int) -> None:
        """Record an optional exclusive raw-index prefix watermark.

        Only an external coordinator that can prove monotonic contiguous
        raw-index consumption should report this telemetry. The batching
        planner deliberately does not derive it from shuffled/bucketed plans.
        Sparse scopes translate the raw value to positional coverage without
        confusing an index with a row count.
        """

        self._validate_open()
        resolved = _non_negative_int(watermark, "watermark")
        with self._lock:
            if resolved > self._consumer_watermark:
                self._consumer_watermark = resolved
        producer = self.producer
        if producer is not None:
            producer._report_consumed(resolved)

    def report_consumed_indexes(self, indexes: Iterable[int]) -> None:
        """Record exact indexes consumed by shuffled or bucketed plans."""

        self._validate_open()
        self._sync_producer_declaration()
        with self._lock:
            producer = self.producer
            scope = self.scope
        # Materialize neither the caller's iterable nor the validated stream.
        # Keep an explicit iterator reference so a producer that reaches full
        # scope coverage (or a bounded rejection) can close a suspended
        # generator and release its caller-owned frame immediately.
        source_iterator: Iterator[object] | None = iter(indexes)

        def validated_indexes() -> Iterator[int]:
            nonlocal source_iterator
            active = source_iterator
            source_iterator = None
            if active is None:
                return
            try:
                for raw_index in active:
                    index = _non_negative_int(raw_index, "index")
                    if scope is not None and index not in scope:
                        raise CostScopeError(
                            "consumed indexes are outside the declared rank-local scope: "
                            f"indexes=({index!r},), scope_digest={scope.digest}."
                        )
                    yield index
            finally:
                _close_consumed_index_iterator(active)

        validated: Iterator[int] | None = validated_indexes()
        try:
            if producer is not None:
                # Keep the report stream bounded end-to-end. The producer
                # consumes this generator in fixed-size chunks and owns the
                # coverage lock; it also stops when a declared scope is full.
                producer._report_consumed_indexes(validated)
                return

            # A detached reader has no consumer state to update, but still
            # validates the stream so scope mistakes fail at the reporting
            # boundary. Use a bounded recent-index window to detect a stream
            # that repeats forever, plus a hard scan ceiling for streams whose
            # pattern keeps changing without making useful progress.
            recent: OrderedDict[int, None] = OrderedDict()
            tracked_scope: set[int] | None = None
            scope_size: int | None = None
            if scope is not None:
                scope_size = len(scope)
                if scope_size <= _MAX_CONSUMER_REPORT_SCAN_ENTRIES:
                    tracked_scope = set()
            reported = 0
            no_progress_chunks = 0
            while True:
                chunk = tuple(islice(validated, _CONSUMER_REPORT_BATCH_SIZE))
                if not chunk:
                    break
                next_reported = reported + len(chunk)
                if next_reported > _MAX_CONSUMER_REPORT_SCAN_ENTRIES:
                    _write_cost_diagnostic(
                        write_warning,
                        "detached consumed-index reporting exceeded its bounded scan limit",
                        event="cost_consumer_tracking_limit_rejected",
                        fields={
                            "reported_index_count": next_reported,
                            "scan_entry_limit": _MAX_CONSUMER_REPORT_SCAN_ENTRIES,
                            "retention_bounded": True,
                            "memory_retention_bounded": True,
                            "disk_retention_bounded": True,
                            "reader_mode": "detached",
                            "scope_digest": (None if scope is None else scope.digest),
                            "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                        },
                    )
                    raise CostScopeError(
                        "detached consumed-index reporting exceeded the bounded "
                        f"scan limit of {_MAX_CONSUMER_REPORT_SCAN_ENTRIES} entries."
                    )
                if tracked_scope is not None:
                    before = len(tracked_scope)
                    tracked_scope.update(chunk)
                    progress = len(tracked_scope) - before
                    complete = len(tracked_scope) >= (scope_size or 0)
                else:
                    progress = 0
                    for index in chunk:
                        if index not in recent:
                            progress += 1
                        recent[index] = None
                        recent.move_to_end(index)
                        while len(recent) > _CONSUMER_REPORT_RECENT_ENTRIES:
                            recent.popitem(last=False)
                    complete = False
                reported = next_reported
                if progress == 0:
                    no_progress_chunks += 1
                else:
                    no_progress_chunks = 0
                if complete:
                    _write_cost_diagnostic(
                        write_info,
                        "detached consumed-index reporting stopped at complete scope coverage",
                        event="cost_consumer_tracking_scope_complete",
                        fields={
                            "reported_index_count": reported,
                            "scope_entry_count": scope_size,
                            "remaining_stream_ignored": True,
                            "retention_bounded": True,
                            "memory_retention_bounded": True,
                            "disk_retention_bounded": True,
                            "reader_mode": "detached",
                            "scope_digest": scope.digest if scope is not None else None,
                            "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                        },
                    )
                    break
                if no_progress_chunks >= _MAX_CONSUMER_REPORT_NO_PROGRESS_CHUNKS:
                    _write_cost_diagnostic(
                        write_warning,
                        "detached consumed-index reporting made no coverage progress",
                        event="cost_consumer_tracking_no_progress",
                        fields={
                            "reported_index_count": reported,
                            "no_progress_chunks": no_progress_chunks,
                            "no_progress_chunk_limit": (
                                _MAX_CONSUMER_REPORT_NO_PROGRESS_CHUNKS
                            ),
                            "report_batch_size": _CONSUMER_REPORT_BATCH_SIZE,
                            "retention_bounded": True,
                            "memory_retention_bounded": True,
                            "disk_retention_bounded": True,
                            "reader_mode": "detached",
                            "scope_digest": (None if scope is None else scope.digest),
                            "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                        },
                    )
                    raise CostScopeError(
                        "detached consumed-index reporting made no coverage progress "
                        f"for {_MAX_CONSUMER_REPORT_NO_PROGRESS_CHUNKS} chunks; "
                        "stop reporting duplicate indexes."
                    )
                if len(chunk) < _CONSUMER_REPORT_BATCH_SIZE:
                    break
        finally:
            active_validated = validated
            validated = None
            if active_validated is not None:
                _close_consumed_index_iterator(active_validated)
            active_validated = None
            # If the delegated producer rejected before it ever started the
            # validation generator, that generator's ``finally`` block never
            # runs. Close the original iterator explicitly in that narrow
            # case as well; once the generator starts it clears this reference
            # and owns the close operation itself.
            active_source = source_iterator
            source_iterator = None
            _close_consumed_index_iterator(active_source)
            # Avoid retaining a caller-owned iterable through an exception
            # traceback after the bounded report has returned or failed.
            indexes = ()

    def declare_epoch(self, epoch: int, *, order_id: str, seed: int) -> None:
        """Record read-side ordering metadata without changing cost scope."""

        self._validate_open()
        resolved_epoch = _non_negative_int(epoch, "epoch")
        order_id = _nonempty_string(order_id, "order_id")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer.")
        seed = _bounded_cost_integer(seed, name="reader seed")
        with self._lock:
            if self._epoch > resolved_epoch:
                raise ValueError("cost reader epoch cannot move backwards.")
            self._epoch = resolved_epoch
            self._order_id = order_id
            self._seed = seed

    def status(self) -> CostReaderStatus:
        """Return a non-blocking reader/producer snapshot."""

        with self._lock:
            wait_count = self._wait_count
            wait_total = self._wait_total_seconds
            last_wait = self._last_wait_seconds
            request_count = self._request_count
            immediate_hit_count = self._immediate_hit_count
            waited_miss_count = self._waited_miss_count
            max_wait_seconds = self._max_wait_seconds
            first_wait_request = self._first_wait_request
            first_immediate_hit_request = self._first_immediate_hit_request
            wait_events = tuple(self._wait_events)
            wait_events_dropped = self._wait_events_dropped
            watermark = self._consumer_watermark
        producer = self.producer
        return CostReaderStatus(
            producer=None if producer is None else producer.status(),
            wait_count=wait_count,
            wait_total_seconds=wait_total,
            last_wait_seconds=last_wait,
            consumer_watermark=watermark,
            request_count=request_count,
            immediate_hit_count=immediate_hit_count,
            waited_miss_count=waited_miss_count,
            max_wait_seconds=max_wait_seconds,
            first_wait_request=first_wait_request,
            first_immediate_hit_request=first_immediate_hit_request,
            wait_events=wait_events,
            wait_events_dropped=wait_events_dropped,
        )

    def close(self) -> None:
        """Close this view without stopping an externally owned producer."""

        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._closed_event.set()
            producer = self.producer
        if producer is not None:
            producer._unregister_reader(self)

    def __getstate__(self) -> NoReturn:
        """Reject pickling a reader with process-local locks and callbacks."""

        raise TypeError(
            "CostReader is process-local and cannot be pickled; construct a "
            "fresh reader against a child-process CostManifest."
        )

    def _bind_producer(
        self,
        producer: CostProducer,
        *,
        scope: LocalShardScope | None,
        identity: CostIdentity | CostContext | None,
    ) -> None:
        """Bind an external producer to an early-created reader.

        ``ManifestCostSource.reader()`` may be called before
        ``attach_producer``.  Reusing that reader avoids leaving a caller with
        a permanently detached view while the source silently swaps in a new
        object.  The source performs the full manifest validation before this
        method is called; the lock below only closes the remaining mutation
        race with ``get``/``close`` and rechecks immutable declarations.
        """

        if not isinstance(producer, CostProducer):
            raise TypeError("producer must be a CostProducer.")
        # Keep the lock order producer -> reader.  ``CostProducer.start`` uses
        # the same order while validating attached readers, so a concurrent
        # attach cannot leave a reader half-bound after startup has committed.
        with producer._lock:
            producer_scope = producer._scope
            if producer_scope is None and producer._phase is CostProducerPhase.IDLE:
                producer_scope = producer._initial_scope
            producer_identity = producer._identity
            if producer_identity is None and producer._phase is CostProducerPhase.IDLE:
                producer_identity = producer._initial_identity
            with self._lock:
                if self._closed:
                    raise RuntimeError("CostReader is closed.")
                if self.producer is not None and self.producer is not producer:
                    raise RuntimeError(
                        "CostReader is already attached to another producer."
                    )
                selected_scope = (
                    scope
                    if scope is not None
                    else self.scope
                    if self.scope is not None
                    else producer_scope
                )
                if self.scope is not None and selected_scope is not None:
                    if self.scope.digest != selected_scope.digest:
                        raise CostScopeError(
                            "cost reader producer and reader scopes must have the "
                            "same scope_digest."
                        )
                if producer_scope is not None and selected_scope is not None:
                    if (
                        producer_scope.rank_id != selected_scope.rank_id
                        or producer_scope.world_size != selected_scope.world_size
                        or producer_scope.digest != selected_scope.digest
                    ):
                        raise CostScopeError(
                            "cost reader producer and reader scopes must have the "
                            "same rank-local scope."
                        )
                selected_identity = (
                    identity
                    if identity is not None
                    else self.identity
                    if self.identity is not None
                    else producer_identity
                )
                if self.identity is not None and selected_identity is not None:
                    _assert_identity_match(
                        self.identity,
                        selected_identity,
                        scope=selected_scope,
                        label="cost reader identities",
                    )
                if producer_identity is not None and selected_identity is not None:
                    _assert_identity_match(
                        selected_identity,
                        producer_identity,
                        scope=selected_scope,
                        label="cost reader and producer identities",
                    )
                if selected_scope is not None:
                    selected_identity = self.manifest._validate_scope_identity(
                        selected_scope,
                        selected_identity,
                    )
                elif selected_identity is not None:
                    selected_identity = self.manifest._validate_identity_context(
                        selected_identity,
                        label="cost reader and producer identity",
                    )

                old_producer = self.producer
                old_scope = self.scope
                old_identity = self.identity
                self.producer = producer
                if selected_scope is not None:
                    self.scope = selected_scope
                    self._persisted_identity_validated = False
                self.identity = selected_identity
                try:
                    producer._register_reader_locked(self)
                except BaseException:
                    self.producer = old_producer
                    self.scope = old_scope
                    self.identity = old_identity
                    raise

    def _lookup_failure(self, sample_id: str) -> CostFailure | None:
        try:
            return _manifest_call(
                lambda: _call_manifest_method(
                    self._failure_lookup_method(),
                    sample_id,
                    blocking=False,
                )
            )
        except _CostManifestBusy:
            return None

    def _check_detached_session(
        self,
        index: int,
        sample_id: str,
        *,
        deadline: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> CostProducerPhase | int | None:
        """Apply the rank-local durable session contract for a detached read.

        ``None`` means no marker has been published yet and the caller should
        continue its normal bounded wait.  A live ``STARTING``/``RUNNING``
        session is also returned so the caller can wait; all terminal phases
        raise their typed public exception here.  A positive integer is a row
        found by the final terminal-state recheck and can be returned directly.

        ``deadline`` is supplied only by the blocking ``get`` path.  A
        non-blocking ``try_get`` must never sleep while giving a replacement
        producer a chance to publish its ``STARTING`` marker.
        """

        with self._lock:
            scope = self.scope
            producer = self.producer
            declared_identity = self.identity
        if producer is not None or scope is None:
            return None
        session = self.manifest._read_producer_session()
        # A terminal transition and lease release can race the first marker
        # read. Interpret a changed atomic snapshot immediately instead of
        # classifying its older RUNNING predecessor as stale. Bound the local
        # retry: sustained producer replacement remains subject to get()'s
        # normal deadline.
        for _attempt in range(3):
            if session is None:
                return None
            snapshot, session_identity = session
            if snapshot["scope_digest"] != scope.digest:
                raise CostManifestMismatch(
                    "producer session scope_digest does not match reader scope: "
                    f"index={index}, rank={self.manifest.rank}."
                )
            # The atomic marker carries a complete identity, so this binds the
            # detached reader to the current cost universe without accepting a
            # context-only or foreign-rank row.
            validated = self.manifest._validate_scope_identity(
                scope,
                declared_identity,
                persisted_identity=session_identity,
            )
            if validated is not None:
                with self._lock:
                    self.identity = validated
                declared_identity = validated
            phase = CostProducerPhase(snapshot["phase"])
            if phase in {CostProducerPhase.STARTING, CostProducerPhase.RUNNING}:
                if self.manifest._producer_lease_active():
                    return phase
                refreshed = self.manifest._read_producer_session()
                if refreshed is not None and refreshed[0] != snapshot:
                    session = refreshed
                    continue
                # Lease acquisition is the next session's linearization point.
                # Probe it again after refreshing the marker so a replacement
                # paused before its STARTING write is treated as live.
                if self.manifest._producer_lease_active():
                    return CostProducerPhase.STARTING
                # Give a replacement one bounded scheduling interval to take
                # the lease and publish its STARTING marker.  Without this
                # grace, a detached reader can observe the old RUNNING marker
                # in the gap between the old process exit and the replacement
                # startup, turning a recoverable restart into a false stale
                # failure.  The stale-session test still fails promptly after
                # this single poll when no replacement appears.
                if deadline is None:
                    # ``try_get`` is explicitly non-blocking.  Returning a
                    # live phase makes it report a miss while allowing a
                    # subsequent blocking read to perform the grace probe.
                    return CostProducerPhase.STARTING
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    # Let the caller's normal deadline path emit its timeout
                    # diagnostic; never sleep beyond the caller's budget.
                    return CostProducerPhase.STARTING
                self._wait_once(
                    min(
                        max(self.poll_interval, _READER_CANCEL_POLL_SECONDS), remaining
                    ),
                    None,
                    cancel_event=cancel_event,
                )
                if cancel_event is not None and cancel_event.is_set():
                    raise CostProducerCancelled("cost reader wait was cancelled")
                if self._closed_event.is_set():
                    return CostProducerPhase.STARTING
                refreshed = self.manifest._read_producer_session()
                if refreshed is not None and refreshed[0] != snapshot:
                    session = refreshed
                    continue
                if self.manifest._producer_lease_active():
                    return CostProducerPhase.STARTING
                raise CostProducerError(
                    "stale producer session: rank-local producer lease is no "
                    "longer active while the session marker remains "
                    f"{phase.value}: index={index}, sample_id={sample_id!r}."
                )

            # A replacement producer may own the lease while the old terminal
            # marker is still visible. Keep the reader waiting in that window.
            if self.manifest._producer_lease_active():
                return CostProducerPhase.STARTING

            # The caller's first lookup can precede the terminal marker commit.
            # Re-probe both durable namespaces after observing terminal state;
            # a busy probe is not evidence of missing coverage.
            try:
                cached = _manifest_call(
                    lambda: _call_manifest_method(
                        self.manifest._lookup_local,
                        sample_id,
                        blocking=False,
                    )
                )
                if cached is not None:
                    return cached
                failure = _manifest_call(
                    lambda: _call_manifest_method(
                        self.manifest._lookup_failure_local,
                        sample_id,
                        blocking=False,
                    )
                )
            except _CostManifestBusy:
                return CostProducerPhase.STARTING
            if failure is not None:
                raise CostProductionError.from_failure(failure)

            if self.manifest._producer_lease_active():
                return CostProducerPhase.STARTING
            refreshed = self.manifest._read_producer_session()
            if refreshed is not None and refreshed[0] != snapshot:
                session = refreshed
                continue
            if phase is CostProducerPhase.COMPLETED:
                raise CostProducerError(
                    "cost producer session completed without publishing or "
                    "marking the requested index: "
                    f"index={index}, sample_id={sample_id!r}, "
                    f"coverage={snapshot['published_count']}/"
                    f"{snapshot['total_count']}, "
                    f"scope_digest={snapshot['scope_digest']}."
                )
            if phase is CostProducerPhase.CANCELLED:
                raise CostProducerCancelled(
                    "cost producer session was cancelled while waiting for "
                    f"index={index}, sample_id={sample_id!r}."
                )
            raw_error = snapshot.get("error")
            if isinstance(raw_error, Mapping):
                detail = raw_error.get("message")
                stage = raw_error.get("stage")
                error_type = raw_error.get("type")
                suffix = f": {detail}" if isinstance(detail, str) and detail else ""
                if isinstance(stage, str) and stage:
                    suffix = f" (stage={stage})" + suffix
                if isinstance(error_type, str) and error_type:
                    suffix = f" [{error_type}]" + suffix
            else:
                suffix = ""
            raise CostProducerError(
                "cost producer session failed while waiting for "
                f"index={index}, sample_id={sample_id!r}{suffix}"
            )
        return CostProducerPhase.STARTING

    def _wait_once(
        self,
        delay: float,
        producer: CostProducer | None,
        *,
        generation: int | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        # Polling through a local event makes ``close()`` interrupt a blocked
        # reader even when the producer is executing an uninterruptible user
        # callback.  Also wait on the producer's cancellation event when one
        # is attached; this avoids making cancellation latency proportional to
        # a caller's large ``poll_interval``.
        if cancel_event is not None and not isinstance(cancel_event, threading.Event):
            raise TypeError("cancel_event must be a threading.Event or None.")
        if self._closed_event.is_set() or (
            cancel_event is not None and cancel_event.is_set()
        ):
            return
        if producer is not None:
            # Use the producer condition for in-process readers so publication
            # and terminal transitions wake promptly. The generation predicate
            # closes the check-then-wait race: a notification that happened
            # before this method acquired the lock is observed without
            # sleeping. Cross-process readers still fall back to the bounded
            # timeout because their producer condition is not shared memory.
            with producer._condition:
                # ``generation`` was captured before this iteration's lookup.
                # If the producer changed while the lookup was running, do
                # not sleep: the next loop will observe the new durable row or
                # terminal state.  A direct/private caller that omits it gets
                # the old behaviour of waiting on the current generation.
                observed_generation = (
                    producer._change_generation if generation is None else generation
                )
                if generation is not None and producer._change_generation != generation:
                    return
                if producer._cancel_event.is_set() or producer._phase in {
                    CostProducerPhase.COMPLETED,
                    CostProducerPhase.CANCELLED,
                    CostProducerPhase.FAILED,
                }:
                    return
                producer._condition.wait_for(
                    lambda: (
                        self._closed_event.is_set()
                        or (cancel_event is not None and cancel_event.is_set())
                        or producer._cancel_event.is_set()
                        or producer._phase
                        in {
                            CostProducerPhase.COMPLETED,
                            CostProducerPhase.CANCELLED,
                            CostProducerPhase.FAILED,
                        }
                        or producer._change_generation != observed_generation
                    ),
                    timeout=(
                        min(delay, _READER_CANCEL_POLL_SECONDS)
                        if cancel_event is not None
                        else delay
                    ),
                )
            return
        if cancel_event is None:
            self._closed_event.wait(delay)
        else:
            cancel_event.wait(delay)

    def _maybe_report_slow_wait(
        self,
        elapsed: float,
        *,
        index: int,
        wait_timeout: float,
        producer: CostProducer | None,
    ) -> bool:
        """Emit one warning once this reader wait crosses ``warn_after``."""

        if producer is not None:
            threshold = max(0.0, float(producer.warn_after))
        else:
            # A detached reader has no producer-level configuration.  Keep a
            # small default so a scoped reader still explains a stalled
            # request instead of remaining silent until timeout.
            threshold = 1.0
        if threshold <= 0.0 or elapsed < threshold:
            return False
        if producer is not None:
            producer._report_reader_wait(elapsed, index=index)
        else:
            _write_cost_diagnostic(
                write_warning,
                "cost reader wait is slow",
                event="cost_producer_slow",
                fields={
                    "reason": "reader_wait",
                    "stage": "schedule",
                    "dominant_stage": "schedule",
                    "execution_scope": "background_or_foreground_reader",
                    "blocks_train_loop": None,
                    "index": index,
                    "wait_seconds": elapsed,
                    "wait_timeout_seconds": wait_timeout,
                    "manifest_path": self.manifest.path,
                    "rank": self.manifest.rank,
                    "rank_id": self.manifest.rank,
                    "scope_digest": (None if self.scope is None else self.scope.digest),
                },
            )
        return True

    def _record_wait(
        self, elapsed: float, *, index: int | None = None
    ) -> CostProducerStatus | None:
        if elapsed <= 0.0:
            return None
        producer = self.producer
        if producer is not None:
            producer._report_reader_wait(elapsed, index=index)
            producer_status = producer.status()
        else:
            producer_status = None
        with self._lock:
            self._wait_count += 1
            self._wait_total_seconds += elapsed
            self._last_wait_seconds = elapsed
            count = self._wait_count
            total = self._wait_total_seconds
        _write_cost_diagnostic(
            write_info,
            "waited for producer-published costs",
            event="cost_wait",
            fields={
                "last_wait_seconds": elapsed,
                "total_wait_seconds": total,
                "average_wait_seconds": total / count,
                "wait_count": count,
                "manifest_path": self.manifest.path,
                "rank": self.manifest.rank,
                "rank_id": self.manifest.rank,
                "index": index,
                "execution_scope": "background_or_foreground_reader",
                "blocks_train_loop": None,
                "scope_digest": None if self.scope is None else self.scope.digest,
                "producer_phase": (
                    None if producer_status is None else producer_status.phase.value
                ),
                "frontier_lag": (
                    None if producer_status is None else producer_status.frontier_lag
                ),
            },
        )
        return producer_status

    def _record_request(
        self,
        *,
        waited: bool,
        elapsed: float,
        index: int | None = None,
        scope_position: int | None = None,
        producer_status_at_miss: CostProducerStatus | None = None,
        producer_status_at_resolve: CostProducerStatus | None = None,
    ) -> None:
        """Record request-time hit classification for benchmark telemetry."""

        elapsed = max(0.0, float(elapsed))
        warn_steady_state = False
        with self._lock:
            request_number = self._request_count + 1
            self._request_count += 1
            if waited:
                self._waited_miss_count += 1
                self._max_wait_seconds = max(self._max_wait_seconds, elapsed)
                if self._first_wait_request is None:
                    self._first_wait_request = request_number
                if index is not None:
                    published_count_at_miss = (
                        None
                        if producer_status_at_miss is None
                        else producer_status_at_miss.published_count
                    )
                    published_count_at_resolve = (
                        None
                        if producer_status_at_resolve is None
                        else producer_status_at_resolve.published_count
                    )
                    producer_position_at_miss = (
                        None
                        if producer_status_at_miss is None
                        else producer_status_at_miss.next_position
                    )
                    producer_position_at_resolve = (
                        None
                        if producer_status_at_resolve is None
                        else producer_status_at_resolve.next_position
                    )
                    if len(self._wait_events) == _READER_WAIT_EVENT_CAPACITY:
                        self._wait_events_dropped += 1
                    self._wait_events.append(
                        CostReaderWaitEvent(
                            index=index,
                            scope_position=scope_position,
                            request_number=request_number,
                            elapsed_seconds=elapsed,
                            published_count_at_miss=published_count_at_miss,
                            published_count_at_resolve=published_count_at_resolve,
                            published_count_delta=(
                                None
                                if published_count_at_miss is None
                                or published_count_at_resolve is None
                                else published_count_at_resolve
                                - published_count_at_miss
                            ),
                            producer_position_at_miss=producer_position_at_miss,
                            producer_position_at_resolve=producer_position_at_resolve,
                            position_gap_at_miss=(
                                None
                                if scope_position is None
                                or producer_position_at_miss is None
                                else scope_position + 1 - producer_position_at_miss
                            ),
                            position_gap_at_resolve=(
                                None
                                if scope_position is None
                                or producer_position_at_resolve is None
                                else scope_position + 1 - producer_position_at_resolve
                            ),
                            publication_buffer_count_at_miss=(
                                None
                                if producer_status_at_miss is None
                                else producer_status_at_miss.queue_depth
                            ),
                            producer_stage_at_miss=(
                                None
                                if producer_status_at_miss is None
                                else producer_status_at_miss.current_stage
                            ),
                        )
                    )
                if (
                    self._first_immediate_hit_request is not None
                    and not self._steady_state_warning_emitted
                ):
                    self._steady_state_warning_emitted = True
                    warn_steady_state = True
            else:
                self._immediate_hit_count += 1
                if self._first_immediate_hit_request is None:
                    self._first_immediate_hit_request = request_number
        if warn_steady_state:
            self._report_steady_state_wait(request_number, elapsed)

    def _report_steady_state_wait(
        self,
        request_number: int,
        elapsed: float,
    ) -> None:
        """Warn once about a background reader wait after an earlier hit."""

        producer = self.producer
        status = None if producer is None else producer.status()
        now = time.monotonic()
        producer_elapsed = (
            0.0
            if status is None or status.started_at is None
            else max(0.0, now - status.started_at)
        )
        producer_rate = (
            0.0
            if status is None or producer_elapsed <= 0.0
            else status.published_count / producer_elapsed
        )
        consumer_rate = (
            0.0 if producer_elapsed <= 0.0 else request_number / producer_elapsed
        )
        dominant_stage = None
        if status is not None and status.stage_metrics:
            dominant_stage = max(
                status.stage_metrics.items(),
                key=lambda item: item[1].total_seconds,
            )[0]
        _write_cost_diagnostic(
            write_warning,
            "cost reader waited for publication after an earlier immediate hit",
            event="cost_producer_steady_state_wait",
            fields={
                "reason": "steady_state_wait",
                "request_number": request_number,
                "wait_seconds": elapsed,
                "rank": self.manifest.rank,
                "rank_id": self.manifest.rank,
                "scope_digest": None if self.scope is None else self.scope.digest,
                "manifest_path": self.manifest.path,
                "producer_phase": None if status is None else status.phase.value,
                "published_coverage": (
                    None if status is None else status.published_coverage
                ),
                "consumer_requests": request_number,
                "producer_rate_rows_per_second": producer_rate,
                "consumer_rate_requests_per_second": consumer_rate,
                "rate_gap_rows_per_second": producer_rate - consumer_rate,
                "dominant_stage": dominant_stage,
                "current_stage": None if status is None else status.current_stage,
                "execution_scope": "background_or_foreground_reader",
                "blocks_train_loop": None,
            },
        )

    def _record_request_batch(self, count: int) -> None:
        """Record an all-hit ``wait_for`` batch without per-index fallback."""

        if count <= 0:
            return
        with self._lock:
            first_request = self._request_count + 1
            self._request_count += count
            self._immediate_hit_count += count
            if self._first_immediate_hit_request is None:
                self._first_immediate_hit_request = first_request


@dataclass(frozen=True)
class _CostComputeResult:
    """Result of the callback-only portion of one producer item.

    The executor is deliberately not allowed to touch the manifest or any
    producer coverage counters.  The producer thread consumes this small
    value in cursor order and owns lookup, failure persistence, publication,
    and progress accounting.
    """

    cost: int | None = None
    stage: str | None = None
    error: BaseException | None = None
    cancelled: bool = False


@dataclass(frozen=True)
class _CostComputeWork:
    """One bounded, ordered hand-off from the producer to a compute worker."""

    index: int
    sample_id: str
    lookup: tuple[int | None, CostFailure | None]
    future: Future[_CostComputeResult] | None


_NO_PREFETCHED_ROW = object()


class CostProducer:
    """Explicit continuous producer for one rank-local whole-shard scope."""

    def __init__(
        self,
        manifest: Any,
        cost_fn: Callable[[Any], int] | CostSpec,
        sample_id: Callable[[int], str],
        cost_row: Callable[[int], Any] | None = None,
        *,
        scope: LocalShardScope | Iterable[int] | None = None,
        identity: CostIdentity | CostContext | None = None,
        sample_fn: Callable[[int], Any] | None = None,
        cost_spec: CostSpec | None = None,
        retries: int = 2,
        publish_retries: int = 2,
        publish_batch_size: int = _DEFAULT_PUBLISH_BATCH_SIZE,
        publish_interval: float = _DEFAULT_PUBLISH_INTERVAL_SECONDS,
        retry_delay: float = 0.05,
        wait_timeout: float = _DEFAULT_WAIT_TIMEOUT,
        poll_interval: float = _PRODUCER_QUEUE_POLL_SECONDS,
        warn_after: float = 1.0,
        allow_degraded: bool = False,
        row_fn: Callable[[int], Any] | None = None,
        cost_rows: Callable[[Sequence[int]], Sequence[Any]] | None = None,
        sample_ids: Callable[[Sequence[int]], Sequence[str]] | None = None,
        max_retries: int | None = None,
        failure_detail_limit: int = _DEFAULT_FAILURE_DETAIL_LIMIT,
        compute_workers: int = 1,
    ) -> None:
        if not isinstance(manifest, CostManifest):
            raise TypeError("manifest must be a CostManifest.")
        if not isinstance(cost_fn, CostSpec) and not callable(cost_fn):
            raise TypeError("cost_fn must be callable or a CostSpec.")
        if not callable(sample_id):
            raise TypeError("sample_id must be callable.")
        if cost_row is not None and not callable(cost_row):
            raise TypeError("cost_row must be callable or None.")
        if row_fn is not None and not callable(row_fn):
            raise TypeError("row_fn must be callable or None.")
        if cost_rows is not None and not callable(cost_rows):
            raise TypeError("cost_rows must be callable or None.")
        if sample_ids is not None and not callable(sample_ids):
            raise TypeError("sample_ids must be callable or None.")
        if cost_row is not None and row_fn is not None:
            raise TypeError("pass only one of cost_row and row_fn.")
        if cost_row is None:
            cost_row = row_fn
        if sample_fn is not None and not callable(sample_fn):
            raise TypeError("sample_fn must be callable or None.")
        if cost_spec is not None and not isinstance(cost_spec, CostSpec):
            raise TypeError("cost_spec must be a CostSpec or None.")
        if isinstance(cost_fn, CostSpec):
            if cost_spec is not None:
                raise TypeError(
                    "pass the CostSpec either as cost_fn or cost_spec, not both."
                )
            cost_spec = cost_fn
            cost_fn = cost_spec.provider
        elif cost_spec is not None and cost_fn is not cost_spec.provider:
            raise ValueError(
                "cost_fn and cost_spec.provider must refer to the same callback; "
                "pass the CostSpec as cost_fn when possible."
            )
        if cost_spec is not None:
            if cost_spec.domain == "sample":
                if cost_rows is not None:
                    raise TypeError(
                        "cost_rows is only valid for a row-domain CostSpec."
                    )
                if sample_fn is not None and cost_row is not None:
                    raise TypeError(
                        "pass only one of sample_fn and cost_row for a sample CostSpec."
                    )
                if sample_fn is not None:
                    cost_row = sample_fn
                if cost_row is None:
                    raise TypeError(
                        "sample-domain CostSpec requires sample_fn (the producer-side "
                        "payload loader)."
                    )
            elif sample_fn is not None:
                raise TypeError(
                    "sample_fn is only valid with a sample-domain CostSpec."
                )
        elif sample_fn is not None:
            raise TypeError("sample_fn requires a sample-domain CostSpec.")
        if scope is not None and not isinstance(scope, LocalShardScope):
            scope = LocalShardScope(
                scope,
                rank_id=manifest.rank,
                world_size=_world_size(),
            )
        if scope is not None and not isinstance(scope, LocalShardScope):
            raise TypeError("scope must be a LocalShardScope or iterable of indexes.")
        if identity is not None and not isinstance(
            identity, (CostIdentity, CostContext)
        ):
            raise TypeError("identity must be CostIdentity, CostContext, or None.")
        if max_retries is not None:
            retries = max_retries
        retries = _non_negative_int(retries, "retries")
        publish_retries = _non_negative_int(publish_retries, "publish_retries")
        publish_batch_size = _bounded_positive_int(
            publish_batch_size,
            "publish_batch_size",
        )
        publish_interval = _finite_non_negative_float(
            publish_interval,
            "publish_interval",
        )
        retry_delay = _finite_non_negative_float(retry_delay, "retry_delay")
        wait_timeout = positive_float("wait_timeout", wait_timeout)
        poll_interval = positive_float("poll_interval", poll_interval)
        warn_after = _finite_non_negative_float(warn_after, "warn_after")
        failure_detail_limit = _bounded_positive_int(
            failure_detail_limit,
            "failure_detail_limit",
        )
        compute_workers = _bounded_positive_int(
            compute_workers,
            "compute_workers",
            maximum=_MAX_COST_COMPUTE_WORKERS,
        )
        if cost_rows is not None and compute_workers > 1:
            raise TypeError(
                "cost_rows batch fetching is only implemented for the serial "
                "producer; pass compute_workers=1 or omit cost_rows."
            )
        if sample_ids is not None and compute_workers > 1:
            raise TypeError(
                "sample_ids batch resolution is only implemented for the serial "
                "producer; pass compute_workers=1 or omit sample_ids."
            )
        if type(allow_degraded) is not bool:
            raise TypeError("allow_degraded must be a boolean.")
        self.manifest = manifest
        self.cost_fn = cost_fn
        self.cost_spec = cost_spec
        self.sample_id = sample_id
        self.cost_row = cost_row
        self.cost_rows = cost_rows
        self.sample_ids = sample_ids
        self._initial_scope = scope
        self._initial_identity = identity
        self.retries = retries
        self.publish_retries = publish_retries
        self.publish_batch_size = publish_batch_size
        self.publish_interval = publish_interval
        self.retry_delay = retry_delay
        self.wait_timeout = wait_timeout
        self.poll_interval = poll_interval
        self.failure_detail_limit = failure_detail_limit
        # ``1`` retains the historical synchronous path.  Values above one
        # create a bounded callback-only executor in the producer thread;
        # lookup, failure persistence, publication, and coverage counters
        # remain serialized by that thread.
        self.compute_workers = compute_workers
        self.warn_after = warn_after
        # Strict coverage is the default: a durable per-index failure must
        # make the producer terminally FAILED so orchestration cannot mistake
        # a sparse/degraded shard for a complete one.  The opt-in escape hatch
        # is deliberately explicit and remains visible through
        # ``CostProducerStatus.degraded``.
        self.allow_degraded = allow_degraded
        self._lock = threading.RLock()
        # Manifest operations are retried by the producer thread.  Keep the
        # jitter source private to this producer so ranks that start together
        # do not repeatedly wake and contend on the same SQLite write lock.
        self._manifest_retry_rng = random.Random()
        self._condition = threading.Condition(self._lock)
        # Cancellation and the final durable success/failure transition share
        # one producer-local linearization gate.  A cancellation request that
        # wins this gate is observed before the manifest call starts; a
        # publication that wins it is allowed to finish before cancellation is
        # recorded.  This closes the check-then-publish race without using the
        # A producer-local durable publication gate.
        self._publication_gate = threading.Lock()
        self._cancel_event = threading.Event()
        # One live producer is allowed for a manifest/rank.  The lease is
        # process-owned and therefore also protects against a second producer
        # created in another DDP-related process; the in-process flock path
        # covers two handles created by the same rank process.
        self._producer_lease: FileLease | None = None
        # Closing is a lifecycle boundary for the producer handle.  Keep it
        # separate from the production phase so a draining close can let the
        # worker reach COMPLETED while rejecting new reader registrations.
        self._closed = False
        self._change_generation = 0
        self._thread: threading.Thread | None = None
        self._phase = CostProducerPhase.IDLE
        self._scope: LocalShardScope | None = None
        self._identity: CostIdentity | None = None
        self._position = 0
        self._processed_count = 0
        self._published_count = 0
        self._publication_count = 0
        self._publication_row_count = 0
        self._cache_hit_count = 0
        self._computed_count = 0
        self._failed_count = 0
        self._pending_publication_count = 0
        self._current_index: int | None = None
        self._current_stage: str | None = None
        self._consumer_watermark = -1
        self._legacy_consumer_watermark = -1
        self._consumer_coverage = 0
        # Keep only a bounded hand-off set when no scope was declared yet.  As
        # soon as an initial scope is known, reports use the fixed-size bitset
        # directly, including the pre-start reader path.
        self._consumed_indexes: set[int] = set()
        self._consumed_bits: bytearray | None = (
            None
            if scope is None
            else bytearray(
                _scope_tracking_bytes(
                    scope.indexes,
                    label="producer scope coverage",
                )
            )
        )
        self._consumed_bit_count = 0
        self._exact_bit_floor_position = 0
        self._scope_index_order: Sequence[int] | None = None
        # Resolve sample IDs in the worker as its cursor advances.  Eagerly
        # materializing them in start() delays the first publication by O(N)
        # and calls user code before the producer thread owns the lifecycle.
        self._started_at: float | None = None
        self._first_published_at: float | None = None
        self._completed_at: float | None = None
        self._lag_since: float | None = None
        self._last_slow_warning_at: float | None = None
        self._first_consumed_at: float | None = None
        self._last_consumed_at: float | None = None
        self._last_consumed_coverage = 0
        self._last_error: CostFailure | None = None
        self._errors: dict[int, CostFailure] = {}
        self._error_order: deque[int] = deque()
        self._failure_detail_seen_count = 0
        self._failure_detail_evicted_count = 0
        self._failure_detail_truncation_logged = False
        self._next_error_retention_log = 1
        self._stage_metrics: dict[str, CostStageStats] = {}
        self._reader: CostReader | None = None
        # ``_reader`` is the canonical convenience view returned by
        # ``producer.reader()``. Keep all explicitly attached readers too so
        # startup can fail fast on a scope/identity mismatch even when a
        # caller constructed ``CostReader(producer=...)`` directly.
        # Readers are caller-owned views. Retaining them strongly here would
        # make every short-lived ``CostReader(producer=...)`` a permanent
        # producer child unless callers remembered to close it explicitly.
        # Keep weak references for startup validation and close-time fanout;
        # the canonical ``_reader`` below remains strong by design.
        self._readers: weakref.WeakSet[CostReader] = weakref.WeakSet()
        # The session id changes on every successful ``start``.  It binds the
        # durable marker to one producer lifecycle so a previous terminal
        # snapshot can never be reused for a replacement producer.
        self._session_id: str | None = None
        self._session_started_at: float | None = None

    @property
    def scope(self) -> LocalShardScope | None:
        with self._lock:
            return self._scope

    @property
    def identity(self) -> CostIdentity | None:
        with self._lock:
            return self._identity

    @property
    def phase(self) -> CostProducerPhase:
        return self.status().phase

    @property
    def done(self) -> bool:
        return self.status().done

    def start(
        self,
        scope: LocalShardScope | Iterable[int] | None = None,
        identity: CostIdentity | CostContext | None = None,
    ) -> CostProducer:
        """Validate and start continuous production for one immutable scope."""

        selected_scope = self._initial_scope if scope is None else scope
        if selected_scope is None:
            raise TypeError("CostProducer.start requires a LocalShardScope.")
        if not isinstance(selected_scope, LocalShardScope):
            selected_scope = LocalShardScope(
                selected_scope,
                rank_id=self.manifest.rank,
                world_size=_world_size(),
            )
        selected_identity = self._initial_identity if identity is None else identity
        normalized_identity = self._normalize_identity(
            selected_scope, selected_identity
        )
        if self.cost_spec is not None:
            declared_version = self.cost_spec.version
            if (
                normalized_identity.cost_fn_version is not None
                and normalized_identity.cost_fn_version != declared_version
            ):
                raise CostManifestMismatch(
                    "cost identity cost_fn_version does not match CostSpec.version: "
                    f"identity={normalized_identity.cost_fn_version!r}, "
                    f"spec={declared_version!r}."
                )
            if normalized_identity.cost_fn_version is None:
                normalized_identity = CostIdentity(
                    signature=normalized_identity.signature,
                    universe_id=normalized_identity.universe_id,
                    rank_id=normalized_identity.rank_id,
                    world_size=normalized_identity.world_size,
                    dataset_revision=normalized_identity.dataset_revision,
                    sharding_version=normalized_identity.sharding_version,
                    scope_digest=normalized_identity.scope_digest,
                    cost_row_version=normalized_identity.cost_row_version,
                    cost_fn_version=declared_version,
                    metadata=normalized_identity.metadata,
                )
        if self.cost_row is None:
            raise TypeError(
                "CostProducer requires an explicit cost_row callback; "
                "the cost_row -> __getitem__ fallback is not supported."
            )
        from ..audit import _cost_producer_start_guard

        with _cost_producer_start_guard(), self._condition:
            if self._closed:
                raise RuntimeError("CostProducer is closed.")
            if self._phase is not CostProducerPhase.IDLE:
                raise RuntimeError(
                    "CostProducer.start may only be called once from the IDLE state."
                )
            outside = tuple(
                index for index in self._consumed_indexes if index not in selected_scope
            )
            if outside:
                raise CostScopeError(
                    "consumed indexes are outside the producer scope: "
                    f"indexes={outside[:8]!r}, "
                    f"scope_digest={selected_scope.digest}."
                )
            # Readers may be created before ``start``. Their declarations must
            # remain aligned with the scope that is actually started;
            # otherwise a later lookup would use stale bounds and report a
            # misleading timeout instead of a structural mismatch. Validate
            # every explicitly attached reader, not only the canonical view
            # returned by ``producer.reader()``.
            readers = tuple(self._readers)
            reader = self._reader
            if reader is not None and reader not in readers:
                readers = (*readers, reader)
            # Validate all declarations before mutating any reader.  In
            # particular, ``_ensure_identity`` below can reject a persisted
            # identity/scope generation; a failed start must not leave a
            # deferred reader carrying a declaration that the producer never
            # accepted.
            reader_updates: list[CostReader] = []
            for attached_reader in readers:
                # A reader may have been created before ``start`` while the
                # producer had no initial declaration. Adopt the final
                # rank-local scope/identity under the producer lock so that
                # this reader cannot later select the manifest-wide lookup
                # namespace. Existing declarations are checked before any
                # mutation; the producer -> reader lock order is shared with
                # ``_register_reader_locked`` and ``_bind_producer``.
                with attached_reader._lock:
                    if attached_reader._closed:
                        continue
                    reader_scope = attached_reader.scope
                    if (
                        reader_scope is not None
                        and reader_scope.digest != selected_scope.digest
                    ):
                        raise CostScopeError(
                            "cost producer start scope does not match an attached "
                            "reader scope_digest."
                        )
                    reader_identity = attached_reader.identity
                    if reader_identity is not None:
                        _assert_identity_match(
                            reader_identity,
                            normalized_identity,
                            scope=selected_scope,
                            label="cost producer and reader identities",
                        )
                    reader_updates.append(attached_reader)
            # Persist/validate the complete rank-local identity while the
            # producer lock is held.  This closes the small window in which a
            # reader could be created between the scope check and identity
            # initialization, and avoids leaving an identity file behind when
            # startup is rejected for a scope mismatch.
            # Identity initialization reconciles the rank-local append log and
            # therefore takes the same shared SQLite writer gate as normal
            # publication.  Do not let the manifest's short per-attempt lock
            # timeout turn startup contention into a terminal producer error;
            # retry the whole operation within the producer's explicit
            # operation budget, just like the publication stage below.
            # The identity handshake performs bounded file/SQLite I/O.  Do
            # not hold the producer condition while waiting for another rank;
            # cancellation, status, and reader registration must remain
            # responsive during cold-start contention.
            self._condition.release()
            try:
                normalized_identity = self._ensure_identity_with_retry(
                    normalized_identity
                )
            finally:
                self._condition.acquire()
            if self._closed:
                raise RuntimeError("CostProducer is closed.")
            if (
                self._cancel_event.is_set()
                or self._phase is CostProducerPhase.CANCELLED
            ):
                raise CostProducerCancelled("cost producer cancelled")
            producer_lease = FileLease(
                self.manifest.producer_lease_path,
                mode="exclusive",
            )
            try:
                # FileLease.acquire() is nonblocking when no wait timeout is
                # supplied.  A second live producer therefore fails at the
                # ownership boundary instead of silently competing for a shard.
                producer_lease.acquire()
            except FileLockError as error:
                raise RuntimeError(
                    "a live CostProducer already owns this rank-local manifest: "
                    f"rank={self.manifest.rank}, "
                    f"manifest={self.manifest.path}"
                ) from error
            self._producer_lease = producer_lease
            # Commit deferred reader declarations only after the durable
            # identity has been accepted.  A reader may close while manifest
            # validation is in progress; closed views are intentionally not
            # rebound and will be rejected on their next operation.
            for attached_reader in reader_updates:
                with attached_reader._lock:
                    if attached_reader._closed:
                        continue
                    if attached_reader.scope is None:
                        attached_reader.scope = selected_scope
                    if attached_reader.identity is None:
                        attached_reader.identity = normalized_identity
            self._scope = selected_scope
            self._identity = normalized_identity
            # Exact consumption is tracked by a fixed-size bitset for every
            # declared scope. Increasing scopes use binary search; arbitrary
            # scopes scan their immutable declaration when translating reports.
            # No sorted/index-position copy is retained, so the only mutable
            # coverage storage is one bit per declared scope entry.
            self._scope_index_order = (
                selected_scope.indexes if selected_scope._strictly_increasing else None
            )
            pending_consumed = self._consumed_indexes
            pending_bits = self._consumed_bits
            pending_bit_count = self._consumed_bit_count
            pending_scope = self._initial_scope
            self._consumed_indexes = set()
            self._consumed_bits = bytearray(
                _scope_tracking_bytes(
                    selected_scope.indexes,
                    label="producer scope coverage",
                )
            )
            self._consumed_bit_count = 0
            self._exact_bit_floor_position = 0
            if (
                pending_bits is not None
                and pending_scope is not None
                and pending_scope.digest == selected_scope.digest
            ):
                # Deferred readers can transfer the existing fixed-size map
                # directly when start uses the declared initial scope.
                self._consumed_bits = pending_bits
                self._consumed_bit_count = pending_bit_count
            elif pending_bits is not None and pending_scope is not None:
                # If start intentionally replaces the initial scope, translate
                # the already reported positions once and release the old map.
                for old_position, index in enumerate(pending_scope.indexes):
                    old_byte, old_bit = divmod(old_position, 8)
                    if not pending_bits[old_byte] & (1 << old_bit):
                        continue
                    position = self._scope_position_locked(selected_scope, index)
                    if position is not None:
                        self._mark_consumed_position_locked(position)
            if pending_consumed:
                for index in pending_consumed:
                    position = self._scope_position_locked(selected_scope, index)
                    if position is not None:
                        self._mark_consumed_position_locked(position)
            if self._legacy_consumer_watermark >= 0:
                if selected_scope._strictly_increasing:
                    self._clear_exact_bits_before_locked(
                        self._scope_prefix_count_locked(
                            selected_scope,
                            self._legacy_consumer_watermark,
                        )
                    )
                else:
                    self._clear_exact_bits_below_raw_locked(
                        selected_scope,
                        self._legacy_consumer_watermark,
                    )
            self._consumer_coverage = self._consumer_coverage_locked()
            self._lag_since = None
            self._last_slow_warning_at = None
            self._first_consumed_at = None
            self._last_consumed_at = None
            self._last_consumed_coverage = 0
            self._phase = CostProducerPhase.STARTING
            self._started_at = time.monotonic()
            self._session_id = uuid.uuid4().hex
            self._session_started_at = time.time()
            try:
                self.manifest._begin_producer_scope_tracking()
                # Publish STARTING while the exclusive lease is held and
                # before the worker can execute user callbacks.  This replaces
                # any previous terminal marker with a fresh session id.
                self._write_session_marker_locked()
                self._thread = threading.Thread(
                    target=self._run,
                    name="anydataset-cost-producer",
                    daemon=True,
                )
                self._thread.start()
            except BaseException:
                self.manifest._clear_producer_scope_tracking()
                self._producer_lease.close()
                self._producer_lease = None
                self._thread = None
                self._phase = CostProducerPhase.IDLE
                self._started_at = None
                self._session_id = None
                self._session_started_at = None
                raise
            self._notify_change_locked()
        _write_cost_diagnostic(
            write_info,
            "cost producer started local shard",
            event="cost_producer_started",
            fields={
                "rank": self.manifest.rank,
                "rank_id": self.manifest.rank,
                "producer_phase": CostProducerPhase.STARTING.value,
                "scope_digest": selected_scope.digest,
                "scope_index_count": len(selected_scope),
                "scope_index_storage": (
                    "range"
                    if isinstance(selected_scope.indexes, range)
                    else _bounded_error_type_name(selected_scope.indexes)
                ),
                "publication_buffer_limit": self.publish_batch_size,
                "publish_interval_seconds": self.publish_interval,
                "compute_workers": self.compute_workers,
                "compute_mode": (
                    "thread_pool" if self._parallel_compute_enabled() else "serial"
                ),
                "config_entry_limit": _MAX_COST_CONFIG_ENTRIES,
                "failure_detail_retention_bounded": True,
                "failure_detail_limit": self.failure_detail_limit,
                "failure_detail_upper_bound": self.failure_detail_limit,
                "failure_detail_count": 0,
                "failure_detail_evicted_count": 0,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            },
        )
        return self

    def _register_reader(self, reader: CostReader) -> None:
        """Register a reader for startup scope/identity validation."""

        if not isinstance(reader, CostReader):
            raise TypeError("reader must be a CostReader.")
        with self._lock:
            self._register_reader_locked(reader)

    def _register_reader_locked(self, reader: CostReader) -> None:
        """Validate/register a reader while ``self._lock`` is held."""

        if self._closed:
            raise RuntimeError("CostProducer is closed.")
        if self._cancel_event.is_set() or self._phase is CostProducerPhase.CANCELLED:
            raise CostProducerCancelled(
                "cannot attach a reader to a cancelled cost producer."
            )
        if self._phase is CostProducerPhase.FAILED:
            detail = self._last_error
            suffix = "" if detail is None else f": {detail.message}"
            raise CostProducerError(
                "cannot attach a reader to a failed cost producer" + suffix
            )

        current_scope = self._scope
        if current_scope is None and self._phase is CostProducerPhase.IDLE:
            current_scope = self._initial_scope
        current_identity = self._identity
        if current_identity is None and self._phase is CostProducerPhase.IDLE:
            current_identity = self._initial_identity
        if self._phase is CostProducerPhase.COMPLETED:
            # A completed producer is still a valid read-only replay source.
            # Revalidate the durable per-rank header while holding the
            # producer lock so a late reader cannot attach to an in-memory
            # terminal snapshot whose persisted identity was replaced or
            # removed by another process.  Missing rows are handled by
            # ``CostReader.get`` as a typed coverage error; registration must
            # not start a wait after the terminal broadcast.
            if current_scope is None or current_identity is None:
                raise CostScopeError(
                    "completed cost producer has no rank-local scope/identity "
                    "for read-only replay."
                )
            self.manifest._validate_scope_identity(
                current_scope,
                current_identity,
                require_persisted=True,
            )
        # Keep the producer lock -> reader lock order. A reader can be
        # constructed concurrently with ``start()``: it may have observed
        # ``producer.scope is None`` before startup published the declaration.
        # Adopt the producer's immutable scope while holding both locks so it
        # cannot accidentally fall back to the manifest-wide namespace.
        with reader._lock:
            if reader._closed:
                return
            reader_scope = reader.scope
            if current_scope is not None and reader_scope is not None:
                if (
                    current_scope.rank_id != reader_scope.rank_id
                    or current_scope.world_size != reader_scope.world_size
                    or current_scope.digest != reader_scope.digest
                ):
                    raise CostScopeError(
                        "cost reader scope does not match the producer scope "
                        "during attachment."
                    )
            if current_scope is not None and reader_scope is None:
                reader.scope = current_scope
        with reader._lock:
            reader_identity = reader.identity
            if current_identity is not None and reader_identity is not None:
                _assert_identity_match(
                    reader_identity,
                    current_identity,
                    scope=(reader.scope if reader.scope is not None else current_scope),
                    label="cost reader and producer identities",
                )
            if current_identity is not None and reader_identity is None:
                reader.identity = current_identity
        self._readers.add(reader)

    def _unregister_reader(self, reader: CostReader) -> None:
        """Remove a closed reader from startup validation bookkeeping."""

        with self._condition:
            self._readers.discard(reader)
            self._notify_change_locked()

    def reader(self) -> CostReader:
        """Return a read-only view bound to this producer's scope."""

        with self._lock:
            if self._closed:
                raise RuntimeError("CostProducer is closed.")
            reader = self._reader
            if reader is not None:
                with reader._lock:
                    if reader._closed:
                        self._reader = None
                        reader = None
            scope = self._scope
            if scope is None:
                scope = self._initial_scope
            if reader is None:
                # Construct and register while the producer lock is held. The
                # constructor re-enters this RLock to register the reader, so
                # concurrent callers cannot each create a duplicate view and
                # leave the losing readers in ``_readers`` forever.
                reader = CostReader(
                    self.manifest,
                    self.sample_id,
                    producer=self,
                    scope=scope if isinstance(scope, LocalShardScope) else None,
                    wait_timeout=self.wait_timeout,
                    poll_interval=self.poll_interval,
                )
                self._reader = reader
        return reader

    def status(self) -> CostProducerStatus:
        # ``status`` is intentionally non-blocking, but it is also the
        # coordinator's usual heartbeat while a reader waits.  Run the
        # throttled lag check here so a consumer that reports a watermark only
        # once still gets a warning when the producer remains behind.
        self._maybe_report_lag()
        with self._lock:
            return CostProducerStatus(
                phase=self._phase,
                scope=self._scope,
                identity=self._identity,
                total_count=0 if self._scope is None else len(self._scope),
                processed_count=self._processed_count,
                published_count=self._published_count,
                failed_count=self._failed_count,
                next_position=self._position,
                current_index=self._current_index,
                current_stage=self._current_stage,
                queue_depth=self._pending_publication_count,
                consumer_watermark=self._consumer_watermark,
                first_published_at=self._first_published_at,
                started_at=self._started_at,
                completed_at=self._completed_at,
                last_error=self._last_error,
                errors=tuple(self._errors.values()),
                stage_metrics=dict(self._stage_metrics),
                degraded=self._failed_count > 0,
                cancel_requested=self._cancel_event.is_set(),
                consumer_coverage=self._consumer_coverage,
                retained_error_count=len(self._errors),
                error_detail_limit=self.failure_detail_limit,
                errors_truncated=self._failure_detail_evicted_count > 0,
            )

    def wait(self, timeout: float | None = None) -> CostProducerStatus:
        """Wait for a terminal producer phase and return its status."""

        with self._lock:
            if self._thread is threading.current_thread() and self._phase not in {
                CostProducerPhase.COMPLETED,
                CostProducerPhase.CANCELLED,
                CostProducerPhase.FAILED,
            }:
                raise RuntimeError(
                    "a CostProducer worker cannot wait for its own terminal state"
                )
        wait_timeout = None if timeout is None else _timeout(timeout)
        deadline = None if wait_timeout is None else time.monotonic() + wait_timeout
        while True:
            status = self.status()
            if status.phase is CostProducerPhase.IDLE:
                raise RuntimeError("cost producer has not been started")
            if status.done:
                if status.phase is CostProducerPhase.FAILED:
                    detail = status.last_error
                    if detail is not None:
                        raise CostProducerError(str(detail.message))
                    raise CostProducerError("cost producer failed")
                if status.phase is CostProducerPhase.CANCELLED:
                    raise CostProducerCancelled("cost producer was cancelled")
                return status
            with self._condition:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0.0:
                    raise TimeoutError("cost producer did not finish within timeout")
                self._condition.wait(
                    timeout=self.poll_interval
                    if remaining is None
                    else min(self.poll_interval, remaining)
                )

    def cancel(self) -> None:
        """Cancel production while retaining already durable rows."""

        # Publish cancellation before touching the publication gate.  A
        # manifest backend can block while committing one batch; cancellation
        # must still become visible to readers immediately instead of waiting
        # behind that arbitrary I/O.  A publication that already acquired the
        # gate is allowed to finish; the worker observes this event before
        # advancing to the next cursor entry and transitions to CANCELLED.
        with self._condition:
            if self._phase in {
                CostProducerPhase.COMPLETED,
                CostProducerPhase.CANCELLED,
                CostProducerPhase.FAILED,
            }:
                return
            self._cancel_event.set()
            if self._phase is CostProducerPhase.IDLE:
                self._phase = CostProducerPhase.CANCELLED
                self._completed_at = time.monotonic()
            self._notify_change_locked()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            # User callbacks are not forcibly interruptible.  Do not block
            # cancellation for the full producer wait timeout; readers see
            # ``cancel_requested`` immediately and fail fast while the worker
            # finishes its current callback and releases its producer lease.
            join_timeout = min(0.1, self.wait_timeout)
            thread.join(timeout=join_timeout)
            if thread.is_alive():
                _write_cost_diagnostic(
                    write_warning,
                    "cost producer cancellation is pending on an active callback",
                    event="cost_producer_cancel_pending",
                    fields={
                        "rank": self.manifest.rank,
                        "index": self._current_index,
                        "stage": self._current_stage,
                        "scope_digest": (
                            None if self._scope is None else self._scope.digest
                        ),
                        "join_timeout_seconds": join_timeout,
                    },
                )

    def close(self, *, drain: bool = True) -> None:
        """Close the producer and join its worker.

        ``drain=False`` cancels the remaining cursor, but an arbitrary user
        callback cannot be interrupted safely. Closing therefore waits for
        the current callback and any already-started atomic publication to
        leave before returning. Call :meth:`cancel` when only a prompt
        cancellation request is required; call ``close`` before closing the
        manifest handle shared with this producer.
        """

        if type(drain) is not bool:
            raise TypeError("drain must be a boolean.")
        with self._lock:
            if (
                drain
                and self._thread is threading.current_thread()
                and self._phase
                not in {
                    CostProducerPhase.COMPLETED,
                    CostProducerPhase.CANCELLED,
                    CostProducerPhase.FAILED,
                }
            ):
                raise RuntimeError(
                    "a CostProducer worker cannot close itself with drain=True; "
                    "use drain=False to request cancellation"
                )
        with self._condition:
            # Mark the handle closed before waiting so a concurrent reader
            # registration cannot slip in after the snapshot below. Existing
            # readers are closed in the finally block after an optional drain.
            self._closed = True
            readers = list(self._readers)
            if self._reader is not None and self._reader not in readers:
                readers.append(self._reader)
            self._notify_change_locked()
        if not drain:
            # Match ``cancel``'s prompt intent publication.  The subsequent
            # join is the resource barrier: it waits for an already-entered
            # publication to leave before the caller can close the manifest.
            with self._condition:
                if self._phase not in {
                    CostProducerPhase.COMPLETED,
                    CostProducerPhase.CANCELLED,
                    CostProducerPhase.FAILED,
                }:
                    self._cancel_event.set()
                    if self._phase is CostProducerPhase.IDLE:
                        self._phase = CostProducerPhase.CANCELLED
                        self._completed_at = time.monotonic()
                    self._notify_change_locked()
        try:
            if drain:
                status = self.status()
                if not status.done and status.phase is not CostProducerPhase.IDLE:
                    self.wait()
        finally:
            # A terminal phase becomes observable just before the worker's
            # final diagnostics return.  Join for both drain modes, including
            # when wait() raised a terminal error, so close remains a true
            # resource boundary for the caller-owned manifest handle.
            thread = self._thread
            if thread is not None and thread is not threading.current_thread():
                thread.join()
            # A terminal marker write can fail after the worker has already
            # transitioned in memory.  In that case ``_finish_terminal_locked``
            # deliberately keeps the lease until the worker exits so a
            # detached reader can classify the old RUNNING marker as stale.
            # ``close`` is the explicit resource boundary that releases such
            # a post-exit lease; never release it while the worker is current.
            with self._condition:
                thread = self._thread
                if thread is None or (
                    thread is not threading.current_thread() and not thread.is_alive()
                ):
                    self._release_producer_lease_locked()
            # Closing a producer also closes every attached reader, including
            # views constructed directly with ``CostReader(producer=...)``.
            # Snapshotting and de-duplicating keeps reader.close()'s
            # unregister callback from mutating the list we iterate.
            for reader in tuple(dict.fromkeys(readers)):
                reader.close()

    def __getstate__(self) -> NoReturn:
        """Reject pickling a live producer thread, lease, and callbacks."""

        raise TypeError(
            "CostProducer is process-local and cannot be pickled; construct it "
            "inside the owning rank process from a lightweight descriptor."
        )

    def _normalize_identity(
        self,
        scope: LocalShardScope,
        identity: CostIdentity | CostContext | None,
    ) -> CostIdentity:
        if scope.rank_id != self.manifest.rank:
            raise CostScopeError(
                "local shard scope rank does not match manifest rank: "
                f"scope_rank={scope.rank_id}, manifest_rank={self.manifest.rank}."
            )
        if isinstance(identity, CostContext):
            result = CostIdentity.from_context(
                identity,
                rank_id=scope.rank_id,
                world_size=scope.world_size,
                dataset_revision=scope.dataset_revision,
                sharding_version=scope.sharding_version,
                scope_digest=scope.digest,
            )
        elif identity is None:
            # A manifest opened with a full ``CostIdentity`` (or one that
            # reloaded its per-rank identity file) already carries immutable
            # version fields such as ``cost_fn_version``.  Reusing only the
            # projected root ``CostContext`` here would silently discard
            # those fields and allow a producer with a different callback
            # version to attach to the same shard.
            persisted = self.manifest.identity
            if isinstance(persisted, CostIdentity):
                result = persisted
            else:
                result = CostIdentity.from_context(
                    self.manifest.context,
                    rank_id=scope.rank_id,
                    world_size=scope.world_size,
                    dataset_revision=scope.dataset_revision,
                    sharding_version=scope.sharding_version,
                    scope_digest=scope.digest,
                )
        elif isinstance(identity, CostIdentity):
            result = identity
        else:
            raise TypeError("identity must be CostIdentity, CostContext, or None.")
        context = self.manifest.context
        if result.signature != context.signature:
            raise CostManifestMismatch(
                "cost producer identity signature does not match manifest context: "
                f"identity={result.signature!r}, manifest={context.signature!r}."
            )
        if result.universe_id is not None and result.universe_id != context.universe_id:
            raise CostManifestMismatch(
                "cost producer universe_id does not match manifest context."
            )
        if result.rank_id != scope.rank_id or result.world_size != scope.world_size:
            raise CostScopeError("cost identity rank/world_size does not match scope.")
        if (
            result.dataset_revision is not None
            and result.dataset_revision != scope.dataset_revision
        ):
            raise CostScopeError("cost identity dataset_revision does not match scope.")
        if result.sharding_version != scope.sharding_version:
            raise CostScopeError("cost identity sharding_version does not match scope.")
        if result.scope_digest is not None and result.scope_digest != scope.digest:
            raise CostScopeError("cost identity scope_digest does not match scope.")
        if result.scope_digest is None or result.dataset_revision is None:
            result = CostIdentity(
                signature=result.signature,
                universe_id=result.universe_id,
                rank_id=result.rank_id,
                world_size=result.world_size,
                dataset_revision=scope.dataset_revision,
                sharding_version=result.sharding_version,
                scope_digest=scope.digest,
                cost_row_version=result.cost_row_version,
                cost_fn_version=result.cost_fn_version,
                metadata=result.metadata,
            )
        return result

    def _session_snapshot_locked(
        self,
        *,
        phase: CostProducerPhase | None = None,
    ) -> dict[str, Any]:
        """Build the bounded durable snapshot; caller holds ``_condition``."""

        if self._session_id is None:
            raise RuntimeError("cost producer session has not been initialized")
        scope = self._scope
        identity = self._identity
        if scope is None or identity is None:
            raise RuntimeError("cost producer session has no scope/identity")
        selected_phase = self._phase if phase is None else phase
        now = time.time()
        snapshot: dict[str, Any] = {
            "schema_version": _PRODUCER_SESSION_SCHEMA_VERSION,
            "session_id": self._session_id,
            "phase": selected_phase.value,
            "rank_id": scope.rank_id,
            "world_size": scope.world_size,
            "scope_digest": scope.digest,
            "identity": identity.to_dict(),
            "started_at": self._session_started_at,
            "updated_at": now,
            "completed_at": now
            if selected_phase
            in {
                CostProducerPhase.COMPLETED,
                CostProducerPhase.CANCELLED,
                CostProducerPhase.FAILED,
            }
            else None,
            "total_count": len(scope),
            "processed_count": self._processed_count,
            "published_count": self._published_count,
            "publication_count": self._publication_count,
            "publication_row_count": self._publication_row_count,
            "cache_hit_count": self._cache_hit_count,
            "computed_count": self._computed_count,
            "failed_count": self._failed_count,
            "next_position": self._position,
            "current_index": self._current_index,
            "current_stage": self._current_stage,
            "publish_batch_size": self.publish_batch_size,
            "publish_interval_seconds": self.publish_interval,
        }
        if self._last_error is not None:
            failure = self._last_error
            snapshot["error"] = {
                "stage": failure.stage,
                "type": failure.error_type,
                "message": failure.message,
                "index": failure.index,
            }
        else:
            snapshot["error"] = None
        return snapshot

    def _write_session_marker_locked(
        self,
        *,
        phase: CostProducerPhase | None = None,
    ) -> None:
        """Atomically publish the current session snapshot."""

        self.manifest._write_producer_session(
            self._session_snapshot_locked(phase=phase)
        )

    def _finish_terminal_locked(
        self,
        phase: CostProducerPhase,
        *,
        error: BaseException | None = None,
    ) -> CostProducerPhase:
        """Publish a terminal marker before releasing the rank lease.

        If the marker write itself fails, retain the lease until a best-effort
        ``FAILED`` marker has been written.  A detached reader then either sees
        that explicit failure or, after the owner exits and the lease is
        released by cleanup, classifies the old RUNNING marker as stale.
        """

        if phase not in {
            CostProducerPhase.COMPLETED,
            CostProducerPhase.CANCELLED,
            CostProducerPhase.FAILED,
        }:
            raise ValueError("terminal producer phase required")
        terminal_stage = self._current_stage or "producer"
        self._phase = phase
        self._completed_at = time.monotonic()
        self._current_stage = None
        if error is not None:
            self._last_error = CostFailure(
                sample_id="<producer>",
                stage=terminal_stage,
                error_type=_bounded_error_type_name(error),
                message=_bounded_error_message(error),
                attempts=1,
                index=self._current_index,
                created_at=time.time(),
            )
        marker_published = False
        try:
            self._write_session_marker_locked()
            marker_published = True
        except BaseException as marker_error:
            # Do not expose a clean terminal state to detached readers when
            # the atomic control-plane write failed.  Keep the original cause
            # when possible, but make the marker failure observable locally.
            self._phase = CostProducerPhase.FAILED
            self._completed_at = time.monotonic()
            self._last_error = CostFailure(
                sample_id="<producer>",
                stage="session_marker",
                error_type=_bounded_error_type_name(marker_error),
                message=_bounded_error_message(marker_error),
                attempts=1,
                index=self._current_index,
                created_at=time.time(),
            )
            try:
                self._write_session_marker_locked()
                marker_published = True
            except BaseException:
                # The lease intentionally remains held.  ``close``/process
                # teardown will release it, allowing a detached reader to
                # report the stale RUNNING session instead of hanging.
                marker_published = False
            _write_cost_diagnostic(
                write_warning,
                "cost producer terminal session marker failed",
                event="cost_producer_session_marker_error",
                fields={
                    "rank": self.manifest.rank,
                    "rank_id": self.manifest.rank,
                    "requested_phase": phase.value,
                    "error_type": _bounded_error_type_name(marker_error),
                    "error": _bounded_error_message(marker_error, limit=500),
                    "index": self._current_index,
                    "scope_digest": (
                        None if self._scope is None else self._scope.digest
                    ),
                },
            )
        if marker_published:
            self._release_producer_lease_locked()
        self._notify_change_locked()
        return self._phase

    def _run(self) -> None:
        """Run the worker and always release its rank-local lease on exit."""

        try:
            self._run_impl()
        except BaseException as error:
            # ``_run_impl`` owns the expected callback/manifest failure paths,
            # but keep the thread entry point fail-closed as well.  A future
            # stage or a monkeypatched integration must not let the worker die
            # while leaving readers on a live-looking STARTING/RUNNING marker.
            with self._condition:
                terminal = self._phase in {
                    CostProducerPhase.COMPLETED,
                    CostProducerPhase.CANCELLED,
                    CostProducerPhase.FAILED,
                }
                cancelled = self._cancel_event.is_set()
            if not terminal:
                if cancelled and isinstance(error, CostProducerCancelled):
                    self._set_cancelled()
                else:
                    self._fail_terminal(error)
        finally:
            # ``_finish_terminal_locked`` normally releases the lease after a
            # successful marker write.  Keep a worker-level fallback for a
            # marker sink that fails twice or for an unexpected exception while
            # emitting terminal diagnostics; a dead daemon thread must never
            # strand the rank-local lease indefinitely.
            with self._condition:
                if self._thread is threading.current_thread():
                    self._release_producer_lease_locked()
                    self._notify_change_locked()
            self.manifest._clear_producer_scope_tracking()

    def _run_impl(self) -> None:
        with self._condition:
            if self._cancel_event.is_set():
                self._finish_terminal_locked(CostProducerPhase.CANCELLED)
                return
            self._phase = CostProducerPhase.RUNNING
            try:
                self._write_session_marker_locked()
            except BaseException as error:
                self._finish_terminal_locked(CostProducerPhase.FAILED, error=error)
                return
            self._notify_change_locked()
        scope = self._scope
        if scope is None:
            self._fail_terminal(RuntimeError("producer scope was lost"))
            return
        batched_lookup = self._supports_batched_local_lookup()
        if self._parallel_compute_enabled():
            # Keep the long-standing synchronous implementation byte-for-byte
            # in the default path.  The parallel path owns its executor and
            # completion boundary, while unexpected errors still propagate to
            # the same fail-closed terminal transition as the serial path.
            try:
                self._run_parallel_impl(scope, batched_lookup)
            except CostProducerCancelled:
                self._set_cancelled()
            except BaseException as error:
                self._fail_terminal(error)
            return
        pending: list[tuple[int, str, int]] = []
        pending_started_at: float | None = None
        prefetched: deque[
            tuple[int, str, tuple[int | None, CostFailure | None], Any]
        ] = deque()
        scope_sample_ids: list[str] = []
        scope_sample_id_set: set[str] = set()
        try:
            while self._position + len(pending) < len(scope):
                if self._cancel_event.is_set():
                    raise CostProducerCancelled("cost producer cancelled")
                if batched_lookup and not prefetched:
                    candidates: list[tuple[int, str]] = []
                    window_start = self._position + len(pending)
                    window_limit = min(self.publish_batch_size, _INDEX_BATCH_ROWS)
                    window_indexes = scope.indexes[
                        window_start : window_start + window_limit
                    ]
                    window_ids = self._resolve_window_sample_ids(window_indexes)
                    for candidate_index, resolved_id in zip(window_indexes, window_ids):
                        if resolved_id is None:
                            with self._condition:
                                self._current_index = candidate_index
                                self._current_stage = "sample_id"
                                self._notify_change_locked()
                            with self._stage("sample_id"):
                                candidate_sample_id = _nonempty_string(
                                    self.sample_id(candidate_index),
                                    "sample_id",
                                )
                        else:
                            candidate_sample_id = _nonempty_string(
                                resolved_id,
                                "sample_id",
                            )
                        if self._cancel_event.is_set():
                            raise CostProducerCancelled("cost producer cancelled")
                        if candidate_sample_id in scope_sample_id_set:
                            raise CostScopeError(
                                "local shard scope maps more than one index to the same "
                                f"sample_id within one batch: sample_id={candidate_sample_id!r}, "
                                f"index={candidate_index}."
                            )
                        candidates.append((candidate_index, candidate_sample_id))
                        scope_sample_ids.append(candidate_sample_id)
                        scope_sample_id_set.add(candidate_sample_id)
                    if len(scope_sample_ids) >= self.publish_batch_size:
                        self.manifest._record_producer_scope_sample_ids(
                            scope_sample_ids
                        )
                        scope_sample_ids.clear()
                        scope_sample_id_set.clear()
                    with self._condition:
                        self._current_index = candidates[0][0]
                        self._current_stage = "lookup"
                        self._notify_change_locked()
                    terminal_states = self._run_manifest_stage(
                        "lookup",
                        lambda: self.manifest._lookup_local_result_many(
                            tuple(sample_id for _index, sample_id in candidates),
                            blocking=False,
                        ),
                    )
                    window_rows = self._prefetch_window_rows(
                        candidates,
                        terminal_states,
                    )
                    prefetched.extend(
                        (index, sample_id, terminal_states[sample_id], row)
                        for (index, sample_id), row in zip(candidates, window_rows)
                    )
                prefetched_lookup: tuple[int | None, CostFailure | None] | None = None
                prefetched_row: Any = _NO_PREFETCHED_ROW
                if prefetched:
                    index, sample_id, prefetched_lookup, prefetched_row = (
                        prefetched.popleft()
                    )
                else:
                    index = scope.indexes[self._position + len(pending)]
                    with self._condition:
                        self._current_index = index
                        self._current_stage = "lookup"
                        self._notify_change_locked()
                    with self._stage("sample_id"):
                        sample_id = _nonempty_string(
                            self.sample_id(index),
                            "sample_id",
                        )
                    if self._cancel_event.is_set():
                        raise CostProducerCancelled("cost producer cancelled")
                    if sample_id in scope_sample_id_set:
                        raise CostScopeError(
                            "local shard scope maps more than one index to the same "
                            f"sample_id within one batch: sample_id={sample_id!r}, "
                            f"index={index}."
                        )
                    scope_sample_ids.append(sample_id)
                    scope_sample_id_set.add(sample_id)
                    if len(scope_sample_ids) >= self.publish_batch_size:
                        self.manifest._record_producer_scope_sample_ids(
                            scope_sample_ids
                        )
                        scope_sample_ids.clear()
                        scope_sample_id_set.clear()
                with self._condition:
                    self._current_index = index
                    self._current_stage = "lookup"
                    self._notify_change_locked()
                if batched_lookup:
                    result = self._produce_index(
                        index,
                        sample_id,
                        lookup_result=prefetched_lookup,
                        prefetched_row=prefetched_row,
                    )
                else:
                    result = self._produce_index(index, sample_id)
                if (
                    result != "published"
                    and result != "failed"
                    and (isinstance(result, bool) or not isinstance(result, int))
                ):
                    raise RuntimeError(
                        "cost producer index preparation returned an invalid result: "
                        f"index={index}, result={result!r}."
                    )
                if pending and result in {"published", "failed"}:
                    # Keep the unpublished batch as a contiguous suffix of the
                    # durable cursor. This lets cancellation or publication
                    # failure retain a valid resumable session frontier even
                    # when later indexes were already cached or failed.
                    self._publish_prepared_batch(pending)
                    pending.clear()
                    pending_started_at = None
                with self._condition:
                    if result == "published":
                        self._published_count += 1
                        if self._first_published_at is None:
                            self._first_published_at = time.monotonic()
                    elif result == "failed":
                        self._failed_count += 1
                    elif isinstance(result, int) and not isinstance(result, bool):
                        if not pending:
                            pending_started_at = time.monotonic()
                        pending.append((index, sample_id, result))
                        self._pending_publication_count = len(pending)
                    else:
                        raise AssertionError("validated cost preparation result lost")
                    if result in {"published", "failed"}:
                        self._processed_count += 1
                        self._position += 1
                    self._current_index = None
                    self._current_stage = None
                    self._notify_change_locked()
                if pending and (
                    len(pending) >= self.publish_batch_size
                    or (
                        self.publish_interval > 0.0
                        and pending_started_at is not None
                        and time.monotonic() - pending_started_at
                        >= self.publish_interval
                    )
                    or self._position + len(pending) >= len(scope)
                ):
                    self._publish_prepared_batch(pending)
                    pending.clear()
                    pending_started_at = None
            if scope_sample_ids:
                self.manifest._record_producer_scope_sample_ids(scope_sample_ids)
                scope_sample_ids.clear()
                scope_sample_id_set.clear()
            self._validate_completion()
            with self._condition:
                terminal_phase = (
                    CostProducerPhase.CANCELLED
                    if self._cancel_event.is_set()
                    else CostProducerPhase.COMPLETED
                )
                terminal_phase = self._finish_terminal_locked(terminal_phase)
            if terminal_phase is not CostProducerPhase.COMPLETED:
                return
            self._emit_completion_diagnostic()
        except CostProducerCancelled:
            # Cancellation is a normal terminal outcome, not a producer
            # failure.  Keep the explicit phase so readers can distinguish a
            # requested stop from an unexpected structural error, and wake
            # every reader waiting on the producer condition.
            with self._condition:
                self._pending_publication_count = 0
            self._set_cancelled()
        except BaseException as error:
            with self._condition:
                self._pending_publication_count = 0
            self._fail_terminal(error)

    def _compute_callbacks(self, index: int) -> _CostComputeResult:
        """Run only user callbacks for one index in a compute worker.

        No manifest method, failure ledger, publication, or coverage counter
        is touched here.  Callback failures are returned to the producer
        thread so it can apply the same cancellation boundary and durable
        failure policy as the synchronous path.
        """

        try:
            row = self._run_stage(
                "cost_row",
                lambda: self.cost_row(index),  # type: ignore[misc]
                diagnostic_index=index,
                publish_current_stage=False,
            )
            if self._cancel_event.is_set():
                raise CostProducerCancelled("cost producer cancelled")
        except CostProducerCancelled:
            return _CostComputeResult(cancelled=True)
        except BaseException as error:
            return _CostComputeResult(stage="cost_row", error=error)
        try:
            cost = _positive_int(
                self._run_stage(
                    "cost_fn",
                    lambda: self.cost_fn(row),
                    diagnostic_index=index,
                    publish_current_stage=False,
                ),
                "cost",
            )
            if self._cancel_event.is_set():
                raise CostProducerCancelled("cost producer cancelled")
        except CostProducerCancelled:
            return _CostComputeResult(cancelled=True)
        except BaseException as error:
            return _CostComputeResult(stage="cost_fn", error=error)
        return _CostComputeResult(cost=cost)

    def _consume_compute_result(
        self,
        index: int,
        sample_id: str,
        result: _CostComputeResult,
    ) -> str | int:
        """Apply one callback result on the producer thread."""

        if result.cancelled or self._cancel_event.is_set():
            raise CostProducerCancelled("cost producer cancelled")
        if result.error is not None:
            stage = result.stage
            if stage is None:
                raise RuntimeError("cost compute result is missing its failure stage")
            failure = self._record_failure_with_cancellation_boundary(
                index,
                sample_id,
                stage,
                result.error,
            )
            if failure is None:
                return "published"
            self._remember_error(index, failure)
            return "failed"
        cost = result.cost
        if cost is None:
            raise RuntimeError("cost compute result is missing a cost")
        return cost

    def _run_parallel_impl(
        self,
        scope: LocalShardScope,
        batched_lookup: bool,
    ) -> None:
        """Run callback computation with a bounded, ordered executor window.

        At most ``compute_workers`` work items are retained between lookup and
        producer-thread consumption.  A separate terminal-lookup buffer holds
        at most ``min(publish_batch_size, _INDEX_BATCH_ROWS)`` small results so
        rolling callback admission does not degrade SQLite reads to one query
        per index.  Futures are consumed FIFO, so a faster later callback can
        never publish ahead of an earlier index.  The executor is shut down
        with pending futures cancelled on every exit; running user callbacks
        are allowed to return, since Python threads cannot be safely interrupted.
        """

        executor = ThreadPoolExecutor(
            max_workers=self.compute_workers,
            thread_name_prefix="anydataset-cost-compute",
        )
        pending: list[tuple[int, str, int]] = []
        pending_started_at: float | None = None
        work_queue: deque[_CostComputeWork] = deque()
        prefetched: deque[tuple[int, str, tuple[int | None, CostFailure | None]]] = (
            deque()
        )
        scope_sample_ids: list[str] = []
        scope_sample_id_set: set[str] = set()
        try:
            while (
                self._position + len(pending) + len(work_queue) < len(scope)
                or work_queue
            ):
                if self._cancel_event.is_set():
                    raise CostProducerCancelled("cost producer cancelled")

                # Fill only the fixed executor window.  The ThreadPoolExecutor
                # work queue is unbounded internally, so this producer-side
                # admission limit is what keeps callback arguments/results
                # bounded in memory.
                while len(work_queue) < self.compute_workers and self._position + len(
                    pending
                ) + len(work_queue) < len(scope):
                    if self._cancel_event.is_set():
                        raise CostProducerCancelled("cost producer cancelled")
                    if batched_lookup and not prefetched:
                        candidates: list[tuple[int, str]] = []
                        remaining = len(scope) - (
                            self._position + len(pending) + len(work_queue)
                        )
                        candidate_limit = min(
                            remaining,
                            self.publish_batch_size,
                            _INDEX_BATCH_ROWS,
                        )
                        while (
                            self._position
                            + len(pending)
                            + len(work_queue)
                            + len(candidates)
                            < len(scope)
                            and len(candidates) < candidate_limit
                        ):
                            candidate_index = scope.indexes[
                                self._position
                                + len(pending)
                                + len(work_queue)
                                + len(candidates)
                            ]
                            with self._condition:
                                self._current_index = candidate_index
                                self._current_stage = "sample_id"
                                self._notify_change_locked()
                            with self._stage("sample_id"):
                                candidate_sample_id = _nonempty_string(
                                    self.sample_id(candidate_index),
                                    "sample_id",
                                )
                            if self._cancel_event.is_set():
                                raise CostProducerCancelled("cost producer cancelled")
                            if candidate_sample_id in scope_sample_id_set:
                                raise CostScopeError(
                                    "local shard scope maps more than one index to the "
                                    f"same sample_id within one batch: sample_id={candidate_sample_id!r}, "
                                    f"index={candidate_index}."
                                )
                            candidates.append((candidate_index, candidate_sample_id))
                            scope_sample_ids.append(candidate_sample_id)
                            scope_sample_id_set.add(candidate_sample_id)
                        if len(scope_sample_ids) >= self.publish_batch_size:
                            self.manifest._record_producer_scope_sample_ids(
                                scope_sample_ids
                            )
                            scope_sample_ids.clear()
                            scope_sample_id_set.clear()
                        with self._condition:
                            self._current_index = candidates[0][0]
                            self._current_stage = "lookup"
                            self._notify_change_locked()
                        terminal_states = self._run_manifest_stage(
                            "lookup",
                            lambda: self.manifest._lookup_local_result_many(
                                tuple(sample_id for _index, sample_id in candidates),
                                blocking=False,
                            ),
                        )
                        prefetched.extend(
                            (index, sample_id, terminal_states[sample_id])
                            for index, sample_id in candidates
                        )

                    if prefetched:
                        index, sample_id, lookup_result = prefetched.popleft()
                    else:
                        index = scope.indexes[
                            self._position + len(pending) + len(work_queue)
                        ]
                        with self._condition:
                            self._current_index = index
                            self._current_stage = "sample_id"
                            self._notify_change_locked()
                        with self._stage("sample_id"):
                            sample_id = _nonempty_string(
                                self.sample_id(index),
                                "sample_id",
                            )
                        if self._cancel_event.is_set():
                            raise CostProducerCancelled("cost producer cancelled")
                        if sample_id in scope_sample_id_set:
                            raise CostScopeError(
                                "local shard scope maps more than one index to the "
                                f"same sample_id within one batch: sample_id={sample_id!r}, "
                                f"index={index}."
                            )
                        scope_sample_ids.append(sample_id)
                        scope_sample_id_set.add(sample_id)
                        if len(scope_sample_ids) >= self.publish_batch_size:
                            self.manifest._record_producer_scope_sample_ids(
                                scope_sample_ids
                            )
                            scope_sample_ids.clear()
                            scope_sample_id_set.clear()
                        with self._condition:
                            self._current_index = index
                            self._current_stage = "lookup"
                            self._notify_change_locked()
                        lookup_result = self._run_manifest_stage(
                            "lookup",
                            lambda: _call_manifest_method(
                                self.manifest._lookup_local_result,
                                sample_id,
                                blocking=False,
                            ),
                        )

                    cached, failure = lookup_result
                    if cached is None and failure is None:
                        future = executor.submit(self._compute_callbacks, index)
                    else:
                        future = None
                    work_queue.append(
                        _CostComputeWork(
                            index=index,
                            sample_id=sample_id,
                            lookup=lookup_result,
                            future=future,
                        )
                    )

                work = work_queue.popleft()
                with self._condition:
                    self._current_index = work.index
                    self._current_stage = (
                        "cost_callbacks" if work.future is not None else "lookup"
                    )
                    self._notify_change_locked()
                if work.future is None:
                    cached, failure = work.lookup
                    if cached is not None:
                        with self._condition:
                            self._cache_hit_count += 1
                        result: str | int = "published"
                    elif failure is not None:
                        self._remember_error(work.index, failure)
                        result = "failed"
                    else:
                        raise RuntimeError(
                            "parallel cost work item has no lookup result or future"
                        )
                else:
                    result = self._consume_compute_result(
                        work.index,
                        work.sample_id,
                        work.future.result(),
                    )
                if (
                    result != "published"
                    and result != "failed"
                    and (isinstance(result, bool) or not isinstance(result, int))
                ):
                    raise RuntimeError(
                        "cost producer index preparation returned an invalid result: "
                        f"index={work.index}, result={result!r}."
                    )
                if pending and result in {"published", "failed"}:
                    self._publish_prepared_batch(pending)
                    pending.clear()
                    pending_started_at = None
                with self._condition:
                    if result == "published":
                        self._published_count += 1
                        if self._first_published_at is None:
                            self._first_published_at = time.monotonic()
                    elif result == "failed":
                        self._failed_count += 1
                    elif isinstance(result, int) and not isinstance(result, bool):
                        if not pending:
                            pending_started_at = time.monotonic()
                        pending.append((work.index, work.sample_id, result))
                        self._pending_publication_count = len(pending)
                    else:
                        raise AssertionError("validated cost preparation result lost")
                    if result in {"published", "failed"}:
                        self._processed_count += 1
                        self._position += 1
                    self._current_index = None
                    self._current_stage = None
                    self._notify_change_locked()
                if pending and (
                    len(pending) >= self.publish_batch_size
                    or (
                        self.publish_interval > 0.0
                        and pending_started_at is not None
                        and time.monotonic() - pending_started_at
                        >= self.publish_interval
                    )
                    or self._position + len(pending) >= len(scope)
                ):
                    self._publish_prepared_batch(pending)
                    pending.clear()
                    pending_started_at = None

            if scope_sample_ids:
                self.manifest._record_producer_scope_sample_ids(scope_sample_ids)
                scope_sample_ids.clear()
                scope_sample_id_set.clear()
            self._validate_completion()
            with self._condition:
                terminal_phase = (
                    CostProducerPhase.CANCELLED
                    if self._cancel_event.is_set()
                    else CostProducerPhase.COMPLETED
                )
                terminal_phase = self._finish_terminal_locked(terminal_phase)
            if terminal_phase is CostProducerPhase.COMPLETED:
                self._emit_completion_diagnostic()
        except CostProducerCancelled:
            # Keep the status contract identical to the synchronous lane:
            # callback work may have completed out of order, but no computed
            # value is considered durable after cancellation wins.
            with self._condition:
                self._pending_publication_count = 0
            raise
        except BaseException:
            with self._condition:
                self._pending_publication_count = 0
            raise
        finally:
            # Cancel work that was admitted but not started.  A running user
            # callback is allowed to finish; its result is discarded if the
            # producer has been cancelled or failed.
            executor.shutdown(wait=True, cancel_futures=True)

    def _validate_completion(self) -> None:
        """Enforce the whole-local-shard coverage invariant before COMPLETED."""

        with self._condition:
            scope = self._scope
            processed = self._processed_count
            published = self._published_count
            failed = self._failed_count
            failures = tuple(self._errors.values())
        if scope is None:
            raise CostProducerError("producer scope was lost before completion")
        total = len(scope)
        if processed != total or published + failed != total:
            raise CostProducerError(
                "cost producer coverage counters are inconsistent: "
                f"processed={processed}, published={published}, failed={failed}, "
                f"total={total}, scope_digest={scope.digest}."
            )
        # A failed index is durable coverage of an error, not successful cost
        # coverage.  Treating ``published + failed == total`` as COMPLETED
        # makes a reader/launcher silently accept a sparse cost universe.  A
        # caller that intentionally accepts this policy must opt in with
        # ``allow_degraded=True``; the terminal marker then remains
        # COMPLETED, with ``status.degraded`` and the durable typed failures
        # making the trade-off explicit.
        if failed and not self.allow_degraded and not self._cancel_event.is_set():
            preview = tuple(
                f"index={failure.index!r}, stage={failure.stage!r}, "
                f"type={failure.error_type}, message={failure.message[:200]}"
                for failure in failures[:8]
            )
            suffix = "..." if len(failures) > len(preview) else ""
            raise CostProducerError(
                "cost producer completed with durable per-index failures; "
                "strict coverage refuses COMPLETED: "
                f"failed={failed}, total={total}, failures={preview!r}{suffix}, "
                f"scope_digest={scope.digest}. Set allow_degraded=True only "
                "when sparse cost coverage is an explicit policy."
            )
        try:
            missing = self.manifest._missing_local_coverage(
                self.manifest._iter_producer_scope_sample_ids(),
                max_entries=total,
            )
            if missing:
                preview = missing.preview
                suffix = "..." if missing.count > len(preview) else ""
                _write_cost_diagnostic(
                    write_warning,
                    "cost producer completion found missing durable coverage",
                    event="cost_producer_coverage_gap",
                    fields={
                        "rank": self.manifest.rank,
                        "rank_id": self.manifest.rank,
                        "scope_digest": scope.digest,
                        "missing_count": missing.count,
                        "missing_preview": preview,
                        "missing_preview_limit": 8,
                        "missing_preview_truncated": missing.count > len(preview),
                        "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                    },
                )
                raise CostProducerError(
                    "cost producer reached the end of its cursor without durable "
                    "coverage for local sample IDs "
                    f"{preview!r}{suffix}; total_missing={missing.count}, "
                    f"scope_digest={scope.digest}."
                )
        finally:
            self.manifest._clear_producer_scope_tracking()

    def _parallel_compute_enabled(self) -> bool:
        """Return whether this producer can use the callback-only fast path.

        A few integrations historically monkeypatch the private
        ``_produce_index`` hook.  Keep those integrations on the established
        serial path rather than silently bypassing their custom preparation
        logic when they happen to pass ``compute_workers > 1``.
        """

        producer_method = self._produce_index
        return (
            self.compute_workers > 1
            and getattr(producer_method, "__self__", None) is self
            and getattr(producer_method, "__func__", None)
            is CostProducer._produce_index
        )

    def _supports_batched_local_lookup(self) -> bool:
        """Return whether the manifest has the built-in batch lookup contract."""

        producer_method = self._produce_index
        manifest_type = type(self.manifest)
        manifest_methods = (
            (
                getattr(self.manifest, "_lookup_local_result"),
                getattr(manifest_type, "_lookup_local_result"),
            ),
            (
                getattr(self.manifest, "_lookup_local"),
                getattr(manifest_type, "_lookup_local"),
            ),
            (
                getattr(self.manifest, "_lookup_failure_local"),
                getattr(manifest_type, "_lookup_failure_local"),
            ),
        )
        return (
            getattr(producer_method, "__self__", None) is self
            and getattr(producer_method, "__func__", None)
            is CostProducer._produce_index
            and all(
                getattr(method, "__self__", None) is self.manifest
                and getattr(method, "__func__", None) is implementation
                for method, implementation in manifest_methods
            )
        )

    def _resolve_window_sample_ids(
        self,
        indexes: Sequence[int],
    ) -> tuple[str | None, ...]:
        """Resolve one window's sample ids, batching when available.

        ``None`` entries mean no batch result is usable for the window (no
        callback, a terminal batch error, or a malformed result) and the
        caller falls back to the historical per-index ``sample_id``
        resolution with identical validation and failure semantics.  The
        batch must return one string per requested index, in request order.
        """

        resolved: list[str | None] = [None] * len(indexes)
        batch_ids = self.sample_ids
        if batch_ids is None or not indexes:
            return tuple(resolved)
        requested = tuple(indexes)
        with self._condition:
            self._current_index = requested[0]
            self._notify_change_locked()
        try:
            fetched = self._run_stage(
                "sample_id",
                lambda: batch_ids(requested),
                diagnostic_index=requested[0],
            )
        except CostProducerCancelled:
            raise
        except BaseException as error:
            self._warn_sample_ids_degraded(
                reason="batch_error",
                error_type=type(error).__name__,
                indexes=requested,
            )
            return tuple(resolved)
        if (
            isinstance(fetched, Sequence)
            and len(fetched) == len(requested)
            and all(isinstance(value, str) for value in fetched)
        ):
            return tuple(fetched)
        self._warn_sample_ids_degraded(
            reason="malformed_result",
            error_type=type(fetched).__name__,
            indexes=requested,
        )
        return tuple(resolved)

    def _warn_sample_ids_degraded(
        self,
        *,
        reason: str,
        error_type: str,
        indexes: tuple[int, ...],
    ) -> None:
        _write_cost_diagnostic(
            write_warning,
            "sample_ids batch resolution degraded to per-index sample_id",
            event="cost_producer_sample_ids_degraded",
            fields={
                "reason": reason,
                "error_type": error_type,
                "batch_size": len(indexes),
                "index": indexes[0],
                "rank": self.manifest.rank,
                "rank_id": self.manifest.rank,
            },
        )

    def _prefetch_window_rows(
        self,
        candidates: Sequence[tuple[int, str]],
        lookup_results: Mapping[str, tuple[int | None, CostFailure | None]],
    ) -> list[Any]:
        """Batch-fetch rows for one window's lookup misses.

        Returns one entry per candidate.  ``_NO_PREFETCHED_ROW`` means the
        index needs no row (already durable) or that a terminal batch failure
        degraded the window back to the historical per-index ``cost_row``
        fetch, whose per-index failures then go through the normal durable
        ledger unchanged.  The batch must return the rows in request order.
        """

        rows: list[Any] = [_NO_PREFETCHED_ROW] * len(candidates)
        batch_rows = self.cost_rows
        if batch_rows is None:
            return rows
        missing_positions = [
            position
            for position, (_index, sample_id) in enumerate(candidates)
            if lookup_results[sample_id] == (None, None)
        ]
        if not missing_positions:
            return rows
        indexes = tuple(candidates[position][0] for position in missing_positions)
        with self._condition:
            self._current_index = indexes[0]
            self._notify_change_locked()
        try:
            fetched = self._run_stage(
                "cost_row",
                lambda: batch_rows(indexes),
                diagnostic_index=indexes[0],
            )
        except CostProducerCancelled:
            raise
        except BaseException as error:
            # A batch read failure is not attributed to any single index:
            # degrade to per-index fetches so durable failure semantics stay
            # identical to the non-batch producer.
            self._warn_cost_rows_degraded(
                reason="batch_error",
                error_type=type(error).__name__,
                indexes=indexes,
            )
            return rows
        if isinstance(fetched, Sequence) and len(fetched) == len(missing_positions):
            for position, row in zip(missing_positions, fetched):
                rows[position] = row
        else:
            self._warn_cost_rows_degraded(
                reason="malformed_result",
                error_type=type(fetched).__name__,
                indexes=indexes,
            )
        return rows

    def _warn_cost_rows_degraded(
        self,
        *,
        reason: str,
        error_type: str,
        indexes: tuple[int, ...],
    ) -> None:
        _write_cost_diagnostic(
            write_warning,
            "cost_rows batch fetch degraded to per-index cost_row",
            event="cost_producer_cost_rows_degraded",
            fields={
                "reason": reason,
                "error_type": error_type,
                "batch_size": len(indexes),
                "index": indexes[0],
                "rank": self.manifest.rank,
                "rank_id": self.manifest.rank,
            },
        )

    def _produce_index(
        self,
        index: int,
        sample_id: str,
        *,
        lookup_result: tuple[int | None, CostFailure | None] | None = None,
        prefetched_row: Any = _NO_PREFETCHED_ROW,
    ) -> str | int:
        """Resolve one cursor entry or return a cost for batched publication."""

        if lookup_result is None:
            cached, failure = self._run_manifest_stage(
                "lookup",
                lambda: _call_manifest_method(
                    self.manifest._lookup_local_result,
                    sample_id,
                    blocking=False,
                ),
            )
        else:
            cached, failure = lookup_result
        if cached is not None:
            with self._condition:
                self._cache_hit_count += 1
            return "published"
        if failure is not None:
            self._remember_error(index, failure)
            return "failed"

        row: Any
        if prefetched_row is not _NO_PREFETCHED_ROW:
            # The batch window already fetched this row; the "cost_row" stage
            # timing was recorded for the window fetch itself.
            row = prefetched_row
        else:
            try:
                row = self._run_stage(
                    "cost_row",
                    lambda: self.cost_row(index),  # type: ignore[misc]
                )
                if self._cancel_event.is_set():
                    raise CostProducerCancelled("cost producer cancelled")
            except CostProducerCancelled:
                raise
            except BaseException as error:
                # Cancellation discards the result of an in-flight callback.  A
                # callback may raise only after ``cancel()`` has set the event, so
                # checking solely on entry to ``_run_stage`` is insufficient.  Do
                # not turn that cancelled attempt into a sticky failure that would
                # poison a later producer restart for the same cost identity.
                if self._cancel_event.is_set():
                    raise CostProducerCancelled("cost producer cancelled") from error
                failure = self._record_failure_with_cancellation_boundary(
                    index,
                    sample_id,
                    "cost_row",
                    error,
                )
                if failure is None:
                    return "published"
                self._remember_error(index, failure)
                return "failed"
        try:
            cost = _positive_int(
                self._run_stage("cost_fn", lambda: self.cost_fn(row)),
                "cost",
            )
            if self._cancel_event.is_set():
                raise CostProducerCancelled("cost producer cancelled")
        except CostProducerCancelled:
            raise
        except BaseException as error:
            # This also covers validation after the callback (for example a
            # non-positive cost) when cancellation raced the callback return.
            # As with a successful callback result, cancellation wins before a
            # new durable row/failure transition has started.
            if self._cancel_event.is_set():
                raise CostProducerCancelled("cost producer cancelled") from error
            failure = self._record_failure_with_cancellation_boundary(
                index,
                sample_id,
                "cost_fn",
                error,
            )
            if failure is None:
                return "published"
            self._remember_error(index, failure)
            return "failed"
        return cost

    def _publish_prepared_batch(
        self,
        pending: Sequence[tuple[int, str, int]],
    ) -> None:
        """Durably publish computed costs without recomputing on contention."""

        if not pending:
            return
        indexes = tuple(index for index, _sample_id, _cost in pending)
        costs = tuple((sample_id, cost) for _index, sample_id, cost in pending)
        with self._condition:
            self._current_index = indexes[0]
            self._pending_publication_count = len(pending)
            self._notify_change_locked()
        try:
            published = self._run_manifest_stage(
                "publish",
                lambda: self._publish_batch_with_cancellation_boundary(costs),
            )
        except CostProducerCancelled:
            raise
        except BaseException as error:
            # Publication is the durable success boundary. Keep the complete
            # computed batch across retries and fail explicitly if its deadline
            # expires rather than recomputing or silently degrading.
            raise CostProducerError(
                "manifest batch publication failed for "
                f"indexes={indexes!r}: {_bounded_error_message(error, limit=1000)}"
            ) from error
        missing = tuple(
            sample_id for sample_id, _cost in costs if sample_id not in published
        )
        if missing:
            raise CostProducerError(
                "manifest batch publication returned incomplete results for "
                f"sample_ids={missing!r}."
            )
        with self._condition:
            self._published_count += len(pending)
            self._publication_count += 1
            self._publication_row_count += len(pending)
            self._computed_count += len(pending)
            self._processed_count += len(pending)
            self._position += len(pending)
            self._pending_publication_count = 0
            self._current_index = None
            if self._first_published_at is None:
                self._first_published_at = time.monotonic()
            self._notify_change_locked()

    def _publish_batch_with_cancellation_boundary(
        self,
        costs: Sequence[tuple[str, int]],
    ) -> dict[str, int]:
        """Run one durable batch publication after a linearized cancel check."""

        with self._publication_gate:
            if self._cancel_event.is_set():
                raise CostProducerCancelled("cost producer cancelled")
            return _call_manifest_method(
                self.manifest._publish_local_many,
                costs,
                # Publication is the durable success boundary. It must
                # reconcile any JSONL suffix left by a prior failed SQLite
                # commit before trying the append again.
                blocking=True,
            )

    def _record_failure_with_cancellation_boundary(
        self,
        index: int,
        sample_id: str,
        stage: str,
        error: BaseException,
    ) -> CostFailure | None:
        """Persist a per-index failure only after a linearized cancel check."""

        with self._publication_gate:
            if self._cancel_event.is_set():
                raise CostProducerCancelled("cost producer cancelled")
            return self._record_index_failure(index, sample_id, stage, error)

    def _run_manifest_stage(
        self,
        stage: str,
        operation: Callable[[], Any],
    ) -> Any:
        """Retry one rank-local manifest operation without recomputing cost."""

        started = time.monotonic()
        deadline = started + self.wait_timeout
        attempts = 0
        budget_warning_emitted = False
        with self._stage(stage):
            while True:
                if self._cancel_event.is_set():
                    raise CostProducerCancelled("cost producer cancelled")
                try:
                    return _manifest_call(operation)
                except _CostManifestBusy:
                    if self._cancel_event.is_set():
                        raise CostProducerCancelled("cost producer cancelled")
                    remaining = deadline - time.monotonic()
                    # A nonblocking lookup is advisory, but it still runs on
                    # the producer's only cursor.  In DDP another rank can
                    # hold the shared SQLite sidecar for several short
                    # transactions; treating the retry hint as a hard cap
                    # would terminate this producer with a false per-index
                    # failure (and make strict coverage fail).  Keep every
                    # manifest stage retrying until its explicit deadline.
                    # The configured retry count remains a warning threshold,
                    # not a correctness limit.  Publication has the same
                    # rule because its computed value must not be discarded.
                    if remaining <= 0.0:
                        raise
                    attempts += 1
                    if not budget_warning_emitted and attempts > self.publish_retries:
                        budget_warning_emitted = True
                        _write_cost_diagnostic(
                            write_warning,
                            "cost producer manifest operation is contended; continuing until wait timeout",
                            event="cost_producer_manifest_contention",
                            fields={
                                "rank": self.manifest.rank,
                                "rank_id": self.manifest.rank,
                                "stage": stage,
                                "attempts": attempts,
                                "configured_publish_retries": self.publish_retries,
                                "wait_timeout_seconds": self.wait_timeout,
                                "remaining_seconds": remaining,
                                "elapsed_seconds": max(0.0, time.monotonic() - started),
                                "scope_digest": (
                                    None if self._scope is None else self._scope.digest
                                ),
                                "manifest_path": self.manifest.path,
                                "current_index": self._current_index,
                                "next_position": self._position,
                                "published_frontier": self._published_count,
                                "processed_count": self._processed_count,
                                "pending_publication_count": (
                                    self._pending_publication_count
                                ),
                                "scope_index_count": (
                                    0 if self._scope is None else len(self._scope)
                                ),
                            },
                        )
                    # A fixed retry interval lets all ranks convoy on the
                    # shared SQLite sidecar.  Back off geometrically and add
                    # bounded per-producer jitter; the explicit stage
                    # deadline remains the correctness boundary and no
                    # computed cost is discarded during these retries.
                    if self.retry_delay <= 0.0:
                        delay = 0.0
                    else:
                        exponent = min(attempts - 1, 6)
                        base = self.retry_delay * (2**exponent)
                        jitter = self._manifest_retry_rng.uniform(0.5, 1.5)
                        delay = min(base * jitter, remaining)
                    if delay > 0.0:
                        self._wait_for_change(delay)

    def _ensure_identity_with_retry(self, identity: CostIdentity) -> CostIdentity:
        """Retry rank identity initialization while the shared index is busy."""

        started = time.monotonic()
        deadline = started + self.wait_timeout
        attempts = 0
        warned = False
        while True:
            if self._cancel_event.is_set():
                raise CostProducerCancelled("cost producer cancelled")
            try:
                return cast(
                    CostIdentity,
                    _manifest_call(lambda: self.manifest._ensure_identity(identity)),
                )
            except _CostManifestBusy:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise
                attempts += 1
                if not warned and attempts > self.publish_retries:
                    warned = True
                    _write_cost_diagnostic(
                        write_warning,
                        "cost producer identity initialization is contended; continuing until wait timeout",
                        event="cost_producer_identity_contention",
                        fields={
                            "rank": self.manifest.rank,
                            "rank_id": self.manifest.rank,
                            "attempts": attempts,
                            "configured_publish_retries": self.publish_retries,
                            "wait_timeout_seconds": self.wait_timeout,
                            "remaining_seconds": remaining,
                            "elapsed_seconds": max(0.0, time.monotonic() - started),
                            "manifest_path": self.manifest.path,
                        },
                    )
                if self.retry_delay <= 0.0:
                    delay = 0.0
                else:
                    exponent = min(attempts - 1, 6)
                    base = self.retry_delay * (2**exponent)
                    jitter = self._manifest_retry_rng.uniform(0.5, 1.5)
                    delay = min(base * jitter, remaining)
                if delay > 0.0:
                    self._cancel_event.wait(delay)

    def _record_index_failure(
        self,
        index: int,
        sample_id: str,
        stage: str,
        error: BaseException,
    ) -> CostFailure | None:
        failure = self.manifest._record_failure_if_unpublished(
            sample_id,
            stage=stage,
            error=error,
            attempts=self.retries + 1,
            index=index,
            metadata={
                "rank": str(self.manifest.rank),
                "scope_digest": "" if self._scope is None else self._scope.digest,
            },
        )
        if failure is None:
            return None
        _write_cost_diagnostic(
            write_warning,
            "cost producer marked an index failed",
            event="cost_producer_index_failed",
            fields={
                "index": index,
                "sample_id": sample_id,
                "stage": stage,
                "error_type": failure.error_type,
                "error": failure.message[:500],
                "rank": self.manifest.rank,
                "rank_id": self.manifest.rank,
                "scope_digest": None if self._scope is None else self._scope.digest,
            },
        )
        return failure

    def _run_stage(
        self,
        stage: str,
        operation: Callable[[], Any],
        *,
        diagnostic_index: int | None = None,
        publish_current_stage: bool = True,
    ) -> Any:
        last_error: BaseException | None = None
        for attempt in range(self.retries + 1):
            if self._cancel_event.is_set():
                raise CostProducerCancelled("cost producer cancelled")
            try:
                with self._stage(
                    stage,
                    diagnostic_index=diagnostic_index,
                    publish_current_stage=publish_current_stage,
                ):
                    return operation()
            except BaseException as error:
                last_error = error
                # The cancellation notification may arrive while arbitrary
                # user code is running.  Observe it before retry backoff so a
                # missed condition notification cannot strand cancellation for
                # a large configured retry_delay, and so the callback error is
                # not later persisted as a sticky production failure.
                if self._cancel_event.is_set():
                    raise CostProducerCancelled("cost producer cancelled") from error
                if attempt >= self.retries:
                    break
                if self.retry_delay > 0.0:
                    self._wait_for_change(self.retry_delay)
        if last_error is None:
            raise RuntimeError(f"{stage} failed without an exception")
        raise last_error

    @contextmanager
    def _stage(
        self,
        stage: str,
        *,
        diagnostic_index: int | None = None,
        publish_current_stage: bool = True,
    ) -> Iterator[None]:
        started = time.monotonic()
        if publish_current_stage:
            with self._condition:
                self._current_stage = stage
                self._notify_change_locked()
        try:
            yield
        finally:
            elapsed = time.monotonic() - started
            slow_fields: dict[str, object] | None = None
            with self._condition:
                previous = self._stage_metrics.get(stage, CostStageStats())
                self._stage_metrics[stage] = CostStageStats(
                    count=previous.count + 1,
                    total_seconds=previous.total_seconds + elapsed,
                    last_seconds=elapsed,
                )
                if self.warn_after > 0.0 and elapsed >= self.warn_after:
                    slow_fields = {
                        "current_stage": self._current_stage,
                        "producer_phase": self._phase.value,
                        "queue_depth": self._pending_publication_count,
                        "stage_metrics": {
                            name: {
                                "count": stats.count,
                                "total_seconds": stats.total_seconds,
                                "average_seconds": stats.average_seconds,
                                "last_seconds": stats.last_seconds,
                            }
                            for name, stats in self._stage_metrics.items()
                        },
                    }
                self._notify_change_locked()
            if slow_fields is not None:
                _write_cost_diagnostic(
                    write_warning,
                    "cost producer stage is slow",
                    event="cost_producer_slow",
                    fields={
                        "reason": "stage_latency",
                        "stage": stage,
                        "dominant_stage": stage,
                        "elapsed_seconds": elapsed,
                        **slow_fields,
                        "diagnostic_schema_version": 1,
                        "rank": self.manifest.rank,
                        "rank_id": self.manifest.rank,
                        "index": (
                            self._current_index
                            if diagnostic_index is None
                            else diagnostic_index
                        ),
                        "scope_digest": None
                        if self._scope is None
                        else self._scope.digest,
                    },
                )
            # A stage completion may be the only progress heartbeat between
            # consumer notifications.  Check the frontier timer after
            # updating metrics, while retaining the same throttled warning
            # stream as reader waits.
            self._maybe_report_lag()

    def _set_cancelled(self) -> None:
        with self._condition:
            self._finish_terminal_locked(CostProducerPhase.CANCELLED)

    def _fail_terminal(self, error: BaseException) -> None:
        with self._condition:
            failure_stage = self._current_stage
            failure_index = self._current_index
            retained_failure_detail_count = len(self._errors)
            failure_detail_count = self._failure_detail_seen_count
            failure_detail_evicted_count = self._failure_detail_evicted_count
        with self._condition:
            self._finish_terminal_locked(CostProducerPhase.FAILED, error=error)
        _write_cost_diagnostic(
            write_warning,
            "cost producer failed",
            event="cost_producer_error",
            fields={
                "rank": self.manifest.rank,
                "rank_id": self.manifest.rank,
                "error_type": _bounded_error_type_name(error),
                "error": _bounded_error_message(error, limit=500),
                "stage": failure_stage,
                "index": failure_index,
                "scope_digest": None if self._scope is None else self._scope.digest,
                "retained_failure_detail_count": retained_failure_detail_count,
                "failure_detail_retention_bounded": True,
                "failure_detail_limit": self.failure_detail_limit,
                "failure_detail_upper_bound": self.failure_detail_limit,
                "failure_detail_count": failure_detail_count,
                "failure_detail_evicted_count": failure_detail_evicted_count,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            },
        )

    def _release_producer_lease_locked(self) -> None:
        """Release the live-producer lease; caller holds ``self._condition``."""

        lease = self._producer_lease
        self._producer_lease = None
        if lease is not None:
            lease.close()

    def _emit_completion_diagnostic(self) -> None:
        with self._condition:
            scope = self._scope
            published_count = self._published_count
            failed_count = self._failed_count
            retained_failure_detail_count = len(self._errors)
            failure_detail_count = self._failure_detail_seen_count
            failure_detail_evicted_count = self._failure_detail_evicted_count
            started_at = self._started_at
            completed_at = self._completed_at
            publication_count = self._publication_count
            publication_row_count = self._publication_row_count
            cache_hit_count = self._cache_hit_count
            computed_count = self._computed_count
        _write_cost_diagnostic(
            write_info,
            "cost producer completed local shard",
            event="cost_producer_complete",
            fields={
                "rank": self.manifest.rank,
                "rank_id": self.manifest.rank,
                "published_count": published_count,
                "failed_count": failed_count,
                "total_count": 0 if scope is None else len(scope),
                "compute_workers": self.compute_workers,
                "publish_batch_size": self.publish_batch_size,
                "publish_interval_seconds": self.publish_interval,
                "publication_count": publication_count,
                "publication_row_count": publication_row_count,
                "cache_hit_count": cache_hit_count,
                "computed_count": computed_count,
                "cache_hit_ratio": (
                    cache_hit_count / published_count if published_count else 0.0
                ),
                "average_rows_per_publication": (
                    0.0
                    if publication_count == 0
                    else publication_row_count / publication_count
                ),
                "compute_mode": (
                    "thread_pool" if self._parallel_compute_enabled() else "serial"
                ),
                "retained_failure_detail_count": retained_failure_detail_count,
                "failure_detail_retention_bounded": True,
                "failure_detail_limit": self.failure_detail_limit,
                "failure_detail_upper_bound": self.failure_detail_limit,
                "failure_detail_count": failure_detail_count,
                "failure_detail_evicted_count": failure_detail_evicted_count,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                "scope_digest": None if scope is None else scope.digest,
                "elapsed_seconds": (
                    None
                    if started_at is None or completed_at is None
                    else completed_at - started_at
                ),
            },
        )

    def _wait_for_change(self, timeout: float) -> None:
        if timeout <= 0.0:
            return
        with self._condition:
            self._condition.wait(timeout=timeout)

    def _notify_change_locked(self) -> None:
        """Wake producer and reader waiters after a state transition.

        Callers must hold ``self._condition``. The generation counter lets a
        reader distinguish a notification that happened before it acquired
        the condition lock from an idle interval, avoiding a check-then-wait
        lost wakeup while retaining polling as a cross-process backstop.
        """

        self._change_generation += 1
        self._condition.notify_all()

    def _scope_position_locked(
        self,
        scope: LocalShardScope,
        index: int,
    ) -> int | None:
        """Resolve a raw index to its declaration position with O(1) memory."""

        if scope._strictly_increasing:
            position = bisect_left(scope.indexes, index)
            if position < len(scope) and scope.indexes[position] == index:
                return position
            return None
        # An arbitrary-order scope already owns a compact membership set for
        # validation.  Do not retain another index->position dictionary: scan
        # the immutable declaration when translating the occasional exact
        # report.  The bitset remains fixed at one bit per scope entry.
        for position, candidate in enumerate(scope.indexes):
            if candidate == index:
                return position
        return None

    def _scope_prefix_count_locked(
        self,
        scope: LocalShardScope,
        watermark: int,
    ) -> int:
        """Count declared raw indexes below a watermark without sorting."""

        if scope._strictly_increasing:
            return bisect_left(scope.indexes, watermark)
        return sum(index < watermark for index in scope.indexes)

    def _report_consumed(self, watermark: int) -> None:
        """Update the legacy rank-local consumer high-water mark."""

        with self._condition:
            if watermark > self._consumer_watermark:
                self._consumer_watermark = watermark
            if watermark > self._legacy_consumer_watermark:
                self._legacy_consumer_watermark = watermark
                # Exact indexes below the legacy watermark are already
                # covered by that prefix. Keep a set union, not two counters.
                if self._consumed_bits is not None and (
                    self._scope is not None or self._initial_scope is not None
                ):
                    selected_scope = (
                        self._scope if self._scope is not None else self._initial_scope
                    )
                    if selected_scope is not None:
                        if selected_scope._strictly_increasing:
                            self._clear_exact_bits_before_locked(
                                self._scope_prefix_count_locked(
                                    selected_scope,
                                    watermark,
                                )
                            )
                        else:
                            self._clear_exact_bits_below_raw_locked(
                                selected_scope,
                                watermark,
                            )
                elif self._consumed_indexes:
                    self._consumed_indexes = {
                        index for index in self._consumed_indexes if index >= watermark
                    }
            self._consumer_coverage = self._consumer_coverage_locked()
            now = time.monotonic()
            if self._consumer_watermark >= 0 and (
                self._first_consumed_at is None
                or self._consumer_coverage > self._last_consumed_coverage
            ):
                if self._first_consumed_at is None:
                    self._first_consumed_at = now
                self._last_consumed_at = now
                self._last_consumed_coverage = self._consumer_coverage
            self._notify_change_locked()
        self._maybe_report_lag()

    def _report_consumed_indexes(self, indexes: Iterable[int]) -> None:
        """Update consumer coverage from exact, potentially shuffled indexes."""

        iterator: Iterator[object] | None = iter(indexes)
        reported = 0
        no_progress_chunks = 0
        try:
            while True:
                chunk: list[int] = []
                exhausted = False
                active_iterator = iterator
                if active_iterator is None:
                    break
                try:
                    for _ in range(_CONSUMER_REPORT_BATCH_SIZE):
                        try:
                            raw_index = next(active_iterator)
                        except StopIteration:
                            exhausted = True
                            break
                        chunk.append(_non_negative_int(raw_index, "index"))
                finally:
                    # Do not keep the last caller-owned value alive across a
                    # limit/validation failure; the bounded chunk is enough
                    # for diagnostics and coverage updates.
                    raw_index = None
                if not chunk:
                    break
                with self._condition:
                    if self._closed:
                        raise RuntimeError("CostProducer is closed.")
                    scope = self._scope
                    if scope is None and self._phase is CostProducerPhase.IDLE:
                        scope = self._initial_scope
                    before_coverage = self._consumer_coverage
                    if scope is not None:
                        outside = tuple(
                            index
                            for index in dict.fromkeys(chunk)
                            if index not in scope
                        )
                        if outside:
                            raise CostScopeError(
                                "consumed indexes are outside the producer scope: "
                                f"indexes={outside[:8]!r}, "
                                f"scope_digest={scope.digest}."
                            )
                    if self._consumed_bits is not None and scope is not None:
                        self._mark_consumed_chunk_locked(scope, chunk)
                    else:
                        retained = {
                            index
                            for index in chunk
                            if index >= self._legacy_consumer_watermark
                        }
                        new_count = len(retained.difference(self._consumed_indexes))
                        if (
                            len(self._consumed_indexes) + new_count
                            > _MAX_PRESTART_CONSUMED_INDEXES
                        ):
                            _write_cost_diagnostic(
                                write_warning,
                                "unscoped consumed-index reports exceeded the bounded hand-off limit",
                                event="cost_producer_consumer_tracking_error",
                                fields={
                                    "rank": self.manifest.rank,
                                    "rank_id": self.manifest.rank,
                                    "reported_index_count": reported + len(chunk),
                                    "retained_index_count": len(self._consumed_indexes),
                                    "retention_bounded": True,
                                    "retention_limit": _MAX_PRESTART_CONSUMED_INDEXES,
                                    "consumer_tracking_backend": "bounded_prestart_set",
                                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                                },
                            )
                            raise CostScopeError(
                                "exact consumed-index reports require a declared scope "
                                f"or at most {_MAX_PRESTART_CONSUMED_INDEXES} pending indexes; "
                                "declare the producer scope before reporting an unbounded stream."
                            )
                        self._consumed_indexes.update(retained)
                    self._consumer_coverage = self._consumer_coverage_locked()
                    after_coverage = self._consumer_coverage
                    now = time.monotonic()
                    if self._first_consumed_at is None:
                        self._first_consumed_at = now
                    if self._consumer_coverage > self._last_consumed_coverage:
                        self._last_consumed_at = now
                        self._last_consumed_coverage = self._consumer_coverage
                    self._notify_change_locked()
                reported += len(chunk)
                if after_coverage > before_coverage:
                    no_progress_chunks = 0
                else:
                    no_progress_chunks += 1
                self._maybe_report_lag()

                # A declared scope has a fixed-size bitmap. Once every
                # declared index is covered, consuming the rest of a caller's
                # iterable can only retain/execute duplicate values. Stop now
                # and let the finally block close a suspended generator.
                if scope is not None and after_coverage >= len(scope):
                    _write_cost_diagnostic(
                        write_info,
                        "cost producer consumed-index reporting reached complete scope coverage",
                        event="cost_producer_consumer_tracking_scope_complete",
                        fields={
                            "rank": self.manifest.rank,
                            "rank_id": self.manifest.rank,
                            "reported_index_count": reported,
                            "scope_entry_count": len(scope),
                            "remaining_stream_ignored": True,
                            "retention_bounded": True,
                            "memory_retention_bounded": True,
                            "disk_retention_bounded": True,
                            "consumer_tracking_backend": (
                                "bytearray_bitset"
                                if self._consumed_bits is not None
                                else "bounded_prestart_set"
                            ),
                            "scope_digest": scope.digest,
                            "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                        },
                    )
                    break
                if no_progress_chunks >= _MAX_CONSUMER_REPORT_NO_PROGRESS_CHUNKS:
                    _write_cost_diagnostic(
                        write_warning,
                        "cost producer consumed-index reporting made no coverage progress",
                        event="cost_producer_consumer_tracking_no_progress",
                        fields={
                            "rank": self.manifest.rank,
                            "rank_id": self.manifest.rank,
                            "reported_index_count": reported,
                            "no_progress_chunks": no_progress_chunks,
                            "no_progress_chunk_limit": (
                                _MAX_CONSUMER_REPORT_NO_PROGRESS_CHUNKS
                            ),
                            "report_batch_size": _CONSUMER_REPORT_BATCH_SIZE,
                            "consumer_coverage": after_coverage,
                            "scope_entry_count": (
                                None if scope is None else len(scope)
                            ),
                            "retention_bounded": True,
                            "memory_retention_bounded": True,
                            "disk_retention_bounded": True,
                            "consumer_tracking_backend": (
                                "bytearray_bitset"
                                if self._consumed_bits is not None
                                else "bounded_prestart_set"
                            ),
                            "scope_digest": (None if scope is None else scope.digest),
                            "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                        },
                    )
                    raise CostScopeError(
                        "cost producer consumed-index reporting made no coverage "
                        f"progress for {_MAX_CONSUMER_REPORT_NO_PROGRESS_CHUNKS} "
                        "chunks; stop reporting duplicate indexes."
                    )
                if exhausted or len(chunk) < _CONSUMER_REPORT_BATCH_SIZE:
                    break
        finally:
            active_iterator = iterator
            iterator = None
            _close_consumed_index_iterator(active_iterator)
            active_iterator = None
            indexes = ()
        if reported:
            _write_cost_diagnostic(
                write_info,
                "cost producer consumed-index report applied in bounded chunks",
                event="cost_producer_consumer_tracking_report",
                fields={
                    "rank": self.manifest.rank,
                    "rank_id": self.manifest.rank,
                    "reported_index_count": reported,
                    "report_batch_size": _CONSUMER_REPORT_BATCH_SIZE,
                    "consumer_tracking_retention_bounded": self._consumed_bits
                    is not None,
                    "consumer_tracking_backend": (
                        "bytearray_bitset"
                        if self._consumed_bits is not None
                        else "bounded_prestart_set"
                    ),
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                },
            )

    def _mark_consumed_chunk_locked(
        self,
        scope: LocalShardScope,
        indexes: Sequence[int],
    ) -> None:
        """Mark one bounded report batch in the fixed-size coverage bitset."""

        if scope._strictly_increasing:
            for index in indexes:
                position = self._scope_position_locked(scope, index)
                if position is not None and position >= self._exact_bit_floor_position:
                    self._mark_consumed_position_locked(position)
            return
        wanted = {
            index for index in indexes if index >= self._legacy_consumer_watermark
        }
        if not wanted:
            return
        # Resolve all positions in one declaration pass. ``wanted`` is bounded
        # by the report chunk size, and no index->position table is retained.
        for position, candidate in enumerate(scope.indexes):
            if candidate in wanted:
                self._mark_consumed_position_locked(position)
                wanted.remove(candidate)
                if not wanted:
                    break

    def _consumer_coverage_locked(self) -> int:
        """Return distinct legacy-prefix plus exact-index coverage."""

        legacy_watermark = self._legacy_consumer_watermark
        scope = self._scope
        if scope is None and self._phase is CostProducerPhase.IDLE:
            scope = self._initial_scope
        if scope is None:
            # Without a declared scope the raw watermark is provisional. The
            # bounded pre-start hand-off set is the only exact state available.
            legacy_coverage = max(0, legacy_watermark)
        elif legacy_watermark < 0:
            legacy_coverage = 0
        else:
            legacy_coverage = self._scope_prefix_count_locked(scope, legacy_watermark)
        if self._consumed_bits is not None:
            return legacy_coverage + self._consumed_bit_count
        return legacy_coverage + len(self._consumed_indexes)

    def _mark_consumed_position_locked(self, position: int) -> None:
        """Set one exact-coverage bit; caller holds ``self._condition``."""

        bits = self._consumed_bits
        if bits is None:
            return
        byte_index, bit_index = divmod(position, 8)
        mask = 1 << bit_index
        if not bits[byte_index] & mask:
            bits[byte_index] |= mask
            self._consumed_bit_count += 1

    def _clear_exact_bits_before_locked(self, boundary: int) -> None:
        """Drop exact bits subsumed by a legacy prefix watermark."""

        bits = self._consumed_bits
        if bits is None:
            return
        boundary = min(len(bits) * 8, max(self._exact_bit_floor_position, boundary))
        position = self._exact_bit_floor_position
        while position < boundary and position % 8:
            byte_index, bit_index = divmod(position, 8)
            mask = 1 << bit_index
            if bits[byte_index] & mask:
                bits[byte_index] &= ~mask
                self._consumed_bit_count -= 1
            position += 1
        full_byte_stop = boundary // 8
        for byte_index in range(position // 8, full_byte_stop):
            self._consumed_bit_count -= bits[byte_index].bit_count()
            bits[byte_index] = 0
        position = full_byte_stop * 8
        while position < boundary:
            byte_index, bit_index = divmod(position, 8)
            mask = 1 << bit_index
            if bits[byte_index] & mask:
                bits[byte_index] &= ~mask
                self._consumed_bit_count -= 1
            position += 1
        self._exact_bit_floor_position = boundary

    def _clear_exact_bits_below_raw_locked(
        self,
        scope: LocalShardScope,
        watermark: int,
    ) -> None:
        """Clear exact bits subsumed by a raw watermark in arbitrary order."""

        bits = self._consumed_bits
        if bits is None:
            return
        # Declaration order is intentionally preserved for the cursor, so a
        # raw prefix is not a contiguous bit range for shuffled scopes. Scan
        # the immutable scope and clear only matching bits; this uses constant
        # additional memory and avoids retaining a sorted O(N) copy.
        for position, index in enumerate(scope.indexes):
            if index >= watermark:
                continue
            byte_index, bit_index = divmod(position, 8)
            mask = 1 << bit_index
            if bits[byte_index] & mask:
                bits[byte_index] &= ~mask
                self._consumed_bit_count -= 1

    def _report_reader_wait(self, elapsed: float, *, index: int | None) -> None:
        """Report a reader wait that crossed the producer's warning budget."""

        elapsed = _finite_non_negative_float(elapsed, "elapsed")
        self._maybe_report_lag(wait_seconds=elapsed, wait_index=index)

    def _maybe_report_lag(
        self,
        *,
        wait_seconds: float | None = None,
        wait_index: int | None = None,
    ) -> None:
        """Emit a throttled, rank-local slow-producer diagnostic.

        This method only observes producer state.  It never changes the
        cursor, retries a row, or alters reader scheduling.  A warning is
        emitted when either a reader wait crosses ``warn_after`` or the
        consumer's positional coverage has remained ahead of publication for
        that interval.  The latter is checked from ``status()`` as well as
        ``report_consumed()`` so a single consumer notification is sufficient
        to diagnose a persistently lagging producer.
        """

        now = time.monotonic()
        warning_fields: dict[str, object] | None = None
        with self._condition:
            threshold = self.warn_after
            if threshold <= 0.0:
                return
            phase = self._phase
            active = phase in {
                CostProducerPhase.STARTING,
                CostProducerPhase.RUNNING,
            }
            if not active and (wait_seconds is None or wait_seconds < threshold):
                # A terminal producer cannot be the source of an ongoing
                # producer-vs-consumer lag.  A completed producer may still
                # have caused a reader wait, however; that one-shot wait
                # warning is handled below when ``wait_seconds`` is given.
                self._lag_since = None
                return

            consumer_coverage = self._consumer_coverage
            published_coverage = self._published_count
            lag = max(0, consumer_coverage - published_coverage)
            if active and lag > 0:
                if self._lag_since is None:
                    self._lag_since = now
            elif active:
                self._lag_since = None

            lag_seconds = (
                0.0 if self._lag_since is None else max(0.0, now - self._lag_since)
            )
            wait_due = wait_seconds is not None and wait_seconds >= threshold
            lag_due = active and lag > 0 and lag_seconds >= threshold
            if not wait_due and not lag_due:
                return

            # Avoid one warning per polling tick while a slow callback or a
            # large manifest lock remains active.  Use the larger of the
            # configured threshold and poll interval so tiny test thresholds
            # still produce a useful, bounded stream in production.
            throttle = max(threshold, self.poll_interval)
            if (
                self._last_slow_warning_at is not None
                and now - self._last_slow_warning_at < throttle
            ):
                return
            self._last_slow_warning_at = now

            dominant_stage = self._dominant_stage_locked()
            stage_metrics = {
                name: {
                    "count": stats.count,
                    "total_seconds": stats.total_seconds,
                    "average_seconds": stats.average_seconds,
                    "last_seconds": stats.last_seconds,
                }
                for name, stats in self._stage_metrics.items()
            }
            elapsed = (
                0.0 if self._started_at is None else max(0.0, now - self._started_at)
            )
            published_rate = 0.0 if elapsed <= 0.0 else self._published_count / elapsed
            consumer_elapsed = (
                0.0
                if self._first_consumed_at is None
                else max(0.0, now - self._first_consumed_at)
            )
            consumer_rate = (
                0.0
                if consumer_elapsed <= 0.0
                else self._consumer_coverage / consumer_elapsed
            )
            detail = self._last_error
            scope = self._scope
            rank_id = self.manifest.rank if scope is None else scope.rank_id
            warning_fields = {
                "reason": ("coverage_lag" if lag_due else "reader_wait"),
                "execution_scope": (
                    "rank_local_producer"
                    if lag_due
                    else "background_or_foreground_reader"
                ),
                "blocks_train_loop": None,
                "stage": dominant_stage,
                "dominant_stage": dominant_stage,
                "last_progress_stage": (
                    dominant_stage
                    if self._current_stage in {None, "lookup", "cost_callbacks"}
                    else self._current_stage
                ),
                "rank": rank_id,
                "rank_id": rank_id,
                "world_size": None if scope is None else scope.world_size,
                "scope_digest": None if scope is None else scope.digest,
                "manifest_path": self.manifest.path,
                "producer_phase": phase.value,
                "index": (
                    wait_index if wait_index is not None else self._current_index
                ),
                "current_index": self._current_index,
                "current_stage": self._current_stage,
                "next_position": self._position,
                "cursor_frontier": self._position,
                "published_frontier": published_coverage,
                "published_coverage": published_coverage,
                "processed_count": self._processed_count,
                "failed_count": self._failed_count,
                "total_count": 0 if scope is None else len(scope),
                "consumer_watermark": self._consumer_watermark,
                "consumer_coverage": consumer_coverage,
                "frontier_delta": consumer_coverage - published_coverage,
                "frontier_lag": lag,
                "coverage_lag": lag,
                "lag_seconds": lag_seconds,
                "wait_seconds": wait_seconds,
                "reader_wait_seconds": wait_seconds,
                "warn_after_seconds": threshold,
                "producer_rate_rows_per_second": published_rate,
                "published_rate_rows_per_second": published_rate,
                "consumer_rate_rows_per_second": consumer_rate,
                "queue_depth": self._pending_publication_count,
                "publish_batch_size": self.publish_batch_size,
                "publish_interval_seconds": self.publish_interval,
                "compute_workers": self.compute_workers,
                "stage_metrics": stage_metrics,
                "last_error": (
                    None
                    if detail is None
                    else {
                        "stage": detail.stage,
                        "error_type": detail.error_type,
                        "message": detail.message,
                        "index": detail.index,
                    }
                ),
            }
        assert warning_fields is not None
        message = (
            "cost producer is behind reported rank-local consumption"
            if warning_fields["reason"] == "coverage_lag"
            else "cost publication did not satisfy a reader wait within the warning budget"
        )
        _write_cost_diagnostic(
            write_warning,
            message,
            event="cost_producer_slow",
            fields=warning_fields,
        )

    def _dominant_stage_locked(self) -> str:
        """Return the active or historically slowest producer stage."""

        if self._current_stage is not None:
            # Lookup polling is scheduler work from the consumer's point of
            # view. Keep the detailed ``current_stage`` in the event, but use
            # the stable stage vocabulary for attribution.
            if self._current_stage == "lookup":
                return "schedule"
            if self._current_stage == "cost_callbacks":
                callback_metrics = (
                    (name, self._stage_metrics[name])
                    for name in ("cost_row", "cost_fn")
                    if name in self._stage_metrics
                )
                return max(
                    callback_metrics,
                    key=lambda item: item[1].total_seconds,
                    default=("schedule", CostStageStats()),
                )[0]
            return self._current_stage
        if self._stage_metrics:
            return max(
                self._stage_metrics.items(),
                key=lambda item: item[1].total_seconds,
            )[0]
        return "schedule"

    def _remember_error(self, index: int, failure: CostFailure) -> None:
        """Store one per-index failure in a bounded status preview.

        The manifest has already persisted the complete failure, so retaining
        every ``CostFailure`` object here would only duplicate potentially
        large messages/metadata.  Keep the newest entries for local status
        diagnostics and expose truncation through the status snapshot.
        """

        growth_fields: dict[str, object] | None = None
        truncation_fields: dict[str, object] | None = None
        with self._condition:
            is_new = index not in self._errors
            if not is_new:
                # A repeated lookup can refresh a detail without consuming a
                # new preview slot or changing the recency order.
                self._errors[index] = failure
            else:
                if len(self._errors) >= self.failure_detail_limit:
                    evicted_index = self._error_order.popleft()
                    self._errors.pop(evicted_index, None)
                    self._failure_detail_evicted_count += 1
                    if not self._failure_detail_truncation_logged:
                        self._failure_detail_truncation_logged = True
                        truncation_fields = {
                            "rank": self.manifest.rank,
                            "rank_id": self.manifest.rank,
                            "index": index,
                            "evicted_index": evicted_index,
                            "retained_failure_detail_count": len(self._errors),
                            "failure_detail_count": self._failure_detail_seen_count + 1,
                            "failure_detail_evicted_count": self._failure_detail_evicted_count,
                            "failure_detail_retention_bounded": True,
                            "failure_detail_limit": self.failure_detail_limit,
                            "failure_detail_upper_bound": self.failure_detail_limit,
                            "scope_digest": (
                                None if self._scope is None else self._scope.digest
                            ),
                            "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                        }
                self._errors[index] = failure
                self._error_order.append(index)
            if is_new:
                self._failure_detail_seen_count += 1
            retained = len(self._errors)
            if retained >= self._next_error_retention_log:
                while self._next_error_retention_log <= retained:
                    self._next_error_retention_log = (
                        1024
                        if self._next_error_retention_log < 1024
                        else self._next_error_retention_log * 4
                    )
                growth_fields = {
                    "rank": self.manifest.rank,
                    "rank_id": self.manifest.rank,
                    "index": index,
                    "stage": failure.stage,
                    "retained_failure_detail_count": retained,
                    "failure_detail_count": self._failure_detail_seen_count,
                    "failure_detail_evicted_count": self._failure_detail_evicted_count,
                    "failure_detail_retention_bounded": True,
                    "failure_detail_limit": self.failure_detail_limit,
                    "failure_detail_upper_bound": self.failure_detail_limit,
                    "status_snapshot_copies_failure_details": True,
                    "scope_digest": (
                        None if self._scope is None else self._scope.digest
                    ),
                    "scope_index_count": (
                        0 if self._scope is None else len(self._scope)
                    ),
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                }
            self._notify_change_locked()
        if growth_fields is not None:
            _write_cost_diagnostic(
                write_warning,
                "cost producer retained failure-detail table is growing",
                event="cost_producer_failure_retention_growth",
                fields=growth_fields,
            )
        if truncation_fields is not None:
            _write_cost_diagnostic(
                write_warning,
                "cost producer failure-detail preview reached its configured limit",
                event="cost_producer_failure_retention_truncated",
                fields=truncation_fields,
            )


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


def _call_manifest_method(
    method: Callable[..., Any],
    *args: Any,
    blocking: bool,
    **kwargs: Any,
) -> Any:
    """Call a manifest operation with compatibility for simple test doubles."""

    try:
        return method(*args, blocking=blocking, **kwargs)
    except TypeError as error:
        # Some test doubles omit the optional nonblocking keyword. Retry only
        # for that precise signature mismatch; never hide a real TypeError
        # raised by the operation body.
        if "unexpected keyword argument 'blocking'" not in _bounded_error_message(
            error
        ):
            raise
        return method(*args, **kwargs)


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


def _validate_group_identity(
    committed: _CostGroupIdentity,
    requested: _CostGroupIdentity,
) -> None:
    """Reject a conflicting rank while allowing omitted optional versions."""

    required = (
        "signature",
        "universe_id",
        "world_size",
        "dataset_revision",
        "sharding_version",
        "metadata",
    )
    conflicts = [
        name
        for name in required
        if getattr(committed, name) != getattr(requested, name)
    ]
    for name in ("cost_row_version", "cost_fn_version"):
        requested_value = getattr(requested, name)
        if requested_value is not None and requested_value != getattr(committed, name):
            conflicts.append(name)
    if conflicts:
        raise CostManifestMismatch(
            "cost group identity does not match the committed DDP root: "
            f"fields={sorted(conflicts)!r}, "
            f"requested={requested.to_dict()!r}, "
            f"committed={committed.to_dict()!r}."
        )


def _identity_with_group(
    identity: CostIdentity,
    group: _CostGroupIdentity,
) -> CostIdentity:
    """Validate and complete omitted versions from one committed group."""

    if not isinstance(identity, CostIdentity):
        raise TypeError("identity must be a CostIdentity.")
    metadata = dict(identity.metadata)

    def requested_field(name: str, value: str | None) -> str | None:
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
    conflicts: list[str] = []
    if identity.signature != group.signature:
        conflicts.append("signature")
    if identity.universe_id != group.universe_id:
        conflicts.append("universe_id")
    if identity.world_size != group.world_size:
        conflicts.append("world_size")
    if identity.sharding_version != group.sharding_version:
        conflicts.append("sharding_version")
    if tuple(sorted(metadata.items())) != group.metadata:
        conflicts.append("metadata")
    for name, requested_value, committed_value in (
        ("dataset_revision", dataset_revision, group.dataset_revision),
        ("cost_row_version", cost_row_version, group.cost_row_version),
        ("cost_fn_version", cost_fn_version, group.cost_fn_version),
    ):
        if requested_value is not None and requested_value != committed_value:
            conflicts.append(name)
    if conflicts:
        raise CostManifestMismatch(
            "cost group identity does not match the committed DDP root: "
            f"fields={sorted(conflicts)!r}, "
            f"requested={identity.to_dict()!r}, "
            f"committed={group.to_dict()!r}."
        )
    return CostIdentity(
        signature=identity.signature,
        universe_id=identity.universe_id,
        rank_id=identity.rank_id,
        world_size=group.world_size,
        dataset_revision=group.dataset_revision,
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
    required = (
        "signature",
        "universe_id",
        "world_size",
        "dataset_revision",
        "sharding_version",
        "metadata",
    )
    for identity in legacy:
        conflicts = [
            name
            for name in required
            if getattr(identity, name) != getattr(requested, name)
        ]
        if conflicts:
            raise CostManifestMismatch(
                "legacy rank identities disagree with the requested group: "
                f"fields={sorted(conflicts)!r}."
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


def _contexts_compatible(expected: object, actual: object) -> bool:
    """Compare root contexts while allowing omitted identity extensions.

    ``CostContext`` predates the rank-local producer and callers are allowed
    to initialize a manifest with only a signature.  A later explicit
    producer adds revision/version fields through ``CostIdentity``; requiring
    exact dictionary equality would make that valid upgrade look like a cache
    conflict.  Ordinary user metadata remains exact, and any reserved field
    present on both sides must match.
    """

    if not isinstance(expected, Mapping) or not isinstance(actual, Mapping):
        return False
    if expected.get("signature") != actual.get("signature"):
        return False
    if expected.get("universe_id") != actual.get("universe_id"):
        return False
    expected_metadata = expected.get("metadata", {})
    actual_metadata = actual.get("metadata", {})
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
    for key in _ROOT_OPTIONAL_IDENTITY_FIELDS:
        if key in expected_metadata and key in actual_metadata:
            if expected_metadata[key] != actual_metadata[key]:
                return False
    return True


def _complete_identity(
    existing: CostIdentity,
    requested: CostIdentity,
) -> CostIdentity:
    """Merge omitted optional identity fields without changing commitments.

    Identity files can be created by a context-only opener before a producer
    has a concrete scope or cost implementation version.  In that case the
    first producer may fill ``None`` fields.  Any two non-empty values must
    still agree; rank, world size, signature, sharding version, and metadata
    are never mergeable.
    """

    if not isinstance(existing, CostIdentity) or not isinstance(
        requested, CostIdentity
    ):
        raise TypeError("identity values must be CostIdentity instances.")
    if (
        existing.signature != requested.signature
        or existing.universe_id != requested.universe_id
        or existing.rank_id != requested.rank_id
        or existing.world_size != requested.world_size
        or existing.sharding_version != requested.sharding_version
        or dict(existing.metadata) != dict(requested.metadata)
    ):
        raise CostManifestMismatch("required cost identity fields differ")

    def choose_optional(name: str) -> str | None:
        old = getattr(existing, name)
        new = getattr(requested, name)
        if old is not None and new is not None and old != new:
            raise CostManifestMismatch(f"identity field {name!r} differs")
        return old if old is not None else new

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
) -> None:
    """Require two identity declarations to describe the same universe.

    ``CostContext`` is the legacy/root-only form, while ``CostIdentity`` also
    carries rank-local fields.  When a scope is available, project contexts
    into that scope and use the same optional-field merge rules as manifest
    initialization.  Without a scope, compare the root contexts and any
    local fields present on both full identities.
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
            _complete_identity(project(left), project(right))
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

    if not _contexts_compatible(root_context(left), root_context(right)):
        raise CostManifestMismatch(f"{label} do not match.")
    if isinstance(left, CostIdentity) and isinstance(right, CostIdentity):
        if (
            left.rank_id != right.rank_id
            or left.world_size != right.world_size
            or left.sharding_version != right.sharding_version
            or left.scope_digest != right.scope_digest
        ):
            raise CostManifestMismatch(f"{label} do not match.")


def _validate_scope_identity(
    scope: LocalShardScope,
    identity: CostIdentity,
) -> None:
    """Reject a reader scope that targets another persisted identity."""

    if identity.rank_id != scope.rank_id or identity.world_size != scope.world_size:
        raise CostScopeError(
            "cost reader scope rank/world_size does not match manifest identity."
        )
    if (
        identity.dataset_revision is not None
        and identity.dataset_revision != scope.dataset_revision
    ):
        raise CostScopeError(
            "cost reader scope dataset_revision does not match manifest identity."
        )
    if identity.sharding_version != scope.sharding_version:
        raise CostScopeError(
            "cost reader scope sharding_version does not match manifest identity."
        )
    if identity.scope_digest is not None and identity.scope_digest != scope.digest:
        raise CostScopeError(
            "cost reader scope_digest does not match manifest identity."
        )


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


__all__ = [
    "CostBucketError",
    "CostContext",
    "CostFailure",
    "CostIdentity",
    "CostManifest",
    "CostManifestMismatch",
    "CostProducer",
    "CostProducerCancelled",
    "CostProducerError",
    "CostProducerPhase",
    "CostProducerStatus",
    "CostProductionError",
    "CostReader",
    "CostReaderStatus",
    "CostReaderWaitEvent",
    "CostSpec",
    "CostScopeError",
    "CostSource",
    "CostStageStats",
    "LocalShardScope",
    "ManifestCostSource",
]
