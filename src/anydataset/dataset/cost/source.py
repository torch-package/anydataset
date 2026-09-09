"""Planner-facing cost source adapters."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable, Mapping
from queue import Empty, Full, Queue
from typing import Any, Iterator, Protocol, runtime_checkable

from ..._io.locking import FileLease, FileLockError
from ..._runtime.logging import write_info, write_warning
from ..._validation import positive_float
from ._cost_limits import (
    _DEFAULT_PREFETCH_WINDOW,
    _PRODUCER_BATCH_SIZE,
    _active_cost_diagnostic_writer,
)
from .manifest import CostManifest
from ._core import (
    CostContext,
    CostFailure,
    CostIdentity,
    CostProducer,
    CostProducerCancelled,
    CostProducerPhase,
    CostProductionError,
    CostReader,
    CostReaderStatus,
    CostScopeError,
    LocalShardScope,
    _CostClaim,
    _CostManifestBusy,
    _CostProducerLeaseBusy,
    _DEFAULT_FAILURE_DETAIL_LIMIT,
    _DEFAULT_WAIT_TIMEOUT,
    _LegacyFailureCause,
    _LegacyFailureDetail,
    _MAX_COST_BATCH_ENTRIES,
    _MAX_COST_CONFIG_ENTRIES,
    _PRODUCER_QUEUE_POLL_SECONDS,
    _assert_identity_match,
    _bounded_error_message,
    _bounded_error_type_name,
    _bounded_positive_int,
    _call_manifest_method,
    _close_consumed_index_iterator,
    _cost_limit_diagnostic,
    _durable_write_gate,
    _finite_non_negative_float,
    _manifest_call,
    _non_negative_int,
    _nonempty_string,
    _positive_int,
    _release_claim_best_effort,
    _safe_process_max_rss_bytes,
)


def _write_cost_diagnostic(
    writer: Callable[..., None],
    message: str,
    *,
    event: str,
    fields: Mapping[str, object],
) -> None:
    _active_cost_diagnostic_writer()(writer, message, event=event, fields=fields)


@runtime_checkable
class CostSource(Protocol):
    """Planner protocol for cost sources needing the sample index."""

    def cost_for(self, index: int, row: Any) -> int: ...


class ManifestCostSource:
    """Read durable costs, with explicit legacy producer-side helpers."""

    cost_row_required = False

    def __init__(
        self,
        manifest: CostManifest,
        cost_fn: Callable[[Any], int] | None,
        sample_id: Callable[[int], str],
        prefetch: Callable[[int], bool] | None = None,
        prefetch_window: int = _DEFAULT_PREFETCH_WINDOW,
        *,
        claim_timeout: float = 300.0,
        wait_timeout: float = _DEFAULT_WAIT_TIMEOUT,
        poll_interval: float = 0.05,
        producer: CostProducer | None = None,
        scope: LocalShardScope | None = None,
        identity: CostIdentity | CostContext | None = None,
        failure_detail_limit: int = _DEFAULT_FAILURE_DETAIL_LIMIT,
    ) -> None:
        if not isinstance(manifest, CostManifest):
            raise TypeError("manifest must be a CostManifest.")
        if cost_fn is not None and not callable(cost_fn):
            raise TypeError("cost_fn must be callable or None.")
        if not callable(sample_id):
            raise TypeError("sample_id must be callable.")
        if prefetch is not None and not callable(prefetch):
            raise TypeError("prefetch must be callable or None.")
        if isinstance(prefetch_window, bool) or not isinstance(prefetch_window, int):
            raise TypeError("prefetch_window must be an integer.")
        if prefetch_window < 0:
            raise ValueError("prefetch_window must be non-negative.")
        if prefetch_window > _MAX_COST_CONFIG_ENTRIES:
            _cost_limit_diagnostic(
                "prefetch_window exceeds the bounded configuration limit",
                event="cost_config_limit_rejected",
                fields={
                    "field": "prefetch_window",
                    "config_limit": _MAX_COST_CONFIG_ENTRIES,
                    "observed_value": prefetch_window,
                    "retention_bounded": True,
                    "memory_retention_bounded": True,
                    "disk_retention_bounded": True,
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                },
            )
            raise ValueError(
                "prefetch_window must not exceed "
                f"{_MAX_COST_CONFIG_ENTRIES} to keep cost buffers bounded."
            )
        if producer is not None and not isinstance(producer, CostProducer):
            raise TypeError("producer must be a CostProducer or None.")
        if scope is not None and not isinstance(scope, LocalShardScope):
            raise TypeError("scope must be a LocalShardScope or None.")
        if identity is not None and not isinstance(
            identity, (CostIdentity, CostContext)
        ):
            raise TypeError("identity must be CostIdentity, CostContext, or None.")
        if scope is not None and scope.rank_id != manifest.rank:
            raise CostScopeError(
                "cost source scope rank does not match manifest rank: "
                f"scope_rank={scope.rank_id}, manifest_rank={manifest.rank}."
            )
        if scope is not None:
            # This is a read-only handshake.  It validates both the
            # rank-local fields (rank/world/revision/sharding/scope digest)
            # and the root identity (signature/universe/metadata), while
            # still allowing a source to be constructed before its producer
            # has persisted an identity file.
            identity = manifest._validate_scope_identity(scope, identity)
        elif identity is not None:
            # An identity declaration is meaningful even when the caller has
            # not supplied a scope.  Validate its root context eagerly so a
            # cached/global reader cannot be attached to a different cost
            # universe and only fail after the first lookup.
            identity = manifest._validate_identity_context(
                identity,
                label="requested cost identity",
            )
        if producer is not None and producer.manifest.rank != manifest.rank:
            raise CostScopeError(
                "cost source producer rank does not match manifest rank: "
                f"producer_rank={producer.manifest.rank}, "
                f"manifest_rank={manifest.rank}."
            )
        claim_timeout = positive_float("claim_timeout", claim_timeout)
        wait_timeout = positive_float("wait_timeout", wait_timeout)
        poll_interval = positive_float("poll_interval", poll_interval)
        failure_detail_limit = _bounded_positive_int(
            failure_detail_limit,
            "failure_detail_limit",
        )
        self.manifest = manifest
        self.cost_fn = cost_fn
        self.sample_id = sample_id
        self._prefetch_submit = prefetch
        self.prefetch_window = prefetch_window
        self.claim_timeout = claim_timeout
        self.wait_timeout = wait_timeout
        self.poll_interval = poll_interval
        self.failure_detail_limit = failure_detail_limit
        self._producer_lock = threading.Lock()
        self._producer_queue: Queue[int] = Queue(maxsize=max(1, prefetch_window))
        self._producer_pending: set[int] = set()
        # Never retain user exception objects here: an exception carries its
        # traceback, whose frames can keep arbitrary callback locals alive.
        # The durable ledger and this bounded text snapshot preserve the
        # diagnostic contract without retaining those object graphs.
        self._producer_errors: dict[int, _LegacyFailureCause] = {}
        self._producer_error_seen_count = 0
        self._producer_error_evicted_count = 0
        self._producer_error_truncation_logged = False
        self._next_producer_error_retention_log = 1
        self._producer_thread: threading.Thread | None = None
        self._producer_closed = threading.Event()
        self._cost_row: Callable[[int], Any] | None = None
        self._producer: CostProducer | None = None
        self._reader: CostReader | None = None
        self._scope = scope
        self._identity = identity
        self._wait_stats_lock = threading.Lock()
        self._wait_count = 0
        self._wait_total_seconds = 0.0
        self._ready_lock = threading.Lock()
        self._ready_frontier = 0
        self._ready_manifest_revision: int | None = None
        if producer is not None:
            self.attach_producer(producer, scope=scope, identity=identity)

    def bind(self, cost_row: Callable[[int], Any]) -> None:
        """Bind a row accessor for an explicit producer-side computation.

        Binding alone never starts work.  New code should pass the callback to
        :class:`CostProducer` directly; this method remains as a narrow
        compatibility hook for callers that construct the source first.
        """

        if not callable(cost_row):
            raise TypeError("cost_row must be callable.")
        with self._producer_lock:
            if self._producer_closed.is_set():
                raise RuntimeError("ManifestCostSource is closed.")
            if self._cost_row is not None and self._cost_row != cost_row:
                raise RuntimeError(
                    "ManifestCostSource is already bound to another dataset."
                )
            self._cost_row = cost_row

    def attach_producer(
        self,
        producer: CostProducer,
        *,
        scope: LocalShardScope | None = None,
        identity: CostIdentity | CostContext | None = None,
    ) -> CostReader:
        """Attach an already-started producer and return a read-only reader."""

        if not isinstance(producer, CostProducer):
            raise TypeError("producer must be a CostProducer.")
        if producer.manifest is not self.manifest:
            # Distinct handles may point to the same path.  Comparing the
            # canonical path keeps attachment useful across those handles
            # while still rejecting an unrelated manifest.
            if producer.manifest.path.resolve() != self.manifest.path.resolve():
                raise ValueError("producer and source must use the same manifest.")
        if producer.manifest.rank != self.manifest.rank:
            raise CostScopeError(
                "producer and source manifest ranks must match: "
                f"producer_rank={producer.manifest.rank}, "
                f"source_rank={self.manifest.rank}."
            )
        if scope is not None and not isinstance(scope, LocalShardScope):
            raise TypeError("scope must be a LocalShardScope or None.")
        if identity is not None and not isinstance(
            identity, (CostIdentity, CostContext)
        ):
            raise TypeError("identity must be CostIdentity, CostContext, or None.")
        with self._producer_lock:
            if self._producer_closed.is_set():
                raise RuntimeError("ManifestCostSource is closed.")
            if self._producer is not None and self._producer is not producer:
                raise RuntimeError(
                    "ManifestCostSource is already attached to a producer."
                )
            # Resolve the producer declaration while its lock is held. The
            # reader bind below takes the same producer -> reader order, so an
            # interleaved start either exposes the final scope or fails with a
            # structural mismatch instead of leaving this source global.
            with producer._lock:
                producer_scope = producer._scope
                if producer_scope is None and producer._phase is CostProducerPhase.IDLE:
                    producer_scope = producer._initial_scope
                producer_identity = producer._identity
                if (
                    producer_identity is None
                    and producer._phase is CostProducerPhase.IDLE
                ):
                    producer_identity = producer._initial_identity
            declared_scope = self._scope
            declared_identity = self._identity
            # A source scope is an immutable declaration.  Do not silently
            # retarget it when an unstarted/started producer is attached.
            for candidate, label in (
                (scope, "source and requested scopes"),
                (producer_scope, "source and producer scopes"),
            ):
                if declared_scope is not None and candidate is not None:
                    if candidate.rank_id != declared_scope.rank_id or (
                        candidate.world_size != declared_scope.world_size
                    ):
                        raise CostScopeError(f"{label} disagree on rank/world_size.")
                    if candidate.digest != declared_scope.digest:
                        raise CostScopeError(
                            f"{label} must have the same scope_digest."
                        )
            if scope is not None and producer_scope is not None:
                if scope.rank_id != producer_scope.rank_id or (
                    scope.world_size != producer_scope.world_size
                ):
                    raise CostScopeError(
                        "producer and source scopes disagree on rank/world_size."
                    )
                if scope.digest != producer_scope.digest:
                    raise CostScopeError(
                        "producer and source scopes must have the same scope_digest."
                    )

            if scope is not None:
                selected_scope = scope
            elif producer_scope is not None:
                selected_scope = producer_scope
            else:
                selected_scope = declared_scope
            if selected_scope is not None:
                if selected_scope.rank_id != self.manifest.rank:
                    raise CostScopeError(
                        "producer scope rank does not match source manifest rank: "
                        f"scope_rank={selected_scope.rank_id}, "
                        f"manifest_rank={self.manifest.rank}."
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
                    scope=selected_scope,
                    label="producer/source identity",
                )
            if selected_scope is not None:
                selected_identity = self.manifest._validate_scope_identity(
                    selected_scope,
                    selected_identity,
                )
            elif selected_identity is not None:
                selected_identity = self.manifest._validate_identity_context(
                    selected_identity,
                    label="producer/source identity",
                )
            elif isinstance(self.manifest.identity, CostIdentity):
                selected_identity = self.manifest._validate_identity_context(
                    self.manifest.identity,
                    label="persisted cost identity",
                )

            # ``reader()`` is intentionally allowed before a producer is
            # attached.  Keep that object as the source's single consumer
            # surface and bind it in place here; replacing it would leave a
            # caller holding a permanently detached reader while the source
            # silently switched to a different object.  A reader that was
            # explicitly closed is the one exception: it cannot be rebound,
            # so create a fresh view for the new attachment.
            reader = self._reader
            if reader is not None:
                try:
                    reader._bind_producer(
                        producer,
                        scope=selected_scope,
                        identity=selected_identity,
                    )
                except RuntimeError:
                    # ``CostReader._bind_producer`` raises this exact class
                    # for a closed view.  Do not mask the other RuntimeError
                    # (which means the view is already bound to another
                    # producer) by silently replacing a live reader.
                    with reader._lock:
                        closed = reader._closed
                    if not closed:
                        raise
                    reader = None
            if reader is None:
                reader = CostReader(
                    self.manifest,
                    self.sample_id,
                    producer=producer,
                    scope=selected_scope,
                    identity=selected_identity,
                    wait_timeout=self.wait_timeout,
                    poll_interval=self.poll_interval,
                )
            # All fallible validation and reader binding is complete.  Commit
            # the source-level attachment only after those operations have
            # succeeded so a concurrent identity/scope conflict cannot leave
            # ``_producer``, ``_scope`` and ``_identity`` pointing at a
            # producer that the returned reader did not accept.
            # ``_bind_producer`` may have observed a scope published by
            # ``start()`` after the earlier snapshot.  Use the bound reader
            # as the commit source so the source cannot remain global while
            # its consumer is already rank-local.
            with reader._lock:
                bound_scope = reader.scope
                bound_identity = reader.identity
            if bound_scope is not None:
                selected_scope = bound_scope
            if bound_identity is not None:
                selected_identity = bound_identity
            self._producer = producer
            self._scope = selected_scope
            self._identity = selected_identity
            self._reader = reader
            return reader

    @property
    def producer(self) -> CostProducer | None:
        """Return the explicitly attached producer, if any."""

        return self._producer

    def reader(self) -> CostReader:
        """Return the consumer-only reader surface for this source."""

        # Serialize creation with ``attach_producer``.  In particular, a
        # caller racing ``reader()`` against attachment must observe the same
        # object that gets rebound above, never a second detached reader.
        with self._producer_lock:
            if self._producer_closed.is_set():
                raise RuntimeError("ManifestCostSource is closed.")
            reader = self._reader
            if reader is None:
                reader = CostReader(
                    self.manifest,
                    self.sample_id,
                    producer=self._producer,
                    scope=self._scope,
                    identity=self._identity,
                    wait_timeout=self.wait_timeout,
                    poll_interval=self.poll_interval,
                )
                self._reader = reader
            return reader

    def _sync_reader_declaration(
        self,
    ) -> tuple[LocalShardScope | None, CostIdentity | CostContext | None]:
        """Mirror a producer-bound reader's deferred declaration.

        A source may be attached before its producer receives a scope in
        ``start(scope)``.  The reader handshake is authoritative in that
        interval; sync it back before selecting a manifest namespace so the
        source never remains on a manifest-wide lookup after startup.
        """

        with self._producer_lock:
            scope = self._scope
            identity = self._identity
            reader = self._reader
            if reader is None:
                return scope, identity
            with reader._lock:
                reader_scope = reader.scope
                reader_identity = reader.identity
            if scope is not None and reader_scope is not None:
                if scope.digest != reader_scope.digest:
                    raise CostScopeError(
                        "cost source and reader scopes must have the same scope_digest."
                    )
            elif scope is None and reader_scope is not None:
                scope = reader_scope
                self._scope = scope
            if identity is not None and reader_identity is not None:
                _assert_identity_match(
                    identity,
                    reader_identity,
                    scope=scope,
                    label="cost source and reader identities",
                )
            elif identity is None and reader_identity is not None:
                identity = reader_identity
                self._identity = identity
            return scope, identity

    @property
    def scope(self) -> LocalShardScope | None:
        """Return the effective rank-local scope, including deferred startup."""

        scope, _identity = self._sync_reader_declaration()
        return scope

    @property
    def identity(self) -> CostIdentity | CostContext | None:
        """Return the effective identity, including deferred startup."""

        _scope, identity = self._sync_reader_declaration()
        return identity

    def _lookup_method(self) -> Callable[..., Any]:
        """Select the local namespace for an explicitly scoped source."""

        scope, _identity = self._sync_reader_declaration()
        return (
            self.manifest._lookup_local if scope is not None else self.manifest._lookup
        )

    def _failure_lookup_method(self) -> Callable[..., Any]:
        """Select the local failure namespace for an explicitly scoped source."""

        scope, _identity = self._sync_reader_declaration()
        return (
            self.manifest._lookup_failure_local
            if scope is not None
            else self.manifest._lookup_failure
        )

    @property
    def _local_namespace(self) -> bool:
        """Whether producer-side compatibility paths are rank-local."""

        scope, _identity = self._sync_reader_declaration()
        return scope is not None

    def _clear_legacy_failure(
        self,
        sample_id: str,
        *,
        blocking: bool = True,
    ) -> None:
        """Clear one retryable background failure marker best-effort."""

        try:
            _manifest_call(
                lambda: self.manifest._clear_legacy_failure(
                    sample_id,
                    blocking=blocking,
                )
            )
        except _CostManifestBusy:
            # A marker is advisory coordination state.  A busy cleanup can be
            # retried by the next direct call; never turn a successful cost
            # publication into a user-visible lock error.
            return

    def _legacy_failure_for_sample(
        self,
        sample_id: str,
        *,
        blocking: bool = False,
    ) -> _LegacyFailureDetail | None:
        """Return a durable retryable legacy failure, if the probe is free."""

        try:
            return _manifest_call(
                lambda: self.manifest._lookup_legacy_failure(
                    sample_id,
                    blocking=blocking,
                )
            )
        except _CostManifestBusy:
            # Nonblocking probes are advisory.  The caller's normal bounded
            # wait path remains responsible for the definitive lookup.
            return None

    def _legacy_failure_for_index(
        self,
        index: int,
        *,
        sample_id: str | None = None,
        blocking: bool = False,
    ) -> _LegacyFailureDetail | None:
        """Look up a durable retryable failure for an indexed request."""

        resolved_sample_id = (
            _nonempty_string(sample_id, "sample_id")
            if sample_id is not None
            else _nonempty_string(self.sample_id(index), "sample_id")
        )
        return self._legacy_failure_for_sample(
            resolved_sample_id,
            blocking=blocking,
        )

    def get(
        self,
        index: int,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> int:
        """Read one durable cost; never compute or enqueue a miss."""

        return self.reader().get(
            index,
            timeout=timeout,
            cancel_event=cancel_event,
        )

    def try_get(self, index: int) -> int | None:
        """Return a published cost without waiting or invoking callbacks."""

        return self.reader().try_get(index)

    def wait_for(
        self,
        indexes: Iterable[int],
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[int, int]:
        """Return a group of durable costs using one bounded deadline."""

        return self.reader().wait_for(
            indexes,
            timeout=timeout,
            cancel_event=cancel_event,
        )

    def _wait_for_cancelable(
        self,
        indexes: Iterable[int],
        *,
        timeout: float | None = None,
        cancel_event: threading.Event,
    ) -> dict[int, int]:
        """Private bucket-runtime hook for interruptible pool waits."""

        return self.wait_for(indexes, timeout=timeout, cancel_event=cancel_event)

    def declare_scope(
        self,
        scope: LocalShardScope,
        *,
        identity: CostIdentity | CostContext | None = None,
    ) -> None:
        """Verify the reader's rank-local scope without starting production."""

        reader = self.reader()
        reader.declare_scope(scope, identity=identity)
        # Keep the source-level declaration in sync with its reader.  Without
        # this assignment a later ``attach_producer`` call could observe
        # ``self._scope is None`` and silently replace the scope just declared
        # by the caller.
        with self._producer_lock:
            if self._scope is not None and self._scope.digest != scope.digest:
                raise CostScopeError(
                    "cost source scope cannot change after declaration."
                )
            self._scope = scope
            self._identity = reader.identity

    def declare_epoch(self, epoch: int, *, order_id: str, seed: int) -> None:
        """Record read-side epoch/order metadata on the consumer surface."""

        self.reader().declare_epoch(epoch, order_id=order_id, seed=seed)

    def report_consumed(self, watermark: int) -> None:
        """Forward a coordinator-proven exclusive raw-prefix watermark."""

        self.reader().report_consumed(watermark)

    def report_consumed_indexes(self, indexes: Iterable[int]) -> None:
        """Report exact consumed indexes without triggering producer work."""

        self.reader().report_consumed_indexes(indexes)

    def status(self) -> CostReaderStatus:
        """Return reader and producer progress without blocking."""

        return self.reader().status()

    @property
    def prefetch_enabled(self) -> bool:
        """Whether a legacy explicit demand callback is available.

        This flag is retained for introspection only.  ``cost_for`` and the
        planner never use it to start work; a whole-shard :class:`CostProducer`
        must be started explicitly.
        """

        return (
            not self._producer_closed.is_set()
            and self.prefetch_window > 0
            and (self._prefetch_submit is not None)
        )

    def ready(self, sample_count: int) -> bool:
        """Return whether the durable manifest covers this dataset revision.

        Row count is only a cheap negative gate: stale or unrelated rows cannot
        substitute for a missing expected sample ID. The source verifies the
        current dataset's IDs against the durable random-access index and keeps
        a process-local dense frontier so incomplete warmup epochs only revisit
        the first previously missing suffix.
        """

        expected = _non_negative_int(sample_count, "sample_count")
        declared_scope, declared_identity = self._sync_reader_declaration()
        if declared_scope is not None:
            # ``ready`` is often used as a cheap cache probe before planning.
            # A row in the rank shard is not trustworthy until the matching
            # per-rank identity is durable; otherwise a legacy/context-only
            # row from an older scope could make this source report ready.
            if self.manifest._read_identity_file() is None:
                return False
            # Preserve identity conflicts as hard errors.  At this point a
            # file is present, so ``require_persisted`` can only succeed or
            # report a real rank/revision/signature mismatch.
            validated_identity = self.manifest._validate_scope_identity(
                declared_scope,
                declared_identity,
                require_persisted=True,
            )
            with self._producer_lock:
                self._identity = validated_identity
        # For an explicitly scoped source, ``sample_count`` is commonly the
        # global dataset length while the manifest only owns a sparse rank
        # shard.  Treat it as an upper bound on the number of declared scope
        # entries rather than probing indexes ``0..sample_count`` (which can
        # belong to another rank).  Passing the local scope length retains the
        # natural "check the complete scope" interpretation.
        scope_indexes = None if declared_scope is None else declared_scope.indexes
        target_count = (
            expected if scope_indexes is None else min(expected, len(scope_indexes))
        )
        with self._ready_lock:
            while True:
                actual = (
                    len(self.manifest)
                    if scope_indexes is None
                    else self.manifest._count(local=True)
                )
                if actual < target_count:
                    return False
                revision = self.manifest._revision
                if self._ready_manifest_revision != revision:
                    self._ready_frontier = 0
                    self._ready_manifest_revision = revision
                if self._ready_frontier > target_count:
                    raise RuntimeError(
                        "cost readiness sample_count decreased after coverage was verified."
                    )
                if self._ready_frontier == target_count:
                    return True
                start = self._ready_frontier
                if scope_indexes is None:
                    requested = (
                        self.sample_id(index) for index in range(start, target_count)
                    )
                else:
                    requested = (
                        self.sample_id(index)
                        for index in scope_indexes[start:target_count]
                    )
                covered = self.manifest._covered_prefix(
                    requested,
                    local=declared_scope is not None,
                    max_entries=target_count - start,
                )
                self._ready_frontier += covered
                if self.manifest._revision != revision:
                    self._ready_frontier = 0
                    continue
                return self._ready_frontier == target_count

    def cost_for(self, index: int, row: Any = None) -> int:
        """Wait for and return a producer-published cost.

        ``row`` remains in the signature for the planner protocol, but it is
        intentionally ignored.  A miss is handled by the attached explicit
        producer (or reported immediately when no producer is attached); this
        method never calls ``cost_row``, ``cost_fn`` or a per-index demand API.
        """

        del row
        return self.get(index)

    def _acquire_legacy_writer_lease(self) -> FileLease:
        """Acquire the shared rank writer lease without waiting on a producer."""

        lease = FileLease(
            self.manifest.producer_lease_path,
            mode="shared",
        )
        try:
            lease.acquire()
        except FileLockError as error:
            raise _CostProducerLeaseBusy(
                "an explicit CostProducer owns this rank-local manifest"
            ) from error
        return lease

    def _try_compute(
        self,
        sample_id: str,
        row: Any,
        *,
        blocking: bool,
        deadline: float | None = None,
    ) -> int | None:
        """Compute and publish one miss without waiting for another owner."""

        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        if self._producer is not None:
            raise RuntimeError(
                "ManifestCostSource is attached to an explicit CostProducer; "
                "demand computation is disabled on the reader surface."
            )
        if self.cost_fn is None:
            raise RuntimeError(
                "ManifestCostSource has no cost_fn; attach an explicit "
                "CostProducer or call only its read-only methods."
            )
        # A legacy background failure is a retryable coordination marker, not
        # the sticky failure contract exposed by ``failure_rows``.  Explicit
        # demand computation therefore clears it before checking terminal
        # sticky state, preserving the historical retry behavior.
        self._clear_legacy_failure(sample_id, blocking=blocking)
        existing_failure = _manifest_call(
            lambda: _call_manifest_method(
                self._failure_lookup_method(),
                sample_id,
                blocking=blocking,
            )
        )
        if existing_failure is not None:
            raise CostProductionError.from_failure(existing_failure)
        cached = _manifest_call(
            lambda: _call_manifest_method(
                self._lookup_method(),
                sample_id,
                blocking=blocking,
            )
        )
        if cached is not None:
            return cached

        # Legacy demand writers may still run concurrently with each other;
        # their per-sample claims retain that single-flight behavior.  The
        # shared rank lease prevents either one from entering its callback
        # while a whole-shard explicit producer owns the exclusive lane.
        writer_lease = self._acquire_legacy_writer_lease()
        try:
            # The cache may have been filled between the optimistic lookup and
            # lease acquisition.  Recheck both terminal states while holding
            # the lease so an explicit producer cannot start between this
            # decision and the callback.
            self._clear_legacy_failure(sample_id, blocking=blocking)
            existing_failure = _manifest_call(
                lambda: _call_manifest_method(
                    self._failure_lookup_method(),
                    sample_id,
                    blocking=blocking,
                )
            )
            if existing_failure is not None:
                raise CostProductionError.from_failure(existing_failure)
            cached = _manifest_call(
                lambda: _call_manifest_method(
                    self._lookup_method(),
                    sample_id,
                    blocking=blocking,
                )
            )
            if cached is not None:
                return cached
            with _durable_write_gate(
                self.manifest,
                blocking=blocking,
                deadline=deadline,
            ):
                claim = _manifest_call(
                    lambda: _call_manifest_method(
                        self.manifest._try_claim,
                        sample_id,
                        lease_seconds=self.claim_timeout,
                        blocking=blocking,
                        local=self._local_namespace,
                    )
                )
            if claim is None:
                # A concurrent legacy publisher may have completed between
                # the second lookup and the claim transition.
                return _manifest_call(
                    lambda: _call_manifest_method(
                        self._lookup_method(),
                        sample_id,
                        blocking=blocking,
                    )
                )
            try:
                cost = _positive_int(self.cost_fn(row), "cost")
                published = self._publish_claim_with_retry(
                    claim,
                    cost,
                    blocking=blocking,
                    deadline=deadline,
                )
                return published
            except _CostManifestBusy:
                # Publication can lose the lock after an expensive
                # calculation. Keep the legacy cleanup best effort; the rank
                # lease remains held until this attempt has fully unwound.
                _release_claim_best_effort(
                    self.manifest,
                    claim,
                    blocking=blocking,
                )
                raise
            except BaseException:
                _release_claim_best_effort(
                    self.manifest,
                    claim,
                    blocking=blocking,
                )
                raise
        finally:
            writer_lease.close()

    def _publish_claim_with_retry(
        self,
        claim: _CostClaim,
        cost: int,
        *,
        blocking: bool,
        deadline: float | None,
        max_retries: int | None = None,
        retry_delay: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> int | None:
        """Publish one computed value without abandoning its ownership claim.

        Durable publication is deliberately serialized by
        :func:`_durable_write_gate`, while the expensive cost calculation stays
        outside that gate.  A blocking producer keeps retrying the same claim
        when SQLite or a file lock is busy, so contention cannot force a
        second expensive computation (or leave an unreleased claim behind).
        """

        if max_retries is not None:
            max_retries = _non_negative_int(max_retries, "publish_retries")
        if retry_delay is not None:
            retry_delay = _finite_non_negative_float(retry_delay, "retry_delay")
        if cancel_event is not None and not isinstance(cancel_event, threading.Event):
            raise TypeError("cancel_event must be a threading.Event or None.")
        attempts = 0
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise CostProducerCancelled("cost producer cancelled")
            # A single manifest append/commit is the in-flight publication
            # boundary and is allowed to finish once it has acquired the
            # durable-write gate. Before that boundary, cap each lock attempt
            # to one polling slice so cancellation can interrupt contention.
            attempt_deadline = deadline
            if cancel_event is not None:
                slice_deadline = time.monotonic() + self.poll_interval
                if attempt_deadline is None or slice_deadline < attempt_deadline:
                    attempt_deadline = slice_deadline
            try:
                with _durable_write_gate(
                    self.manifest,
                    blocking=blocking,
                    deadline=attempt_deadline,
                ):
                    return _manifest_call(
                        lambda: _call_manifest_method(
                            self.manifest._publish_claim,
                            claim,
                            cost,
                            blocking=blocking,
                        )
                    )
            except _CostManifestBusy:
                if cancel_event is not None and cancel_event.is_set():
                    raise CostProducerCancelled("cost producer cancelled")
                # An explicit producer may cap publication retries while
                # retaining the same claim token.  Direct source callers that
                # omit ``max_retries`` remain bounded by their deadline.
                if not blocking or (
                    max_retries is not None and attempts >= max_retries
                ):
                    raise
                attempts += 1
                delay = self.poll_interval if retry_delay is None else retry_delay
                if deadline is None:
                    if delay > 0.0:
                        if cancel_event is None:
                            time.sleep(delay)
                        elif cancel_event.wait(delay):
                            raise CostProducerCancelled("cost producer cancelled")
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise
                delay = min(delay, remaining)
                if cancel_event is None:
                    time.sleep(delay)
                elif cancel_event.wait(delay):
                    raise CostProducerCancelled("cost producer cancelled")

    def _publish_claims_with_retry(
        self,
        claim_costs: Iterable[tuple[_CostClaim, int]],
        *,
        blocking: bool,
        deadline: float | None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, int | None]:
        """Retry one batch publication without recomputing its costs."""

        if cancel_event is not None and not isinstance(cancel_event, threading.Event):
            raise TypeError("cancel_event must be a threading.Event or None.")
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise CostProducerCancelled("cost producer cancelled")
            attempt_deadline = deadline
            if cancel_event is not None:
                slice_deadline = time.monotonic() + self.poll_interval
                if attempt_deadline is None or slice_deadline < attempt_deadline:
                    attempt_deadline = slice_deadline
            try:
                with _durable_write_gate(
                    self.manifest,
                    blocking=blocking,
                    deadline=attempt_deadline,
                ):
                    return _manifest_call(
                        lambda: _call_manifest_method(
                            self.manifest._publish_claims,
                            claim_costs,
                            blocking=blocking,
                        )
                    )
            except _CostManifestBusy:
                if cancel_event is not None and cancel_event.is_set():
                    raise CostProducerCancelled("cost producer cancelled")
                if not blocking or deadline is None:
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise
                delay = min(self.poll_interval, remaining)
                if cancel_event is None:
                    time.sleep(delay)
                elif cancel_event.wait(delay):
                    raise CostProducerCancelled("cost producer cancelled")

    def try_compute_if_missing(self, index: int, row: Any) -> int | None:
        """Try one indexed miss without waiting for an active owner.

        A cached or durably published cost is returned as an integer. ``None``
        means that another process currently owns the sample, or that this
        caller lost its lease before it could publish; callers can then move
        on to an independent sample.
        """

        return self._try_compute_index(index, row, blocking=False)

    def _try_compute_index(
        self,
        index: int,
        row: Any,
        *,
        blocking: bool,
    ) -> int | None:
        resolved_index = _non_negative_int(index, "index")
        sample_id = _nonempty_string(self.sample_id(resolved_index), "sample_id")
        try:
            result = self._try_compute(sample_id, row, blocking=blocking)
            if result is not None:
                self._clear_producer_error(resolved_index)
            return result
        except (_CostManifestBusy, _CostProducerLeaseBusy):
            return None

    def _wait_for_cost(
        self,
        index: int,
        sample_id: str,
        *,
        deadline: float,
        started: float,
    ) -> int:
        """Wait read-only after observing an explicit producer's rank lease."""

        while True:
            if self._producer_closed.is_set():
                raise CostProducerCancelled(
                    "legacy cost wait was cancelled because the source closed"
                )
            try:
                cached = _manifest_call(
                    lambda: _call_manifest_method(
                        self._lookup_method(),
                        sample_id,
                        blocking=False,
                    )
                )
            except _CostManifestBusy:
                cached = None
            if cached is not None:
                self._clear_producer_error(index)
                self._record_wait(index, time.monotonic() - started)
                return cached
            try:
                failure = _manifest_call(
                    lambda: _call_manifest_method(
                        self._failure_lookup_method(),
                        sample_id,
                        blocking=False,
                    )
                )
            except _CostManifestBusy:
                failure = None
            if failure is not None:
                raise CostProductionError.from_failure(failure)
            if time.monotonic() < deadline:
                delay = min(
                    self.poll_interval,
                    max(0.0, deadline - time.monotonic()),
                )
                if delay > 0.0:
                    time.sleep(delay)
                continue
            # A publication can become visible between the last polling
            # iteration and the deadline. Take one final point lookup before
            # consulting the compatibility failure preview so a stale marker
            # cannot turn a successful cross-rank publication into an error.
            try:
                cached = _manifest_call(
                    lambda: _call_manifest_method(
                        self._lookup_method(),
                        sample_id,
                        blocking=False,
                    )
                )
            except _CostManifestBusy:
                cached = None
            if cached is not None:
                self._clear_producer_error(index)
                self._record_wait(index, time.monotonic() - started)
                return cached
            self._raise_producer_error(index)
            elapsed = time.monotonic() - started
            _write_cost_diagnostic(
                write_warning,
                "timed out waiting for a producer-published cost",
                event="cost_wait_timeout",
                fields={
                    "index": index,
                    "wait_seconds": elapsed,
                    "wait_timeout_seconds": self.wait_timeout,
                    "reason": "explicit_producer_lease",
                    "manifest_path": self.manifest.path,
                    "rank": self.manifest.rank,
                },
            )
            raise TimeoutError(
                "timed out waiting for a producer-published cost: "
                f"index={index}, sample_id={sample_id!r}, "
                f"wait_seconds={elapsed:.3f}."
            )

    def prefetch_indexes(self, indexes: Iterable[int]) -> int:
        """Submit legacy work for explicit caller-provided indexes."""

        if self._producer is not None:
            raise RuntimeError(
                "per-index cost prefetch is not supported with an explicit "
                "CostProducer; production covers the complete rank-local shard"
            )
        if not self.prefetch_enabled:
            return 0
        iterator = iter(indexes)
        try:
            return self._prefetch_indexes_from_iterator(iterator)
        finally:
            # The planner frequently passes a generator that owns row/payload
            # state.  Release it on exhaustion, cancellation, validation
            # failure, or a user callback exception; this is cleanup only and
            # never replaces the operation's original outcome.
            _close_consumed_index_iterator(iterator)

    def _prefetch_indexes_from_iterator(self, iterator: Iterator[object]) -> int:
        """Run the bounded legacy prefetch loop on an owned iterator."""

        accepted = 0
        # A legacy caller may pass a generator whose every candidate is
        # already cached/claimed.  Scanning until ``accepted`` reaches the
        # window would then retain no list but could still run forever on an
        # infinite source, tying up the planner thread indefinitely.  Consume
        # lazily so a successful early window keeps its historical short-circuit,
        # while rejecting a source that cannot produce an accepted candidate
        # within the shared bound.
        scanned = 0
        while accepted < self.prefetch_window:
            try:
                index = next(iterator)
            except StopIteration:
                break
            scanned += 1
            if scanned > _MAX_COST_BATCH_ENTRIES:
                _cost_limit_diagnostic(
                    "legacy cost prefetch index stream exceeds the bounded scan limit",
                    event="cost_batch_materialization_limit_rejected",
                    fields={
                        "field": "legacy cost prefetch index batch",
                        "batch_entry_limit": _MAX_COST_BATCH_ENTRIES,
                        "observed_entry_count": scanned,
                        "retention_bounded": True,
                        "memory_retention_bounded": True,
                        "disk_retention_bounded": True,
                        "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                    },
                )
                close = getattr(iterator, "close", None)
                if callable(close):
                    try:
                        close()
                    except BaseException:
                        pass
                raise ValueError(
                    "legacy cost prefetch index batch exceeds the maximum "
                    f"batch size of {_MAX_COST_BATCH_ENTRIES}."
                )
            if accepted >= self.prefetch_window:
                break
            resolved = _non_negative_int(index, "index")
            sample_id = _nonempty_string(self.sample_id(resolved), "sample_id")
            try:
                cached = _manifest_call(
                    lambda: _call_manifest_method(
                        self._lookup_method(),
                        sample_id,
                        blocking=False,
                    )
                )
                durable_failure = _manifest_call(
                    lambda: _call_manifest_method(
                        self._failure_lookup_method(),
                        sample_id,
                        blocking=False,
                    )
                )
                legacy_failure = self._legacy_failure_for_sample(
                    sample_id,
                    blocking=False,
                )
                active = _manifest_call(
                    lambda: _call_manifest_method(
                        self.manifest._has_active_claim,
                        sample_id,
                        blocking=False,
                        local=self._local_namespace,
                    )
                )
            except _CostManifestBusy:
                continue
            if (
                cached is not None
                or durable_failure is not None
                or legacy_failure is not None
                or active
            ):
                continue
            if self._prefetch_submit is not None:
                accepted += int(self._prefetch_submit(resolved))
                continue
            accepted += int(self._submit_internal(resolved))
        return accepted

    def compute_if_missing(self, index: int, row: Any) -> int:
        """Run the explicit legacy demand API, or wait for an active producer."""

        if self._producer is not None:
            raise RuntimeError(
                "ManifestCostSource is attached to an explicit CostProducer; "
                "demand computation is disabled on the reader surface."
            )
        resolved_index = _non_negative_int(index, "index")
        sample_id = _nonempty_string(self.sample_id(resolved_index), "sample_id")
        deadline = time.monotonic() + self.wait_timeout
        started = time.monotonic()
        waited = False
        while True:
            try:
                published = self._try_compute(
                    sample_id,
                    row,
                    blocking=True,
                    deadline=deadline,
                )
            except _CostProducerLeaseBusy:
                # Once an exclusive owner is observed, this invocation stays
                # read-only.  Retrying writer-lease acquisition after the
                # explicit producer exits could recompute a failed/missing
                # entry and hide that producer's terminal state.
                return self._wait_for_cost(
                    resolved_index,
                    sample_id,
                    deadline=deadline,
                    started=started,
                )
            except _CostManifestBusy:
                published = None
                waited = True
            if published is not None:
                self._clear_producer_error(resolved_index)
                if waited:
                    self._record_wait(resolved_index, time.monotonic() - started)
                return published
            if time.monotonic() >= deadline:
                elapsed = time.monotonic() - started
                _write_cost_diagnostic(
                    write_warning,
                    "timed out waiting to compute or observe a durable cost",
                    event="cost_producer_wait_timeout",
                    fields={
                        "index": resolved_index,
                        "wait_seconds": elapsed,
                        "wait_timeout_seconds": self.wait_timeout,
                        "manifest_path": self.manifest.path,
                        "rank": self.manifest.rank,
                    },
                )
                raise TimeoutError(
                    "timed out waiting to compute or observe a durable cost: "
                    f"index={resolved_index}, sample_id={sample_id!r}, "
                    f"wait_seconds={elapsed:.3f}."
                )
            waited = True
            time.sleep(min(self.poll_interval, max(0.0, deadline - time.monotonic())))

    def close(self) -> None:
        """Close this source without stopping an attached external producer.

        A source may still own the legacy process-local demand worker when no
        explicit :class:`CostProducer` is attached; that worker is drained
        and stopped here.  An attached whole-shard producer has an independent
        lifecycle and is deliberately never cancelled by this method.
        """

        with self._producer_lock:
            # Serialize the terminal transition with ``reader()`` and
            # ``attach_producer``.  Taking the snapshot before setting the
            # closed flag would let a concurrent attachment create a reader
            # after this method had decided which view to close.
            reader = self._reader
            self._producer_closed.set()
            thread = self._producer_thread
        try:
            if thread is not None and thread is not threading.current_thread():
                # A cost function may be in the middle of an expensive call.
                # Wait for it to leave before draining the queue so close()
                # guarantees no background publication can occur after it
                # returns.
                thread.join()
            if thread is not threading.current_thread():
                self._discard_pending_work()
        finally:
            if reader is not None:
                reader.close()

    def _submit_internal(self, index: int) -> bool:
        # A bounded in-memory preview may have evicted this index.  Consult
        # the durable failure table before accepting it again so a sticky
        # failure can never be recomputed merely because its preview expired.
        resolved_index = _non_negative_int(index, "index")
        sample_id = _nonempty_string(
            self.sample_id(resolved_index),
            "sample_id",
        )
        # Resolve the hook before taking ``_producer_lock``.  The normal source
        # selector synchronizes deferred reader declarations and would
        # deadlock if invoked while that lock is held.
        failure_method = self._failure_lookup_method()
        if (
            self._durable_failure_for_index(
                resolved_index,
                sample_id=sample_id,
                failure_method=failure_method,
            )
            is not None
        ):
            return False
        if self._legacy_failure_for_sample(sample_id, blocking=False) is not None:
            return False
        with self._producer_lock:
            if self._producer_closed.is_set():
                return False
            if (
                resolved_index in self._producer_errors
                or resolved_index in self._producer_pending
            ):
                return False
            if self._cost_row is None:
                return False
            # The worker records the durable legacy marker before it updates
            # the bounded in-memory preview. Recheck under the submission lock
            # to close the probe/eviction race without retaining another set.
            if (
                self._durable_failure_for_index(
                    resolved_index,
                    sample_id=sample_id,
                    failure_method=failure_method,
                )
                is not None
            ):
                return False
            if self._legacy_failure_for_sample(sample_id, blocking=False) is not None:
                return False
            try:
                self._producer_pending.add(resolved_index)
                self._producer_queue.put_nowait(resolved_index)
            except Full:
                self._producer_pending.remove(resolved_index)
                return False
            # Enqueue before starting/restarting the worker. This closes the
            # empty-queue exit race where a worker could observe no work,
            # release the lock, and retire just after a submitter saw it as
            # alive, leaving the newly queued index stranded forever.
            if self._producer_thread is None or not self._producer_thread.is_alive():
                self._producer_thread = threading.Thread(
                    target=self._produce,
                    name="anydataset-cost-producer",
                    daemon=True,
                )
                self._producer_thread.start()
            return True

    def _durable_failure_for_index(
        self,
        index: int,
        *,
        sample_id: str | None = None,
        failure_method: Callable[..., Any] | None = None,
        blocking: bool = False,
    ) -> CostFailure | None:
        """Return a durable failure for an index, when the nonblocking probe succeeds."""

        sample_id = (
            _nonempty_string(sample_id, "sample_id")
            if sample_id is not None
            else _nonempty_string(self.sample_id(index), "sample_id")
        )
        if failure_method is None:
            failure_method = self._failure_lookup_method()
        try:
            return _manifest_call(
                lambda: _call_manifest_method(
                    failure_method,
                    sample_id,
                    blocking=blocking,
                )
            )
        except _CostManifestBusy:
            # A busy probe is advisory; the worker/request path will perform a
            # bounded retry and must not reject unrelated prefetch work.
            return None

    def _produce_batch(self, indexes: list[int]) -> dict[int, BaseException]:
        """Run one legacy batch under the shared rank writer lease."""

        try:
            writer_lease = self._acquire_legacy_writer_lease()
        except _CostProducerLeaseBusy:
            # A whole-shard producer owns the rank. Keep this invocation
            # read-only even if that lease is released before all requested
            # rows become visible.
            errors: dict[int, BaseException] = {}
            deadline = time.monotonic() + self.wait_timeout
            started = time.monotonic()
            for index in indexes:
                try:
                    sample_id = _nonempty_string(self.sample_id(index), "sample_id")
                    self._wait_for_cost(
                        index,
                        sample_id,
                        deadline=deadline,
                        started=started,
                    )
                except BaseException as error:
                    errors[index] = error
            return errors
        try:
            return self._produce_batch_with_writer_lease(indexes)
        finally:
            writer_lease.close()

    def _produce_batch_with_writer_lease(
        self,
        indexes: list[int],
    ) -> dict[int, BaseException]:
        """Compute a FIFO group and publish owned results together."""

        cost_row = self._cost_row
        if cost_row is None:
            raise RuntimeError("cost producer lost its dataset binding.")

        def finish_unclaimed(index: int, sample_id: str) -> BaseException | None:
            """Finish a row that became cached/claimed during batch setup."""

            try:
                cached = _manifest_call(
                    lambda: _call_manifest_method(
                        self._lookup_method(),
                        sample_id,
                        blocking=True,
                    )
                )
                if cached is not None:
                    return None
                active = _manifest_call(
                    lambda: _call_manifest_method(
                        self.manifest._has_active_claim,
                        sample_id,
                        blocking=True,
                        local=self._local_namespace,
                    )
                )
                if active:
                    self.compute_if_missing(index, cost_row(index))
                    return None
                self.compute_if_missing(index, cost_row(index))
                return None
            except BaseException as error:
                return error

        if len(indexes) == 1:
            index = indexes[0]
            sample_id = _nonempty_string(self.sample_id(index), "sample_id")
            error = finish_unclaimed(index, sample_id)
            return {} if error is None else {index: error}

        errors: dict[int, BaseException] = {}
        sample_ids = tuple(
            _nonempty_string(self.sample_id(index), "sample_id") for index in indexes
        )
        if len(set(sample_ids)) != len(sample_ids):
            # A duplicated sample ID cannot be claimed twice in one batch. Keep
            # the established single-item semantics for this unusual mapping.
            for index in indexes:
                try:
                    self.compute_if_missing(index, cost_row(index))
                except BaseException as error:
                    errors[index] = error
            return errors

        deadline = time.monotonic() + self.wait_timeout
        try:
            with _durable_write_gate(
                self.manifest,
                blocking=True,
                deadline=deadline,
            ):
                claims = _manifest_call(
                    lambda: _call_manifest_method(
                        self.manifest._try_claim_many,
                        sample_ids,
                        lease_seconds=self.claim_timeout,
                        blocking=True,
                        local=self._local_namespace,
                    )
                )
        except _CostManifestBusy:
            for index in indexes:
                try:
                    self.compute_if_missing(index, cost_row(index))
                except BaseException as error:
                    errors[index] = error
            return errors

        claimed_costs: list[tuple[_CostClaim, int]] = []
        claimed_rows: dict[str, Any] = {}
        for index, sample_id in zip(indexes, sample_ids, strict=True):
            claim = claims.get(sample_id)
            if claim is None:
                error = finish_unclaimed(index, sample_id)
                if error is not None:
                    errors[index] = error
                continue
            try:
                row = cost_row(index)
                claimed_rows[sample_id] = row
                cost_fn = self.cost_fn
                if cost_fn is None:
                    raise RuntimeError(
                        "ManifestCostSource has no cost_fn for producer computation."
                    )
                claimed_costs.append((claim, _positive_int(cost_fn(row), "cost")))
            except BaseException as error:
                errors[index] = error
                _release_claim_best_effort(self.manifest, claim, blocking=True)

        if not claimed_costs:
            return errors
        claimed_sample_ids = {claim.sample_id for claim, _cost in claimed_costs}
        try:
            published = self._publish_claims_with_retry(
                claimed_costs,
                blocking=True,
                deadline=deadline,
                cancel_event=self._producer_closed,
            )
        except BaseException as error:
            for claim, _cost in claimed_costs:
                _release_claim_best_effort(self.manifest, claim, blocking=True)
            for index, sample_id in zip(indexes, sample_ids, strict=True):
                if sample_id in claimed_sample_ids:
                    errors.setdefault(index, error)
            return errors

        for index, sample_id in zip(indexes, sample_ids, strict=True):
            if sample_id not in claimed_sample_ids:
                continue
            result = published.get(sample_id)
            if result is not None:
                continue
            # The lease was replaced while the cost was being calculated. Use
            # the normal single-flight path to observe or reacquire ownership.
            try:
                self.compute_if_missing(index, claimed_rows[sample_id])
            except BaseException as error:
                errors[index] = error
        return errors

    def _produce(self) -> None:
        try:
            while not self._producer_closed.is_set():
                try:
                    index = self._producer_queue.get(
                        timeout=_PRODUCER_QUEUE_POLL_SECONDS
                    )
                except Empty:
                    with self._producer_lock:
                        if self._producer_queue.empty():
                            # Mark the worker stopped while holding the same
                            # lock used by _submit_internal. A concurrent
                            # submitter will therefore enqueue first and
                            # start a replacement worker instead of racing a
                            # false ``is_alive`` observation.
                            if self._producer_thread is threading.current_thread():
                                self._producer_thread = None
                            return
                    continue
                batch = [index]
                while len(batch) < _PRODUCER_BATCH_SIZE:
                    try:
                        batch.append(self._producer_queue.get_nowait())
                    except Empty:
                        break
                errors: dict[int, BaseException]
                try:
                    if self._producer_closed.is_set():
                        errors = {}
                    else:
                        errors = self._produce_batch(batch)
                except BaseException as error:
                    errors = {item: error for item in batch}
                for item in batch:
                    error = errors.get(item)
                    if error is not None:
                        retained_error_count = self._remember_producer_error(
                            item, error
                        )
                        try:
                            write_warning(
                                "cost",
                                "background cost producer failed",
                                event="cost_producer_error",
                                fields={
                                    "index": item,
                                    "error_type": _bounded_error_type_name(error),
                                    "error": _bounded_error_message(error, limit=500),
                                    "manifest_path": self.manifest.path,
                                    "rank": self.manifest.rank,
                                    "retained_error_count": retained_error_count,
                                    "error_retention_bounded": True,
                                    "error_detail_limit": self.failure_detail_limit,
                                    "error_retention_upper_bound": self.failure_detail_limit,
                                    "error_detail_count": self._producer_error_seen_count,
                                    "error_detail_evicted_count": (
                                        self._producer_error_evicted_count
                                    ),
                                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                                },
                            )
                        except BaseException:
                            # Logging is diagnostic and must not leave the worker
                            # thread dead with its queue item marked unfinished.
                            pass
                with self._producer_lock:
                    for item in batch:
                        self._producer_pending.discard(item)
                for _item in batch:
                    self._producer_queue.task_done()
        finally:
            with self._producer_lock:
                if self._producer_thread is threading.current_thread():
                    self._producer_thread = None

    def _remember_producer_error(self, index: int, error: BaseException) -> int:
        """Retain a bounded compatibility-path exception preview."""

        # Persist the lightweight detail before publishing the in-memory
        # preview.  Submission checks can then safely reject an index even if
        # its exception object is evicted immediately afterwards.  Failure to
        # write this advisory ledger must not kill the worker; the bounded
        # local preview remains available for the current process.
        try:
            sample_id = _nonempty_string(self.sample_id(index), "sample_id")
        except BaseException as sample_id_error:
            sample_id = None
            _write_cost_diagnostic(
                write_warning,
                "could not derive sample ID for legacy cost failure ledger",
                event="cost_source_failure_ledger_error",
                fields={
                    "index": index,
                    "error_type": _bounded_error_type_name(sample_id_error),
                    "error": _bounded_error_message(sample_id_error, limit=500),
                    "manifest_path": self.manifest.path,
                    "rank": self.manifest.rank,
                },
            )
        if sample_id is not None:
            try:
                _manifest_call(
                    lambda: self.manifest._record_legacy_failure(
                        sample_id,
                        error=error,
                        index=index,
                        blocking=True,
                        local=self._local_namespace,
                    )
                )
            except BaseException as ledger_error:
                _write_cost_diagnostic(
                    write_warning,
                    "could not persist legacy cost failure detail",
                    event="cost_source_failure_ledger_error",
                    fields={
                        "index": index,
                        "sample_id": sample_id,
                        "error_type": _bounded_error_type_name(ledger_error),
                        "error": _bounded_error_message(ledger_error, limit=500),
                        "manifest_path": self.manifest.path,
                        "rank": self.manifest.rank,
                    },
                )

        # Snapshot only after the ledger attempt so the temporary snapshot
        # itself is not live while SQLite serializes the same error text.
        snapshot = _LegacyFailureCause.from_error(error)
        growth_fields: dict[str, object] | None = None
        truncation_fields: dict[str, object] | None = None
        with self._producer_lock:
            if index in self._producer_errors:
                self._producer_errors[index] = snapshot
            else:
                if len(self._producer_errors) >= self.failure_detail_limit:
                    evicted_index = next(iter(self._producer_errors))
                    self._producer_errors.pop(evicted_index)
                    self._producer_error_evicted_count += 1
                    if not self._producer_error_truncation_logged:
                        self._producer_error_truncation_logged = True
                        truncation_fields = {
                            "index": index,
                            "evicted_index": evicted_index,
                            "retained_error_count": self.failure_detail_limit,
                            "error_detail_count": self._producer_error_seen_count + 1,
                            "error_detail_evicted_count": self._producer_error_evicted_count,
                            "error_retention_bounded": True,
                            "error_detail_limit": self.failure_detail_limit,
                            "error_retention_upper_bound": self.failure_detail_limit,
                            "manifest_path": self.manifest.path,
                            "rank": self.manifest.rank,
                            "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                        }
                self._producer_errors[index] = snapshot
            self._producer_error_seen_count += 1
            retained_error_count = len(self._producer_errors)
            if retained_error_count >= self._next_producer_error_retention_log:
                while self._next_producer_error_retention_log <= retained_error_count:
                    self._next_producer_error_retention_log = (
                        1024
                        if self._next_producer_error_retention_log < 1024
                        else self._next_producer_error_retention_log * 4
                    )
                growth_fields = {
                    "index": index,
                    "retained_error_count": retained_error_count,
                    "error_detail_count": self._producer_error_seen_count,
                    "error_detail_evicted_count": self._producer_error_evicted_count,
                    "error_retention_bounded": True,
                    "error_detail_limit": self.failure_detail_limit,
                    "error_retention_upper_bound": self.failure_detail_limit,
                    "manifest_path": self.manifest.path,
                    "rank": self.manifest.rank,
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                }
        if growth_fields is not None:
            _write_cost_diagnostic(
                write_warning,
                "legacy cost source retained failure table is growing",
                event="cost_source_failure_retention_growth",
                fields=growth_fields,
            )
        if truncation_fields is not None:
            _write_cost_diagnostic(
                write_warning,
                "legacy cost source failure preview reached its configured limit",
                event="cost_source_failure_retention_truncated",
                fields=truncation_fields,
            )
        return retained_error_count

    def _discard_pending_work(self) -> None:
        """Drop queued process-local work after the worker has stopped."""

        with self._producer_lock:
            self._producer_pending.clear()
            while True:
                try:
                    self._producer_queue.get_nowait()
                except Empty:
                    break
                else:
                    self._producer_queue.task_done()

    def _raise_producer_error(self, index: int) -> None:
        # Direct maintenance/test callers can arrive after another rank has
        # published the cost but before the local compatibility marker is
        # cleared. Costs are authoritative, so suppress a stale preview in
        # that case as well as in the normal wait loop.
        try:
            sample_id = _nonempty_string(self.sample_id(index), "sample_id")
            cached = _manifest_call(
                lambda: _call_manifest_method(
                    self._lookup_method(),
                    sample_id,
                    blocking=False,
                )
            )
        except _CostManifestBusy:
            cached = None
        if cached is not None:
            self._clear_producer_error(index)
            return
        durable_failure = self._durable_failure_for_index(index)
        if durable_failure is not None:
            raise CostProductionError.from_failure(durable_failure)
        with self._producer_lock:
            snapshot = self._producer_errors.get(index)
        error: BaseException | None = (
            None if snapshot is None else snapshot.as_exception()
        )
        if error is None:
            detail = self._legacy_failure_for_index(index, blocking=False)
            if detail is not None:
                # Reconstruct only a small exception wrapper when the original
                # preview was evicted. The durable record remains available
                # after process restart and preserves the wrapper/message
                # contract without retaining callback traceback frames.
                error = RuntimeError(f"{detail.error_type}: {detail.message}")
        if error is not None:
            raise RuntimeError(
                f"background cost producer failed for index={index}."
            ) from error

    def _clear_producer_error(self, index: int) -> None:
        with self._producer_lock:
            self._producer_errors.pop(index, None)
        try:
            sample_id = _nonempty_string(self.sample_id(index), "sample_id")
        except BaseException:
            return
        self._clear_legacy_failure(sample_id, blocking=True)

    def _record_wait(self, index: int, elapsed: float) -> None:
        with self._wait_stats_lock:
            self._wait_count += 1
            self._wait_total_seconds += elapsed
            count = self._wait_count
            total = self._wait_total_seconds
        _write_cost_diagnostic(
            write_info,
            "waited for producer-published costs",
            event="cost_wait",
            fields={
                "index": index,
                "last_wait_seconds": elapsed,
                "total_wait_seconds": total,
                "average_wait_seconds": total / count,
                "wait_count": count,
                "manifest_path": self.manifest.path,
                "rank": self.manifest.rank,
            },
        )

    def __call__(self, row: Any) -> int:
        raise TypeError(
            "ManifestCostSource needs the sample index; pass it to LoadingPlan.costs()."
        )


__all__ = ["CostSource", "ManifestCostSource"]
