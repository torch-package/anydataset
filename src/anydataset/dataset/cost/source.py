"""Planner-facing read-only cost source adapters."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Protocol, runtime_checkable

from ..._validation import positive_float
from ._core import (
    CostContext,
    CostIdentity,
    CostProducer,
    CostReader,
    CostReaderStatus,
    CostScopeError,
    LocalShardScope,
    _DEFAULT_WAIT_TIMEOUT,
    _non_negative_int,
)
from ._cost_limits import (
    _DEFAULT_FAILURE_DETAIL_LIMIT,
    _DEFAULT_PUBLISH_BATCH_SIZE,
)
from .manifest import CostManifest
from .producer_process import SubprocessCostProducer


@runtime_checkable
class CostSource(Protocol):
    """Planner protocol for cost sources needing the sample index."""

    def cost_for(self, index: int, row: Any, *, priority: int = 0) -> int: ...


class ManifestCostSource:
    """Read-only planner facade over a durable :class:`CostReader`.

    Cost production belongs to an explicit whole-shard :class:`CostProducer`.
    This facade never owns a cost callback, claims individual samples, starts a
    worker, or submits per-index prefetch work.
    """

    def __init__(
        self,
        manifest: CostManifest,
        sample_id: Callable[[int], str],
        *,
        wait_timeout: float = _DEFAULT_WAIT_TIMEOUT,
        poll_interval: float = 0.05,
        producer: CostProducer | None = None,
        scope: LocalShardScope | None = None,
        identity: CostIdentity | CostContext | None = None,
    ) -> None:
        if not isinstance(manifest, CostManifest):
            raise TypeError("manifest must be a CostManifest.")
        if not callable(sample_id):
            raise TypeError("sample_id must be callable.")
        self.manifest = manifest
        self.sample_id = sample_id
        self.wait_timeout = positive_float("wait_timeout", wait_timeout)
        self.poll_interval = positive_float("poll_interval", poll_interval)
        self._lock = threading.RLock()
        self._closed = False
        self._producer: CostProducer | None = None
        self._scope = scope
        self._identity = identity
        self._reader: CostReader | None = None
        self._ready_lock = threading.Lock()
        self._ready_frontier = 0
        self._ready_manifest_revision: int | None = None
        if producer is not None:
            self.attach_producer(producer, scope=scope, identity=identity)

    def attach_producer(
        self,
        producer: CostProducer,
        *,
        scope: LocalShardScope | None = None,
        identity: CostIdentity | CostContext | None = None,
    ) -> CostReader:
        """Attach an explicitly owned producer to this consumer facade."""

        if not isinstance(producer, CostProducer):
            raise TypeError("producer must be a CostProducer.")
        if producer.manifest.path.resolve() != self.manifest.path.resolve():
            raise ValueError("producer and source must use the same manifest.")
        if producer.manifest.rank != self.manifest.rank:
            raise CostScopeError(
                "producer and source manifest ranks must match: "
                f"producer_rank={producer.manifest.rank}, "
                f"source_rank={self.manifest.rank}."
            )
        with self._lock:
            if self._closed:
                raise RuntimeError("ManifestCostSource is closed.")
            if self._producer is not None and self._producer is not producer:
                raise RuntimeError(
                    "ManifestCostSource is already attached to a producer."
                )
            selected_scope = self._scope if scope is None else scope
            selected_identity = self._identity if identity is None else identity
            reader = self._reader
            if reader is not None:
                with reader._lock:
                    reader_closed = reader._closed
                if reader_closed:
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
            else:
                reader._bind_producer(
                    producer,
                    scope=selected_scope,
                    identity=selected_identity,
                )
            with reader._lock:
                bound_scope = reader.scope
                bound_identity = reader.identity
            self._producer = producer
            self._scope = bound_scope
            self._identity = bound_identity
            self._reader = reader
            return reader

    @property
    def producer(self) -> CostProducer | None:
        """Return the explicitly attached producer, if any."""

        with self._lock:
            return self._producer

    def reader(self) -> CostReader:
        """Return the source's single consumer-only reader view."""

        with self._lock:
            if self._closed:
                raise RuntimeError("ManifestCostSource is closed.")
            if self._reader is None:
                self._reader = CostReader(
                    self.manifest,
                    self.sample_id,
                    producer=self._producer,
                    scope=self._scope,
                    identity=self._identity,
                    wait_timeout=self.wait_timeout,
                    poll_interval=self.poll_interval,
                )
            return self._reader

    def _sync_reader_declaration(
        self,
    ) -> tuple[LocalShardScope | None, CostIdentity | CostContext | None]:
        with self._lock:
            reader = self._reader
            if reader is None:
                return self._scope, self._identity
            reader._sync_producer_declaration()
            with reader._lock:
                reader_scope = reader.scope
                reader_identity = reader.identity
            if self._scope is not None and reader_scope is not None:
                if self._scope.digest != reader_scope.digest:
                    raise CostScopeError(
                        "cost source and reader scopes must have the same scope_digest."
                    )
            elif reader_scope is not None:
                self._scope = reader_scope
            if self._identity is None and reader_identity is not None:
                self._identity = reader_identity
            return self._scope, self._identity

    @property
    def scope(self) -> LocalShardScope | None:
        """Return the effective rank-local read scope."""

        scope, _identity = self._sync_reader_declaration()
        return scope

    @property
    def identity(self) -> CostIdentity | CostContext | None:
        """Return the effective durable cost identity."""

        _scope, identity = self._sync_reader_declaration()
        return identity

    def spawn_producer(
        self,
        cost_fn: Callable[[Any], int],
        cost_row: Callable[[int], Any],
        *,
        sample_id: Callable[[int], str] | None = None,
        scope: LocalShardScope | None = None,
        identity: CostIdentity | CostContext | None = None,
        retries: int = 2,
        publish_retries: int = 2,
        publish_batch_size: int = _DEFAULT_PUBLISH_BATCH_SIZE,
        retry_delay: float = 0.05,
        poll_interval: float = 0.1,
        failure_detail_limit: int = _DEFAULT_FAILURE_DETAIL_LIMIT,
        compute_workers: int = 1,
        allow_degraded: bool = False,
        cost_rows: Callable[[Sequence[int]], Sequence[Any]] | None = None,
        sample_ids: Callable[[Sequence[int]], Sequence[str]] | None = None,
    ) -> SubprocessCostProducer:
        """Start a producer in a dedicated child process and return its handle.

        The child owns the producer thread, manifest handle, and rank-local
        lease, so this process keeps only read-only views and a ``fork``
        multiprocessing context stays valid for DataLoader workers. Callbacks
        default to this source's ``sample_id`` and the declared scope and
        identity, and must be picklable (module-level functions or picklable
        objects) because they cross a ``spawn`` process boundary.
        """

        with self._lock:
            if self._closed:
                raise RuntimeError("ManifestCostSource is closed.")
            selected_scope = self._scope if scope is None else scope
            selected_identity = self._identity if identity is None else identity
        if selected_scope is None:
            raise CostScopeError(
                "spawn_producer requires a declared or explicit LocalShardScope; "
                "call declare_scope(...) or pass scope=... first."
            )
        return SubprocessCostProducer(
            self.manifest.path,
            self.manifest.context,
            self.manifest.rank,
            cost_fn,
            self.sample_id if sample_id is None else sample_id,
            cost_row,
            scope=selected_scope,
            identity=selected_identity,
            retries=retries,
            publish_retries=publish_retries,
            publish_batch_size=publish_batch_size,
            retry_delay=retry_delay,
            poll_interval=poll_interval,
            failure_detail_limit=failure_detail_limit,
            compute_workers=compute_workers,
            allow_degraded=allow_degraded,
            cost_rows=cost_rows,
            sample_ids=sample_ids,
        ).start()

    def get(
        self,
        index: int,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> int:
        return self.reader().get(
            index,
            timeout=timeout,
            cancel_event=cancel_event,
        )

    def try_get(self, index: int) -> int | None:
        return self.reader().try_get(index)

    def wait_for(
        self,
        indexes: Iterable[int],
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[int, int]:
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
        return self.wait_for(indexes, timeout=timeout, cancel_event=cancel_event)

    def declare_scope(
        self,
        scope: LocalShardScope,
        *,
        identity: CostIdentity | CostContext | None = None,
    ) -> None:
        reader = self.reader()
        reader.declare_scope(scope, identity=identity)
        with self._lock:
            self._scope = reader.scope
            self._identity = reader.identity

    def declare_epoch(self, epoch: int, *, order_id: str, seed: int) -> None:
        self.reader().declare_epoch(epoch, order_id=order_id, seed=seed)

    def report_consumed(self, watermark: int) -> None:
        self.reader().report_consumed(watermark)

    def report_consumed_indexes(self, indexes: Iterable[int]) -> None:
        self.reader().report_consumed_indexes(indexes)

    def status(self) -> CostReaderStatus:
        return self.reader().status()

    def ready(self, sample_count: int) -> bool:
        """Return whether the durable manifest covers the declared read scope."""

        expected = _non_negative_int(sample_count, "sample_count")
        declared_scope, declared_identity = self._sync_reader_declaration()
        if declared_scope is not None:
            if self.manifest._read_identity_file() is None:
                return False
            validated_identity = self.manifest._validate_scope_identity(
                declared_scope,
                declared_identity,
                require_persisted=True,
            )
            with self._lock:
                self._identity = validated_identity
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

    def cost_for(
        self,
        index: int,
        row: Any = None,
        *,
        priority: int = 0,
    ) -> int:
        """Wait for and return an explicitly produced durable cost."""

        del row, priority
        return self.get(index)

    def close(self) -> None:
        """Close the consumer view without stopping its external producer."""

        with self._lock:
            if self._closed:
                return
            self._closed = True
            reader = self._reader
        if reader is not None:
            reader.close()


__all__ = ["CostSource", "ManifestCostSource"]
