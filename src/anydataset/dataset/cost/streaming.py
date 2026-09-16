"""Bounded pseudo-map cost access for live iterable datasets.

The regular cost producer owns a complete, replayable map-style scope.  A
streaming source has no such scope: rows arrive once and a bounded local
window may eventually evict old rows.  ``StreamingCostAdapter`` makes that
boundary explicit.  It retains a bounded queue of rows, computes costs in a
single background worker, and exposes pinned ``StreamingMapWindow`` snapshots
to map-style planners.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
import heapq
from typing import Any, Protocol, Self, cast

from ..._runtime.logging import write_event
from .._shuffle import contiguous_rank_range, index_groups, rank_local_shuffle_groups
from .backend import _DurableCostBackend


class StreamingCostError(RuntimeError):
    """Base error for the bounded streaming cost adapter."""


class StreamingSampleExpired(StreamingCostError, IndexError):
    """A row/cost was requested after its bounded streaming window evicted it."""

    def __init__(self, index: int, sample_id: str) -> None:
        self.index = index
        self.sample_id = sample_id
        super().__init__(
            f"streaming sample expired: index={index}, sample_id={sample_id!r}"
        )


class StreamingQueueFull(StreamingCostError):
    """The queue contains only pinned or in-flight rows and cannot advance."""


class StreamingCostFailure(StreamingCostError):
    """The cost callback failed for one retained streaming row."""

    def __init__(self, index: int, sample_id: str, error: BaseException) -> None:
        self.index = index
        self.sample_id = sample_id
        self.error = error
        super().__init__(
            f"streaming cost failed: index={index}, sample_id={sample_id!r}: "
            f"{type(error).__name__}: {error}"
        )


class StreamingCostStore(Protocol):
    """Optional durable ID-keyed cost store, such as a virtual-disk metadata slot."""

    def get_cost(self, sample_id: str) -> int | None: ...

    def put_cost(self, sample_id: str, cost: int) -> None: ...


_UNSET = object()


@dataclass(frozen=True)
class StreamingCostStatus:
    """A bounded adapter snapshot."""

    next_index: int
    retained: int
    pending: int
    computing: int
    ready: int
    failed: int
    evicted: int
    appended: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    reloads: int = 0
    computed: int = 0
    compute_seconds: float = 0.0
    wait_count: int = 0
    wait_seconds: float = 0.0
    elapsed_seconds: float = 0.0
    append_samples_per_second: float = 0.0
    compute_samples_per_second: float = 0.0


@dataclass
class _Entry:
    index: int
    sample_id: str
    row: Any
    priority: int
    enqueued_at: float
    state: str = "pending"
    cost: int | None = None
    error: BaseException | None = None
    pins: int = 0
    schedule_version: int = 0


class StreamingCostAdapter:
    """Turn a bounded iterable window into a priority-aware cost source.

    ``append`` assigns a monotonic source index and immediately schedules the
    row for cost production.  ``window`` returns a pinned map-style snapshot;
    its local indexes remain valid until the snapshot is closed.  Rows outside
    all open windows may be evicted once the bounded queue is full.  A lookup
    of an evicted source index raises :class:`StreamingSampleExpired` rather
    than becoming an ambiguous cache miss.

    Higher ``priority`` values run first.  Pending rows also gain one aging
    point per ``aging_interval`` seconds, so a continuously arriving stream
    cannot starve an older low-priority row forever.
    """

    def __init__(
        self,
        cost_fn: Callable[[Any], int],
        *,
        max_entries: int = 4096,
        aging_interval: float = 1.0,
        cost_store: StreamingCostStore | None = None,
        cost_backend: _DurableCostBackend | None = None,
        publish_batch_size: int = 64,
        telemetry_interval: float = 1.0,
        telemetry_source: str = "anydataset.streaming_cost",
    ) -> None:
        if not callable(cost_fn):
            raise TypeError("cost_fn must be callable.")
        if isinstance(max_entries, bool) or not isinstance(max_entries, int):
            raise TypeError("max_entries must be an integer.")
        if max_entries <= 0:
            raise ValueError("max_entries must be positive.")
        if isinstance(aging_interval, bool) or not isinstance(
            aging_interval, (int, float)
        ):
            raise TypeError("aging_interval must be a positive number.")
        if aging_interval <= 0:
            raise ValueError("aging_interval must be positive.")
        if isinstance(publish_batch_size, bool) or not isinstance(
            publish_batch_size, int
        ):
            raise TypeError("publish_batch_size must be an integer.")
        if publish_batch_size <= 0:
            raise ValueError("publish_batch_size must be positive.")
        if isinstance(telemetry_interval, bool) or not isinstance(
            telemetry_interval, (int, float)
        ):
            raise TypeError("telemetry_interval must be a non-negative number.")
        if telemetry_interval < 0:
            raise ValueError("telemetry_interval must be non-negative.")
        if not isinstance(telemetry_source, str) or not telemetry_source:
            raise TypeError("telemetry_source must be a non-empty string.")
        if cost_store is not None and (
            not callable(getattr(cost_store, "get_cost", None))
            or not callable(getattr(cost_store, "put_cost", None))
        ):
            raise TypeError("cost_store must provide get_cost() and put_cost().")
        if cost_store is not None and cost_backend is not None:
            raise TypeError("pass only one of cost_store and cost_backend.")
        if cost_backend is not None and (
            not callable(getattr(cost_backend, "get_cost", None))
            or not callable(getattr(cost_backend, "get_costs", None))
            or not callable(getattr(cost_backend, "put_cost", None))
            or not callable(getattr(cost_backend, "put_costs", None))
        ):
            raise TypeError(
                "cost_backend must provide get_cost(), get_costs(), "
                "put_cost(), and put_costs()."
            )
        self.cost_fn = cost_fn
        self.max_entries = max_entries
        self.aging_interval = float(aging_interval)
        self.cost_store = cost_store
        self.cost_backend = cost_backend
        self.publish_batch_size = publish_batch_size
        self.telemetry_interval = float(telemetry_interval)
        self.telemetry_source = telemetry_source
        self._entries: dict[int, _Entry] = {}
        self._sample_ids: dict[str, int] = {}
        self._expired_ids: OrderedDict[int, str] = OrderedDict()
        self._pending_order: deque[int] = deque()
        self._pending_heap: list[tuple[int, float, int, int]] = []
        self._ready_order: deque[int] = deque()
        self._next_index = 0
        self._evicted = 0
        self._started_at = time.monotonic()
        self._telemetry_last_emit = self._started_at
        self._telemetry_window_started = self._started_at
        self._telemetry_window_appended = 0
        self._telemetry_window_cache_hits = 0
        self._telemetry_window_cache_misses = 0
        self._telemetry_window_computed = 0
        self._telemetry_window_wait_count = 0
        self._telemetry_window_wait_seconds = 0.0
        self._telemetry_reload_ids: deque[str] = deque(maxlen=32)
        self._telemetry_dirty = False
        self._appended = 0
        self._cache_hits = 0
        self._cache_misses = 0
        self._reloads = 0
        self._computed = 0
        self._compute_seconds = 0.0
        self._wait_count = 0
        self._wait_seconds = 0.0
        self._condition = threading.Condition()
        self._telemetry_emit_lock = threading.Lock()
        self._closed = False
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="anydataset-streaming-cost",
            daemon=True,
        )
        self._worker.start()

    def __enter__(self) -> Self:
        self._ensure_open()
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def __len__(self) -> int:
        with self._condition:
            return len(self._entries)

    def append(
        self,
        sample_id: str,
        row: Any,
        *,
        priority: int = 0,
        timeout: float | None = None,
    ) -> int:
        """Append one row and return its monotonic source index."""

        _validate_sample_id(sample_id)
        priority = _priority(priority)
        deadline = _deadline(timeout)
        access: tuple[str, bool, int] | None = None
        with self._condition:
            self._ensure_open()
            if sample_id in self._sample_ids:
                raise ValueError(
                    f"duplicate retained streaming sample_id: {sample_id!r}"
                )
            while len(self._entries) >= self.max_entries:
                if self._evict_one_locked():
                    break
                remaining = _remaining(deadline)
                if remaining == 0.0:
                    raise StreamingQueueFull(
                        "streaming cost queue is full of pinned or in-flight rows"
                    )
                self._condition.wait(remaining)
                self._ensure_open()
            index, cache_hit = self._append_locked(sample_id, row, priority)
            access = (sample_id, cache_hit, index)
            self._condition.notify_all()
        assert access is not None
        self._record_accesses((access,))
        self._maybe_emit_telemetry()
        return index

    def append_many(
        self,
        rows: Iterable[tuple[str, Any]],
        *,
        priority: int = 0,
        timeout: float | None = None,
    ) -> tuple[int, ...]:
        """Append one producer chunk while amortizing queue synchronization.

        ``rows`` is consumed before acquiring the queue lock.  All entries use
        the same default priority; callers that need per-row priorities can
        use :meth:`append` for those rows.  The returned indexes preserve the
        input order.
        """

        raw_records = tuple(rows)
        if not raw_records:
            with self._condition:
                self._ensure_open()
            return ()
        priority = _priority(priority)
        records: list[tuple[str, Any]] = []
        seen: set[str] = set()
        for record in raw_records:
            try:
                sample_id, row = record
            except (TypeError, ValueError):
                raise TypeError("rows must contain (sample_id, row) pairs.") from None
            _validate_sample_id(sample_id)
            if sample_id in seen:
                raise ValueError(f"duplicate streaming sample_id: {sample_id!r}")
            seen.add(sample_id)
            records.append((sample_id, row))
        deadline = _deadline(timeout)
        stored_costs = self._lookup_stored_costs(tuple(seen))
        indexes: list[int] = []
        accesses: list[tuple[str, bool, int]] = []
        try:
            with self._condition:
                self._ensure_open()
                if any(sample_id in self._sample_ids for sample_id in seen):
                    duplicate = next(
                        sample_id for sample_id in seen if sample_id in self._sample_ids
                    )
                    raise ValueError(
                        f"duplicate retained streaming sample_id: {duplicate!r}"
                    )
                for position, (sample_id, row) in enumerate(records):
                    while len(self._entries) >= self.max_entries:
                        if self._evict_one_locked():
                            break
                        remaining = _remaining(deadline)
                        if remaining == 0.0:
                            raise StreamingQueueFull(
                                "streaming cost queue is full of pinned or in-flight rows"
                            )
                        # Wake the worker before waiting: a pending row may become
                        # ready and therefore evictable while this producer waits.
                        self._condition.notify()
                        self._condition.wait(remaining)
                        self._ensure_open()
                    index, cache_hit = self._append_locked(
                        sample_id,
                        row,
                        priority,
                        stored_cost=stored_costs.get(sample_id),
                    )
                    indexes.append(index)
                    accesses.append((sample_id, cache_hit, index))
                    if (
                        position == len(records) - 1
                        or len(self._entries) >= self.max_entries
                    ):
                        self._condition.notify()
                self._condition.notify_all()
        finally:
            if accesses:
                self._record_accesses(accesses)
            self._maybe_emit_telemetry()
        return tuple(indexes)

    def request(self, index: int, *, priority: int = 0) -> None:
        """Raise a pending row's priority without waiting for its cost."""

        with self._condition:
            entry = self._entry_locked(index)
            entry.priority = max(entry.priority, _priority(priority))
            entry.schedule_version += 1
            if entry.state == "pending":
                heapq.heappush(
                    self._pending_heap,
                    (-entry.priority, entry.enqueued_at, index, entry.schedule_version),
                )
            self._condition.notify_all()

    def get(
        self,
        index: int,
        *,
        timeout: float | None = None,
        priority: int = 0,
        cancel_event: threading.Event | None = None,
    ) -> int:
        """Wait for one cost, optionally raising its scheduling priority."""

        deadline = _deadline(timeout)
        priority = _priority(priority)
        wait_started: float | None = None
        try:
            with self._condition:
                entry = self._entry_locked(index)
                entry.priority = max(entry.priority, priority)
                while entry.state not in {"ready", "failed"}:
                    _check_cancel(cancel_event)
                    remaining = _remaining(deadline)
                    if remaining == 0.0:
                        raise TimeoutError(
                            f"timed out waiting for streaming cost index={index}"
                        )
                    if wait_started is None:
                        wait_started = time.perf_counter()
                    self._condition.wait(remaining)
                    self._ensure_open()
                if entry.state == "failed":
                    assert entry.error is not None
                    raise StreamingCostFailure(
                        entry.index, entry.sample_id, entry.error
                    )
                assert entry.cost is not None
                return entry.cost
        finally:
            if wait_started is not None:
                self._record_wait(time.perf_counter() - wait_started)
                self._maybe_emit_telemetry()

    def demand(
        self,
        index: int,
        *,
        timeout: float | None = None,
        priority: int = 0,
        cancel_event: threading.Event | None = None,
    ) -> int:
        """Wait for a streaming row's cost as an explicit demand.

        ``demand`` is the streaming-only scheduling surface.  ``get`` remains
        as the compact indexed lookup used by existing adapters.
        """

        return self.get(
            index,
            timeout=timeout,
            priority=priority,
            cancel_event=cancel_event,
        )

    def get_by_id(
        self,
        sample_id: str,
        *,
        timeout: float | None = None,
        priority: int = 0,
        cancel_event: threading.Event | None = None,
    ) -> int:
        """Read a cost by stable ID, including rows already evicted from RAM."""

        _validate_sample_id(sample_id)
        with self._condition:
            index = self._sample_ids.get(sample_id)
        if index is not None:
            return self.get(
                index,
                timeout=timeout,
                priority=priority,
                cancel_event=cancel_event,
            )
        if self.cost_backend is not None:
            stored = self.cost_backend.get_cost(sample_id)
        elif self.cost_store is not None:
            stored = self.cost_store.get_cost(sample_id)
        else:
            stored = None
        if stored is not None:
            _validate_cost(stored)
            return stored
        raise StreamingSampleExpired(-1, sample_id)

    def cost_for(
        self,
        index: int,
        row: Any = None,
        *,
        priority: int = 0,
    ) -> int:
        """Indexed-cost protocol with an optional scheduling priority."""

        del row
        return self.get(index, priority=priority)

    def wait_for(
        self,
        indexes: Sequence[int],
        *,
        timeout: float | None = None,
        priority: int = 0,
        cancel_event: threading.Event | None = None,
    ) -> dict[int, int]:
        """Wait for a bounded batch of source indexes."""

        normalized = tuple(indexes)
        for index in normalized:
            if isinstance(index, bool) or not isinstance(index, int):
                raise TypeError("streaming cost index must be an integer.")
        deadline = _deadline(timeout)
        selected_priority = _priority(priority)
        wait_started: float | None = None
        try:
            with self._condition:
                entries = []
                for index in normalized:
                    entry = self._entry_locked(index)
                    entry.priority = max(entry.priority, selected_priority)
                    if entry.state == "pending":
                        entry.schedule_version += 1
                        heapq.heappush(
                            self._pending_heap,
                            (
                                -entry.priority,
                                entry.enqueued_at,
                                entry.index,
                                entry.schedule_version,
                            ),
                        )
                    entries.append(entry)
                while True:
                    _check_cancel(cancel_event)
                    failed = next(
                        (entry for entry in entries if entry.state == "failed"),
                        None,
                    )
                    if failed is not None:
                        assert failed.error is not None
                        raise StreamingCostFailure(
                            failed.index, failed.sample_id, failed.error
                        )
                    if all(entry.state == "ready" for entry in entries):
                        return {entry.index: cast(int, entry.cost) for entry in entries}
                    remaining = _remaining(deadline)
                    if remaining == 0.0:
                        raise TimeoutError("timed out waiting for streaming costs")
                    if wait_started is None:
                        wait_started = time.perf_counter()
                    self._condition.wait(remaining)
                    self._ensure_open()
        finally:
            if wait_started is not None:
                self._record_wait(time.perf_counter() - wait_started)
                self._maybe_emit_telemetry()

    def demand_many(
        self,
        indexes: Sequence[int],
        *,
        timeout: float | None = None,
        priority: int = 0,
        cancel_event: threading.Event | None = None,
    ) -> dict[int, int]:
        """Wait for a batch of streaming demands with one shared deadline."""

        return self.wait_for(
            indexes,
            timeout=timeout,
            priority=priority,
            cancel_event=cancel_event,
        )

    def window(
        self, *, start: int | None = None, stop: int | None = None
    ) -> StreamingMapWindow:
        """Pin a map-style snapshot of the currently retained rows."""

        with self._condition:
            self._ensure_open()
            indexes = tuple(self._entries)
            selected = indexes[slice(start, stop)]
            for index in selected:
                self._entries[index].pins += 1
            return StreamingMapWindow(
                self,
                selected,
                entries=tuple(self._entries[index] for index in selected),
            )

    def status(self) -> StreamingCostStatus:
        with self._condition:
            states = [entry.state for entry in self._entries.values()]
            elapsed = max(0.0, time.monotonic() - self._started_at)
            compute_seconds = self._compute_seconds
            return StreamingCostStatus(
                next_index=self._next_index,
                retained=len(states),
                pending=states.count("pending"),
                computing=states.count("computing"),
                ready=states.count("ready"),
                failed=states.count("failed"),
                evicted=self._evicted,
                appended=self._appended,
                cache_hits=self._cache_hits,
                cache_misses=self._cache_misses,
                reloads=self._reloads,
                computed=self._computed,
                compute_seconds=compute_seconds,
                wait_count=self._wait_count,
                wait_seconds=self._wait_seconds,
                elapsed_seconds=elapsed,
                append_samples_per_second=(
                    self._appended / elapsed if elapsed > 0 else 0.0
                ),
                compute_samples_per_second=(
                    self._computed / compute_seconds if compute_seconds > 0 else 0.0
                ),
            )

    def close(self, *, wait: bool = True) -> None:
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._condition.notify_all()
        if wait:
            self._worker.join()
        self._maybe_emit_telemetry(force=True)

    def __del__(self) -> None:
        try:
            self.close(wait=False)
        except Exception:
            pass

    def _worker_loop(self) -> None:
        while True:
            with self._condition:
                while True:
                    if self._closed:
                        return
                    entry = self._select_pending_locked()
                    if entry is not None:
                        batch = [entry]
                        entry.state = "computing"
                        while len(batch) < self.publish_batch_size:
                            next_entry = self._select_pending_locked()
                            if next_entry is None:
                                break
                            next_entry.state = "computing"
                            batch.append(next_entry)
                        break
                    self._condition.wait()
            results: list[tuple[_Entry, int | None, BaseException | None]] = []
            publishable: list[tuple[str, int]] = []
            compute_seconds = 0.0
            for entry in batch:
                started = time.perf_counter()
                try:
                    cost = self.cost_fn(entry.row)
                    _validate_cost(cost)
                    error = None
                    publishable.append((entry.sample_id, cost))
                except BaseException as exc:
                    cost = None
                    error = exc
                compute_seconds += time.perf_counter() - started
                results.append((entry, cost, error))
            if self._has_cost_persistence and publishable:
                try:
                    self._persist_costs(publishable)
                except BaseException as exc:
                    results = [
                        (entry, cost, exc if error is None else error)
                        for entry, cost, error in results
                    ]
            if self.cost_backend is not None:
                record_failure = getattr(self.cost_backend, "record_failure", None)
                if callable(record_failure):
                    updated: list[tuple[_Entry, int | None, BaseException | None]] = []
                    for entry, cost, error in results:
                        if error is not None:
                            try:
                                record_failure(
                                    entry.sample_id,
                                    stage="cost_fn",
                                    error=error,
                                )
                            except BaseException as failure_error:
                                error = failure_error
                        updated.append((entry, cost, error))
                    results = updated
            with self._condition:
                self._computed += len(batch)
                self._compute_seconds += compute_seconds
                self._telemetry_window_computed += len(batch)
                self._telemetry_dirty = True
                for entry, cost, error in results:
                    # A computing entry is never evictable, but keep this
                    # guard so a future cancellation policy cannot publish
                    # into a recycled index.
                    current = self._entries.get(entry.index)
                    if current is not entry:
                        continue
                    if error is None:
                        entry.cost = cost
                        entry.state = "ready"
                    else:
                        entry.error = error
                        entry.state = "failed"
                    self._ready_order.append(entry.index)
                self._condition.notify_all()
            self._maybe_emit_telemetry()

    def _record_wait(self, seconds: float) -> None:
        with self._condition:
            self._wait_count += 1
            self._wait_seconds += max(0.0, seconds)
            self._telemetry_window_wait_count += 1
            self._telemetry_window_wait_seconds += max(0.0, seconds)
            self._telemetry_dirty = True

    def _record_accesses(self, accesses: Sequence[tuple[str, bool, int]]) -> None:
        """Persist append/cache classifications without blocking training on audit IO."""

        if not accesses:
            return
        target = self.cost_backend if self.cost_backend is not None else self.cost_store
        recorder = None if target is None else getattr(target, "record_accesses", None)
        if not callable(recorder):
            return
        try:
            recorder(accesses)
        except BaseException as error:
            # Access history is diagnostic metadata.  A full or unavailable
            # metadata slot must not turn a valid cost append into a failed
            # training sample.
            try:
                write_event(
                    self.telemetry_source,
                    "streaming_cost_access_history_error",
                    {
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "access_count": len(accesses),
                    },
                    level="WARNING",
                )
            except BaseException:
                pass

    def _maybe_emit_telemetry(self, *, force: bool = False) -> None:
        """Write a bounded summary event when the telemetry window is due."""

        with self._telemetry_emit_lock:
            now = time.monotonic()
            with self._condition:
                if not force and (
                    not self._telemetry_dirty
                    or now - self._telemetry_last_emit < self.telemetry_interval
                ):
                    return
                window_elapsed = max(0.0, now - self._telemetry_window_started)
                elapsed = max(0.0, now - self._started_at)
                cache_total = self._cache_hits + self._cache_misses
                states = [entry.state for entry in self._entries.values()]
                compute_seconds = self._compute_seconds
                fields: dict[str, object] = {
                    "final": force,
                    "cache_enabled": self._cache_enabled,
                    "cache_hit": self._telemetry_window_cache_hits > 0,
                    "cache_hits": self._cache_hits,
                    "cache_misses": self._cache_misses,
                    "cache_hit_ratio": (
                        self._cache_hits / cache_total if cache_total else 0.0
                    ),
                    "reloads": self._reloads,
                    "reload_sample_ids": list(self._telemetry_reload_ids),
                    "appended": self._appended,
                    "computed": self._computed,
                    "compute_seconds": compute_seconds,
                    "wait_count": self._wait_count,
                    "wait_seconds": self._wait_seconds,
                    "elapsed_seconds": elapsed,
                    "append_samples_per_second": (
                        self._appended / elapsed if elapsed > 0 else 0.0
                    ),
                    "compute_samples_per_second": (
                        self._computed / compute_seconds if compute_seconds > 0 else 0.0
                    ),
                    "batch_samples_per_second": (
                        self._telemetry_window_appended / window_elapsed
                        if window_elapsed > 0
                        else 0.0
                    ),
                    "batch_compute_samples_per_second": (
                        self._telemetry_window_computed / window_elapsed
                        if window_elapsed > 0
                        else 0.0
                    ),
                    "batch_cache_hits": self._telemetry_window_cache_hits,
                    "batch_cache_misses": self._telemetry_window_cache_misses,
                    "batch_wait_count": self._telemetry_window_wait_count,
                    "batch_wait_seconds": self._telemetry_window_wait_seconds,
                    "retained": len(states),
                    "pending": states.count("pending"),
                    "computing": states.count("computing"),
                    "ready": states.count("ready"),
                    "failed": states.count("failed"),
                    "evicted": self._evicted,
                }
                self._telemetry_last_emit = now
                self._telemetry_window_started = now
                self._telemetry_window_appended = 0
                self._telemetry_window_cache_hits = 0
                self._telemetry_window_cache_misses = 0
                self._telemetry_window_computed = 0
                self._telemetry_window_wait_count = 0
                self._telemetry_window_wait_seconds = 0.0
                self._telemetry_reload_ids.clear()
                self._telemetry_dirty = False
            try:
                write_event(
                    self.telemetry_source,
                    "streaming_cost_summary",
                    fields,
                )
            except BaseException:
                # Telemetry is deliberately best effort; the adapter remains
                # usable when the run-log filesystem is unavailable.
                pass

    @property
    def _cache_enabled(self) -> bool:
        return self.cost_store is not None or self.cost_backend is not None

    @property
    def _has_cost_persistence(self) -> bool:
        return self._cache_enabled

    def _lookup_stored_cost(self, sample_id: str) -> int | None:
        if self.cost_backend is not None:
            stored = self.cost_backend.get_cost(sample_id)
        elif self.cost_store is not None:
            stored = self.cost_store.get_cost(sample_id)
        else:
            stored = None
        if stored is not None:
            _validate_cost(stored)
        return stored

    def _lookup_stored_costs(self, sample_ids: Sequence[str]) -> dict[str, int]:
        if not sample_ids:
            return {}
        if self.cost_backend is not None:
            stored = self.cost_backend.get_costs(sample_ids)
        elif self.cost_store is not None:
            get_many = getattr(self.cost_store, "get_costs", None)
            if callable(get_many):
                stored = get_many(sample_ids)
            else:
                stored = {
                    sample_id: value
                    for sample_id in sample_ids
                    if (value := self.cost_store.get_cost(sample_id)) is not None
                }
        else:
            return {}
        if not isinstance(stored, dict):
            raise TypeError("cost backend get_costs() must return a dict.")
        for sample_id, cost in stored.items():
            _validate_sample_id(sample_id)
            _validate_cost(cost)
        return dict(stored)

    def _persist_costs(self, costs: Iterable[tuple[str, int]]) -> None:
        if self.cost_backend is not None:
            self.cost_backend.put_costs(costs)
            return
        if self.cost_store is None:
            return
        put_many = getattr(self.cost_store, "put_costs", None)
        if callable(put_many):
            put_many(costs)
            return
        for sample_id, cost in costs:
            self.cost_store.put_cost(sample_id, cost)

    def _append_locked(
        self,
        sample_id: str,
        row: Any,
        priority: int,
        *,
        stored_cost: int | None | object = _UNSET,
    ) -> tuple[int, bool]:
        index = self._next_index
        self._next_index += 1
        entry = _Entry(
            index=index,
            sample_id=sample_id,
            row=row,
            priority=priority,
            enqueued_at=time.monotonic(),
        )
        resolved_cost = (
            self._lookup_stored_cost(sample_id)
            if stored_cost is _UNSET
            else cast(int | None, stored_cost)
        )
        cache_hit = resolved_cost is not None
        if self._cache_enabled:
            self._appended += 1
            self._telemetry_window_appended += 1
            if cache_hit:
                self._cache_hits += 1
                self._reloads += 1
                self._telemetry_window_cache_hits += 1
                self._telemetry_reload_ids.append(sample_id)
            else:
                self._cache_misses += 1
                self._telemetry_window_cache_misses += 1
            self._telemetry_dirty = True
        else:
            self._appended += 1
            self._telemetry_window_appended += 1
            self._telemetry_dirty = True
        if resolved_cost is not None:
            entry.state = "ready"
            entry.cost = resolved_cost
        self._entries[index] = entry
        self._sample_ids[sample_id] = index
        if resolved_cost is None:
            self._pending_order.append(index)
            heapq.heappush(
                self._pending_heap,
                (-priority, entry.enqueued_at, index, entry.schedule_version),
            )
        else:
            self._ready_order.append(index)
        return index, cache_hit

    def _select_pending_locked(self) -> _Entry | None:
        """Select one pending row without scanning the retained queue."""

        while self._pending_order:
            index = self._pending_order[0]
            entry = self._entries.get(index)
            if entry is not None and entry.state == "pending":
                break
            self._pending_order.popleft()
        if not self._pending_order:
            return None
        now = time.monotonic()
        oldest = self._entries[self._pending_order[0]]
        oldest_score = oldest.priority + int(
            (now - oldest.enqueued_at) / self.aging_interval
        )
        while self._pending_heap:
            _negative_priority, _enqueued_at, index, version = self._pending_heap[0]
            candidate = self._entries.get(index)
            if (
                candidate is None
                or candidate.state != "pending"
                or candidate.schedule_version != version
            ):
                heapq.heappop(self._pending_heap)
                continue
            candidate_score = candidate.priority + int(
                (now - candidate.enqueued_at) / self.aging_interval
            )
            if oldest_score >= candidate_score:
                return oldest
            heapq.heappop(self._pending_heap)
            return candidate
        return oldest

    def _entry_locked(self, index: int) -> _Entry:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("streaming cost index must be an integer.")
        entry = self._entries.get(index)
        if entry is not None:
            return entry
        if index < self._next_index:
            sample_id = self._expired_ids.get(index, f"<evicted:{index}>")
            raise StreamingSampleExpired(index, sample_id)
        raise IndexError(f"streaming cost index out of range: {index}")

    def _evict_one_locked(self) -> bool:
        for _ in range(len(self._ready_order)):
            index = self._ready_order.popleft()
            entry = self._entries.get(index)
            if entry is None or entry.state not in {"ready", "failed"}:
                continue
            if entry.pins:
                self._ready_order.append(index)
                continue
            del self._entries[index]
            self._sample_ids.pop(entry.sample_id, None)
            self._expired_ids[index] = entry.sample_id
            while len(self._expired_ids) > self.max_entries:
                self._expired_ids.popitem(last=False)
            self._evicted += 1
            return True
        return False

    def _release(self, indexes: Sequence[int]) -> None:
        with self._condition:
            for index in indexes:
                entry = self._entries.get(index)
                if entry is not None and entry.pins > 0:
                    entry.pins -= 1
            self._condition.notify_all()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("streaming cost adapter is closed")


class StreamingMapWindow:
    """Pinned map-style view used by a loader while a stream keeps advancing."""

    def __init__(
        self,
        owner: StreamingCostAdapter,
        indexes: Sequence[int],
        *,
        entries: Sequence[_Entry] | None = None,
    ) -> None:
        self._owner = owner
        self._indexes = tuple(indexes)
        self._entry_cache = None if entries is None else tuple(entries)
        self._closed = False

    def __len__(self) -> int:
        return len(self._indexes)

    def __getitem__(self, index: int) -> Any:
        return self._entry(index).row

    def cost_row(self, index: int) -> Any:
        return self._entry(index).row

    def refresh(self) -> None:
        """A window is a fixed snapshot; the stream owner opens the next one."""

        return None

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        if not shuffle:
            yield contiguous_rank_range(len(self), num_replicas, rank)
            return
        yield from rank_local_shuffle_groups(
            index_groups(len(self), 4096),
            sample_count=len(self),
            shuffle=True,
            seed=seed,
            epoch=epoch,
            num_replicas=num_replicas,
            rank=rank,
        )

    def sample_id(self, index: int) -> str:
        return self._entry(index).sample_id

    def global_index(self, index: int) -> int:
        return self._entry(index).index

    def get(
        self,
        index: int,
        *,
        timeout: float | None = None,
        priority: int = 0,
        cancel_event: threading.Event | None = None,
    ) -> int:
        return self._owner.get(
            self.global_index(index),
            timeout=timeout,
            priority=priority,
            cancel_event=cancel_event,
        )

    def demand(
        self,
        index: int,
        *,
        timeout: float | None = None,
        priority: int = 0,
        cancel_event: threading.Event | None = None,
    ) -> int:
        """Wait for a local streaming demand with explicit priority."""

        return self.get(
            index,
            timeout=timeout,
            priority=priority,
            cancel_event=cancel_event,
        )

    def cost_for(
        self,
        index: int,
        row: Any = None,
        *,
        priority: int = 0,
    ) -> int:
        """Indexed-cost protocol with an explicit scheduling priority."""

        del row
        return self.get(index, priority=priority)

    def wait_for(
        self,
        indexes: Sequence[int],
        *,
        timeout: float | None = None,
        priority: int = 0,
        cancel_event: threading.Event | None = None,
    ) -> dict[int, int]:
        local_indexes = tuple(indexes)
        global_indexes = tuple(self.global_index(index) for index in local_indexes)
        values = self._owner.wait_for(
            global_indexes,
            timeout=timeout,
            priority=priority,
            cancel_event=cancel_event,
        )
        return {
            local_index: values[global_index]
            for local_index, global_index in zip(
                local_indexes, global_indexes, strict=True
            )
        }

    def demand_many(
        self,
        indexes: Sequence[int],
        *,
        timeout: float | None = None,
        priority: int = 0,
        cancel_event: threading.Event | None = None,
    ) -> dict[int, int]:
        """Wait for local streaming demands with one shared deadline."""

        return self.wait_for(
            indexes,
            timeout=timeout,
            priority=priority,
            cancel_event=cancel_event,
        )

    def _wait_for_cancelable(
        self,
        indexes: Sequence[int],
        *,
        timeout: float | None = None,
        cancel_event: threading.Event,
    ) -> dict[int, int]:
        return self.wait_for(indexes, timeout=timeout, cancel_event=cancel_event)

    def ready(self, sample_count: int) -> bool:
        if sample_count < 0:
            raise ValueError("sample_count must be non-negative.")
        if sample_count > len(self):
            return False
        try:
            return all(
                self.get(index, timeout=0.0) is not None
                for index in range(sample_count)
            )
        except (TimeoutError, StreamingCostFailure):
            return False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._owner._release(self._indexes)

    def __enter__(self) -> Self:
        if self._closed:
            raise RuntimeError("streaming map window is closed")
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _entry(self, index: int) -> _Entry:
        if self._closed:
            raise RuntimeError("streaming map window is closed")
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("streaming map index must be an integer.")
        position = index + len(self._indexes) if index < 0 else index
        if position < 0 or position >= len(self._indexes):
            raise IndexError("streaming map index out of range")
        if self._entry_cache is not None:
            return self._entry_cache[position]
        with self._owner._condition:
            entry = self._owner._entries.get(self._indexes[position])
            if entry is None:
                sample_id = self._owner._expired_ids.get(
                    self._indexes[position],
                    f"<evicted:{self._indexes[position]}>",
                )
                raise StreamingSampleExpired(self._indexes[position], sample_id)
            return entry


def _validate_sample_id(value: str) -> None:
    if not isinstance(value, str) or not value:
        raise TypeError("streaming sample_id must be a non-empty string.")


def _priority(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("priority must be an integer.")
    if value < 0:
        raise ValueError("priority must be non-negative.")
    return value


def _validate_cost(value: int | None) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("streaming cost must be an integer.")
    if value <= 0:
        raise ValueError("streaming cost must be positive.")


def _deadline(timeout: float | None) -> float | None:
    if timeout is None:
        return None
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise TypeError("timeout must be a non-negative number or None.")
    if timeout < 0:
        raise ValueError("timeout must be non-negative.")
    return time.monotonic() + float(timeout)


def _remaining(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    return max(0.0, deadline - time.monotonic())


def _check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("streaming cost wait was cancelled")


__all__ = [
    "StreamingCostAdapter",
    "StreamingCostError",
    "StreamingCostFailure",
    "StreamingCostStatus",
    "StreamingMapWindow",
    "StreamingQueueFull",
    "StreamingSampleExpired",
]
