"""Cost-aware batching for map-style dataset inputs.

The planner is a consumer of index-level costs.  When a cost source exposes
the reader protocol, it waits for batches of durable values and reports a
rank-local consumption watermark; it never starts or feeds a producer.
"""

from __future__ import annotations

import operator
import random
import time
import warnings
from bisect import bisect_left
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice
from math import isfinite
from threading import Event, RLock
from typing import (
    Any,
    Literal,
    Optional,
    Protocol,
    SupportsIndex,
    cast,
    overload,
    runtime_checkable,
)
from torch.utils.data import Dataset, Sampler

from ._ddp import (
    debug_plans_enabled,
    log_debug_plan,
    rank,
    synchronized_plans,
)
from ._map_style import _BatchDataset
from .audit import (
    AuditSink,
    AuditedDataLoader,
    BatchReporter,
    _use_audit_sink,
    audit_event,
    audit_flush,
    validate_dataloader_cost_producer_fork,
)
from .._runtime.logging import write_warning
from .cost import (
    CostBucketError,
    CostProducerCancelled,
    CostReader,
    CostSpec,
    _write_cost_diagnostic,
)


_CostFn = Callable[[Any], int] | CostSpec
_Costs = Optional[Sequence[int]]
_DistributedPlanSync = Literal["epoch", "window"]
CostAggregation = Literal["sum", "padded_max"]
_MAX_CALLABLE_COST_CACHE = 4096
# A plain iterable only exposes values in arrival order.  Looking up a later
# index therefore requires advancing the iterator through the missing prefix.
# Keep that implicit catch-up bounded so an accidentally shuffled/sparse index
# stream cannot turn the first batch into a scan of an arbitrarily large cost
# iterable.  Callers that need unrestricted random access should provide a
# ``Sequence`` (or a callable/indexed ``CostSource``) instead.
_MAX_ITERABLE_COST_CATCH_UP = 4096
_LENGTH_BUCKET_CONFIG_VERSION = "v1"


@runtime_checkable
class _IndexGroupSampler(Protocol):
    """Optional sampler contract for preserving source-local batch boundaries."""

    def index_groups(self) -> Iterator[Sequence[int]]: ...


@runtime_checkable
class _IndexedCostSource(Protocol):
    """Cost source that can use the stable dataset index for cache lookup."""

    def cost_for(self, index: int, row: Any) -> int: ...


_CostSource = _IndexedCostSource | CostReader


def _is_indexed_cost_source(value: object) -> bool:
    """Recognize both the legacy ``cost_for`` and strict reader surfaces."""

    # ``Mapping.get`` is a container lookup, not the indexed cost protocol.
    # Keep mappings on the normal iterable/sequence path instead of trying to
    # coerce a missing key's ``None`` into an integer cost.
    if isinstance(value, Mapping):
        return False
    return (
        isinstance(value, _IndexedCostSource)
        or callable(getattr(value, "get", None))
        or callable(getattr(value, "cost_for", None))
    )


def _is_reader_cost_source(value: object) -> bool:
    """Return whether ``value`` exposes the strict read-only ``get`` API.

    ``cost_for(index, row)`` is an older producer-capable protocol.  It is
    intentionally kept separate from a reader so a source that only exposes
    ``cost_for`` cannot accidentally be treated as a consumer-only surface.
    In particular, reader paths must never synthesize a row from the dataset.
    """

    return not isinstance(value, Mapping) and callable(getattr(value, "get", None))


@dataclass(frozen=True)
class CostBatching:
    """Dataset-independent options for cost-aware batch planning.

    ``drop_oversized`` is intentionally opt-in: strict mode surfaces a cost
    or budget mismatch, while drop mode warns and emits a sparse sample
    sequence for callers that explicitly accept missing samples.
    """

    cost_aggregation: CostAggregation = "sum"
    planning_window: int = 256
    max_padding_ratio: float = 0.2
    # False: pack freely from the planning window (starvation is fine).
    # True: pack a contiguous arrival-order prefix (materializer prefix progress).
    # Both maximize effective sample cost within the hard budget.
    ordered: bool = False
    # By default an oversized sample is a configuration/data error.  Callers
    # that can tolerate sparse output may explicitly opt into warning+drop.
    drop_oversized: bool = False

    def __post_init__(self) -> None:
        _cost_aggregation(self.cost_aggregation)
        _positive_int("planning_window", self.planning_window)
        _non_negative_float("max_padding_ratio", self.max_padding_ratio)
        if not isinstance(self.ordered, bool):
            raise TypeError("ordered must be a bool.")
        if not isinstance(self.drop_oversized, bool):
            raise TypeError("drop_oversized must be a bool.")

    def fields(self) -> dict[str, object]:
        """Return JSON-compatible planner configuration fields."""

        return {
            "cost_aggregation": self.cost_aggregation,
            "planning_window": self.planning_window,
            "max_padding_ratio": self.max_padding_ratio,
            "ordered": self.ordered,
            "drop_oversized": self.drop_oversized,
        }


@dataclass(frozen=True)
class LengthBucketOrder:
    """Bounded sortish ordering for variable-length samples.

    Each rank-local index stream is split into ``pool_size`` samples, sorted by
    their published indexed cost in descending order, and then handed to the
    normal budget planner.  This is deliberately bounded: it never scans the
    complete dataset just to order the first batch.  A CostReader wait covers
    each whole pool, so bucketing never invokes ``cost_row``/``cost_fn`` or
    opens a second producer lane.
    """

    pool_size: int = 2048
    shuffle_ties: bool = True
    prefetch_pools: int = 1

    def __post_init__(self) -> None:
        _positive_int("length_bucket.pool_size", self.pool_size)
        if not isinstance(self.shuffle_ties, bool):
            raise TypeError("length_bucket.shuffle_ties must be a bool.")
        _positive_int("length_bucket.prefetch_pools", self.prefetch_pools)

    def fields(self) -> dict[str, object]:
        """Return JSON-compatible ordering configuration fields."""

        return {
            "pool_size": self.pool_size,
            "shuffle_ties": self.shuffle_ties,
            "prefetch_pools": self.prefetch_pools,
        }


class _CallableCosts(Sequence[int]):
    def __init__(self, dataset: _BatchDataset, cost_fn: _CostFn | _CostSource) -> None:
        self.dataset = dataset
        self.cost_fn = cost_fn
        self._sample_count = len(dataset)
        self._cache: OrderedDict[int, int] = OrderedDict()
        self._lock = RLock()
        # A CostReader is deliberately not bound to the dataset.  Binding a
        # ``cost_row`` callback here used to create a loader-owned producer;
        # the explicit CostProducer now owns that callback and may outlive any
        # number of loaders.  Keep all reader interaction on the read-only
        # methods below.
        self._consumed_watermark = -1

    def __len__(self) -> int:
        return self._sample_count

    @property
    def prefetch_window(self) -> int:
        """Return a legacy lookahead hint (never used for production).

        This property remains readable for third-party ``CostSource``
        implementations, but the planner no longer submits per-index
        prefetch requests.  Whole-shard production is an explicit lifecycle
        owned by :class:`CostProducer`.
        """

        value = getattr(self.cost_fn, "prefetch_window", 0)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise TypeError("indexed cost source prefetch_window must be non-negative.")
        return value

    @property
    def prefetch_supported(self) -> bool:
        """Return whether a legacy source exposes a prefetch method.

        The value is retained for source compatibility and diagnostics only;
        no planner path calls :meth:`prefetch_indexes` anymore.
        """

        prefetch = getattr(self.cost_fn, "prefetch_indexes", None)
        if not callable(prefetch):
            return False
        # Some indexed sources expose the method unconditionally but only
        # enable it when constructed with a producer callback.  Preserve the
        # historical default for custom sources that do not expose this flag.
        return bool(getattr(self.cost_fn, "prefetch_enabled", True))

    def prefetch_indexes(self, indexes: Iterable[int]) -> int:
        """Compatibility shim for old callers.

        New planners must not use a demand lane.  Calling this method directly
        is therefore rejected instead of silently starting producer work.
        """

        del indexes
        raise RuntimeError(
            "per-index cost prefetch is not supported; start an explicit "
            "CostProducer for the rank-local shard"
        )

    @property
    def reader_supported(self) -> bool:
        """Whether this source exposes the consumer-only reader protocol."""

        return _is_reader_cost_source(self.cost_fn) and callable(
            getattr(self.cost_fn, "wait_for", None)
        )

    @property
    def cancelable_reader_supported(self) -> bool:
        """Whether a bucket wait can be interrupted without closing the reader."""

        return self.reader_supported and callable(
            getattr(self.cost_fn, "_wait_for_cancelable", None)
        )

    def wait_for(
        self,
        indexes: Iterable[int],
        *,
        timeout: float | None = None,
        cancel_event: Event | None = None,
    ) -> None:
        """Wait for a batch of durable costs without computing any row.

        A reader may implement ``wait_for`` to coalesce manifest polling or an
        IPC completion notification.  The method is intentionally called once
        per planner window (or bucket pool), never once per index.
        """

        values = tuple(operator.index(index) for index in indexes)
        if not values:
            return
        wait_for = getattr(self.cost_fn, "wait_for", None)
        if not callable(wait_for):
            # A minimal reader may only expose ``get``.  Looking up each value
            # still remains read-only; no cost callback is available here.
            for index in values:
                self._reader_get(index, timeout=timeout)
            return
        typed_wait = cast(Callable[..., object], wait_for)
        # Built-in manifest readers expose a private cancel-aware hook.  Keep
        # the public compatibility protocol permissive for third-party
        # readers that only accept ``timeout``.
        cancelable = getattr(self.cost_fn, "_wait_for_cancelable", None)
        if cancel_event is not None and callable(cancelable):
            typed_cancelable = cast(Callable[..., object], cancelable)
            typed_cancelable(values, timeout=timeout, cancel_event=cancel_event)
        elif cancel_event is not None:
            raise TypeError(
                "asynchronous length bucketing requires a cancel-aware cost "
                "reader; use CostReader/ManifestCostSource or provide "
                "_wait_for_cancelable(indexes, timeout=..., cancel_event=...)"
            )
        else:
            typed_wait(values, timeout=timeout)

    def declare_epoch(self, epoch: int, *, order_id: str, seed: int) -> None:
        """Declare read-side epoch/order state when the reader supports it."""

        declare = getattr(self.cost_fn, "declare_epoch", None)
        if not callable(declare):
            return
        typed_declare = cast(Callable[..., object], declare)
        typed_declare(epoch, order_id=order_id, seed=seed)

    def report_consumed(self, watermark: int) -> None:
        """Publish a monotonic consumer watermark to the reader."""

        resolved = operator.index(watermark)
        if resolved < self._consumed_watermark:
            return
        report = getattr(self.cost_fn, "report_consumed", None)
        if callable(report):
            typed_report = cast(Callable[[int], object], report)
            typed_report(resolved)
        self._consumed_watermark = resolved

    def report_consumed_indexes(self, indexes: Iterable[int]) -> None:
        """Report the exact indexes handed to the DataLoader.

        This keeps shuffled and bucketed consumption from being mistaken for
        a contiguous prefix.  Older reader implementations only expose the
        integer watermark API, so they receive the historical high-water
        fallback.
        """

        values = tuple(operator.index(index) for index in indexes)
        if not values:
            return
        resolved = max(values) + 1
        report_indexes = getattr(self.cost_fn, "report_consumed_indexes", None)
        if callable(report_indexes):
            cast(Callable[[Iterable[int]], object], report_indexes)(values)
            if resolved > self._consumed_watermark:
                self._consumed_watermark = resolved
            return
        self.report_consumed(resolved)

    def _reader_get(self, index: int, *, timeout: float | None = None) -> int:
        """Read one cost from a consumer-only indexed source."""

        getter = getattr(self.cost_fn, "get", None)
        if not callable(getter):
            raise TypeError(
                "strict indexed cost readers must expose get(index); "
                "a cost_for-only source is producer-capable and cannot use "
                "the reader path"
            )
        typed_get = cast(Callable[..., SupportsIndex], getter)
        if timeout is None:
            value = typed_get(index)
        else:
            value = typed_get(index, timeout=timeout)
        return operator.index(value)

    @property
    def readiness_supported(self) -> bool:
        """Return whether the indexed source exposes durable completeness."""

        return callable(getattr(self.cost_fn, "ready", None))

    def ready(self, sample_count: int) -> bool:
        """Return one source's durable readiness for the current dataset."""

        ready = getattr(self.cost_fn, "ready", None)
        if not callable(ready):
            return True
        typed_ready = cast(Callable[[int], bool], ready)
        value = typed_ready(sample_count)
        if not isinstance(value, bool):
            raise TypeError("indexed cost source ready() must return a bool.")
        return value

    @overload
    def __getitem__(self, index: int) -> int: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[int]: ...

    def __getitem__(self, index: int | slice) -> int | Sequence[int]:
        with self._lock:
            if isinstance(index, slice):
                return tuple(
                    self[offset] for offset in range(*index.indices(len(self)))
                )
            resolved = operator.index(index)
            if resolved < 0:
                resolved += len(self)
            if resolved < 0 or resolved >= len(self):
                raise IndexError("cost index out of range.")
            if _is_reader_cost_source(self.cost_fn):
                # Reader-backed values are cheap durable lookups, and their
                # identity/manifest generation can change independently of
                # this planner object (for example after a producer restart
                # or an explicit shard replacement).  Do not let the
                # planner's callable-cost LRU turn a later reader miss or
                # generation change into a stale in-memory hit.
                return self._reader_get(resolved)
            cached = self._cache.get(resolved)
            if cached is None:
                if _is_indexed_cost_source(self.cost_fn):
                    # Keep the legacy indexed ``cost_for`` protocol explicit:
                    # it is not a reader and may request the dataset's
                    # declared lightweight cost row.  Crucially this branch
                    # is never reached for a source exposing ``get``.
                    row = (
                        self.dataset.cost_row(resolved)
                        if bool(getattr(self.cost_fn, "cost_row_required", True))
                        else None
                    )
                    indexed = cast(_IndexedCostSource, self.cost_fn)
                    cached = operator.index(indexed.cost_for(resolved, row))
                else:
                    row = self.dataset.cost_row(resolved)
                    # ``_is_indexed_cost_source`` is a structural runtime
                    # check, so basedpyright cannot narrow the remaining
                    # union to a plain callable on its own.  The branch is
                    # only reachable for the callable form accepted by
                    # ``_costs``; keep that contract explicit for static
                    # checkers as well.
                    typed_cost_fn = cast(Callable[[Any], int], self.cost_fn)
                    cached = operator.index(typed_cost_fn(row))
                self._cache[resolved] = cached
                if len(self._cache) > _MAX_CALLABLE_COST_CACHE:
                    self._cache.popitem(last=False)
            else:
                self._cache.move_to_end(resolved)
            return cached

    def advance(self, sample_count: int) -> None:
        """Expose an appended suffix without recomputing stable prefix costs."""

        with self._lock:
            current = _non_negative_int("sample_count", sample_count)
            if current < self._sample_count:
                raise ValueError(
                    "callable costs cannot shrink with an append-only dataset."
                )
            self._sample_count = current

class _IterableCosts(Sequence[int]):
    """Lazily expose a one-pass iterable as an indexable cost sequence.

    Cost metadata is conventionally supplied in global dataset-index order,
    but accepting an arbitrary ``Iterable`` historically forced ``tuple()`` at
    loader construction.  That made building a loader block on every cost row.
    This adapter retains only the prefix requested by the planner and reuses it
    on subsequent epochs.  A bounded catch-up guard protects the foreground
    path when a shuffled or sparse sampler asks for a far-away unseen index;
    such workloads need a random-access ``Sequence`` or callable source.
    """

    def __init__(self, source: Iterable[int], sample_count: int) -> None:
        # Do not even initialize a potentially expensive custom iterable at
        # loader construction.  ``iter(source)`` is deferred until the first
        # cost lookup (or final exact-length validation).
        self._source_input = source
        self._source: Iterator[int] | None = None
        self._sample_count = _non_negative_int("sample_count", sample_count)
        self._values: list[int] = []
        self._source_exhausted = False
        self._validated = False
        self._lock = RLock()

    def __len__(self) -> int:
        return self._sample_count

    @property
    def consumed(self) -> int:
        """Return the number of source values consumed so far (diagnostics)."""

        with self._lock:
            return len(self._values)

    @overload
    def __getitem__(self, index: int) -> int: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[int]: ...

    def __getitem__(self, index: int | slice) -> int | Sequence[int]:
        with self._lock:
            if isinstance(index, slice):
                return tuple(
                    self[offset] for offset in range(*index.indices(len(self)))
                )
            resolved = operator.index(index)
            if resolved < 0:
                resolved += len(self)
            if resolved < 0 or resolved >= len(self):
                raise IndexError("cost index out of range.")
            self._ensure(resolved)
            return self._values[resolved]

    def validate_complete(self) -> None:
        """Validate that the iterable has exactly the dataset's cost count.

        Validation is deliberately deferred until the planner reaches the end
        of an epoch.  It may consume at most one additional source value to
        detect an overlong iterable; it is never called while yielding an
        intermediate batch.
        """

        with self._lock:
            if self._validated:
                return
            if self._sample_count == 0:
                # There is no requested index that can prove an empty source
                # is finite.  Avoid touching a potentially blocking iterator
                # merely to probe for an extra value.
                self._validated = True
                return
            if len(self._values) < self._sample_count:
                # A custom sampler may intentionally cover only a subset of
                # the dataset.  Without observing ``StopIteration`` there is
                # no evidence that the source is short, so leave validation
                # deferred until a later epoch requests the missing prefix.
                if self._source_exhausted:
                    raise ValueError("costs and dataset must have equal length.")
                return
            if not self._source_exhausted:
                try:
                    next(self._iterator())
                except StopIteration:
                    self._source_exhausted = True
                else:
                    raise ValueError("costs and dataset must have equal length.")
            self._validated = True

    def _ensure(self, index: int) -> None:
        missing = index + 1 - len(self._values)
        if missing <= 0:
            return
        if missing > _MAX_ITERABLE_COST_CATCH_UP:
            raise RuntimeError(
                "plain iterable costs cannot satisfy a far-away index lookup "
                f"(index={index}, uncached={missing}); provide a Sequence, "
                "callable, or indexed CostSource to avoid an implicit scan."
            )
        while len(self._values) <= index:
            if self._source_exhausted:
                raise ValueError("costs and dataset must have equal length.")
            try:
                value = next(self._iterator())
            except StopIteration as error:
                self._source_exhausted = True
                raise ValueError("costs and dataset must have equal length.") from error
            self._values.append(value)

    def _iterator(self) -> Iterator[int]:
        source = self._source
        if source is None:
            source = iter(self._source_input)
            self._source = source
        return source


@dataclass(frozen=True)
class _Record:
    index: int
    cost: int


@dataclass(frozen=True)
class _PendingRecord:
    arrival: int
    record: _Record


@dataclass(frozen=True)
class _Plan:
    records: tuple[_Record, ...]
    cost: int


@dataclass(frozen=True)
class _Candidate:
    records: tuple[_PendingRecord, ...]
    cost: int
    padding_ratio: float
    arrival: int


@dataclass(frozen=True)
class _CandidateRange:
    start: int
    stop: int
    cost: int
    padding_ratio: float
    arrival: int


class _DatasetSampler(Sampler[int]):
    """Expose dataset-owned rank-local ordering through PyTorch's sampler contract."""

    def __init__(self, batch_sampler: _BatchSampler) -> None:
        self.batch_sampler = batch_sampler

    def __iter__(self) -> Iterator[int]:
        for indexes in self.batch_sampler._dataset_index_groups():
            yield from indexes

    def set_epoch(self, epoch: int) -> None:
        self.batch_sampler.epoch = _non_negative_int("epoch", epoch)


class _BatchSampler(Sampler[list[int]]):
    """Plan memory-bounded batches and balance their compute across ranks."""

    def __init__(
        self,
        dataset: _BatchDataset,
        *,
        costs: None | Iterable[int] | _CostFn | _CostSource,
        max_batch_memory: int,
        cost_aggregation: CostAggregation = "sum",
        sampler: Sampler[int] | None,
        shuffle: bool,
        seed: int,
        epoch: int,
        planning_window: int = 256,
        distributed_plan_window: int = 32,
        # Windowed DDP planning uses an explicit planner process group; never
        # silently fall back to full-epoch materialization on the model group.
        distributed_plan_sync: _DistributedPlanSync = "window",
        planner_process_group: object | None = None,
        locality_window: int | None = None,
        max_batch_samples: int | None = None,
        length_bucket: LengthBucketOrder | None = None,
        max_padding_ratio: float = 0.2,
        ordered: bool = False,
        drop_oversized: bool = False,
        drop_distributed_tail: bool = True,
        plan_observer: Callable[[Sequence[int], Sequence[int], int, int], None]
        | None = None,
        audit_name: str | None = None,
        audit_sink: AuditSink | None = None,
    ) -> None:
        if not isinstance(dataset, _BatchDataset):
            raise TypeError("dataset must be a MapStyleABC.")
        self.dataset = dataset
        self.cost_aggregation: CostAggregation = _cost_aggregation(cost_aggregation)
        self.costs = _costs(costs, dataset=dataset, sample_count=len(dataset))
        self.max_batch_memory = _positive_int("max_batch_memory", max_batch_memory)
        self._source_sampler = sampler
        if not isinstance(shuffle, bool):
            raise TypeError("shuffle must be a bool.")
        self.shuffle = shuffle
        self.seed = _int("seed", seed)
        self.epoch = _non_negative_int("epoch", epoch)
        self.planning_window = _positive_int("planning_window", planning_window)
        self.distributed_plan_window = _positive_int(
            "distributed_plan_window", distributed_plan_window
        )
        self.distributed_plan_sync: _DistributedPlanSync = _distributed_plan_sync(
            distributed_plan_sync
        )
        self.planner_process_group = planner_process_group
        self.locality_window = (
            None
            if locality_window is None
            else _positive_int("locality_window", locality_window)
        )
        self.max_batch_samples = (
            None
            if max_batch_samples is None
            else _positive_int("max_batch_samples", max_batch_samples)
        )
        if length_bucket is not None and not isinstance(
            length_bucket, LengthBucketOrder
        ):
            raise TypeError("length_bucket must be a LengthBucketOrder or None.")
        if length_bucket is not None and self.costs is None:
            raise ValueError("length_bucket requires explicit costs.")
        if length_bucket is not None and isinstance(self.costs, _CallableCosts):
            if not self.costs.reader_supported:
                raise TypeError(
                    "length_bucket does not execute foreground cost callbacks; "
                    "pass precomputed costs or an explicit CostReader"
                )
            if not self.costs.cancelable_reader_supported:
                raise TypeError(
                    "length_bucket requires a cancel-aware CostReader so closing "
                    "the bucket cannot block on an uninterruptible reader wait"
                )
        self.length_bucket = length_bucket
        self.max_padding_ratio = _non_negative_float(
            "max_padding_ratio", max_padding_ratio
        )
        if not isinstance(ordered, bool):
            raise TypeError("ordered must be a bool.")
        self.ordered = ordered
        if not isinstance(drop_oversized, bool):
            raise TypeError("drop_oversized must be a bool.")
        self.drop_oversized = drop_oversized
        if not isinstance(drop_distributed_tail, bool):
            raise TypeError("drop_distributed_tail must be a bool.")
        if plan_observer is not None and not callable(plan_observer):
            raise TypeError("plan_observer must be callable or None.")
        self.drop_distributed_tail = drop_distributed_tail
        self.plan_observer = plan_observer
        self.audit_name = audit_name
        self.audit_sink = audit_sink
        self._audit_iteration = 0
        self.sampler: Sampler[int] = (
            sampler if sampler is not None else _DatasetSampler(self)
        )

    def __iter__(self) -> Iterator[list[int]]:
        iteration = self._audit_iteration
        self._audit_iteration += 1
        planner_operation_id = (
            f"{self.audit_name or type(self.dataset).__qualname__}:epoch:{self.epoch}"
            f":iteration:{iteration}"
        )
        common = {
            "dataloader": self.audit_name,
            "planner": "cost_batching",
            "planner_operation_id": planner_operation_id,
            "epoch": self.epoch,
            "iteration": iteration,
            "cost_aggregation": self.cost_aggregation,
            "max_batch_memory": self.max_batch_memory,
            "planning_window": self.planning_window,
            "distributed_plan_window": self.distributed_plan_window,
            "distributed_plan_sync": self.distributed_plan_sync,
            "planner_process_group": (
                "configured" if self.planner_process_group is not None else None
            ),
            "shuffle": self.shuffle,
            "ordered": self.ordered,
        }
        audit_event(
            "planner_iterator_opened",
            sink=self.audit_sink,
            operation_id=planner_operation_id,
            status="opened",
            execution_scope="metadata",
            blocks_train_loop=False,
            **common,
        )
        planned_batches = 0
        planned_samples = 0
        plan_sequence = 0
        sample_count: int | None = None
        synchronized: Iterator[_Plan] | None = None
        try:
            while True:
                operation_id = f"{planner_operation_id}:batch:{plan_sequence}"
                planner_started = time.perf_counter_ns()
                audit_event(
                    "planner_batch_start",
                    sink=self.audit_sink,
                    operation_id=operation_id,
                    plan_sequence=plan_sequence,
                    execution_scope="foreground",
                    blocks_train_loop=True,
                    **common,
                )
                try:
                    if synchronized is None:
                        plan_audit_fields: dict[str, object] = {
                            "epoch": self.epoch,
                            "iteration": iteration,
                            "sample_count": sample_count,
                            "cost_aggregation": self.cost_aggregation,
                            "planning_window": self.planning_window,
                            "distributed_plan_window": self.distributed_plan_window,
                            "distributed_plan_sync": self.distributed_plan_sync,
                            "planner_process_group": (
                                "configured"
                                if self.planner_process_group is not None
                                else None
                            ),
                        }

                        def setup_and_iter_plans() -> Iterator[_Plan]:
                            nonlocal sample_count
                            with _use_audit_sink(self.audit_sink):
                                previous_length = len(self.dataset)
                                growth = self.dataset.refresh()
                                sample_count = len(self.dataset)
                            if growth is not None and (
                                growth.previous_length != previous_length
                                or growth.current_length != sample_count
                            ):
                                raise RuntimeError(
                                    "dataset refresh returned inconsistent growth "
                                    "lengths."
                                )
                            self._advance_costs(sample_count)
                            # Epoch/order declarations are read-side metadata.  A
                            # CostProducer is started by the orchestrator and is
                            # intentionally never created or nudged here.
                            self._declare_cost_epoch()
                            plan_audit_fields["sample_count"] = sample_count
                            yield from self._iter_plans()

                        def observe_accepted_plan(plan: _Plan) -> None:
                            observer = self.plan_observer
                            if observer is None:
                                return
                            indexes = tuple(record.index for record in plan.records)
                            observer(
                                indexes,
                                tuple(record.cost for record in plan.records),
                                (
                                    plan.cost
                                    if self.cost_aggregation == "sum"
                                    else _padded_plan_cost(plan)
                                ),
                                self.max_batch_memory,
                            )

                        # Setup is deliberately deferred into the generator
                        # consumed by ``synchronized_plans``. Its existing first
                        # count collective then transports a rank-local setup
                        # failure without adding another collective per epoch.
                        # A third-party ``refresh`` that diverges inside its own
                        # collective is outside this post-operation sentinel.
                        plans = setup_and_iter_plans()
                        synchronized = iter(
                            synchronized_plans(
                                plans,
                                drop_tail=self.drop_distributed_tail,
                                mode=self.distributed_plan_sync,
                                plan_window=self.distributed_plan_window,
                                balance_key=(
                                    _padded_plan_cost
                                    if self.cost_aggregation == "padded_max"
                                    else None
                                ),
                                audit_name=self.audit_name,
                                audit_sink=self.audit_sink,
                                audit_operation_id=planner_operation_id,
                                audit_fields=plan_audit_fields,
                                before_yield=(
                                    observe_accepted_plan
                                    if self.plan_observer is not None
                                    else None
                                ),
                                process_group=self.planner_process_group,
                            )
                        )
                    try:
                        # Dataset-owned planning hooks (including append-only
                        # DDP length collectives) do not accept loader kwargs;
                        # carry the explicit sink through this producer call.
                        with _use_audit_sink(self.audit_sink):
                            plan = next(synchronized)
                    except StopIteration:
                        audit_event(
                            "planner_batch_done",
                            sink=self.audit_sink,
                            operation_id=operation_id,
                            plan_sequence=plan_sequence,
                            sample_count=sample_count,
                            planned_batches=planned_batches,
                            planned_samples=planned_samples,
                            status="exhausted",
                            latency_ms=(time.perf_counter_ns() - planner_started)
                            / 1_000_000.0,
                            execution_scope="foreground",
                            blocks_train_loop=True,
                            **common,
                        )
                        audit_event(
                            "planner_iterator_closed",
                            sink=self.audit_sink,
                            operation_id=planner_operation_id,
                            sample_count=sample_count,
                            planned_batches=planned_batches,
                            planned_samples=planned_samples,
                            status="exhausted",
                            reason="source_exhausted",
                            execution_scope="metadata",
                            blocks_train_loop=False,
                            **common,
                        )
                        return
                    indexes = tuple(record.index for record in plan.records)
                    # ``before_yield`` may run during planner preflight, before
                    # any plan reaches the DataLoader. Do not report that
                    # speculative work as consumed: advance the reader
                    # watermark only when this plan is actually handed to the
                    # DataLoader iterator.
                    self._report_consumed(indexes)
                    batch = list(indexes)
                    planned_batches += 1
                    planned_samples += len(batch)
                    audit_event(
                        "planner_batch_done",
                        sink=self.audit_sink,
                        operation_id=operation_id,
                        plan_sequence=plan_sequence,
                        sample_count=sample_count,
                        batch_samples=len(batch),
                        planned_batches=planned_batches,
                        planned_samples=planned_samples,
                        status="ready",
                        latency_ms=(time.perf_counter_ns() - planner_started)
                        / 1_000_000.0,
                        execution_scope="foreground",
                        blocks_train_loop=True,
                        **common,
                    )
                except BaseException as error:
                    audit_event(
                        "planner_batch_error",
                        sink=self.audit_sink,
                        operation_id=operation_id,
                        plan_sequence=plan_sequence,
                        sample_count=sample_count,
                        planned_batches=planned_batches,
                        planned_samples=planned_samples,
                        status="error",
                        latency_ms=(time.perf_counter_ns() - planner_started)
                        / 1_000_000.0,
                        error_type=type(error).__name__,
                        error=str(error)[:1000],
                        execution_scope="foreground",
                        blocks_train_loop=True,
                        **common,
                    )
                    audit_event(
                        "planner_iterator_closed",
                        sink=self.audit_sink,
                        operation_id=planner_operation_id,
                        sample_count=sample_count,
                        planned_batches=planned_batches,
                        planned_samples=planned_samples,
                        status="error",
                        reason="planning_error",
                        error_type=type(error).__name__,
                        error=str(error)[:1000],
                        execution_scope="metadata",
                        blocks_train_loop=False,
                        **common,
                    )
                    audit_flush(sink=self.audit_sink)
                    raise
                plan_sequence += 1
                yield batch
        except GeneratorExit:
            audit_event(
                "planner_iterator_closed",
                sink=self.audit_sink,
                operation_id=planner_operation_id,
                sample_count=sample_count,
                planned_batches=planned_batches,
                planned_samples=planned_samples,
                status="cancelled",
                reason="consumer_closed",
                execution_scope="metadata",
                blocks_train_loop=False,
                **common,
            )
            audit_flush(sink=self.audit_sink)
            raise

    def _advance_costs(self, sample_count: int) -> None:
        if isinstance(self.costs, _CallableCosts):
            self.costs.advance(sample_count)
            return
        if self.costs is not None and len(self.costs) != sample_count:
            raise ValueError(
                "fixed costs cannot follow append-only dataset growth; "
                "use callable costs or an appendable sequence."
            )

    def _declare_cost_epoch(self) -> None:
        costs = self.costs
        if not isinstance(costs, _CallableCosts):
            return
        costs.declare_epoch(
            self.epoch,
            order_id=(
                f"{self.audit_name or type(self.dataset).__qualname__}:"
                f"seed:{self.seed}:shuffle:{int(self.shuffle)}"
            ),
            seed=self.seed,
        )

    def _report_consumed(self, indexes: Sequence[int]) -> None:
        """Report indexes after a plan is handed off to the DataLoader."""

        if not indexes or not isinstance(self.costs, _CallableCosts):
            return
        # This method is called after ``next(synchronized)`` so DDP epoch
        # preflight never reports speculative consumption. Reader-backed
        # sources use the exact index set; legacy readers receive the old
        # high-water integer through _CallableCosts' compatibility fallback.
        self.costs.report_consumed_indexes(indexes)

    def _iter_plans(self) -> Iterator[_Plan]:
        costs = self.costs
        # A singleton-batch planner has no useful lookahead.  Keep its reader
        # request stream equally bounded; otherwise a large planning_window
        # would make the first step wait for unrelated costs.
        record_window = 1 if self.max_batch_samples == 1 else self.planning_window
        for indexes in self._index_groups():
            for local_indexes in _locality_index_groups(
                indexes,
                self.locality_window,
            ):
                if self.length_bucket is None:
                    records = _records(
                        costs,
                        local_indexes,
                        planning_window=record_window,
                    )
                else:
                    records = _length_bucket_records(
                        costs,
                        local_indexes,
                        order=self.length_bucket,
                        seed=self.seed,
                        epoch=self.epoch,
                    )
                yield from _plans(
                    records,
                    max_batch_memory=self.max_batch_memory,
                    cost_aggregation=self.cost_aggregation,
                    planning_window=self.planning_window,
                    max_batch_samples=self.max_batch_samples,
                    max_padding_ratio=self.max_padding_ratio,
                    ordered=self.ordered,
                    drop_oversized=self.drop_oversized,
                )
        if isinstance(costs, _IterableCosts):
            # Do the exact-length check only after the index stream is
            # exhausted.  In particular, never turn a first-batch request into
            # a complete metadata scan merely to validate an iterable's tail.
            costs.validate_complete()

    def __len__(self) -> int:
        raise TypeError("dataloader batch count is unavailable before planning.")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = _non_negative_int("epoch", epoch)
        set_epoch = getattr(self._source_sampler, "set_epoch", None)
        if callable(set_epoch):
            set_epoch(epoch)

    def _index_groups(self) -> Iterator[Iterable[int]]:
        if self._source_sampler is not None:
            if isinstance(self._source_sampler, _IndexGroupSampler):
                yield from self._source_sampler.index_groups()
            else:
                yield self._source_sampler
            return
        # The requested shuffle/order is never changed because a manifest is
        # incomplete.  Reader waits are explicit and bounded instead.
        yield from self._dataset_index_groups()

    def _dataset_index_groups(
        self,
        *,
        shuffle: bool | None = None,
    ) -> Iterator[Sequence[int]]:
        num_replicas, rank_id = rank()
        effective_shuffle = (
            self.shuffle if shuffle is None else self.shuffle and shuffle
        )
        groups = self.dataset._shuffle(
            shuffle=effective_shuffle,
            seed=self.seed,
            epoch=self.epoch,
            num_replicas=num_replicas,
            rank=rank_id,
        )
        if debug_plans_enabled():
            yield from self._debug_dataset_index_groups(
                groups,
                num_replicas=num_replicas,
                rank_id=rank_id,
                shuffle=effective_shuffle,
            )
            return
        yield from groups

    def _debug_dataset_index_groups(
        self,
        groups: Iterable[Sequence[int]],
        *,
        num_replicas: int,
        rank_id: int,
        shuffle: bool,
    ) -> Iterator[Sequence[int]]:
        log_debug_plan(
            "rank-local dataset index groups "
            f"rank={rank_id} world_size={num_replicas} "
            f"dataset_length={len(self.dataset)} shuffle={shuffle} "
            f"seed={self.seed} epoch={self.epoch}"
        )
        count = 0
        for indexes in groups:
            if count < 3:
                log_debug_plan(
                    "rank-local dataset index group "
                    f"rank={rank_id} group={count} length={len(indexes)} "
                    f"head={_index_group_head(indexes)}"
                )
            count += 1
            yield indexes
        if count == 0:
            log_debug_plan(
                "rank-local dataset index groups empty "
                f"rank={rank_id} world_size={num_replicas} "
                f"dataset_length={len(self.dataset)}"
            )


def _records(
    costs: _Costs,
    indexes: Iterable[int],
    *,
    planning_window: int,
) -> Iterator[_Record]:
    # A reader-backed source is consumer-only.  Coalesce the requested index
    # window into one bounded wait, then perform cheap point lookups from the
    # durable manifest.  In particular, do not call ``prefetch_indexes`` or
    # any other per-index demand API: production is an explicit whole-shard
    # CostProducer lifecycle owned by the orchestrator.
    if isinstance(costs, _CallableCosts) and costs.reader_supported:
        source = iter(indexes)
        # ``planning_window=0`` is used by the length-bucket stage, whose
        # caller has already materialized one bounded pool.  Treat that as a
        # single batch request rather than degrading to one reader wait per
        # index.
        if planning_window <= 0:
            group = tuple(source)
            if group:
                costs.wait_for(group)
                yield from (_record(costs, index) for index in group)
            return
        window = planning_window
        while True:
            group = tuple(islice(source, window))
            if not group:
                return
            costs.wait_for(group)
            yield from (_record(costs, index) for index in group)
        return
    yield from (_record(costs, index) for index in indexes)


def _length_bucket_records(
    costs: _Costs,
    indexes: Iterable[int],
    *,
    order: LengthBucketOrder,
    seed: int,
    epoch: int,
) -> Iterator[_Record]:
    source = iter(indexes)
    executor = ThreadPoolExecutor(
        max_workers=1,
        thread_name_prefix="anydataset-length-bucket",
    )
    pending: deque[Future[tuple[_Record, ...]]] = deque()
    active: Future[tuple[_Record, ...]] | None = None
    pool_number = 0
    cancel_event = Event()

    def submit_next() -> bool:
        nonlocal pool_number
        pool = tuple(islice(source, order.pool_size))
        if not pool:
            return False
        if len(set(pool)) != len(pool):
            raise ValueError(
                "length bucket pool indexes must be unique: "
                f"pool_number={pool_number}, indexes={pool!r}"
            )
        scope_fields = _bucket_scope_fields(costs)
        rank_id = scope_fields.get("rank_id")
        rank_token = "unknown" if rank_id is None else str(rank_id)
        pool_id = (
            f"rank={rank_token}/epoch={epoch}/seed={seed}/"
            f"config={_LENGTH_BUCKET_CONFIG_VERSION}/pool={pool_number}"
        )
        pending.append(
            executor.submit(
                _sort_length_bucket,
                costs,
                pool,
                shuffle_ties=order.shuffle_ties,
                seed=seed,
                epoch=epoch,
                pool_number=pool_number,
                pool_id=pool_id,
                cancel_event=cancel_event,
            )
        )
        pool_number += 1
        return True

    try:
        for _ in range(order.prefetch_pools + 1):
            if not submit_next():
                break
        while pending:
            future = pending.popleft()
            active = future
            try:
                yield from future.result()
            except BaseException:
                # Keep the failed/dequeued future visible to cleanup so its
                # exception is explicitly settled along with queued sibling
                # pools before the executor is shut down.
                raise
            else:
                # The worker has returned a complete tuple and its exception
                # has been consumed. A consumer may still close the generator
                # while yielding that tuple, in which case ``active`` remains
                # visible until the outer cleanup below.
                active = None
            submit_next()
    finally:
        # Wake a pool currently blocked in a reader wait before asking the
        # executor to join.  The shared CostProducer/CostReader remains owned
        # by the orchestrator and is intentionally not closed here.
        cancel_event.set()
        to_settle: list[Future[tuple[_Record, ...]]] = []
        if active is not None:
            to_settle.append(active)
        to_settle.extend(pending)
        for future in to_settle:
            future.cancel()
        # There is one worker per bucket stream, so after the current future
        # has yielded or failed all remaining futures are queued.  Wait for
        # that worker to observe cancellation before returning; otherwise a
        # failed pool can leave a live executor thread that continues polling
        # the producer after the planner has already raised.
        executor.shutdown(wait=True, cancel_futures=True)
        # Consume every sibling outcome explicitly. ``Future.result`` is
        # idempotent for already-consumed futures and prevents an exception
        # from a concurrently started pool from remaining unobserved.
        for future in to_settle:
            try:
                future.result()
            except BaseException:
                pass


def _bucket_scope_fields(costs: _Costs) -> dict[str, object]:
    """Return rank-local context for bucket diagnostics without doing I/O."""

    if not isinstance(costs, _CallableCosts):
        return {}
    source = costs.cost_fn
    manifest = getattr(source, "manifest", None)
    rank_id = getattr(source, "rank_id", None)
    if rank_id is None and manifest is not None:
        rank_id = getattr(manifest, "rank", None)
    scope = getattr(source, "scope", None)
    if scope is None:
        scope = getattr(source, "_scope", None)
    fields: dict[str, object] = {
        "rank": rank_id,
        "rank_id": rank_id,
        "world_size": getattr(scope, "world_size", None),
        "scope_digest": getattr(scope, "digest", None),
    }
    return fields


def _bucket_warn_after(costs: _Costs) -> float:
    """Return the producer/read-side warning budget for bucket work."""

    if not isinstance(costs, _CallableCosts):
        return 0.0
    source = costs.cost_fn
    producer = getattr(source, "producer", None)
    if producer is None:
        producer = getattr(source, "producer_session", None)
    value = getattr(producer, "warn_after", None)
    if value is None:
        value = getattr(source, "warn_after", None)
    if value is None:
        return 0.0
    try:
        resolved = float(value)
    except (TypeError, ValueError):
        return 0.0
    return resolved if isfinite(resolved) and resolved > 0.0 else 0.0


def _report_bucket_stage_slow(
    costs: _Costs,
    *,
    pool_id: str,
    epoch: int,
    pool_number: int,
    indexes: Sequence[int],
    stage: str,
    elapsed: float,
) -> None:
    """Emit a diagnostic when read-side bucket work exceeds its budget."""

    threshold = _bucket_warn_after(costs)
    if threshold <= 0.0 or elapsed < threshold:
        return
    _write_cost_diagnostic(
        write_warning,
        "length bucket stage is slow",
        event="bucket_stage_slow",
        fields={
            "reason": "stage_latency",
            "pool_id": pool_id,
            "epoch": epoch,
            "pool_number": pool_number,
            "indexes": tuple(indexes),
            "stage": stage,
            "elapsed_seconds": elapsed,
            "warn_after_seconds": threshold,
            **_bucket_scope_fields(costs),
        },
    )


def _sort_length_bucket(
    costs: _Costs,
    indexes: Sequence[int],
    *,
    shuffle_ties: bool,
    seed: int,
    epoch: int,
    pool_number: int,
    pool_id: str,
    cancel_event: Event | None = None,
) -> tuple[_Record, ...]:
    if cancel_event is not None and not isinstance(cancel_event, Event):
        raise TypeError("cancel_event must be a threading.Event or None.")
    if len(set(indexes)) != len(indexes):
        raise ValueError(
            "length bucket pool indexes must be unique: "
            f"pool_id={pool_id!r}, indexes={tuple(indexes)!r}"
        )
    # A bucket is a keyed join over one complete pool.  Reader-backed costs
    # therefore wait once for the whole pool, rather than issuing one wait per
    # index (and, critically, never starting a producer from this executor).
    join_started = time.monotonic()
    try:
        if isinstance(costs, _CallableCosts) and costs.reader_supported:
            costs.wait_for(indexes, cancel_event=cancel_event)
            records = [_record(costs, index) for index in indexes]
        else:
            records = list(_records(costs, indexes, planning_window=0))
    except CostProducerCancelled:
        # Cancellation is a lifecycle outcome, not a bucket derivation
        # failure. Preserve the typed signal so the caller can distinguish an
        # intentional producer stop from a timeout, sticky index failure, or
        # sort error. The pool context remains available in the producer/reader
        # diagnostics that caused the cancellation.
        raise
    except BaseException as error:
        scope_fields = _bucket_scope_fields(costs)
        bucket_error = CostBucketError(
            pool_id=pool_id,
            epoch=epoch,
            indexes=indexes,
            stage="join",
            cause=error,
            seed=seed,
            rank_id=cast(int | None, scope_fields.get("rank_id")),
            world_size=cast(int | None, scope_fields.get("world_size")),
            scope_digest=cast(str | None, scope_fields.get("scope_digest")),
        )
        _write_cost_diagnostic(
            # ``_write_cost_diagnostic`` swallows logging failures so the
            # original producer/reader exception remains authoritative.
            write_warning,
            "length bucket join failed",
            event="cost_bucket_error",
            fields={
                "pool_id": pool_id,
                "epoch": epoch,
                "seed": seed,
                "pool_number": pool_number,
                "indexes": tuple(indexes),
                "stage": "join",
                "error_type": type(error).__name__,
                "error": str(error)[:1000],
                **scope_fields,
            },
        )
        raise bucket_error from error
    _report_bucket_stage_slow(
        costs,
        pool_id=pool_id,
        epoch=epoch,
        pool_number=pool_number,
        indexes=indexes,
        stage="join",
        elapsed=time.monotonic() - join_started,
    )
    sort_started = time.monotonic()
    try:
        if shuffle_ties:
            random.Random(f"{seed}:{epoch}:{pool_number}:{indexes[0]}").shuffle(records)
        records.sort(key=lambda record: record.cost, reverse=True)
        result = tuple(records)
    except BaseException as error:
        scope_fields = _bucket_scope_fields(costs)
        bucket_error = CostBucketError(
            pool_id=pool_id,
            epoch=epoch,
            indexes=indexes,
            stage="sort",
            cause=error,
            seed=seed,
            rank_id=cast(int | None, scope_fields.get("rank_id")),
            world_size=cast(int | None, scope_fields.get("world_size")),
            scope_digest=cast(str | None, scope_fields.get("scope_digest")),
        )
        _write_cost_diagnostic(
            write_warning,
            "length bucket sort failed",
            event="cost_bucket_error",
            fields={
                "pool_id": pool_id,
                "epoch": epoch,
                "seed": seed,
                "pool_number": pool_number,
                "indexes": tuple(indexes),
                "stage": "sort",
                "error_type": type(error).__name__,
                "error": str(error)[:1000],
                **scope_fields,
            },
        )
        raise bucket_error from error
    _report_bucket_stage_slow(
        costs,
        pool_id=pool_id,
        epoch=epoch,
        pool_number=pool_number,
        indexes=indexes,
        stage="sort",
        elapsed=time.monotonic() - sort_started,
    )
    return result


class _DataLoader(AuditedDataLoader):
    """Materialize batches planned from index-level sample costs."""

    def __init__(
        self,
        dataset: _BatchDataset,
        *,
        costs: None | Iterable[int] | _CostFn | _CostSource,
        max_batch_memory: int,
        cost_aggregation: CostAggregation = "sum",
        shuffle: bool = False,
        sampler: Sampler[int] | None = None,
        seed: int = 0,
        epoch: int = 0,
        planning_window: int = 256,
        distributed_plan_window: int = 32,
        # Match _BatchSampler's bounded DDP synchronization default.
        distributed_plan_sync: _DistributedPlanSync = "window",
        planner_process_group: object | None = None,
        locality_window: int | None = None,
        max_batch_samples: int | None = None,
        length_bucket: LengthBucketOrder | None = None,
        max_padding_ratio: float = 0.2,
        ordered: bool = False,
        drop_oversized: bool = False,
        drop_distributed_tail: bool = True,
        plan_observer: Callable[[Sequence[int], Sequence[int], int, int], None]
        | None = None,
        audit_name: str | None = None,
        audit_sink: AuditSink | None = None,
        batch_report: BatchReporter | None = None,
        wait_recorder: Callable[[object, float], None] | None = None,
        **loader_kwargs: Any,
    ) -> None:
        validate_dataloader_cost_producer_fork(
            num_workers=loader_kwargs.get("num_workers", 0),
            multiprocessing_context=loader_kwargs.get("multiprocessing_context"),
        )
        conflicts = {"batch_sampler", "batch_size", "drop_last"} & loader_kwargs.keys()
        if conflicts:
            names = ", ".join(sorted(conflicts))
            raise ValueError(f"dataloader owns loader kwargs: {names}.")
        if sampler is not None and shuffle:
            raise ValueError("sampler and shuffle define overlapping sample order.")
        effective_audit_name = audit_name or type(dataset).__qualname__
        batch_sampler = _BatchSampler(
            dataset,
            costs=costs,
            max_batch_memory=max_batch_memory,
            cost_aggregation=cost_aggregation,
            sampler=sampler,
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            planning_window=planning_window,
            distributed_plan_window=distributed_plan_window,
            distributed_plan_sync=distributed_plan_sync,
            planner_process_group=planner_process_group,
            locality_window=locality_window,
            max_batch_samples=max_batch_samples,
            length_bucket=length_bucket,
            max_padding_ratio=max_padding_ratio,
            ordered=ordered,
            drop_oversized=drop_oversized,
            drop_distributed_tail=drop_distributed_tail,
            plan_observer=plan_observer,
            audit_name=effective_audit_name,
            audit_sink=audit_sink,
        )
        self._batch_sampler = batch_sampler
        self.audit_name = effective_audit_name
        self.audit_sink = audit_sink
        super().__init__(
            dataset=cast(Dataset[Any], dataset),
            batch_sampler=batch_sampler,
            audit_name=effective_audit_name,
            audit_sink=audit_sink,
            batch_report=batch_report,
            wait_recorder=wait_recorder,
            **loader_kwargs,
        )

    def __len__(self) -> int:
        raise TypeError("dataloader batch count is unavailable before planning.")

    def set_epoch(self, epoch: int) -> None:
        """Advance the underlying distributed sampler before the next iteration."""
        self._batch_sampler.set_epoch(epoch)


def _plans(
    records: Iterable[_Record],
    *,
    max_batch_memory: int,
    cost_aggregation: CostAggregation = "sum",
    planning_window: int,
    max_batch_samples: int | None,
    max_padding_ratio: float = 0.2,
    ordered: bool = False,
    drop_oversized: bool = False,
) -> Iterator[_Plan]:
    if not isinstance(ordered, bool):
        raise TypeError("ordered must be a bool.")
    if not isinstance(drop_oversized, bool):
        raise TypeError("drop_oversized must be a bool.")
    source = iter(records)
    pending: list[_PendingRecord] = []
    next_arrival = 0
    source_exhausted = False
    window = 1 if max_batch_samples == 1 else planning_window
    while True:
        while len(pending) < window and not source_exhausted:
            try:
                record = next(source)
            except StopIteration:
                source_exhausted = True
                break
            pending.append(_PendingRecord(arrival=next_arrival, record=record))
            next_arrival += 1
        if not pending:
            return
        oldest = min(pending, key=lambda item: item.arrival)
        if oldest.record.cost > max_batch_memory:
            if drop_oversized:
                warnings.warn(
                    "Dropped oversized sample: "
                    f"index={oldest.record.index} memory={oldest.record.cost} "
                    f"budget={max_batch_memory}.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                pending = [item for item in pending if item.arrival != oldest.arrival]
                continue
            raise ValueError(
                "A sample exceeds max_batch_memory: "
                f"index={oldest.record.index} memory={oldest.record.cost} "
                f"budget={max_batch_memory}."
            )
        if ordered:
            # Contiguous arrival-order prefix: maximize effective cost under
            # budget. Materializers use this for dense prefix progress.
            candidate = _select_ordered_prefix(
                pending,
                max_batch_memory=max_batch_memory,
                cost_aggregation=cost_aggregation,
                max_batch_samples=max_batch_samples,
                max_padding_ratio=max_padding_ratio,
            )
        else:
            # Free packing over the whole window; early samples may wait.
            candidate = _select_candidate(
                pending,
                max_batch_memory=max_batch_memory,
                cost_aggregation=cost_aggregation,
                max_batch_samples=max_batch_samples,
                max_padding_ratio=max_padding_ratio,
            )
        selected_arrivals = {item.arrival for item in candidate.records}
        pending = [item for item in pending if item.arrival not in selected_arrivals]
        selected = tuple(
            item.record
            for item in sorted(candidate.records, key=lambda item: item.arrival)
        )
        yield _Plan(records=selected, cost=candidate.cost)


def _select_ordered_prefix(
    pending: Sequence[_PendingRecord],
    *,
    max_batch_memory: int,
    cost_aggregation: CostAggregation,
    max_batch_samples: int | None,
    max_padding_ratio: float,
) -> _Candidate:
    """Pick a contiguous arrival-order prefix that maximizes effective cost."""

    ordered_pending = sorted(pending, key=lambda item: item.arrival)
    best_threshold: _Candidate | None = None
    best_fallback: _Candidate | None = None
    singleton: _Candidate | None = None
    total_cost = 0
    max_cost = 0
    for stop, item in enumerate(ordered_pending):
        count = stop + 1
        if max_batch_samples is not None and count > max_batch_samples:
            break
        total_cost += item.record.cost
        max_cost = max(max_cost, item.record.cost)
        memory = total_cost if cost_aggregation == "sum" else max_cost * count
        if memory > max_batch_memory:
            break
        padding_ratio = _padding_ratio(total_cost, max_cost, count)
        candidate = _Candidate(
            records=tuple(ordered_pending[:count]),
            cost=total_cost,
            padding_ratio=padding_ratio,
            arrival=ordered_pending[0].arrival,
        )
        if count == 1:
            singleton = candidate
            continue
        if padding_ratio <= max_padding_ratio:
            if best_threshold is None or (
                candidate.cost,
                -candidate.padding_ratio,
            ) > (
                best_threshold.cost,
                -best_threshold.padding_ratio,
            ):
                best_threshold = candidate
        elif best_fallback is None or (
            -candidate.padding_ratio,
            candidate.cost,
        ) > (
            -best_fallback.padding_ratio,
            best_fallback.cost,
        ):
            best_fallback = candidate
    if best_threshold is not None:
        return best_threshold
    if best_fallback is not None:
        return best_fallback
    if singleton is not None:
        return singleton
    oldest = ordered_pending[0]
    raise ValueError(
        "A sample exceeds max_batch_memory: "
        f"index={oldest.record.index} memory={oldest.record.cost} "
        f"budget={max_batch_memory}."
    )


def _select_candidate(
    pending: Sequence[_PendingRecord],
    *,
    max_batch_memory: int,
    cost_aggregation: CostAggregation,
    max_batch_samples: int | None,
    max_padding_ratio: float,
) -> _Candidate:
    sorted_pending = sorted(
        pending,
        key=lambda item: (item.record.cost, item.arrival),
    )
    prefix_costs = [0]
    for item in sorted_pending:
        prefix_costs.append(prefix_costs[-1] + item.record.cost)

    tree_size = 1 << (len(sorted_pending) - 1).bit_length()
    arrival_sentinel = max(item.arrival for item in sorted_pending) + 1
    arrival_tree = [arrival_sentinel] * (tree_size * 2)
    for offset, item in enumerate(sorted_pending):
        arrival_tree[tree_size + offset] = item.arrival
    for offset in range(tree_size - 1, 0, -1):
        arrival_tree[offset] = min(
            arrival_tree[offset * 2], arrival_tree[offset * 2 + 1]
        )

    def minimum_arrival(start: int, stop: int) -> int:
        left = tree_size + start
        right = tree_size + stop + 1
        result = arrival_sentinel
        while left < right:
            if left & 1:
                result = min(result, arrival_tree[left])
                left += 1
            if right & 1:
                right -= 1
                result = min(result, arrival_tree[right])
            left //= 2
            right //= 2
        return result

    def first_start_with_padding_at_most(
        start: int,
        stop: int,
        maximum: float,
    ) -> int:
        left = start
        right = stop - 1
        while left < right:
            middle = (left + right) // 2
            count = stop - middle + 1
            cost = prefix_costs[stop + 1] - prefix_costs[middle]
            if (
                _padding_ratio(
                    cost,
                    sorted_pending[stop].record.cost,
                    count,
                )
                <= maximum
            ):
                right = middle
            else:
                left = middle + 1
        return left

    def candidate_range(start: int, stop: int) -> _CandidateRange:
        total_cost = prefix_costs[stop + 1] - prefix_costs[start]
        count = stop - start + 1
        max_cost = sorted_pending[stop].record.cost
        return _CandidateRange(
            start=start,
            stop=stop,
            cost=total_cost,
            padding_ratio=_padding_ratio(
                total_cost,
                max_cost,
                count,
            ),
            arrival=minimum_arrival(start, stop),
        )

    best_threshold: _CandidateRange | None = None
    feasible_ranges: list[tuple[int, int, float]] = []
    if max_batch_samples is None or max_batch_samples >= 2:
        for stop in range(1, len(sorted_pending)):
            # For a fixed maximum cost, both budget feasibility and padding
            # improve monotonically as the range start moves right.
            if cost_aggregation == "sum":
                start = bisect_left(
                    prefix_costs,
                    prefix_costs[stop + 1] - max_batch_memory,
                    0,
                    stop,
                )
            else:
                max_count = max_batch_memory // sorted_pending[stop].record.cost
                start = max(0, stop - max_count + 1)
            if max_batch_samples is not None:
                start = max(start, stop - max_batch_samples + 1)
            if start >= stop:
                continue

            pair_start = stop - 1
            pair_cost = prefix_costs[stop + 1] - prefix_costs[pair_start]
            pair_padding = _padding_ratio(
                pair_cost,
                sorted_pending[stop].record.cost,
                2,
            )
            feasible_ranges.append((start, stop, pair_padding))
            if pair_padding > max_padding_ratio:
                continue
            threshold_start = first_start_with_padding_at_most(
                start,
                stop,
                max_padding_ratio,
            )
            threshold = candidate_range(threshold_start, stop)
            if best_threshold is None or (
                threshold.cost,
                -threshold.padding_ratio,
                -threshold.arrival,
                -threshold.start,
                -threshold.stop,
            ) > (
                best_threshold.cost,
                -best_threshold.padding_ratio,
                -best_threshold.arrival,
                -best_threshold.start,
                -best_threshold.stop,
            ):
                best_threshold = threshold

    best_fallback: _CandidateRange | None = None
    if best_threshold is None:
        for start, stop, pair_padding in feasible_ranges:
            # Preserve the largest cost on a rounded minimum-padding plateau.
            fallback = candidate_range(
                first_start_with_padding_at_most(
                    start,
                    stop,
                    pair_padding,
                ),
                stop,
            )
            if best_fallback is None or (
                -fallback.padding_ratio,
                fallback.cost,
                -fallback.arrival,
                -fallback.start,
                -fallback.stop,
            ) > (
                -best_fallback.padding_ratio,
                best_fallback.cost,
                -best_fallback.arrival,
                -best_fallback.start,
                -best_fallback.stop,
            ):
                best_fallback = fallback

    selected = best_threshold if best_threshold is not None else best_fallback
    if selected is not None:
        return _Candidate(
            records=tuple(sorted_pending[selected.start : selected.stop + 1]),
            cost=selected.cost,
            padding_ratio=selected.padding_ratio,
            arrival=selected.arrival,
        )

    single = max(
        (item for item in sorted_pending if item.record.cost <= max_batch_memory),
        key=lambda item: (item.record.cost, -item.arrival),
        default=None,
    )
    if single is not None:
        return _single_candidate(single)
    oldest = min(pending, key=lambda item: item.arrival)
    raise ValueError(
        "A sample exceeds max_batch_memory: "
        f"index={oldest.record.index} memory={oldest.record.cost} "
        f"budget={max_batch_memory}."
    )


def _locality_index_groups(
    indexes: Iterable[int],
    locality_window: int | None,
) -> Iterator[Iterable[int]]:
    if locality_window is None:
        yield indexes
        return
    batch: list[int] = []
    for index in indexes:
        batch.append(index)
        if len(batch) == locality_window:
            yield tuple(batch)
            batch = []
    if batch:
        yield tuple(batch)


def _padded_plan_cost(plan: _Plan) -> int:
    return len(plan.records) * max(record.cost for record in plan.records)


def _padding_ratio(cost: int, max_cost: int, count: int) -> float:
    padded = max_cost * count
    return 0.0 if padded == 0 else (padded - cost) / padded


def _single_candidate(record: _PendingRecord) -> _Candidate:
    return _Candidate(
        records=(record,),
        cost=record.record.cost,
        padding_ratio=0.0,
        arrival=record.arrival,
    )


def _cost_aggregation(value: object) -> CostAggregation:
    if not isinstance(value, str):
        raise TypeError("cost_aggregation must be a string.")
    if value == "sum" or value == "padded_max":
        return value
    raise ValueError("cost_aggregation must be 'sum' or 'padded_max'.")


def _int(name: str, value: int) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    return operator.index(value)


def _non_negative_int(name: str, value: int) -> int:
    resolved = _int(name, value)
    if resolved < 0:
        raise ValueError(f"{name} must be non-negative.")
    return resolved


def _non_negative_float(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a number.")
    resolved = float(value)
    if not isfinite(resolved) or resolved < 0:
        raise ValueError(f"{name} must be a finite non-negative number.")
    return resolved


def _positive_int(name: str, value: int) -> int:
    resolved = _int(name, value)
    if resolved <= 0:
        raise ValueError(f"{name} must be positive.")
    return resolved


def _distributed_plan_sync(value: object) -> _DistributedPlanSync:
    if not isinstance(value, str):
        raise TypeError("distributed_plan_sync must be a string.")
    if value == "epoch":
        return "epoch"
    if value == "window":
        return "window"
    raise ValueError("distributed_plan_sync must be 'epoch' or 'window'.")


def _costs(
    costs: None | Iterable[int] | _CostFn | _CostSource,
    *,
    dataset: _BatchDataset,
    sample_count: int,
) -> _Costs:
    if isinstance(costs, bool) or isinstance(costs, int):
        raise TypeError("costs must be None, an iterable of integers, or a callable.")
    if costs is None:
        return None
    if isinstance(costs, CostSpec) and costs.domain == "sample":
        raise TypeError(
            "sample-domain CostSpec is producer-only; pass a CostReader or "
            "row-domain CostSpec to the DataLoader"
        )
    if _is_reader_cost_source(costs):
        return _CallableCosts(
            dataset,
            cast(_CostFn | _CostSource, costs),
        )
    if _is_indexed_cost_source(costs):
        raise TypeError(
            "cost_for-only sources are producer-capable and cannot run in the "
            "DataLoader planner; pass a read-only CostReader exposing get(index)"
        )
    if callable(costs):
        warnings.warn(
            "callable costs execute synchronously in the DataLoader planner; "
            "use an explicit rank-local CostProducer and CostReader for "
            "continuous asynchronous whole-shard production",
            RuntimeWarning,
            stacklevel=3,
        )
        return _CallableCosts(
            dataset,
            cast(_CostFn | _CostSource, costs),
        )
    if isinstance(costs, (str, bytes, bytearray)) or not isinstance(costs, Iterable):
        raise TypeError("costs must be None, an iterable of integers, or a callable.")
    if isinstance(costs, Sequence):
        if len(costs) != sample_count:
            raise ValueError("costs and dataset must have equal length.")
        return costs
    # A one-pass iterable used to be eagerly converted to ``tuple`` here,
    # blocking loader construction on every cost row.  Keep it as a lazy,
    # cached sequence; values are consumed only when the planner requests the
    # corresponding prefix index.
    return _IterableCosts(costs, sample_count)


def _index_group_head(indexes: Sequence[int], limit: int = 8) -> tuple[int, ...]:
    return tuple(indexes[:limit])


def _record(costs: _Costs, index: int) -> _Record:
    resolved = operator.index(index)
    return _Record(index=resolved, cost=_sample_cost(costs, resolved))


def _sample_cost(costs: _Costs, index: int) -> int:
    cost = 1 if costs is None else operator.index(costs[index])
    if cost <= 0:
        raise ValueError(f"sample cost must be a positive integer: index={index}.")
    return cost
