"""Cost-aware batching for map-style dataset inputs."""

from __future__ import annotations

import operator
import random
import time
import warnings
from bisect import bisect_left
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice
from math import isfinite
from threading import RLock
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

from .._runtime.logging import write_info, write_warning
from ._ddp import (
    debug_plans_enabled,
    log_debug_plan,
    rank,
    synchronized_flag,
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
)


_CostFn = Callable[[Any], int]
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


def _write_cost_diagnostic(
    writer: Callable[..., None],
    message: str,
    *,
    event: str,
    fields: dict[str, object],
) -> None:
    """Write warmup diagnostics without interrupting batch planning."""

    try:
        writer("cost", message, event=event, fields=fields)
    except Exception:
        return


@runtime_checkable
class _IndexGroupSampler(Protocol):
    """Optional sampler contract for preserving source-local batch boundaries."""

    def index_groups(self) -> Iterator[Sequence[int]]: ...


@runtime_checkable
class _IndexedCostSource(Protocol):
    """Cost source that can use the stable dataset index for cache lookup."""

    def cost_for(self, index: int, row: Any) -> int: ...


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
    their indexed cost in descending order, and then handed to the normal
    budget planner.  This is deliberately bounded: it never scans the complete
    dataset just to order the first batch.  Future pools are always computed on
    a background thread while the current pool is being packed.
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
    def __init__(
        self, dataset: _BatchDataset, cost_fn: _CostFn | _IndexedCostSource
    ) -> None:
        self.dataset = dataset
        self.cost_fn = cost_fn
        self._sample_count = len(dataset)
        self._cache: OrderedDict[int, int] = OrderedDict()
        self._materialized: tuple[int, ...] | None = None
        self._lock = RLock()
        if isinstance(cost_fn, _IndexedCostSource):
            bind = getattr(cost_fn, "bind", None)
            if callable(bind):
                typed_bind = cast(Callable[[Callable[[int], Any]], None], bind)
                typed_bind(dataset.cost_row)

    def __len__(self) -> int:
        return self._sample_count

    @property
    def prefetch_window(self) -> int:
        """Return the optional source-owned lookahead distance."""

        value = getattr(self.cost_fn, "prefetch_window", 0)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise TypeError("indexed cost source prefetch_window must be non-negative.")
        return value

    @property
    def prefetch_supported(self) -> bool:
        """Return whether the indexed source accepts prefetch submissions."""

        prefetch = getattr(self.cost_fn, "prefetch_indexes", None)
        if not callable(prefetch):
            return False
        # Some indexed sources expose the method unconditionally but only
        # enable it when constructed with a producer callback.  Preserve the
        # historical default for custom sources that do not expose this flag.
        return bool(getattr(self.cost_fn, "prefetch_enabled", True))

    def prefetch_indexes(self, indexes: Iterable[int]) -> int:
        """Submit actual planner-order indexes to an indexed cost source."""

        prefetch = getattr(self.cost_fn, "prefetch_indexes", None)
        if not callable(prefetch):
            return 0
        typed_prefetch = cast(Callable[[Iterable[int]], SupportsIndex], prefetch)
        return operator.index(typed_prefetch(indexes))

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
            if self._materialized is not None:
                return self._materialized[resolved]
            cached = self._cache.get(resolved)
            if cached is None:
                if isinstance(self.cost_fn, _IndexedCostSource):
                    row = (
                        self.dataset.cost_row(resolved)
                        if bool(getattr(self.cost_fn, "cost_row_required", True))
                        else None
                    )
                    cached = operator.index(self.cost_fn.cost_for(resolved, row))
                else:
                    row = self.dataset.cost_row(resolved)
                    cached = operator.index(self.cost_fn(row))
                self._cache[resolved] = cached
                if len(self._cache) > _MAX_CALLABLE_COST_CACHE:
                    self._cache.popitem(last=False)
            else:
                self._cache.move_to_end(resolved)
            return cached

    def materialize(self) -> tuple[int, ...]:
        with self._lock:
            if self._materialized is not None:
                return self._materialized
            try:
                materialized = self._materialize_range(0, len(self))
            except BaseException:
                self._cache.clear()
                raise
            self._cache.clear()
            self._materialized = materialized
            return materialized

    def advance(self, sample_count: int) -> None:
        """Expose an appended suffix without recomputing stable prefix costs."""

        with self._lock:
            current = _non_negative_int("sample_count", sample_count)
            if current < self._sample_count:
                raise ValueError(
                    "callable costs cannot shrink with an append-only dataset."
                )
            if current == self._sample_count:
                return
            if self._materialized is not None:
                previous_count = self._sample_count
                prefix = self._materialized
                self._sample_count = current
                self._materialized = None
                try:
                    suffix = self._materialize_range(previous_count, current)
                except BaseException:
                    self._cache.clear()
                    self._sample_count = previous_count
                    self._materialized = prefix
                    raise
                self._cache.clear()
                self._materialized = prefix + suffix
                return
            self._sample_count = current

    def _materialize_range(self, start: int, stop: int) -> tuple[int, ...]:
        records = _records(
            self,
            range(start, stop),
            planning_window=max(1, self.prefetch_window),
        )
        return tuple(record.cost for record in records)

    def _compute(self, index: int) -> int:
        row = self.dataset.cost_row(index)
        if isinstance(self.cost_fn, _IndexedCostSource):
            return operator.index(self.cost_fn.cost_for(index, row))
        return operator.index(self.cost_fn(row))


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
                raise ValueError(
                    "costs and dataset must have equal length."
                ) from error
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
        costs: None | Iterable[int] | _CostFn | _IndexedCostSource,
        max_batch_memory: int,
        cost_aggregation: CostAggregation = "sum",
        sampler: Sampler[int] | None,
        shuffle: bool,
        seed: int,
        epoch: int,
        materialize_callable_costs: bool = False,
        planning_window: int = 256,
        distributed_plan_window: int = 32,
        # Windowed synchronization bounds first-batch latency by default;
        # callers can explicitly request the legacy full-epoch mode.
        distributed_plan_sync: _DistributedPlanSync = "window",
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
        if not isinstance(materialize_callable_costs, bool):
            raise TypeError("materialize_callable_costs must be a bool.")
        self.materialize_callable_costs = materialize_callable_costs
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
        self._cost_materialization_warning_emitted = False
        self._cost_warmup_active = False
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
                        with _use_audit_sink(self.audit_sink):
                            previous_length = len(self.dataset)
                            growth = self.dataset.refresh()
                            sample_count = len(self.dataset)
                        if growth is not None and (
                            growth.previous_length != previous_length
                            or growth.current_length != sample_count
                        ):
                            raise RuntimeError(
                                "dataset refresh returned inconsistent growth lengths."
                            )
                        self._advance_costs(sample_count)
                        cost_warmup = self._cost_warmup(sample_count)
                        plans = self._iter_plans(cost_warmup=cost_warmup)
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
                                audit_fields={
                                    "epoch": self.epoch,
                                    "iteration": iteration,
                                    "sample_count": sample_count,
                                    "cost_aggregation": self.cost_aggregation,
                                    "planning_window": self.planning_window,
                                    "distributed_plan_window": (
                                        self.distributed_plan_window
                                    ),
                                    "distributed_plan_sync": (
                                        self.distributed_plan_sync
                                    ),
                                },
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
                    if self.plan_observer is not None:
                        self.plan_observer(
                            indexes,
                            tuple(record.cost for record in plan.records),
                            (
                                plan.cost
                                if self.cost_aggregation == "sum"
                                else _padded_plan_cost(plan)
                            ),
                            self.max_batch_memory,
                        )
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

    def _cost_warmup(self, sample_count: int) -> bool:
        costs = self.costs
        if (
            not self.shuffle
            or self._source_sampler is not None
            or not isinstance(costs, _CallableCosts)
            or not costs.readiness_supported
        ):
            return False
        ready = synchronized_flag(
            lambda: costs.ready(sample_count),
            context="cost readiness",
            audit_name=self.audit_name,
            audit_sink=self.audit_sink,
            audit_operation_id=(
                f"{self.audit_name or type(self.dataset).__qualname__}:"
                f"epoch:{self.epoch}:cost-readiness"
            ),
            audit_fields={
                "epoch": self.epoch,
                "sample_count": sample_count,
                "shuffle": self.shuffle,
            },
        )
        if ready:
            if self._cost_warmup_active:
                _write_cost_diagnostic(
                    write_info,
                    "durable costs are complete; restored requested shuffle",
                    event="cost_shuffle_restored",
                    fields={
                        "epoch": self.epoch,
                        "sample_count": sample_count,
                        "requested_shuffle": True,
                        "effective_shuffle": True,
                    },
                )
            self._cost_warmup_active = False
            return False
        message = (
            "cost manifest is incomplete; shuffle=True is disabled and ordered "
            "batching is forced for this epoch while the producer fills costs"
        )
        if not self._cost_warmup_active:
            warnings.warn(message, RuntimeWarning, stacklevel=3)
        _write_cost_diagnostic(
            write_warning,
            message,
            event="cost_ordered_warmup",
            fields={
                "epoch": self.epoch,
                "sample_count": sample_count,
                "requested_shuffle": True,
                "effective_shuffle": False,
                "requested_ordered": self.ordered,
                "effective_ordered": True,
            },
        )
        self._cost_warmup_active = True
        return True

    def _iter_plans(self, *, cost_warmup: bool = False) -> Iterator[_Plan]:
        costs = self.costs
        if self.materialize_callable_costs and isinstance(costs, _CallableCosts):
            if not self._cost_materialization_warning_emitted:
                warnings.warn(
                    "materialize_callable_costs=True performs an O(N) metadata "
                    "scan before the first batch and retains one cost per sample; "
                    "use the default lazy mode for one-pass or very large datasets.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                self._cost_materialization_warning_emitted = True
            costs = costs.materialize()
        for indexes in self._index_groups(cost_warmup=cost_warmup):
            for local_indexes in _locality_index_groups(
                indexes,
                self.locality_window,
            ):
                if self.length_bucket is None or cost_warmup:
                    records = _records(
                        costs,
                        local_indexes,
                        planning_window=self.planning_window,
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
                    ordered=self.ordered or cost_warmup,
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

    def _index_groups(self, *, cost_warmup: bool = False) -> Iterator[Iterable[int]]:
        if self._source_sampler is not None:
            if isinstance(self._source_sampler, _IndexGroupSampler):
                yield from self._source_sampler.index_groups()
            else:
                yield self._source_sampler
            return
        yield from self._dataset_index_groups(shuffle=not cost_warmup)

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
    if (
        not isinstance(costs, _CallableCosts)
        or costs.prefetch_window == 0
        or not costs.prefetch_supported
    ):
        yield from (_record(costs, index) for index in indexes)
        return

    # Prime the producer with the actual head before the first cost read, then
    # keep the bounded queue full in planner order. This is also what makes a
    # cold ordered warmup safe: the foreground never has to execute cost_fn.
    source = iter(indexes)
    buffered: deque[int] = deque(
        islice(source, planning_window + costs.prefetch_window)
    )
    max_buffered = planning_window + 2 * costs.prefetch_window

    if buffered:
        accepted = costs.prefetch_indexes(iter(buffered))
        replacements = 0
        while (
            accepted < costs.prefetch_window
            and replacements < costs.prefetch_window
            and len(buffered) < max_buffered
        ):
            try:
                future = next(source)
            except StopIteration:
                break
            buffered.append(future)
            replacements += 1
            accepted += int(costs.prefetch_indexes((future,)) > 0)
    while buffered:
        index = buffered.popleft()
        yield _record(costs, index)
        try:
            future = next(source)
        except StopIteration:
            pass
        else:
            buffered.append(future)
            if len(buffered) > planning_window:
                accepted = costs.prefetch_indexes((future,))
                while accepted == 0 and len(buffered) < max_buffered:
                    try:
                        replacement = next(source)
                    except StopIteration:
                        break
                    buffered.append(replacement)
                    accepted = costs.prefetch_indexes((replacement,))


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
    pool_number = 0

    def submit_next() -> bool:
        nonlocal pool_number
        pool = tuple(islice(source, order.pool_size))
        if not pool:
            return False
        pending.append(
            executor.submit(
                _sort_length_bucket,
                costs,
                pool,
                shuffle_ties=order.shuffle_ties,
                seed=seed,
                epoch=epoch,
                pool_number=pool_number,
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
            yield from future.result()
            submit_next()
    finally:
        for future in pending:
            future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)


def _sort_length_bucket(
    costs: _Costs,
    indexes: Sequence[int],
    *,
    shuffle_ties: bool,
    seed: int,
    epoch: int,
    pool_number: int,
) -> tuple[_Record, ...]:
    # Sorting needs every cost in the pool, so source-owned prefetch can begin
    # at the pool head instead of staying ahead of a planner window.
    records = list(_records(costs, indexes, planning_window=0))
    if shuffle_ties:
        random.Random(f"{seed}:{epoch}:{pool_number}:{indexes[0]}").shuffle(records)
    records.sort(key=lambda record: record.cost, reverse=True)
    return tuple(records)


class _DataLoader(AuditedDataLoader):
    """Materialize batches planned from index-level sample costs."""

    def __init__(
        self,
        dataset: _BatchDataset,
        *,
        costs: None | Iterable[int] | _CostFn | _IndexedCostSource,
        max_batch_memory: int,
        materialize_callable_costs: bool = False,
        cost_aggregation: CostAggregation = "sum",
        shuffle: bool = False,
        sampler: Sampler[int] | None = None,
        seed: int = 0,
        epoch: int = 0,
        planning_window: int = 256,
        distributed_plan_window: int = 32,
        # Match _BatchSampler's bounded default for direct internal callers.
        distributed_plan_sync: _DistributedPlanSync = "window",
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
            materialize_callable_costs=materialize_callable_costs,
            cost_aggregation=cost_aggregation,
            sampler=sampler,
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            planning_window=planning_window,
            distributed_plan_window=distributed_plan_window,
            distributed_plan_sync=distributed_plan_sync,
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
                pending = [
                    item for item in pending if item.arrival != oldest.arrival
                ]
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
    costs: None | Iterable[int] | _CostFn | _IndexedCostSource,
    *,
    dataset: _BatchDataset,
    sample_count: int,
) -> _Costs:
    if isinstance(costs, bool) or isinstance(costs, int):
        raise TypeError("costs must be None, an iterable of integers, or a callable.")
    if costs is None:
        return None
    if callable(costs) or isinstance(costs, _IndexedCostSource):
        return _CallableCosts(dataset, costs)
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
