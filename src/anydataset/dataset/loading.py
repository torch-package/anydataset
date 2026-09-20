"""Public loading-plan builder for map-style dataset DataLoaders.

The builder keeps batching presets, cost metadata, and PyTorch runtime kwargs
as one auditable value before constructing the concrete DataLoader. It is the
only public loader entrance for map-style datasets.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from math import isfinite
from typing import TYPE_CHECKING, Any, Literal, cast, overload

from ._map_style import _BatchDataset
from .batching import (
    CostAggregation,
    CostBatching,
    LengthBucketOrder,
    LengthBucketTelemetry,
)
from .cost._cost_limits import (
    _MAX_COST_CONFIG_ENTRIES,
)
from ._guards import require_prepared
from .cost.source import validate_cost_source

if TYPE_CHECKING:
    from .reader_session import Reader, ReaderLoader, ReaderSession
    from .cost import CostSource
    from ._costs import CostFn
    from torch.utils.data import DataLoader, Sampler


LoadingPreset = Literal["sequential", "cost_aware", "locality_aware"]
DistributedPlanSync = Literal["epoch", "window"]
PlanObserver = Callable[[Sequence[int], Sequence[int], int, int], None]


_PRESETS: tuple[LoadingPreset, ...] = (
    "sequential",
    "cost_aware",
    "locality_aware",
)


@dataclass(frozen=True)
class LoadingPlan:
    """Configurable map-style dataset loading plan.

    Use :meth:`MapStyleABC.loading` to create plans.  Builder methods return a
    new immutable plan so callers can share a base preset and apply local
    overrides without mutating the original configuration.
    """

    dataset: _BatchDataset
    preset: LoadingPreset
    cost_source: CostSource | CostFn | None = None
    max_batch_memory: int | None = None
    cost_batching: CostBatching = field(default_factory=CostBatching)
    shuffle: bool = False
    sampler: Sampler[int] | None = None
    # Custom samplers must identify their rank-invariant ownership/order in
    # distributed planning.  The value is intentionally compact metadata; it
    # is never derived by iterating a sampler.
    sampler_identity: str | None = field(default=None, kw_only=True)
    seed: int = 0
    epoch: int = 0
    distributed_plan_window: int = 32
    # Windowed DDP planning uses a separate process group supplied by the
    # training orchestrator. Without it, iteration fails explicitly instead
    # of silently scanning the full rank-local shard.
    distributed_plan_sync: DistributedPlanSync = "window"
    planner_process_group: object | None = field(default=None, kw_only=True)
    locality_window: int | None = None
    max_batch_samples: int | None = None
    length_bucket: LengthBucketOrder | None = None
    length_bucket_telemetry: LengthBucketTelemetry | None = None
    drop_distributed_tail: bool = True
    plan_observer: PlanObserver | None = None
    loader_kwargs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_cost_source(self.cost_source)
        # ``LoadingPlan`` is public and can be instantiated directly, bypassing
        # ``batching()``. Validate every count here as well as at the concrete
        # sampler boundary so a huge configuration cannot reach materialization.
        _bounded_positive_int(
            "planning_window",
            self.cost_batching.planning_window,
        )
        _bounded_positive_int(
            "distributed_plan_window",
            self.distributed_plan_window,
        )
        _distributed_plan_sync(self.distributed_plan_sync)
        if self.locality_window is not None:
            _bounded_positive_int("locality_window", self.locality_window)
        if self.max_batch_samples is not None:
            _bounded_positive_int("max_batch_samples", self.max_batch_samples)

    @classmethod
    def create(
        cls,
        dataset: _BatchDataset,
        *,
        preset: str = "sequential",
    ) -> LoadingPlan:
        """Create a loading plan with named production defaults."""

        selected = _preset(preset)
        if selected == "sequential":
            return cls(
                dataset=dataset,
                preset=selected,
                cost_source=None,
                cost_batching=CostBatching(max_padding_ratio=0.0),
            )
        if selected == "cost_aware":
            return cls(dataset=dataset, preset=selected)
        return cls(
            dataset=dataset,
            preset=selected,
            cost_batching=CostBatching(
                planning_window=2048,
                max_padding_ratio=0.2,
            ),
            locality_window=2048,
            distributed_plan_sync="window",
        )

    def costs(
        self,
        costs: CostSource | CostFn,
        *,
        max_batch_memory: int | None = None,
    ) -> LoadingPlan:
        """Evaluate a downstream cost_fn over batched dataset metadata.

        The callable receives a mapping of metadata keys to columns and returns
        one positive integer per row. No payload or cost producer is involved.
        Indexed CostSource implementations are also accepted.
        """

        return replace(
            self,
            cost_source=costs,
            max_batch_memory=(
                self.max_batch_memory
                if max_batch_memory is None
                else _positive_int("max_batch_memory", max_batch_memory)
            ),
        )

    def batching(
        self,
        *,
        batch_size: int | None = None,
        max_batch_memory: int | None = None,
        planning_window: int | None = None,
        locality_window: int | None = None,
        max_batch_samples: int | None = None,
        length_bucket: LengthBucketOrder | None = None,
        length_bucket_telemetry: LengthBucketTelemetry | None = None,
        max_padding_ratio: float | None = None,
        cost_aggregation: CostAggregation | None = None,
        ordered: bool | None = None,
        drop_oversized: bool | None = None,
        distributed_plan_window: int | None = None,
        distributed_plan_sync: DistributedPlanSync | None = None,
        planner_process_group: object | None = None,
        drop_distributed_tail: bool | None = None,
        shuffle: bool | None = None,
        sampler: Sampler[int] | None = None,
        sampler_identity: str | None = None,
        seed: int | None = None,
        epoch: int | None = None,
        plan_observer: PlanObserver | None = None,
    ) -> LoadingPlan:
        """Override planning, locality, shuffle, and distributed batching knobs."""

        if batch_size is not None and max_batch_memory is not None:
            raise ValueError("batch_size and max_batch_memory are mutually exclusive.")
        if batch_size is not None and self.cost_source is not None:
            raise ValueError("batch_size is only valid for unit-cost loading plans.")
        if length_bucket is not None and not isinstance(
            length_bucket, LengthBucketOrder
        ):
            raise TypeError("length_bucket must be a LengthBucketOrder or None.")
        if length_bucket_telemetry is not None and not isinstance(
            length_bucket_telemetry,
            LengthBucketTelemetry,
        ):
            raise TypeError(
                "length_bucket_telemetry must be a LengthBucketTelemetry or None."
            )
        selected_length_bucket = (
            self.length_bucket if length_bucket is None else length_bucket
        )
        selected_bucket_telemetry = (
            self.length_bucket_telemetry
            if length_bucket_telemetry is None
            else length_bucket_telemetry
        )
        if selected_bucket_telemetry is not None and selected_length_bucket is None:
            raise ValueError("length_bucket_telemetry requires length_bucket.")
        selected_sampler = self.sampler if sampler is None else sampler
        selected_sampler_identity = (
            self.sampler_identity
            if sampler is None and sampler_identity is None
            else (
                None
                if sampler_identity is None
                else _sampler_identity(sampler_identity)
            )
        )
        if selected_sampler is None and selected_sampler_identity is not None:
            raise ValueError("sampler_identity requires a custom sampler.")
        memory = self.max_batch_memory
        if batch_size is not None:
            memory = _positive_int("batch_size", batch_size)
        if max_batch_memory is not None:
            memory = _positive_int("max_batch_memory", max_batch_memory)
        batching = replace(
            self.cost_batching,
            cost_aggregation=(
                self.cost_batching.cost_aggregation
                if cost_aggregation is None
                else cost_aggregation
            ),
            planning_window=(
                self.cost_batching.planning_window
                if planning_window is None
                else _bounded_positive_int("planning_window", planning_window)
            ),
            max_padding_ratio=(
                self.cost_batching.max_padding_ratio
                if max_padding_ratio is None
                else _non_negative_float("max_padding_ratio", max_padding_ratio)
            ),
            ordered=(
                self.cost_batching.ordered
                if ordered is None
                else _bool("ordered", ordered)
            ),
            drop_oversized=(
                self.cost_batching.drop_oversized
                if drop_oversized is None
                else _bool("drop_oversized", drop_oversized)
            ),
        )
        return replace(
            self,
            max_batch_memory=memory,
            cost_batching=batching,
            locality_window=(
                self.locality_window
                if locality_window is None
                else _bounded_positive_int("locality_window", locality_window)
            ),
            max_batch_samples=(
                self.max_batch_samples
                if max_batch_samples is None
                else _bounded_positive_int("max_batch_samples", max_batch_samples)
            ),
            length_bucket=selected_length_bucket,
            length_bucket_telemetry=selected_bucket_telemetry,
            distributed_plan_window=(
                self.distributed_plan_window
                if distributed_plan_window is None
                else _bounded_positive_int(
                    "distributed_plan_window", distributed_plan_window
                )
            ),
            distributed_plan_sync=(
                self.distributed_plan_sync
                if distributed_plan_sync is None
                else _distributed_plan_sync(distributed_plan_sync)
            ),
            planner_process_group=(
                self.planner_process_group
                if planner_process_group is None
                else planner_process_group
            ),
            drop_distributed_tail=(
                self.drop_distributed_tail
                if drop_distributed_tail is None
                else _bool("drop_distributed_tail", drop_distributed_tail)
            ),
            shuffle=self.shuffle if shuffle is None else _bool("shuffle", shuffle),
            sampler=selected_sampler,
            sampler_identity=selected_sampler_identity,
            seed=self.seed if seed is None else _int("seed", seed),
            epoch=self.epoch if epoch is None else _non_negative_int("epoch", epoch),
            plan_observer=(
                self.plan_observer
                if plan_observer is None
                else _plan_observer(plan_observer)
            ),
        )

    def runtime(self, **loader_kwargs: Any) -> LoadingPlan:
        """Set or override PyTorch DataLoader runtime keyword arguments."""

        merged = dict(self.loader_kwargs)
        merged.update(loader_kwargs)
        return replace(self, loader_kwargs=merged)

    @overload
    def build(self) -> DataLoader[Any]: ...

    @overload
    def build(
        self, *, session: ReaderSession, reader_factory: Callable[[], Reader]
    ) -> ReaderLoader: ...

    def build(
        self,
        *,
        session: ReaderSession | None = None,
        reader_factory: Callable[[], Reader] | None = None,
    ) -> DataLoader[Any] | ReaderLoader:
        """Build a loader, optionally reading through a reusable ReaderSession."""

        if (session is None) != (reader_factory is None):
            raise ValueError("session and reader_factory must be supplied together")
        if session is not None:
            supported = {
                "num_workers",
                "pin_memory",
                "collate_fn",
                "generator",
                "audit_name",
            }
            if set(self.loader_kwargs) - supported:
                raise ValueError(
                    "reader session does not support these DataLoader runtime kwargs: "
                    + str(sorted(set(self.loader_kwargs) - supported))
                )
            if self.loader_kwargs.get("num_workers", 0) != 0:
                raise ValueError(
                    "reader session owns workers; runtime num_workers must be zero"
                )

        if self.max_batch_memory is None:
            raise ValueError(
                "loading plan requires batch_size or max_batch_memory before build()."
            )
        if self.preset == "locality_aware" and self.cost_source is None:
            raise ValueError("locality_aware loading preset requires explicit costs.")
        if self.sampler is None and self.sampler_identity is not None:
            raise ValueError("sampler_identity requires a custom sampler.")
        # ``_DataLoader`` constructs its batch sampler synchronously.  The
        # sampler needs the dataset length to validate costs, and asking a cold
        # ``AnyDataset`` for that length would implicitly run source.prepare()
        # (which may download or convert the complete dataset).  Keep source
        # preparation explicit at this public loader boundary; the guard walks
        # known wrappers through private storage and therefore cannot trigger a
        # prepare as a side effect.
        # Store preparation opens manifest metadata and row-group layout; it
        # does not validate every sample ID unless ``preload=True``.  Preserve
        # the established cold store loader path while keeping source scans
        # (HF/TSV/CSV) explicitly prepared by the caller.
        require_prepared(
            self.dataset,
            "LoadingPlan.build",
            allow_store_prepare=True,
        )
        _require_window_planner_group(
            self.distributed_plan_sync,
            self.planner_process_group,
        )
        from .batching import _DataLoader

        loader = _DataLoader(
            self.dataset,
            costs=self.cost_source,
            max_batch_memory=self.max_batch_memory,
            cost_aggregation=self.cost_batching.cost_aggregation,
            shuffle=self.shuffle,
            sampler=self.sampler,
            sampler_identity=self.sampler_identity,
            seed=self.seed,
            epoch=self.epoch,
            planning_window=self.cost_batching.planning_window,
            distributed_plan_window=self.distributed_plan_window,
            distributed_plan_sync=self.distributed_plan_sync,
            planner_process_group=self.planner_process_group,
            locality_window=self.locality_window,
            max_batch_samples=self.max_batch_samples,
            length_bucket=self.length_bucket,
            length_bucket_telemetry=self.length_bucket_telemetry,
            max_padding_ratio=self.cost_batching.max_padding_ratio,
            ordered=self.cost_batching.ordered,
            drop_oversized=self.cost_batching.drop_oversized,
            drop_distributed_tail=self.drop_distributed_tail,
            plan_observer=self.plan_observer,
            **self.loader_kwargs,
        )
        if session is not None and reader_factory is not None:
            from .reader_session import ReaderLoader

            return ReaderLoader(loader, session, reader_factory)
        return loader

    def effective_config(self) -> dict[str, Any]:
        """Return a serializable summary of the effective loading configuration."""

        cost_source = None if self.cost_source is None else "read_only_cost_source"
        return {
            "preset": self.preset,
            "cost_source": cost_source,
            "max_batch_memory": self.max_batch_memory,
            "cost_scan": (
                "bounded_length_bucket_pool"
                if self.length_bucket is not None
                else "lazy_planning_window"
            ),
            "cost_batching": self.cost_batching.fields(),
            "shuffle": self.shuffle,
            "sampler": None if self.sampler is None else type(self.sampler).__name__,
            "sampler_identity": self.sampler_identity,
            "seed": self.seed,
            "epoch": self.epoch,
            "distributed_plan_window": self.distributed_plan_window,
            "distributed_plan_sync": self.distributed_plan_sync,
            "planner_process_group": (
                None if self.planner_process_group is None else "configured"
            ),
            "ddp_first_batch_planning": (
                "full_rank_epoch"
                if self.distributed_plan_sync == "epoch"
                else "windowed_rank_local"
            ),
            "locality_window": self.locality_window,
            "max_batch_samples": self.max_batch_samples,
            "length_bucket": (
                None if self.length_bucket is None else self.length_bucket.fields()
            ),
            "length_bucket_telemetry": (
                None
                if self.length_bucket is None
                else (
                    "injected"
                    if self.length_bucket_telemetry is not None
                    else "loader_local"
                )
            ),
            "drop_distributed_tail": self.drop_distributed_tail,
            "plan_observer": _describe(self.plan_observer),
            "planner_execution": (
                "unit_cost_local" if self.cost_source is None else "subprocess"
            ),
            "planner_prefetch_batches": 0 if self.cost_source is None else 2,
            "loader_kwargs": {
                key: _describe(value)
                for key, value in sorted(self.loader_kwargs.items())
            },
        }

    def explain(self) -> tuple[str, ...]:
        """Return concise human-readable notes for logs and benchmark reports."""

        notes = [
            f"preset={self.preset}",
            (
                "unit-cost batches"
                if self.cost_source is None
                else "explicit cost-aware batches"
            ),
            f"max_batch_memory={self.max_batch_memory}",
            f"planning_window={self.cost_batching.planning_window}",
            f"ordered={self.cost_batching.ordered}",
            f"drop_oversized={self.cost_batching.drop_oversized}",
        ]
        if self.locality_window is not None:
            notes.append(f"locality_window={self.locality_window}")
        if self.length_bucket is not None:
            notes.append("bounded asynchronous length bucket ordering")
        if self.length_bucket is not None:
            notes.append("cost reader lookups stay within bounded length bucket pools")
        else:
            notes.append("cost reader lookups stay bounded within the planning window")
        if self.distributed_plan_sync == "epoch":
            notes.append("DDP consumes the full rank-local plan before first batch")
        else:
            notes.append(
                "DDP plans bounded windows; an explicit planner process group is required"
            )
        if self.preset == "locality_aware":
            notes.append(
                "locality-aware preset preserves source locality within windows"
            )
        if self.plan_observer is not None:
            notes.append(f"plan_observer={_describe(self.plan_observer)}")
        return tuple(notes)


def _preset(value: str) -> LoadingPreset:
    if value in _PRESETS:
        return cast(LoadingPreset, value)
    choices = ", ".join(_PRESETS)
    raise ValueError(
        f"unsupported loading preset {value!r}; expected one of {choices}."
    )


def _distributed_plan_sync(value: str) -> DistributedPlanSync:
    if not isinstance(value, str):
        raise TypeError("distributed_plan_sync must be a string.")
    if value in ("epoch", "window"):
        return cast(DistributedPlanSync, value)
    raise ValueError("distributed_plan_sync must be 'epoch' or 'window'.")


def _require_window_planner_group(
    sync_mode: DistributedPlanSync,
    process_group: object | None,
) -> None:
    """Fail window-mode DDP misconfiguration at build time, not first batch.

    The authoritative checks still run at iteration; this pre-flight only
    covers the state that is already visible when ``build()`` is called, so
    loaders assembled after ``torch.distributed`` initialization fail fast
    instead of hanging or erroring inside the first ``__iter__``.
    """

    if sync_mode != "window":
        return
    try:
        from torch import distributed as dist
    except ImportError:
        return
    if not dist.is_available() or not dist.is_initialized():
        return
    try:
        world_size = dist.get_world_size()
    except Exception:
        return
    if type(world_size) is not int or world_size <= 1:
        return
    if process_group is None:
        raise RuntimeError(
            "distributed_plan_sync='window' requires an explicit planner "
            "process group. Create it before DataLoader iteration and pass it "
            "as planner_process_group; refusing to fall back to epoch planning "
            "because that would scan the full rank-local shard before batch 1."
        )
    default_group = getattr(getattr(dist, "group", None), "WORLD", None)
    if default_group is not None and process_group is default_group:
        raise ValueError(
            "planner_process_group must be a separate process group; "
            "the default DDP group is reserved for model collectives."
        )


def _bool(name: str, value: bool) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool.")
    return value


def _plan_observer(value: PlanObserver) -> PlanObserver:
    if not callable(value):
        raise TypeError("plan_observer must be callable.")
    return value


def _sampler_identity(value: str) -> str:
    """Validate a compact rank-invariant custom-sampler identity."""

    if not isinstance(value, str) or not value:
        raise TypeError("sampler_identity must be a non-empty string.")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError("sampler_identity must be valid UTF-8.") from error
    return value


def _int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    return value


def _non_negative_int(name: str, value: int) -> int:
    value = _int(name, value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative.")
    return value


def _positive_int(name: str, value: int) -> int:
    value = _int(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _bounded_positive_int(name: str, value: int) -> int:
    """Validate a loading-plan count before it reaches planner materialization."""

    resolved = _positive_int(name, value)
    if resolved > _MAX_COST_CONFIG_ENTRIES:
        raise ValueError(
            f"{name} must not exceed {_MAX_COST_CONFIG_ENTRIES} "
            "to keep cost buffers bounded."
        )
    return resolved


def _non_negative_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number.")
    converted = float(value)
    if not isfinite(converted) or converted < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return converted


def _describe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if callable(value):
        module = getattr(value, "__module__", type(value).__module__)
        name = getattr(value, "__qualname__", type(value).__qualname__)
        return f"{module}.{name}"
    return type(value).__name__
