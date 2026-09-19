"""Configuration and telemetry contracts for cost-aware batching.

This module owns the dataset-independent value objects used by the planner.
Execution, cost-source adaptation, and batch selection remain in
``dataset.batching``.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from threading import RLock
from typing import Callable, Literal

from .._runtime.logging import process_max_rss_bytes, write_warning
from .cost._cost_limits import (
    _MAX_COST_BATCH_ENTRIES,
    _MAX_COST_BUCKET_RESIDENT_ENTRIES,
    _bounded_cost_integer,
)
from .cost.types import CostStageStats


CostAggregation = Literal["sum", "padded_max"]
_MAX_COST_CONFIG_ENTRIES = _MAX_COST_BATCH_ENTRIES
_MAX_LENGTH_BUCKET_TELEMETRY_KEYS = 256

_Diagnostic = Callable[..., None]
_RssReader = Callable[[], int | None]
_LimitReader = Callable[[], int]


def _default_rss() -> int | None:
    try:
        return process_max_rss_bytes()
    except BaseException:
        return None


def _default_diagnostic(
    message: str,
    *,
    event: str,
    fields: Mapping[str, object],
) -> None:
    try:
        write_warning("cost", message, event=event, fields=fields)
    except BaseException:
        return


_diagnostic: _Diagnostic = _default_diagnostic
_rss_reader: _RssReader = _default_rss


def _default_limit() -> int:
    return _MAX_LENGTH_BUCKET_TELEMETRY_KEYS


_limit_reader: _LimitReader = _default_limit


def _batching_rss() -> int | None:
    try:
        return _rss_reader()
    except BaseException:
        return None


def _telemetry_key_limit() -> int:
    try:
        return max(1, int(_limit_reader()))
    except BaseException:
        return _MAX_LENGTH_BUCKET_TELEMETRY_KEYS


def _write_batching_diagnostic(
    message: str,
    *,
    event: str,
    fields: Mapping[str, object],
) -> None:
    """Forward diagnostics through batching's compatibility hook."""

    try:
        _diagnostic(message, event=event, fields=fields)
    except BaseException:
        return


def _install_compatibility_hooks(
    *,
    diagnostic: _Diagnostic,
    rss_reader: _RssReader,
    limit_reader: _LimitReader,
) -> None:
    """Install optional legacy hooks without importing the planner module.

    The planner registers wrappers that resolve its current warning/RSS globals
    at call time. This keeps historical diagnostic monkeypatches effective
    while the config module remains independently importable.
    """

    global _diagnostic, _rss_reader, _limit_reader
    _diagnostic = diagnostic
    _rss_reader = rss_reader
    _limit_reader = limit_reader


def _cost_aggregation(value: object) -> CostAggregation:
    if not isinstance(value, str):
        raise TypeError("cost_aggregation must be a string.")
    if value == "sum" or value == "padded_max":
        return value
    raise ValueError("cost_aggregation must be 'sum' or 'padded_max'.")


def _bounded_positive_int(
    name: str,
    value: int,
    *,
    maximum: int = _MAX_COST_CONFIG_ENTRIES,
) -> int:
    """Validate a positive planner count against the shared hard ceiling."""

    resolved = _bounded_cost_integer(value, name=name)
    if resolved <= 0:
        raise ValueError(f"{name} must be positive.")
    if resolved > maximum:
        _write_batching_diagnostic(
            f"{name} exceeds the bounded configuration limit",
            event="cost_config_limit_rejected",
            fields={
                "field": name,
                "config_limit": maximum,
                "observed_value": resolved,
                "retention_bounded": True,
                "disk_retention_bounded": True,
                "memory_retention_bounded": True,
                "process_max_rss_bytes": _batching_rss(),
            },
        )
        raise ValueError(
            f"{name} must not exceed {maximum} to keep cost buffers bounded."
        )
    return resolved


def _non_negative_float(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a number.")
    resolved = float(value)
    if not isfinite(resolved) or resolved < 0:
        raise ValueError(f"{name} must be a finite non-negative number.")
    return resolved


def _validate_bucket_buffer_config(pool_size: int, prefetch_pools: int) -> None:
    """Reject bucket settings whose combined resident references are too large."""

    resident = pool_size * (prefetch_pools + 3)
    if resident > _MAX_COST_BUCKET_RESIDENT_ENTRIES:
        _write_batching_diagnostic(
            "length bucket configuration exceeds its bounded resident-entry limit",
            event="cost_bucket_buffer_config_limit_rejected",
            fields={
                "pool_size": pool_size,
                "prefetch_pools": prefetch_pools,
                "resident_pool_entry_reference_count": resident,
                "resident_pool_entry_reference_limit": (
                    _MAX_COST_BUCKET_RESIDENT_ENTRIES
                ),
                "retention_bounded": True,
                "disk_retention_bounded": True,
                "memory_retention_bounded": True,
                "process_max_rss_bytes": _batching_rss(),
            },
        )
        raise ValueError(
            "length bucket pool_size and prefetch_pools would retain "
            f"{resident} index references; the bounded limit is "
            f"{_MAX_COST_BUCKET_RESIDENT_ENTRIES}."
        )


@dataclass(frozen=True)
class CostBatching:
    """Dataset-independent options for cost-aware batch planning."""

    cost_aggregation: CostAggregation = "sum"
    planning_window: int = 256
    max_padding_ratio: float = 0.2
    ordered: bool = False
    drop_oversized: bool = False

    def __post_init__(self) -> None:
        _cost_aggregation(self.cost_aggregation)
        _bounded_positive_int("planning_window", self.planning_window)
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
    """Bounded sortish ordering for variable-length samples."""

    pool_size: int = 2048
    shuffle_ties: bool = True
    prefetch_pools: int = 1

    def __post_init__(self) -> None:
        _bounded_positive_int("length_bucket.pool_size", self.pool_size)
        if not isinstance(self.shuffle_ties, bool):
            raise TypeError("length_bucket.shuffle_ties must be a bool.")
        _bounded_positive_int("length_bucket.prefetch_pools", self.prefetch_pools)
        _validate_bucket_buffer_config(self.pool_size, self.prefetch_pools)

    def fields(self) -> dict[str, object]:
        """Return JSON-compatible ordering configuration fields."""

        return {
            "pool_size": self.pool_size,
            "shuffle_ties": self.shuffle_ties,
            "prefetch_pools": self.prefetch_pools,
        }


@dataclass(frozen=True)
class LengthBucketStatus:
    """Monotonic rank-local counters for one bucket planning consumer."""

    demand_count: int = 0
    ready_at_demand_count: int = 0
    blocked_at_demand_count: int = 0
    failed_demand_count: int = 0
    cancelled_demand_count: int = 0
    demand_wait_total_seconds: float = 0.0
    demand_wait_max_seconds: float = 0.0
    stage_metrics: Mapping[str, CostStageStats] = field(default_factory=dict)


class LengthBucketTelemetry:
    """Thread-safe telemetry explicitly owned by one bucket consumer."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._demand_count = 0
        self._ready_at_demand_count = 0
        self._blocked_at_demand_count = 0
        self._failed_demand_count = 0
        self._cancelled_demand_count = 0
        self._demand_wait_total_seconds = 0.0
        self._demand_wait_max_seconds = 0.0
        self._stage_metrics: OrderedDict[str, CostStageStats] = OrderedDict()
        self._warning_epochs: OrderedDict[tuple[str, str], int] = OrderedDict()
        self._warning_key_evicted_count = 0
        self._warning_key_truncation_logged = False

    def status(self) -> LengthBucketStatus:
        """Return a detached counter snapshot without waiting for bucket work."""

        with self._lock:
            return LengthBucketStatus(
                demand_count=self._demand_count,
                ready_at_demand_count=self._ready_at_demand_count,
                blocked_at_demand_count=self._blocked_at_demand_count,
                failed_demand_count=self._failed_demand_count,
                cancelled_demand_count=self._cancelled_demand_count,
                demand_wait_total_seconds=self._demand_wait_total_seconds,
                demand_wait_max_seconds=self._demand_wait_max_seconds,
                stage_metrics=dict(self._stage_metrics),
            )

    def _record_demand(
        self,
        *,
        ready_at_demand: bool,
        elapsed: float,
        failed: bool,
        cancelled: bool,
    ) -> None:
        if failed and cancelled:
            raise ValueError("bucket demand cannot be both failed and cancelled.")
        waited = max(0.0, float(elapsed))
        with self._lock:
            self._demand_count += 1
            if cancelled:
                self._cancelled_demand_count += 1
            elif failed:
                self._failed_demand_count += 1
            elif ready_at_demand:
                self._ready_at_demand_count += 1
            else:
                self._blocked_at_demand_count += 1
                self._demand_wait_total_seconds += waited
                self._demand_wait_max_seconds = max(
                    self._demand_wait_max_seconds,
                    waited,
                )

    def _record_stage(self, stage: str, elapsed: float) -> None:
        measured = max(0.0, float(elapsed))
        with self._lock:
            previous = self._stage_metrics.pop(stage, CostStageStats())
            self._stage_metrics[stage] = CostStageStats(
                count=previous.count + 1,
                total_seconds=previous.total_seconds + measured,
                last_seconds=measured,
            )
            while len(self._stage_metrics) > _telemetry_key_limit():
                self._stage_metrics.popitem(last=False)

    def _claim_warning(self, *, epoch: int, reason: str, stage: str = "") -> bool:
        """Return whether this is the first matching warning in an epoch."""

        key = (reason, stage)
        with self._lock:
            if self._warning_epochs.get(key) == epoch:
                return False
            self._warning_epochs.pop(key, None)
            self._warning_epochs[key] = epoch
            while len(self._warning_epochs) > _telemetry_key_limit():
                self._warning_epochs.popitem(last=False)
                self._warning_key_evicted_count += 1
                if not self._warning_key_truncation_logged:
                    self._warning_key_truncation_logged = True
                    _write_batching_diagnostic(
                        "length bucket warning-key telemetry reached its bounded limit",
                        event="cost_bucket_warning_key_retention_truncated",
                        fields={
                            "warning_key_limit": _telemetry_key_limit(),
                            "warning_key_evicted_count": self._warning_key_evicted_count,
                            "retention_bounded": True,
                            "memory_retention_bounded": True,
                            "process_max_rss_bytes": _batching_rss(),
                            "disk_retention_bounded": True,
                        },
                    )
            return True


class PlannerTelemetry:
    """Bounded timing statistics for one planner iteration, without execution state."""

    def __init__(self) -> None:
        self.operations = 0
        self.errors = 0
        self.ready_count = 0
        self.total_ms = 0.0
        self.wait_ms = 0.0
        self.sync_ms = 0.0
        self.ready_latencies: deque[float] = deque(maxlen=4096)

    def record(
        self,
        elapsed_ms: float,
        wait_ms: float,
        sync_ms: float,
        *,
        ready: bool = False,
        error: bool = False,
    ) -> None:
        self.operations += 1
        self.total_ms += max(0.0, elapsed_ms)
        bounded_wait_ms = max(0.0, min(elapsed_ms, wait_ms))
        self.wait_ms += bounded_wait_ms
        remaining_ms = max(0.0, elapsed_ms - bounded_wait_ms)
        bounded_sync_ms = max(0.0, min(remaining_ms, sync_ms))
        self.sync_ms += bounded_sync_ms
        if ready:
            self.ready_count += 1
            self.ready_latencies.append(max(0.0, elapsed_ms))
        if error:
            self.errors += 1

    def summary(self) -> dict[str, object]:
        values = sorted(self.ready_latencies)
        if values:
            p50 = values[(len(values) - 1) // 2]
            p95 = values[min(len(values) - 1, int(len(values) * 0.95))]
            maximum = values[-1]
        else:
            p50 = p95 = maximum = 0.0
        compute_ms = max(0.0, self.total_ms - self.wait_ms - self.sync_ms)
        dominant = max(
            (
                ("cost_wait", self.wait_ms),
                ("plan_sync", self.sync_ms),
                ("planner", compute_ms),
            ),
            key=lambda item: item[1],
        )
        dominant_stage = "none" if dominant[1] <= 0.0 else dominant[0]
        return {
            "planner_summary_schema_version": 2,
            "planner_operations": self.operations,
            "planner_ready_operations": self.ready_count,
            "planner_error_operations": self.errors,
            "planner_total_ms": self.total_ms,
            "planner_wait_ms": self.wait_ms,
            "planner_sync_ms": self.sync_ms,
            "planner_compute_ms": compute_ms,
            "planner_dominant_stage": dominant_stage,
            "dominant_stage": dominant_stage,
            "planner_wait_fraction": 0.0
            if self.total_ms <= 0.0
            else self.wait_ms / self.total_ms,
            "planner_sync_fraction": 0.0
            if self.total_ms <= 0.0
            else self.sync_ms / self.total_ms,
            "planner_compute_fraction": 0.0
            if self.total_ms <= 0.0
            else compute_ms / self.total_ms,
            "planner_latency_p50_ms": p50,
            "planner_latency_p95_ms": p95,
            "planner_latency_max_ms": maximum,
            "planner_latency_sample_count": len(self.ready_latencies),
            "planner_latency_sample_bounded": True,
        }

    @staticmethod
    def batch(elapsed_ms: float, timing: Mapping[str, float]) -> dict[str, object]:
        wait_ms = max(0.0, min(elapsed_ms, timing.get("wait_ms", 0.0)))
        remaining_ms = max(0.0, elapsed_ms - wait_ms)
        sync_ms = max(0.0, min(remaining_ms, timing.get("sync_ms", 0.0)))
        remaining_ms -= sync_ms
        compute_ms = max(0.0, remaining_ms)
        dominant = max(
            (("cost_wait", wait_ms), ("plan_sync", sync_ms), ("planner", compute_ms)),
            key=lambda item: item[1],
        )
        dominant_stage = "none" if dominant[1] <= 0.0 else dominant[0]
        return {
            "planner_wait_ms": wait_ms,
            "planner_sync_ms": sync_ms,
            "planner_compute_ms": compute_ms,
            "planner_dominant_stage": dominant_stage,
            "dominant_stage": dominant_stage,
        }


__all__ = [
    "CostAggregation",
    "CostBatching",
    "LengthBucketOrder",
    "LengthBucketStatus",
    "LengthBucketTelemetry",
    "_MAX_COST_CONFIG_ENTRIES",
    "_MAX_LENGTH_BUCKET_TELEMETRY_KEYS",
    "_install_compatibility_hooks",
    "_cost_aggregation",
    "_bounded_positive_int",
    "_non_negative_float",
    "_validate_bucket_buffer_config",
]
