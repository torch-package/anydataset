"""Low-overhead counters shared by dataset runtime performance logs.

The counters measure stage boundaries owned by AnyDataset. Local CUDA providers
may also attach Torch allocator telemetry; provider internals, external device
processes, and retained sample data remain outside this boundary. Optional
caller-owned work metrics may inspect each output transiently and return scalar
units for aggregation.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite
from typing import Any

from .device_memory import TorchCudaMemoryTracker
from .logging import write_info, write_warning
from .progress import write_progress_message


DEFAULT_PERFORMANCE_PROGRESS_INTERVAL = 300.0


def mean(total: int | float, count: int | float) -> float:
    """Return a zero-safe arithmetic mean."""

    if count <= 0:
        return 0.0
    return total / count


def rate(total: int | float, elapsed: int | float) -> float:
    """Return a zero-safe rate for a wall-clock or service interval."""

    if elapsed <= 0:
        return 0.0
    return total / elapsed


def emit_performance_warnings(
    source: str,
    warnings: Sequence[Mapping[str, object]],
    seen_codes: set[str],
) -> None:
    """Write each performance warning code at most once per run."""

    for warning in warnings:
        code = warning.get("code")
        if not isinstance(code, str) or code in seen_codes:
            continue
        seen_codes.add(code)
        write_warning(
            source,
            str(warning["message"]),
            event=f"{source}_performance_warning",
            fields=warning,
        )


@dataclass
class BatchStats:
    """Accumulate call counts, batch sizes, and boundary service time."""

    calls: int = 0
    samples: int = 0
    batch_size_min: int | None = None
    batch_size_max: int | None = None
    elapsed_seconds: float = 0.0

    def record(self, batch_size: int, elapsed: float) -> None:
        self.calls += 1
        self.samples += batch_size
        self.elapsed_seconds += elapsed
        if self.batch_size_min is None:
            self.batch_size_min = batch_size
        else:
            self.batch_size_min = min(self.batch_size_min, batch_size)
        if self.batch_size_max is None:
            self.batch_size_max = batch_size
        else:
            self.batch_size_max = max(self.batch_size_max, batch_size)

    @property
    def batch_size_mean(self) -> float:
        return mean(self.samples, self.calls)

    @property
    def call_seconds_mean(self) -> float:
        return mean(self.elapsed_seconds, self.calls)

    @property
    def service_samples_per_second(self) -> float:
        return rate(self.samples, self.elapsed_seconds)


@dataclass
class BatchCostStats:
    """Accumulate opaque sample costs emitted by a cost-aware planner."""

    name: str
    budget: int
    planned_batches: int = 0
    planned_samples: int = 0
    sample_cost_sum: int = 0
    sample_cost_min: int | None = None
    sample_cost_max: int | None = None
    batch_cost_sum: int = 0
    batch_cost_min: int | None = None
    batch_cost_max: int | None = None

    def record(
        self,
        sample_costs: Sequence[int],
        batch_cost: int,
    ) -> None:
        """Record one planner-emitted batch without touching provider inputs."""

        if not sample_costs:
            raise ValueError("planned batch must contain at least one sample cost.")
        if any(cost <= 0 for cost in sample_costs):
            raise ValueError("planned sample costs must be positive.")
        if batch_cost <= 0:
            raise ValueError("planned batch cost must be positive.")
        self.planned_batches += 1
        self.planned_samples += len(sample_costs)
        self.sample_cost_sum += sum(sample_costs)
        self.batch_cost_sum += batch_cost
        minimum = min(sample_costs)
        maximum = max(sample_costs)
        self.sample_cost_min = (
            minimum
            if self.sample_cost_min is None
            else min(self.sample_cost_min, minimum)
        )
        self.sample_cost_max = (
            maximum
            if self.sample_cost_max is None
            else max(self.sample_cost_max, maximum)
        )
        self.batch_cost_min = (
            batch_cost
            if self.batch_cost_min is None
            else min(self.batch_cost_min, batch_cost)
        )
        self.batch_cost_max = (
            batch_cost
            if self.batch_cost_max is None
            else max(self.batch_cost_max, batch_cost)
        )

    def fields(self) -> dict[str, object]:
        """Return JSON-compatible planner counters."""

        return {
            "cost_name": self.name,
            "max_batch_memory": self.budget,
            "planned_batches": self.planned_batches,
            "planned_samples": self.planned_samples,
            "sample_cost_sum": self.sample_cost_sum,
            "sample_cost_min": self.sample_cost_min,
            "sample_cost_mean": mean(self.sample_cost_sum, self.planned_samples),
            "sample_cost_max": self.sample_cost_max,
            "batch_cost_sum": self.batch_cost_sum,
            "batch_cost_min": self.batch_cost_min,
            "batch_cost_mean": mean(self.batch_cost_sum, self.planned_batches),
            "batch_cost_max": self.batch_cost_max,
            "batch_budget_utilization_mean": rate(
                self.batch_cost_sum,
                self.budget * self.planned_batches,
            ),
            "batch_budget_utilization_max": rate(
                self.batch_cost_max or 0,
                self.budget,
            ),
        }


@dataclass
class WorkStats:
    """Accumulate one caller-named unit over materialized output samples."""

    count: int = 0
    total: float = 0.0
    minimum: float | None = None
    maximum: float | None = None

    def record(self, value: int | float) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("materialization work metric must return an int or float.")
        resolved = float(value)
        if not isfinite(resolved) or resolved < 0.0:
            raise ValueError(
                "materialization work metric must return a finite non-negative value."
            )
        self.count += 1
        self.total += resolved
        self.minimum = resolved if self.minimum is None else min(self.minimum, resolved)
        self.maximum = resolved if self.maximum is None else max(self.maximum, resolved)

    def fields(
        self,
        *,
        operation_seconds: float,
        wall_seconds: float,
    ) -> dict[str, object]:
        return {
            "count": self.count,
            "sum": self.total,
            "min": self.minimum,
            "mean": mean(self.total, self.count),
            "max": self.maximum,
            "provider_units_per_second": rate(self.total, operation_seconds),
            "wall_clock_units_per_second": rate(self.total, wall_seconds),
        }


@dataclass
class PeriodicPerformanceReporter:
    """Emit a bounded-rate performance snapshot while a pipeline is running."""

    source: str
    event: str
    worker_id: int | None = None
    interval_seconds: float = DEFAULT_PERFORMANCE_PROGRESS_INTERVAL
    context: Mapping[str, object] = field(default_factory=dict)
    _last_report_at: float | None = field(default=None, init=False, repr=False)
    _warning_codes: set[str] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("performance report source must be non-empty.")
        if not isinstance(self.event, str) or not self.event.strip():
            raise ValueError("performance report event must be non-empty.")
        if isinstance(self.interval_seconds, bool) or not isinstance(
            self.interval_seconds, (int, float)
        ):
            raise TypeError("performance report interval must be a number.")
        if self.interval_seconds <= 0.0:
            raise ValueError("performance report interval must be positive.")

    def maybe_report(
        self,
        fields_factory: Callable[[], Mapping[str, object]],
        *,
        force: bool = False,
    ) -> bool:
        """Emit one snapshot when the configured interval has elapsed."""

        now = time.perf_counter()
        if (
            not force
            and self._last_report_at is not None
            and now - self._last_report_at < self.interval_seconds
        ):
            return False
        fields = dict(fields_factory())
        fields.update(self.context)
        fields["report_kind"] = "progress"
        add_wait_diagnostics(fields, wall_seconds_key="elapsed_seconds")
        warnings = wait_warnings(fields)
        fields["performance_warnings"] = list(warnings)
        elapsed = _number(fields.get("elapsed_seconds"))
        samples = _number(
            fields.get("processed_samples", fields.get("scan_samples", 0))
        )
        rate_value = _number(fields.get("wall_clock_samples_per_second", 0.0))
        bottleneck = fields.get("wait_bottleneck")
        message = (
            f"{self.source} performance progress: "
            f"worker={self.worker_id if self.worker_id is not None else 'main'} "
            f"samples={int(samples)} rate={rate_value:.1f}/s "
            f"reader_wait={_number(fields.get('reader_wait_seconds')):.2f}s "
            f"provider_wait={_number(fields.get('provider_wait_seconds')):.2f}s "
            f"writer_wait={_number(fields.get('writer_wait_seconds')):.2f}s "
            f"bottleneck={bottleneck or 'none'} elapsed={elapsed:.1f}s"
        )
        write_info(self.source, message, event=self.event, fields=fields)
        if self.worker_id in (None, 0):
            write_progress_message(self.source, message)
        emit_performance_warnings(self.source, warnings, self._warning_codes)
        self._last_report_at = now
        return True


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return float(value)


@dataclass
class PipelineWorkerStats:
    """Shared reader/operation/writer counters for one pipeline worker."""

    worker: int
    operation: str
    operation_name: str
    requested_batch_size: int
    num_workers: int
    prefetch_factor: int | None
    device: str | None = None
    setup_seconds: float = 0.0
    started_at: float = field(default_factory=time.perf_counter)
    processed_samples: int = 0
    selected_samples: int = 0
    loader: BatchStats = field(default_factory=BatchStats)
    operation_calls: BatchStats = field(default_factory=BatchStats)
    identity: BatchStats = field(default_factory=BatchStats)
    postprocess: BatchStats = field(default_factory=BatchStats)
    writer: BatchStats = field(default_factory=BatchStats)
    writer_pending: int | None = None
    writer_pending_max: int = 0
    writer_backpressure_seconds: float = 0.0
    writer_wait_seconds: float = 0.0
    oom_count: int = 0
    output_queue_blocked_seconds: float = 0.0
    batch_cost: BatchCostStats | None = field(default=None, repr=False)
    work_metrics: Mapping[str, Callable[[Any], int | float]] = field(
        default_factory=dict,
        repr=False,
    )
    work_units: dict[str, WorkStats] = field(default_factory=dict, init=False)
    work_metric_seconds: float = field(default=0.0, init=False)
    device_memory: TorchCudaMemoryTracker | None = field(
        default=None,
        init=False,
        repr=False,
    )
    progress_reporter: PeriodicPerformanceReporter | None = field(
        default=None,
        repr=False,
    )

    def __post_init__(self) -> None:
        for name, metric in self.work_metrics.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("work metric names must be non-empty strings.")
            if not callable(metric):
                raise TypeError("work metrics must be callable.")
            self.work_units[name] = WorkStats()

    def start_device_memory(self) -> None:
        """Start allocator telemetry before constructing a local provider."""

        if self.device is None or self.device_memory is not None:
            return
        tracker = TorchCudaMemoryTracker(self.device)
        tracker.start()
        self.device_memory = tracker

    def _report_progress(self) -> None:
        reporter = self.progress_reporter
        if reporter is not None:
            reporter.maybe_report(lambda: self.fields(status="running"))

    def record_loader(self, batch_size: int, elapsed: float) -> None:
        self.loader.record(batch_size, elapsed)
        self._report_progress()

    def record_outputs(self, outputs: Sequence[Any]) -> None:
        """Measure optional caller-defined units on provider outputs."""

        started = time.perf_counter()
        try:
            for output in outputs:
                for name, metric in self.work_metrics.items():
                    self.work_units[name].record(metric(output))
        finally:
            self.work_metric_seconds += time.perf_counter() - started
        self._report_progress()

    def record_plan(
        self,
        indexes: Sequence[int],
        sample_costs: Sequence[int],
        batch_cost: int,
        budget: int,
    ) -> None:
        """Record one cost-aware plan emitted by the active DataLoader."""

        if self.batch_cost is None:
            return
        if len(indexes) != len(sample_costs):
            raise ValueError("planned indexes and sample costs must have equal length.")
        if budget != self.batch_cost.budget:
            raise ValueError("planned batch budget changed during one worker run.")
        self.batch_cost.record(sample_costs, batch_cost)
        self._report_progress()

    def record_operation(self, batch_size: int, elapsed: float) -> None:
        self.operation_calls.record(batch_size, elapsed)
        self._report_progress()

    def record_scalar_operations(self, calls: int, elapsed: float) -> None:
        if calls <= 0:
            return
        self.operation_calls.calls += calls
        self.operation_calls.samples += calls
        self.operation_calls.elapsed_seconds += elapsed
        self.operation_calls.batch_size_min = 1
        self.operation_calls.batch_size_max = 1
        self._report_progress()

    def record_identity(self, batch_size: int, elapsed: float) -> None:
        self.identity.record(batch_size, elapsed)
        self._report_progress()

    def record_postprocess(self, batch_size: int, elapsed: float) -> None:
        self.postprocess.record(batch_size, elapsed)
        self._report_progress()

    def record_writer_submit(self, pending: int) -> None:
        self.writer_pending = pending
        self.writer_pending_max = max(self.writer_pending_max, pending)
        self._report_progress()

    def record_writer_complete(
        self,
        samples: int,
        pending: int,
        elapsed: float,
    ) -> None:
        self.writer.record(samples, elapsed)
        self.writer_pending = pending
        self.writer_pending_max = max(self.writer_pending_max, pending)
        self._report_progress()

    def record_writer_backpressure(self, elapsed: float) -> None:
        self.writer_backpressure_seconds += elapsed
        self._report_progress()

    def record_writer_wait(self, elapsed: float) -> None:
        self.writer_wait_seconds += elapsed
        self._report_progress()

    @property
    def split_call_ratio(self) -> float:
        return rate(self.oom_count, self.operation_calls.calls)

    def fields(
        self,
        *,
        status: str,
        error_type: str | None = None,
    ) -> dict[str, object]:
        elapsed = time.perf_counter() - self.started_at
        operation = self.operation
        fields: dict[str, object] = {
            "worker": self.worker,
            "status": status,
            operation: self.operation_name,
            "requested_batch_size": self.requested_batch_size,
            "num_workers": self.num_workers,
            "prefetch_factor": self.prefetch_factor,
            "processed_samples": self.processed_samples,
            "selected_samples": self.selected_samples,
            "loader_batches": self.loader.calls,
            "loader_samples": self.loader.samples,
            "loader_batch_size_min": self.loader.batch_size_min,
            "loader_batch_size_mean": self.loader.batch_size_mean,
            "loader_batch_size_max": self.loader.batch_size_max,
            "loader_wait_seconds": self.loader.elapsed_seconds,
            "reader_wait_seconds": self.loader.elapsed_seconds,
            "loader_wait_seconds_mean": self.loader.call_seconds_mean,
            "loader_service_samples_per_second": (
                self.loader.service_samples_per_second
            ),
            f"{operation}_setup_seconds": self.setup_seconds,
            f"{operation}_calls": self.operation_calls.calls,
            f"{operation}_samples": self.operation_calls.samples,
            f"{operation}_batch_size_min": self.operation_calls.batch_size_min,
            f"{operation}_batch_size_mean": self.operation_calls.batch_size_mean,
            f"{operation}_batch_size_max": self.operation_calls.batch_size_max,
            f"{operation}_seconds": self.operation_calls.elapsed_seconds,
            "provider_wait_seconds": self.operation_calls.elapsed_seconds,
            f"{operation}_call_seconds_mean": self.operation_calls.call_seconds_mean,
            f"{operation}_service_samples_per_second": (
                self.operation_calls.service_samples_per_second
            ),
            "identity_batches": self.identity.calls,
            "identity_samples": self.identity.samples,
            "identity_seconds": self.identity.elapsed_seconds,
            "identity_seconds_mean": self.identity.call_seconds_mean,
            "identity_service_samples_per_second": (
                self.identity.service_samples_per_second
            ),
            "postprocess_batches": self.postprocess.calls,
            "postprocess_samples": self.postprocess.samples,
            "postprocess_seconds": self.postprocess.elapsed_seconds,
            "postprocess_seconds_mean": self.postprocess.call_seconds_mean,
            "postprocess_service_samples_per_second": (
                self.postprocess.service_samples_per_second
            ),
            "writer_jobs": self.writer.calls,
            "writer_samples": self.writer.samples,
            "writer_job_seconds": self.writer.elapsed_seconds,
            "writer_job_seconds_mean": self.writer.call_seconds_mean,
            "writer_service_samples_per_second": (
                self.writer.service_samples_per_second
            ),
            "writer_pending": self.writer_pending,
            "writer_pending_max": self.writer_pending_max,
            "writer_backpressure_seconds": self.writer_backpressure_seconds,
            "writer_wait_seconds": self.writer_wait_seconds,
            "oom_count": self.oom_count,
            "split_call_ratio": self.split_call_ratio,
            "output_queue_blocked_seconds": self.output_queue_blocked_seconds,
            "elapsed_seconds": elapsed,
            "worker_elapsed_seconds": elapsed,
            "wall_clock_samples_per_second": rate(
                self.processed_samples,
                elapsed,
            ),
            # Compatibility with the original filter worker summary.
            "samples_per_second": rate(self.processed_samples, elapsed),
        }
        if self.device is not None:
            fields["device"] = self.device
        if self.device_memory is not None:
            fields.update(self.device_memory.fields())
        if self.batch_cost is not None:
            fields.update(self.batch_cost.fields())
        if self.work_units:
            fields["work_metric_seconds"] = self.work_metric_seconds
            fields["work_units"] = {
                name: stats.fields(
                    operation_seconds=self.operation_calls.elapsed_seconds,
                    wall_seconds=elapsed,
                )
                for name, stats in self.work_units.items()
            }
        if operation == "provider":
            fields["provider_load_seconds"] = self.setup_seconds
        if error_type is not None:
            fields["error_type"] = error_type
        return fields


def aggregate_worker_summaries(
    summaries: Sequence[Mapping[str, object]],
    *,
    operation: str,
) -> dict[str, object]:
    """Aggregate ``PipelineWorkerStats.fields()`` dictionaries."""

    operation_samples = _sum_int(summaries, f"{operation}_samples")
    operation_calls = _sum_int(summaries, f"{operation}_calls")
    operation_seconds = _sum_float(summaries, f"{operation}_seconds")
    loader_samples = _sum_int(summaries, "loader_samples")
    loader_batches = _sum_int(summaries, "loader_batches")
    writer_samples = _sum_int(summaries, "writer_samples")
    writer_jobs = _sum_int(summaries, "writer_jobs")
    writer_seconds = _sum_float(summaries, "writer_job_seconds")
    identity_samples = _sum_int(summaries, "identity_samples")
    identity_batches = _sum_int(summaries, "identity_batches")
    identity_seconds = _sum_float(summaries, "identity_seconds")
    postprocess_samples = _sum_int(summaries, "postprocess_samples")
    postprocess_batches = _sum_int(summaries, "postprocess_batches")
    postprocess_seconds = _sum_float(summaries, "postprocess_seconds")
    setup_seconds = _sum_float(summaries, f"{operation}_setup_seconds")
    oom_count = _sum_int(summaries, "oom_count")
    fields: dict[str, object] = {
        "worker_count": len(summaries),
        "processed_samples": _sum_int(summaries, "processed_samples"),
        "selected_samples": _sum_int(summaries, "selected_samples"),
        "loader_batches": loader_batches,
        "loader_samples": loader_samples,
        "loader_batch_size_min": _summary_min(summaries, "loader_batch_size_min"),
        "loader_batch_size_mean": mean(loader_samples, loader_batches),
        "loader_batch_size_max": _summary_max(summaries, "loader_batch_size_max"),
        "loader_wait_seconds": _sum_float(summaries, "loader_wait_seconds"),
        "reader_wait_seconds": _sum_float(summaries, "reader_wait_seconds"),
        "loader_wait_seconds_mean": mean(
            _sum_float(summaries, "loader_wait_seconds"), loader_batches
        ),
        "loader_service_samples_per_second": rate(
            loader_samples, _sum_float(summaries, "loader_wait_seconds")
        ),
        f"{operation}_setup_seconds": setup_seconds,
        f"{operation}_setup_seconds_max": _summary_max_float(
            summaries, f"{operation}_setup_seconds"
        ),
        f"{operation}_calls": operation_calls,
        f"{operation}_samples": operation_samples,
        f"{operation}_batch_size_min": _summary_min(
            summaries, f"{operation}_batch_size_min"
        ),
        f"{operation}_batch_size_mean": mean(operation_samples, operation_calls),
        f"{operation}_batch_size_max": _summary_max(
            summaries, f"{operation}_batch_size_max"
        ),
        f"{operation}_seconds": operation_seconds,
        "provider_wait_seconds": operation_seconds,
        f"{operation}_call_seconds_mean": mean(operation_seconds, operation_calls),
        f"{operation}_service_samples_per_second": rate(
            operation_samples, operation_seconds
        ),
        "identity_batches": identity_batches,
        "identity_samples": identity_samples,
        "identity_seconds": identity_seconds,
        "identity_seconds_mean": mean(identity_seconds, identity_batches),
        "identity_service_samples_per_second": rate(identity_samples, identity_seconds),
        "postprocess_batches": postprocess_batches,
        "postprocess_samples": postprocess_samples,
        "postprocess_seconds": postprocess_seconds,
        "postprocess_seconds_mean": mean(postprocess_seconds, postprocess_batches),
        "postprocess_service_samples_per_second": rate(
            postprocess_samples, postprocess_seconds
        ),
        "writer_jobs": writer_jobs,
        "writer_samples": writer_samples,
        "writer_job_seconds": writer_seconds,
        "writer_job_seconds_mean": mean(writer_seconds, writer_jobs),
        "writer_service_samples_per_second": rate(writer_samples, writer_seconds),
        "writer_pending_max": _summary_max_value(summaries, "writer_pending_max"),
        "writer_backpressure_seconds": _sum_float(
            summaries, "writer_backpressure_seconds"
        ),
        "writer_wait_seconds": _sum_float(summaries, "writer_wait_seconds"),
        "oom_count": oom_count,
        "split_call_ratio": rate(oom_count, operation_calls),
        "output_queue_blocked_seconds": _sum_float(
            summaries, "output_queue_blocked_seconds"
        ),
        "worker_elapsed_seconds_sum": _sum_float(summaries, "worker_elapsed_seconds"),
        "worker_elapsed_seconds_max": _summary_max_float(
            summaries, "worker_elapsed_seconds"
        ),
    }
    if operation == "provider":
        fields["provider_load_seconds"] = setup_seconds
        fields["provider_load_seconds_max"] = _summary_max_float(
            summaries, "provider_load_seconds"
        )
    add_wait_diagnostics(fields)
    fields.update(_aggregate_torch_cuda_memory(summaries))
    fields.update(_aggregate_batch_costs(summaries))
    fields.update(
        _aggregate_work_units(
            summaries,
            operation_seconds=operation_seconds,
            wall_seconds=_summary_max_float(summaries, "worker_elapsed_seconds"),
        )
    )
    if any("work_metric_seconds" in summary for summary in summaries):
        fields["work_metric_seconds"] = _sum_float(
            summaries,
            "work_metric_seconds",
        )
    return fields


def add_wait_diagnostics(
    fields: dict[str, object],
    *,
    wall_seconds_key: str = "worker_elapsed_seconds_sum",
) -> None:
    """Add comparable wait shares and a conservative bottleneck hint."""

    wall = fields.get(wall_seconds_key, 0.0)
    if not isinstance(wall, (int, float)) or isinstance(wall, bool) or wall <= 0:
        fields["reader_wait_fraction"] = 0.0
        fields["provider_wait_fraction"] = 0.0
        fields["writer_wait_fraction"] = 0.0
        fields["wait_bottleneck"] = None
        return
    waits: dict[str, float] = {}
    for stage in ("reader", "provider", "writer"):
        value = fields.get(f"{stage}_wait_seconds", 0.0)
        waits[stage] = (
            float(value)
            if isinstance(value, (int, float)) and not isinstance(value, bool)
            else 0.0
        )
    for name, elapsed in waits.items():
        fields[f"{name}_wait_fraction"] = rate(elapsed, wall)
    fields["wait_bottleneck"] = (
        max(waits, key=lambda name: waits[name]) if any(waits.values()) else None
    )


def wait_warnings(
    fields: Mapping[str, object],
    *,
    threshold: float = 0.5,
    min_observed_seconds: float = 1.0,
) -> tuple[dict[str, object], ...]:
    """Return actionable warnings for a completed pipeline report."""

    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError("warning threshold must be a number.")
    if threshold <= 0.0 or threshold > 1.0:
        raise ValueError("warning threshold must be in (0, 1].")
    if isinstance(min_observed_seconds, bool) or not isinstance(
        min_observed_seconds, (int, float)
    ):
        raise TypeError("minimum observed seconds must be a number.")
    if min_observed_seconds < 0.0:
        raise ValueError("minimum observed seconds must be non-negative.")
    observed = fields.get(
        "worker_elapsed_seconds_sum",
        fields.get("elapsed_seconds", 0.0),
    )
    if (
        not isinstance(observed, (int, float))
        or isinstance(observed, bool)
        or observed < min_observed_seconds
    ):
        return ()
    fractions = {
        stage: fields.get(f"{stage}_wait_fraction", 0.0)
        for stage in ("reader", "provider", "writer")
    }
    numeric = {
        stage: float(value)
        for stage, value in fractions.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    if not numeric:
        return ()
    stage = max(numeric, key=lambda name: numeric[name])
    fraction = numeric[stage]
    if fraction < threshold:
        return ()
    if stage == "reader":
        message = (
            "reader is the dominant wait stage; inspect source I/O, "
            "DataLoader workers, and prefetch settings."
        )
    elif stage == "provider":
        message = (
            "provider is the dominant wait stage; inspect provider batch "
            "size, device placement, and provider service time."
        )
    else:
        message = (
            "writer is the dominant wait stage; inspect write workers, "
            "prefetch capacity, and storage latency."
        )
    return (
        {
            "code": f"{stage}_wait_dominant",
            "stage": stage,
            "fraction": fraction,
            "threshold": float(threshold),
            "message": message,
        },
    )


def _aggregate_batch_costs(
    summaries: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    tracked = tuple(summary for summary in summaries if "cost_name" in summary)
    if not tracked:
        return {}
    names: set[str] = set()
    budgets: set[int] = set()
    for summary in tracked:
        name = summary.get("cost_name")
        budget = summary.get("max_batch_memory")
        if not isinstance(name, str) or type(budget) is not int:
            raise TypeError("worker cost summaries contain invalid configuration.")
        names.add(name)
        budgets.add(budget)
    if len(names) != 1 or len(budgets) != 1:
        raise ValueError("worker cost summaries must share one name and budget.")
    name = next(iter(names))
    budget = next(iter(budgets))
    planned_batches = _sum_int(tracked, "planned_batches")
    planned_samples = _sum_int(tracked, "planned_samples")
    batch_cost_sum = _sum_int(tracked, "batch_cost_sum")
    fields: dict[str, object] = {
        "cost_name": name,
        "max_batch_memory": budget,
        "planned_batches": planned_batches,
        "planned_samples": planned_samples,
        "sample_cost_sum": _sum_int(tracked, "sample_cost_sum"),
        "sample_cost_min": _summary_min(tracked, "sample_cost_min"),
        "sample_cost_mean": mean(
            _sum_int(tracked, "sample_cost_sum"),
            planned_samples,
        ),
        "sample_cost_max": _summary_max(tracked, "sample_cost_max"),
        "batch_cost_sum": batch_cost_sum,
        "batch_cost_min": _summary_min(tracked, "batch_cost_min"),
        "batch_cost_mean": mean(batch_cost_sum, planned_batches),
        "batch_cost_max": _summary_max(tracked, "batch_cost_max"),
        "batch_budget_utilization_mean": rate(
            batch_cost_sum,
            budget * planned_batches,
        ),
        "batch_budget_utilization_max": rate(
            int(_summary_max(tracked, "batch_cost_max") or 0),
            budget,
        ),
    }
    return fields


def _aggregate_work_units(
    summaries: Sequence[Mapping[str, object]],
    *,
    operation_seconds: float,
    wall_seconds: float,
) -> dict[str, object]:
    unit_names: set[str] = set()
    for summary in summaries:
        value = summary.get("work_units")
        if isinstance(value, Mapping):
            unit_names.update(name for name in value if isinstance(name, str))
    if not unit_names:
        return {}

    aggregated: dict[str, object] = {}
    for name in sorted(unit_names):
        records: list[Mapping[str, object]] = []
        for summary in summaries:
            value = summary.get("work_units")
            if not isinstance(value, Mapping):
                continue
            record = value.get(name)
            if isinstance(record, Mapping):
                records.append(record)
        total = sum(
            float(value)
            for record in records
            if isinstance((value := record.get("sum")), (int, float))
            and not isinstance(value, bool)
        )
        count = _sum_int(records, "count")
        minimum = _summary_min_float(records, "min")
        maximum = _summary_max_float(records, "max")
        aggregated[name] = {
            "count": count,
            "sum": total,
            "min": minimum,
            "mean": mean(total, count),
            "max": maximum,
            "provider_units_per_second": rate(total, operation_seconds),
            "wall_clock_units_per_second": rate(total, wall_seconds),
        }
    return {"work_units": aggregated}


def _aggregate_torch_cuda_memory(
    summaries: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    tracked = tuple(
        summary
        for summary in summaries
        if summary.get("torch_cuda_memory_scope") == "provider_lifetime"
    )
    if not tracked:
        return {}
    fields: dict[str, object] = {
        "torch_cuda_memory_scope": "provider_lifetime",
        "torch_cuda_memory_worker_count": len(tracked),
    }
    for key in (
        "torch_cuda_memory_allocated_bytes",
        "torch_cuda_memory_reserved_bytes",
        "torch_cuda_peak_allocated_bytes",
        "torch_cuda_peak_reserved_bytes",
    ):
        fields[f"{key}_sum"] = _sum_int(tracked, key)
        fields[f"{key}_max"] = _summary_max_value(tracked, key)
    return fields


def _sum_int(summaries: Sequence[Mapping[str, object]], key: str) -> int:
    return sum(
        int(value) for summary in summaries if type(value := summary.get(key, 0)) is int
    )


def _sum_float(summaries: Sequence[Mapping[str, object]], key: str) -> float:
    return sum(
        float(value)
        for summary in summaries
        if isinstance((value := summary.get(key, 0.0)), (int, float))
        and not isinstance(value, bool)
    )


def _summary_max_value(summaries: Sequence[Mapping[str, object]], key: str) -> int:
    values = tuple(
        value for summary in summaries if type(value := summary.get(key)) is int
    )
    return max(values) if values else 0


def _summary_min(summaries: Sequence[Mapping[str, object]], key: str) -> int | None:
    values = tuple(
        value for summary in summaries if type(value := summary.get(key)) is int
    )
    return min(values) if values else None


def _summary_max(summaries: Sequence[Mapping[str, object]], key: str) -> int | None:
    values = tuple(
        value for summary in summaries if type(value := summary.get(key)) is int
    )
    return max(values) if values else None


def _summary_max_float(summaries: Sequence[Mapping[str, object]], key: str) -> float:
    values = tuple(
        float(value)
        for summary in summaries
        if isinstance((value := summary.get(key)), (int, float))
        and not isinstance(value, bool)
    )
    return max(values) if values else 0.0


def _summary_min_float(
    summaries: Sequence[Mapping[str, object]],
    key: str,
) -> float | None:
    values = tuple(
        float(value)
        for summary in summaries
        if isinstance((value := summary.get(key)), (int, float))
        and not isinstance(value, bool)
    )
    return min(values) if values else None
