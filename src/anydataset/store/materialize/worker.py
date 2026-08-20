from __future__ import annotations

import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

from ..._runtime.logging import (
    use_run_logs_dir,
    worker_logger,
    write_info,
    write_warning,
)
from ..._runtime.performance import (
    BatchCostStats,
    PeriodicPerformanceReporter,
    PipelineWorkerStats,
)
from ..._runtime.parallel import (
    DeviceWorker,
    restore_environment,
    set_isolated_worker_environment,
    set_torch_device,
)
from ..._runtime.progress import Progress, ProgressWriter, put_progress
from ..._io.permissions import use_permissions
from ...dataset.batching import CostBatching
from ...permissions import WritePermissions
from ...runtime import Runtime
from .types import MaterializerProvider
from ..part.commit import commit_fragment_part, store_fragments

DatasetFactory = Callable[[], Any]
ProviderFactory = Callable[[str], MaterializerProvider]


class WorkerMaterializer(Protocol):
    @property
    def dataset_id(self) -> str: ...

    def write_batches(
        self,
        provider: MaterializerProvider,
        *,
        dataset_factory: DatasetFactory,
        sample_count: int,
        use_map_style_loader: bool,
        completed_indexes: Sequence[int] | None,
        sample_indexes: Sequence[int],
        fragments_dir: Path,
        expected: int,
        progress: ProgressWriter[object],
        worker_id: int,
        performance: PipelineWorkerStats | None = None,
        on_fragment_complete: Callable[[tuple[int, ...]], None] | None = None,
    ) -> None: ...


@dataclass(frozen=True)
class WorkerConfig:
    split: str | None
    provenance: Mapping[str, str]
    max_shard_samples: int
    max_shard_bytes: int | None
    batch_size: int
    cost_name: str
    max_batch_memory: int | None
    cost_batching: CostBatching
    work_metrics: Mapping[str, Callable[[Any], int | float]]
    shuffle: bool
    seed: int
    fragment_samples: int
    num_workers: int
    prefetch_factor: int | None
    write_workers: int
    write_prefetch: int | None
    runtime: Runtime
    use_map_style_loader: bool
    completed_indexes: Sequence[int] | None
    missing_indexes: Sequence[int]
    fragments_dir: Path
    parts_dir: Path
    expected: int
    logs_dir: Path
    worker_logs_dir: Path
    device: str
    worker_device: str
    num_shards: int
    shard_id: int
    master_addr: str
    master_port: str
    finalize: bool
    report_fragments: bool
    permissions: WritePermissions | None


@dataclass(frozen=True)
class FragmentComplete:
    """One immutable fragment made durable by a device worker."""

    indexes: tuple[int, ...]


@dataclass(frozen=True)
class _FragmentReporter:
    progress: ProgressWriter[object]

    def __call__(self, indexes: tuple[int, ...]) -> None:
        self.progress.put(FragmentComplete(indexes))


def materialize_worker(
    config: WorkerConfig,
    materializer: WorkerMaterializer,
    dataset_factory: DatasetFactory,
    provider_factory: ProviderFactory,
    progress: ProgressWriter[object],
    barrier: Any,
) -> None:
    with use_permissions(config.permissions):
        _materialize_worker(
            config,
            materializer,
            dataset_factory,
            provider_factory,
            progress,
            barrier,
        )


def _materialize_worker(
    config: WorkerConfig,
    materializer: WorkerMaterializer,
    dataset_factory: DatasetFactory,
    provider_factory: ProviderFactory,
    progress: ProgressWriter[object],
    barrier: Any,
) -> None:
    with use_run_logs_dir(config.logs_dir):
        logger = worker_logger("materializer", config.worker_logs_dir, config.shard_id)
        logger.info(
            "starting shard %s/%s on %s missing=%s map_style=%s",
            config.shard_id,
            config.num_shards,
            config.device,
            shard_missing_count(
                config.missing_indexes, config.num_shards, config.shard_id
            ),
            config.use_map_style_loader,
        )
        env = set_isolated_worker_environment(
            DeviceWorker(
                device=config.worker_device,
                rank=config.shard_id,
                world_size=config.num_shards,
                master_addr=config.master_addr,
                master_port=config.master_port,
            ),
            device_env="ANYDATASET_MATERIALIZE_DEVICE",
        )
        performance = PipelineWorkerStats(
            worker=config.shard_id,
            operation="provider",
            operation_name=type(provider_factory).__name__,
            requested_batch_size=config.batch_size,
            num_workers=config.num_workers,
            prefetch_factor=config.prefetch_factor,
            device=config.worker_device,
            batch_cost=(
                None
                if config.max_batch_memory is None
                else BatchCostStats(config.cost_name, config.max_batch_memory)
            ),
            work_metrics=config.work_metrics,
            progress_reporter=PeriodicPerformanceReporter(
                "materializer",
                "materializer_performance_progress",
                worker_id=config.shard_id,
                context={
                    "expected_samples": config.expected,
                    "target_samples": shard_missing_count(
                        config.missing_indexes,
                        config.num_shards,
                        config.shard_id,
                    ),
                    "device": config.device,
                    "worker_device": config.worker_device,
                },
            ),
        )
        status = "complete"
        error_type: str | None = None
        error: str | None = None
        try:
            if config.runtime.uses_local_device:
                set_torch_device(config.worker_device)
                performance.start_device_memory()
            if config.worker_device == config.device:
                logger.info("loading provider on %s", config.device)
            else:
                logger.info(
                    "loading provider for %s as %s",
                    config.device,
                    config.worker_device,
                )
            setup_started = time.perf_counter()
            try:
                provider = provider_factory(config.worker_device)
            finally:
                performance.setup_seconds = time.perf_counter() - setup_started
            performance.operation_name = type(provider).__name__
            logger.info("loaded provider on %s", config.device)
            logger.info("starting materialization on %s", config.device)
            materializer.write_batches(
                provider,
                dataset_factory=dataset_factory,
                sample_count=config.expected,
                use_map_style_loader=config.use_map_style_loader,
                completed_indexes=config.completed_indexes,
                sample_indexes=config.missing_indexes,
                fragments_dir=config.fragments_dir,
                expected=config.expected,
                progress=progress,
                worker_id=config.shard_id,
                performance=performance,
                on_fragment_complete=(
                    _FragmentReporter(progress) if config.report_fragments else None
                ),
            )
            if config.finalize:
                logger.info("waiting to merge shard %s fragments", config.shard_id)
                barrier.wait()
                fragments = store_fragments(
                    config.fragments_dir,
                    dataset_id=materializer.dataset_id,
                    split=config.split,
                    shard_id=config.shard_id,
                    num_shards=config.num_shards,
                )
                commit_fragment_part(
                    config.parts_dir / f"part-{config.shard_id:05d}",
                    fragments,
                    dataset_id=materializer.dataset_id,
                    split=config.split,
                    shard_id=config.shard_id,
                    num_shards=config.num_shards,
                    max_shard_samples=config.max_shard_samples,
                    max_shard_bytes=config.max_shard_bytes,
                    provenance=config.provenance,
                )
        except Exception as exc:
            status = "failed"
            error_type = type(exc).__name__
            error = traceback.format_exc()
            logger.error("worker failed\n%s", error)
            raise
        finally:
            fields = performance.fields(status=status, error_type=error_type)
            if config.worker_device != config.device:
                fields["device"] = config.device
                fields["worker_device"] = config.worker_device
            fields.update(
                {
                    "expected_samples": config.expected,
                    "target_samples": shard_missing_count(
                        config.missing_indexes,
                        config.num_shards,
                        config.shard_id,
                    ),
                    "fragment_samples": config.fragment_samples,
                    "shuffle": config.shuffle,
                    "seed": config.seed,
                    "write_workers": config.write_workers,
                    "write_prefetch": config.write_prefetch,
                }
            )
            if config.max_batch_memory is not None:
                fields.update(
                    {
                        "cost_name": config.cost_name,
                        "max_batch_memory": config.max_batch_memory,
                        **config.cost_batching.fields(),
                    }
                )
            elapsed = cast(float, fields["elapsed_seconds"])
            message = (
                "materializer worker summary: "
                f"worker={config.shard_id} status={status!r} "
                f"samples={performance.processed_samples} "
                f"provider_calls={performance.operation_calls.calls} "
                f"elapsed={elapsed:.3f}s"
            )
            write = write_info if status == "complete" else write_warning
            write(
                "materializer",
                message,
                event="materializer_worker_summary",
                fields=fields,
            )
            put_progress(
                progress,
                Progress(
                    config.shard_id,
                    0,
                    True,
                    error,
                    details=fields,
                ),
            )
            restore_environment(env)
        logger.info("finished shard %s", config.shard_id)


def shard_missing_count(indexes: Sequence[int], num_shards: int, shard_id: int) -> int:
    if shard_id >= len(indexes):
        return 0
    return (len(indexes) - 1 - shard_id) // num_shards + 1
