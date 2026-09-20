"""Internal parallel worker helpers for `anydataset.store.DatasetWriter`."""

from __future__ import annotations

import multiprocessing
import sys
import traceback
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from torch.utils.data import DataLoader, IterableDataset, Sampler

if TYPE_CHECKING:
    from multiprocessing.sharedctypes import Synchronized

from ..._io.permissions import (
    make_directory,
    use_permissions,
    validate_permissions,
)
from ...permissions import WritePermissions
from ..._runtime.progress import (
    Progress,
    iter_with_progress,
    put_progress,
    watch_workers,
)
from ..._io.atomic import validate_empty_target
from ..._runtime.parallel import (
    DeviceWorker,
    MapStyleSampleIndexDataset,
    ProcessHandle,
    can_select_indexes,
    free_port,
    runtime_sample_index_loader,
    iter_ordered_samples,
    multiprocessing_context,
    restore_environment,
    set_isolated_worker_environment,
    set_worker_environment,
    validate_spawn_value,
)
from .commit import commit_store_parts
from .writer import DatasetPartWriter, SampleRecord, sample_record
from ...types.item import Modality, Role, Sample, View
from ...dataset.metadata import Field, Row

DatasetFactory = Callable[[], Any]
_PRIVATE_PERMISSIONS = WritePermissions(file=0o600, directory=0o700)


def write_dataset_parts(
    output_dir: str | Path,
    *,
    dataset_id: str,
    split: str | None,
    views: tuple[tuple[Role, Modality, View], ...] | None,
    max_shard_samples: int,
    max_shard_bytes: int | None,
    num_shards: int,
    num_workers: int,
    prefetch_factor: int | None,
    provenance: Mapping[str, str],
    dataset_factory: DatasetFactory,
    permissions: WritePermissions | None = None,
    metadata_fields: tuple[Field, ...] | None = None,
    metadata_fn: Callable[[Sample], Row] | None = None,
    metadata_block_samples: int = 8192,
) -> Path:
    permissions = validate_permissions(permissions)
    with use_permissions(permissions):
        return _write_dataset_parts(
            output_dir,
            dataset_id=dataset_id,
            split=split,
            views=views,
            max_shard_samples=max_shard_samples,
            max_shard_bytes=max_shard_bytes,
            num_shards=num_shards,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            provenance=provenance,
            dataset_factory=dataset_factory,
            permissions=permissions,
            metadata_fields=metadata_fields,
            metadata_fn=metadata_fn,
            metadata_block_samples=metadata_block_samples,
        )


def _write_dataset_parts(
    output_dir: str | Path,
    *,
    dataset_id: str,
    split: str | None,
    views: tuple[tuple[Role, Modality, View], ...] | None,
    max_shard_samples: int,
    max_shard_bytes: int | None,
    num_shards: int,
    num_workers: int,
    prefetch_factor: int | None,
    provenance: Mapping[str, str],
    dataset_factory: DatasetFactory,
    permissions: WritePermissions | None,
    metadata_fields: tuple[Field, ...] | None,
    metadata_fn: Callable[[Sample], Row] | None,
    metadata_block_samples: int,
) -> Path:
    validate_spawn_value(
        "dataset_factory",
        dataset_factory,
        context="parallel dataset write",
    )
    if metadata_fn is not None:
        validate_spawn_value(
            "metadata_fn", metadata_fn, context="parallel dataset write"
        )
    output = Path(output_dir).expanduser()
    validate_empty_target(output)
    make_directory(output, exist_ok=True)
    sample_count = _prepare_loader_dataset(dataset_factory)
    with TemporaryDirectory(
        prefix=f".{output.name}-parts-",
        dir=str(output.parent),
    ) as tmpdir:
        parts_dir = Path(tmpdir)
        _run_parts(
            parts_dir,
            dataset_id=dataset_id,
            split=split,
            views=views,
            max_shard_samples=max_shard_samples,
            max_shard_bytes=max_shard_bytes,
            num_shards=num_shards,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            provenance=provenance,
            dataset_factory=dataset_factory,
            permissions=_PRIVATE_PERMISSIONS,
            metadata_fields=metadata_fields,
            metadata_fn=metadata_fn,
            metadata_block_samples=metadata_block_samples,
            sample_count=sample_count,
        )
        return commit_store_parts(
            output,
            parts_dir,
            dataset_id=dataset_id,
            split=split,
            provenance=provenance,
            # Native iterable sharding retains its modulo contract. Restore
            # contiguous physical layout without decoding payloads again.
            max_shard_samples=max_shard_samples if sample_count is None else None,
            max_shard_bytes=max_shard_bytes if sample_count is None else None,
        )


def _run_parts(
    parts_dir: Path,
    *,
    dataset_id: str,
    split: str | None,
    views: tuple[tuple[Role, Modality, View], ...] | None,
    max_shard_samples: int,
    max_shard_bytes: int | None,
    num_shards: int,
    num_workers: int,
    prefetch_factor: int | None,
    provenance: Mapping[str, str],
    dataset_factory: DatasetFactory,
    permissions: WritePermissions | None = None,
    metadata_fields: tuple[Field, ...] | None = None,
    metadata_fn: Callable[[Sample], Row] | None = None,
    metadata_block_samples: int = 8192,
    sample_count: int | None = None,
) -> None:
    context = multiprocessing_context()
    progress = context.Queue()
    try:
        claim = context.Value("q", 0) if sample_count is not None else None
        worker_count = (
            min(
                num_shards,
                max(1, (sample_count + max_shard_samples - 1) // max_shard_samples),
            )
            if sample_count is not None
            else num_shards
        )
        master_addr = "127.0.0.1"
        master_port = free_port() if sample_count is None else "0"
        workers = [
            context.Process(
                target=_write_worker,
                args=(
                    _WorkerConfig(
                        dataset_id=dataset_id,
                        split=split,
                        views=views,
                        max_shard_samples=max_shard_samples,
                        max_shard_bytes=max_shard_bytes,
                        num_shards=num_shards,
                        shard_id=shard_id,
                        num_workers=num_workers,
                        prefetch_factor=prefetch_factor,
                        provenance=provenance,
                        parts_dir=parts_dir,
                        master_addr=master_addr,
                        master_port=master_port,
                        permissions=permissions,
                        metadata_fields=metadata_fields,
                        metadata_fn=metadata_fn,
                        metadata_block_samples=metadata_block_samples,
                        sample_count=sample_count,
                    ),
                    dataset_factory,
                    progress,
                    claim,
                ),
                name=f"anydataset-write-{shard_id}",
            )
            for shard_id in range(worker_count)
        ]
        started: list[ProcessHandle] = []
        completed = False
        try:
            for worker in workers:
                worker.start()
                started.append(worker)
            watch_workers(
                workers,
                progress,
                desc="write dataset",
                early_exit_message="Dataset write worker exited early.",
                failure_prefix="Dataset write worker",
            )
            completed = True
        finally:
            if not completed:
                for worker in started:
                    if worker.is_alive():
                        worker.terminate()
            for worker in started:
                worker.join()

        failed = [worker for worker in workers if worker.exitcode != 0]
        if failed:
            details = ", ".join(
                f"{worker.name} exited {worker.exitcode}" for worker in failed
            )
            raise RuntimeError(f"Dataset write workers failed: {details}.")
    finally:
        _close_queue(progress, suppress_errors=sys.exc_info()[0] is not None)


def _close_queue(progress: Any, *, suppress_errors: bool) -> None:
    error: Exception | None = None
    for cleanup in (progress.close, progress.join_thread):
        try:
            cleanup()
        except Exception as exc:
            if error is None:
                error = exc
    if error is not None and not suppress_errors:
        raise error


def _prepare_loader_dataset(dataset_factory: DatasetFactory) -> int | None:
    dataset = dataset_factory()
    try:
        prepare = getattr(dataset, "prepare", None)
        if callable(prepare):
            prepare()
        return (
            len(dataset)
            if not isinstance(dataset, IterableDataset) and can_select_indexes(dataset)
            else None
        )
    finally:
        close = getattr(dataset, "close", None)
        if callable(close):
            close()


@dataclass(frozen=True)
class _WorkerConfig:
    dataset_id: str
    split: str | None
    views: tuple[tuple[Role, Modality, View], ...] | None
    max_shard_samples: int
    max_shard_bytes: int | None
    num_shards: int
    shard_id: int
    num_workers: int
    prefetch_factor: int | None
    provenance: Mapping[str, str]
    parts_dir: Path
    master_addr: str
    master_port: str
    permissions: WritePermissions | None
    metadata_fields: tuple[Field, ...] | None
    metadata_fn: Callable[[Sample], Row] | None
    metadata_block_samples: int
    sample_count: int | None = None


def _write_worker(
    config: _WorkerConfig,
    dataset_factory: DatasetFactory,
    progress: multiprocessing.Queue,
    claim: Synchronized | None = None,
) -> None:
    block_mode = config.sample_count is not None
    setup = set_isolated_worker_environment if block_mode else set_worker_environment
    env = setup(
        DeviceWorker(
            device=str(config.shard_id),
            rank=0 if block_mode else config.shard_id,
            world_size=1 if block_mode else config.num_shards,
            master_addr=config.master_addr,
            master_port=config.master_port,
        ),
        device_env="ANYDATASET_WRITE_SHARD",
    )
    try:
        with use_permissions(config.permissions):
            if config.sample_count is not None:
                assert claim is not None
                _write_blocks(config, dataset_factory, progress, claim)
                put_progress(progress, Progress(config.shard_id, 0, True, None))
                return
            writer = DatasetPartWriter(
                config.parts_dir / f"part-{config.shard_id:05d}",
                dataset_id=config.dataset_id,
                split=config.split,
                shard_id=config.shard_id,
                num_shards=config.num_shards,
                views=config.views,
                max_shard_samples=config.max_shard_samples,
                max_shard_bytes=config.max_shard_bytes,
                provenance=config.provenance,
                metadata_fields=config.metadata_fields,
                metadata_fn=config.metadata_fn,
                metadata_block_samples=config.metadata_block_samples,
            )
            writer.write(
                iter_with_progress(
                    _sample_records(
                        dataset_factory,
                        num_workers=config.num_workers,
                        prefetch_factor=config.prefetch_factor,
                    ),
                    worker_id=config.shard_id,
                    progress=progress,
                )
            )
    except Exception:
        put_progress(
            progress,
            Progress(config.shard_id, 0, True, traceback.format_exc()),
        )
        raise
    finally:
        restore_environment(env)
    put_progress(progress, Progress(config.shard_id, 0, True, None))


@dataclass
class _BlockSampler(Sampler[int]):
    sample_count: int
    block_samples: int
    claim: Synchronized

    def __iter__(self) -> Iterator[int]:
        while True:
            with self.claim.get_lock():
                start = self.claim.value
                if start >= self.sample_count:
                    return
                self.claim.value = min(start + self.block_samples, self.sample_count)
            yield from range(start, min(start + self.block_samples, self.sample_count))


def _indexed_batch(batch: list[tuple[int, Sample]]) -> list[tuple[int, Sample]]:
    return batch


def _write_blocks(
    config: _WorkerConfig,
    dataset_factory: DatasetFactory,
    progress: multiprocessing.Queue,
    claim: Synchronized,
) -> None:
    """Claim bounded contiguous ranges; payload names depend on range, not worker."""
    assert config.sample_count is not None
    source = dataset_factory()
    try:
        count = config.sample_count
        block_samples = config.max_shard_samples
        block_count = max(1, (count + block_samples - 1) // block_samples)
        loader = DataLoader(
            MapStyleSampleIndexDataset(dataset_factory, source, sample_count=count),
            sampler=_BlockSampler(count, block_samples, claim),
            batch_size=1,
            collate_fn=_indexed_batch,
            num_workers=config.num_workers,
            multiprocessing_context=(
                multiprocessing_context() if config.num_workers else None
            ),
            prefetch_factor=(
                config.prefetch_factor or 2 if config.num_workers else None
            ),
        )
        records = (
            sample_record(source, index, sample)
            for batch in loader
            for index, sample in batch
        )
        try:
            blocks = (
                groupby(records, key=lambda row: row[0] // block_samples)
                if count
                else ((0, iter(())),)
            )
            for block_id, rows in blocks:
                writer = DatasetPartWriter(
                    config.parts_dir / f"part-{block_id:05d}",
                    dataset_id=config.dataset_id,
                    split=config.split,
                    shard_id=block_id,
                    num_shards=block_count,
                    views=config.views,
                    max_shard_samples=config.max_shard_samples,
                    max_shard_bytes=config.max_shard_bytes,
                    provenance=config.provenance,
                    metadata_fields=config.metadata_fields,
                    metadata_fn=config.metadata_fn,
                    metadata_block_samples=config.metadata_block_samples,
                )
                writer.write(
                    iter_with_progress(
                        rows, worker_id=config.shard_id, progress=progress
                    )
                )
        finally:
            records.close()
    finally:
        close = getattr(source, "close", None)
        if callable(close):
            close()


def _sample_records(
    dataset_factory: DatasetFactory,
    *,
    num_workers: int,
    prefetch_factor: int | None,
) -> Iterator[SampleRecord]:
    identity_source = dataset_factory()
    try:
        for batch in runtime_sample_index_loader(
            dataset_factory,
            batch_size=1,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
        ):
            for index, sample in batch:
                yield sample_record(identity_source, index, sample)
    finally:
        close = getattr(identity_source, "close", None)
        if callable(close):
            close()


def ordered_sample_records(dataset: Any) -> Iterator[SampleRecord]:
    for index, sample in enumerate(iter_ordered_samples(dataset)):
        yield sample_record(dataset, index, sample)
