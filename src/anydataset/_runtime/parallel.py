"""Shared spawn/DataLoader runtime for dataset-wide parallel scans.

The module exposes device worker setup, runtime index sharding, map-style
sample-index loaders, and picklability checks used by higher-level filter and
materialization flows. It does not own filter labels, view generation, cache
layout, or store writing rules.
"""

from __future__ import annotations

import multiprocessing
import os
import pickle
import socket
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from threading import RLock
from typing import Any, Literal, Union, cast

from multiprocessing.context import (
    ForkContext,
    ForkProcess,
    ForkServerContext,
    ForkServerProcess,
    SpawnContext,
    SpawnProcess,
)

import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset, Sampler

from ..dataset._map_style import _BatchDataset, _Growth
from ..dataset.batching import CostBatching, _DataLoader
from .logging import run_logs_dir, set_run_logs_dir
from .resume import ComplementIndexes
from .sharding import (
    SHARD_COUNT_ENV,
    SHARD_INDEX_ENV,
    iter_map_style_shard,
    runtime_shard,
    validate_shard,
    validated_shard_rows,
)

DatasetFactory = Callable[[], Any]
StartMethod = Literal["fork", "spawn", "forkserver"]
ProcessContext = Union[
    ForkContext,
    SpawnContext,
    ForkServerContext,
]
ProcessHandle = Union[ForkProcess, SpawnProcess, ForkServerProcess]
_START_METHODS = frozenset({"fork", "spawn", "forkserver"})
_CUDA_VISIBLE_DEVICES = "CUDA_VISIBLE_DEVICES"
_CUDA_WORKER_VISIBILITY_LOCK = RLock()

_DEFAULT_LOADER_PREFETCH_FACTOR = 2


@dataclass(frozen=True)
class DeviceWorker:
    device: str
    rank: int
    world_size: int
    master_addr: str
    master_port: str


class RuntimeSampleIndexDataset(IterableDataset):
    def __init__(
        self,
        dataset_factory: DatasetFactory,
    ) -> None:
        self.dataset_factory = dataset_factory

    def __iter__(self) -> Iterator[tuple[int, Any]]:
        dataset = self.dataset_factory()
        shard = runtime_shard()
        yield from iter_shard(dataset, shard.flat_count, shard.flat_index)


class MapStyleSampleIndexDataset(Dataset):
    def __init__(
        self,
        dataset_factory: DatasetFactory,
        dataset: Any | None = None,
    ) -> None:
        self.dataset_factory = dataset_factory
        self._dataset = dataset

    def __getstate__(self) -> dict[str, Any]:
        return {"dataset_factory": self.dataset_factory}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.dataset_factory = state["dataset_factory"]
        self._dataset = None

    @property
    def dataset(self) -> Any:
        if self._dataset is None:
            self._dataset = self.dataset_factory()
        return self._dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[int, Any]:
        return index, self.dataset[index]

    def __getitems__(self, indexes: Sequence[int]) -> list[tuple[int, Any]]:
        positions = tuple(indexes)
        getitems = getattr(self.dataset, "__getitems__", None)
        if callable(getitems):
            values = list(cast(Iterable[Any], getitems(positions)))
        else:
            values = [self.dataset[index] for index in positions]
        if len(values) != len(positions):
            raise ValueError("dataset batch read returned the wrong count.")
        return list(zip(positions, values, strict=True))


class CostAwareSampleIndexDataset(Dataset):
    """Expose indexed samples while delegating lightweight source costs."""

    def __init__(
        self,
        dataset_factory: DatasetFactory,
        dataset: _BatchDataset | None = None,
    ) -> None:
        self.dataset_factory = dataset_factory
        self._dataset = dataset

    def __getstate__(self) -> dict[str, Any]:
        return {"dataset_factory": self.dataset_factory}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.dataset_factory = state["dataset_factory"]
        self._dataset = None

    @property
    def dataset(self) -> _BatchDataset:
        if self._dataset is None:
            value = self.dataset_factory()
            if not isinstance(value, _BatchDataset):
                raise TypeError("cost-aware materialization requires MapStyleABC.")
            self._dataset = value
        return self._dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Any:
        return index, self.dataset[index]

    def cost_row(self, index: int) -> Any:
        return self.dataset.cost_row(index)

    def refresh(self) -> _Growth | None:
        return self.dataset.refresh()

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        yield from self.dataset._shuffle(
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            num_replicas=num_replicas,
            rank=rank,
        )


@dataclass(frozen=True)
class GlobalIndexSampler(Sampler[int]):
    sample_count: int
    num_shards: int
    shard_id: int

    def __post_init__(self) -> None:
        if self.sample_count < 0:
            raise ValueError("sample_count must be non-negative.")
        validate_shard(self.num_shards, self.shard_id)

    def __iter__(self) -> Iterator[int]:
        return iter(range(self.shard_id, self.sample_count, self.num_shards))

    def __len__(self) -> int:
        if self.shard_id >= self.sample_count:
            return 0
        return (self.sample_count - 1 - self.shard_id) // self.num_shards + 1


@dataclass(frozen=True)
class SelectedIndexSampler(Sampler[int]):
    indexes: Sequence[int]
    num_shards: int
    shard_id: int

    def __post_init__(self) -> None:
        validate_shard(self.num_shards, self.shard_id)
        if isinstance(self.indexes, range):
            if self.indexes.step <= 0:
                raise ValueError("sample indexes must be strictly increasing.")
            if self.indexes and self.indexes.start < 0:
                raise ValueError("sample indexes must be non-negative.")
            return
        if isinstance(self.indexes, ComplementIndexes):
            return
        previous: int | None = None
        for index in self.indexes:
            if isinstance(index, bool) or not isinstance(index, int):
                raise ValueError("sample indexes must be integers.")
            if index < 0:
                raise ValueError("sample indexes must be non-negative.")
            if previous is not None and index <= previous:
                raise ValueError("sample indexes must be strictly increasing.")
            previous = index

    def __iter__(self) -> Iterator[int]:
        if isinstance(self.indexes, range):
            return iter(self.indexes[self.shard_id :: self.num_shards])
        if isinstance(self.indexes, ComplementIndexes):
            return (
                self.indexes[position]
                for position in range(self.shard_id, len(self.indexes), self.num_shards)
            )
        return islice(self.indexes, self.shard_id, None, self.num_shards)

    def __len__(self) -> int:
        if self.shard_id >= len(self.indexes):
            return 0
        return (len(self.indexes) - 1 - self.shard_id) // self.num_shards + 1


def iter_shard(
    dataset: Any,
    num_shards: int,
    shard_id: int,
) -> Iterator[tuple[int, Any]]:
    validate_shard(num_shards, shard_id)
    iter_shard = getattr(dataset, "iter_shard", None)
    if callable(iter_shard):
        sample_count = len(dataset) if can_select_indexes(dataset) else None
        method = cast(
            Callable[[int, int], Any],
            iter_shard,
        )
        yield from validated_shard_rows(
            method(num_shards, shard_id),
            num_shards=num_shards,
            shard_id=shard_id,
            sample_count=sample_count,
            label="dataset iter_shard()",
        )
        return

    if hasattr(dataset, "__len__") and hasattr(dataset, "__getitem__"):
        yield from iter_map_style_shard(dataset, num_shards, shard_id)
        return

    raise TypeError("dataset must provide iter_shard() or be map-style.")


def can_select_indexes(dataset: object) -> bool:
    return hasattr(dataset, "__len__") and hasattr(dataset, "__getitem__")


def iter_ordered_samples(dataset: Any) -> Iterator[Any]:
    if can_select_indexes(dataset):
        for index in range(len(dataset)):
            yield dataset[index]
        return
    yield from dataset


def runtime_sample_index_loader(
    dataset_factory: DatasetFactory,
    *,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int | None = None,
    start_method: StartMethod = "spawn",
) -> DataLoader:
    return DataLoader(
        RuntimeSampleIndexDataset(dataset_factory),
        **_sample_index_loader_kwargs(
            dataset_factory,
            batch_size=batch_size,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            start_method=start_method,
        ),
    )


def map_style_sample_index_loader(
    dataset_factory: DatasetFactory,
    *,
    sample_count: int,
    sample_indexes: Sequence[int] | None = None,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int | None = None,
    start_method: StartMethod = "spawn",
    dataset: Any | None = None,
) -> DataLoader:
    shard = runtime_shard()
    if sample_indexes is None:
        sampler = GlobalIndexSampler(
            sample_count=sample_count,
            num_shards=shard.rank_count,
            shard_id=shard.rank_index,
        )
    else:
        sampler = SelectedIndexSampler(
            sample_indexes,
            num_shards=shard.rank_count,
            shard_id=shard.rank_index,
        )
    return DataLoader(
        MapStyleSampleIndexDataset(dataset_factory, dataset=dataset),
        sampler=sampler,
        **_sample_index_loader_kwargs(
            dataset_factory,
            batch_size=batch_size,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            start_method=start_method,
        ),
    )


def sample_index_loader(
    dataset_factory: DatasetFactory,
    *,
    dataset: Any | None = None,
    sample_count: int | None = None,
    sample_indexes: Sequence[int] | None = None,
    use_map_style_loader: bool | None = None,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int | None = None,
    start_method: StartMethod = "spawn",
) -> DataLoader:
    if dataset is None:
        if use_map_style_loader is None or sample_count is None:
            dataset = dataset_factory()
    if use_map_style_loader is None:
        use_map_style_loader = can_select_indexes(dataset)
    if not use_map_style_loader:
        return runtime_sample_index_loader(
            dataset_factory,
            batch_size=batch_size,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            start_method=start_method,
        )
    if sample_count is None:
        if dataset is None:
            raise RuntimeError("map-style loader dataset was not initialized.")
        sample_count = len(dataset)
    return map_style_sample_index_loader(
        dataset_factory,
        sample_count=sample_count,
        sample_indexes=sample_indexes,
        batch_size=batch_size,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        start_method=start_method,
        dataset=dataset,
    )


def cost_aware_sample_index_loader(
    dataset_factory: DatasetFactory,
    *,
    costs: None | Iterable[int] | Callable[[Any], int],
    max_batch_memory: int,
    max_batch_samples: int | None,
    cost_batching: CostBatching | None = None,
    dataset: Any | None = None,
    sample_count: int | None = None,
    sample_indexes: Sequence[int] | None = None,
    num_workers: int,
    prefetch_factor: int | None = None,
    start_method: StartMethod = "spawn",
    plan_observer: Callable[[Sequence[int], Sequence[int], int, int], None]
    | None = None,
) -> DataLoader:
    """Load indexed materialization batches with the dataset cost planner."""

    if dataset is None:
        dataset = dataset_factory()
    batching = CostBatching() if cost_batching is None else cost_batching
    if not isinstance(batching, CostBatching):
        raise TypeError("cost_batching must be CostBatching or None.")
    if not isinstance(dataset, _BatchDataset):
        raise TypeError("cost-aware materialization requires MapStyleABC.")
    if sample_count is not None and len(dataset) != sample_count:
        raise ValueError("materialization sample_count changed before cost planning.")
    shard = runtime_shard()
    indexes: Sequence[int]
    if sample_indexes is None:
        indexes = range(len(dataset))
    else:
        indexes = sample_indexes
    sampler = SelectedIndexSampler(
        indexes,
        num_shards=shard.rank_count,
        shard_id=shard.rank_index,
    )
    indexed = CostAwareSampleIndexDataset(dataset_factory, dataset)
    kwargs = _sample_index_loader_kwargs(
        dataset_factory,
        batch_size=1,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        start_method=start_method,
    )
    del kwargs["batch_size"]
    return _DataLoader(
        indexed,
        costs=costs,
        max_batch_memory=max_batch_memory,
        cost_aggregation=batching.cost_aggregation,
        sampler=sampler,
        planning_window=batching.planning_window,
        max_batch_samples=max_batch_samples,
        max_padding_ratio=batching.max_padding_ratio,
        oldest_pending_policy=batching.oldest_pending_policy,
        drop_distributed_tail=False,
        plan_observer=plan_observer,
        **kwargs,
    )


def _sample_index_collate(
    batch: Sequence[tuple[int, Any]],
) -> tuple[tuple[int, Any], ...]:
    return tuple(batch)


def _sample_index_loader_kwargs(
    dataset_factory: DatasetFactory,
    *,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int | None,
    start_method: StartMethod,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "collate_fn": _sample_index_collate,
        "num_workers": num_workers,
    }
    if num_workers > 0:
        validate_process_value(
            "dataset_factory",
            dataset_factory,
            context="DataLoader workers",
            start_method=start_method,
        )
        kwargs["multiprocessing_context"] = multiprocessing_context(start_method)
        kwargs["prefetch_factor"] = prefetch_factor or _DEFAULT_LOADER_PREFETCH_FACTOR
        kwargs["worker_init_fn"] = _RunLogsWorkerInit(run_logs_dir())
    return kwargs


@dataclass(frozen=True)
class _RunLogsWorkerInit:
    logs_dir: Path

    def __call__(self, worker_id: int) -> None:
        set_run_logs_dir(self.logs_dir)


def worker_configs(
    devices: Sequence[str],
    *,
    master_addr: str | None = None,
    master_port: str | None = None,
) -> tuple[DeviceWorker, ...]:
    addr = master_addr or os.environ.get("MASTER_ADDR", "127.0.0.1")
    port = master_port or os.environ.get("MASTER_PORT", free_port())
    return tuple(
        DeviceWorker(
            device=device,
            rank=rank,
            world_size=len(devices),
            master_addr=addr,
            master_port=port,
        )
        for rank, device in enumerate(devices)
    )


def multiprocessing_context(start_method: StartMethod = "spawn") -> ProcessContext:
    return cast(ProcessContext, multiprocessing.get_context(start_method))


def validate_start_method(
    name: str,
    value: str | None,
    *,
    auto: bool = False,
    optional: bool = False,
) -> None:
    if value is None:
        if optional:
            return
        raise TypeError(f"{name} must be a string.")
    if not isinstance(value, str):
        expected = "a string or None" if optional else "a string"
        raise TypeError(f"{name} must be {expected}.")
    allowed = _START_METHODS | ({"auto"} if auto else set())
    if value not in allowed:
        names = ", ".join(sorted(allowed))
        raise ValueError(f"{name} must be one of: {names}.")


def validate_process_parent(*, context: str) -> None:
    process = multiprocessing.current_process()
    if not process.daemon:
        return
    raise RuntimeError(
        f"{context} cannot start child processes from daemonic process "
        f"{process.name!r}. Run it from the application main process; changing "
        "the multiprocessing start method does not remove this restriction."
    )


def validate_process_value(
    name: str,
    value: object,
    *,
    context: str,
    start_method: StartMethod,
) -> None:
    if start_method == "fork":
        return
    validate_spawn_value(name, value, context=context)


def validate_spawn_value(name: str, value: object, *, context: str) -> None:
    try:
        pickle.dumps(value)
    except Exception as exc:
        raise TypeError(f"{name} must be picklable for {context}.") from exc


def set_worker_environment(
    worker: DeviceWorker,
    *,
    device_env: str,
) -> dict[str, str | None]:
    previous = {
        name: os.environ.get(name)
        for name in (
            "RANK",
            "LOCAL_RANK",
            "WORLD_SIZE",
            "LOCAL_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
            device_env,
        )
    }
    os.environ["RANK"] = str(worker.rank)
    os.environ["LOCAL_RANK"] = local_rank(worker.device, worker.rank)
    os.environ["WORLD_SIZE"] = str(worker.world_size)
    os.environ["LOCAL_WORLD_SIZE"] = str(worker.world_size)
    os.environ["MASTER_ADDR"] = worker.master_addr
    os.environ["MASTER_PORT"] = worker.master_port
    os.environ[device_env] = worker.device
    return previous


def set_single_worker_environment(
    device: str,
    *,
    device_env: str,
) -> dict[str, str | None]:
    master_port = os.environ.get("MASTER_PORT", "0")
    return set_worker_environment(
        DeviceWorker(
            device=device,
            rank=0,
            world_size=1,
            master_addr=os.environ.get("MASTER_ADDR", "127.0.0.1"),
            master_port=master_port,
        ),
        device_env=device_env,
    )


def set_isolated_worker_environment(
    worker: DeviceWorker,
    *,
    device_env: str,
) -> dict[str, str | None]:
    """Expose one model replica while retaining private dataset sharding."""

    previous_shard = {
        SHARD_COUNT_ENV: os.environ.get(SHARD_COUNT_ENV),
        SHARD_INDEX_ENV: os.environ.get(SHARD_INDEX_ENV),
    }
    previous = set_worker_environment(
        DeviceWorker(
            device=worker.device,
            rank=0,
            world_size=1,
            master_addr="127.0.0.1",
            master_port="0",
        ),
        device_env=device_env,
    )
    os.environ[SHARD_COUNT_ENV] = str(worker.world_size)
    os.environ[SHARD_INDEX_ENV] = str(worker.rank)
    return {**previous, **previous_shard}


def restore_environment(previous: Mapping[str, str | None]) -> None:
    for name, value in previous.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def isolated_worker_device(device: str, start_method: StartMethod) -> str:
    """Return the process-local device for an isolated CUDA worker."""

    index = cuda_device(device)
    if index is None:
        return device
    if start_method != "spawn":
        raise ValueError(
            "CUDA worker device isolation requires process_start_method='spawn'; "
            f"got {start_method!r}."
        )
    with _CUDA_WORKER_VISIBILITY_LOCK:
        _cuda_visibility_token(index)
    return "cuda:0"


@contextmanager
def cuda_worker_visibility(device: str) -> Iterator[None]:
    """Expose only one assigned CUDA device while a worker process starts."""

    index = cuda_device(device)
    if index is None:
        yield
        return
    with _CUDA_WORKER_VISIBILITY_LOCK:
        selected = _cuda_visibility_token(index)
        previous = os.environ.get(_CUDA_VISIBLE_DEVICES)
        os.environ[_CUDA_VISIBLE_DEVICES] = selected
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop(_CUDA_VISIBLE_DEVICES, None)
            else:
                os.environ[_CUDA_VISIBLE_DEVICES] = previous


def set_torch_device(device: str) -> None:
    cuda = cuda_device(device)
    if cuda is None:
        return
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")
    torch.cuda.set_device(cuda)


def cuda_device(device: str) -> int | None:
    prefix = "cuda:"
    if not device.startswith(prefix):
        return None
    index = device.removeprefix(prefix)
    if not index.isdecimal():
        raise ValueError(f"CUDA device must use cuda:<index>: {device}")
    return int(index)


def _cuda_visibility_token(index: int) -> str:
    visibility = os.environ.get(_CUDA_VISIBLE_DEVICES)
    if visibility is None:
        return str(index)
    visible = tuple(token.strip() for token in visibility.split(","))
    if any(not token for token in visible):
        raise ValueError(
            f"{_CUDA_VISIBLE_DEVICES}={visibility!r} contains an empty device token."
        )
    if index >= len(visible):
        raise ValueError(
            f"CUDA device cuda:{index} is not exposed by "
            f"{_CUDA_VISIBLE_DEVICES}={visibility!r}."
        )
    return visible[index]


def local_rank(device: str, fallback: int) -> str:
    prefix = "cuda:"
    if device.startswith(prefix):
        return device.removeprefix(prefix)
    return str(fallback)


def free_port() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return str(sock.getsockname()[1])
