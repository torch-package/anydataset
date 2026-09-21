"""Shared spawn/DataLoader runtime for dataset-wide parallel scans.

The module exposes device worker setup, runtime index sharding, map-style
sample-index loaders, and picklability checks used by higher-level filter and
materialization flows. It does not own filter labels, view generation, cache
layout, or store writing rules.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import multiprocessing
import os
import pickle
import socket
import threading
from array import array
from bisect import bisect_left
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Any, Literal, Union, cast, overload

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
from ..dataset._shuffle import shuffle_prefix
from ..dataset.batching import CostBatching, _DataLoader
from ..dataset.metadata import Metadata
from ..dataset._costs import MetadataInput
from .logging import run_logs_dir, set_run_logs_dir
from .resume import CompactIndexes, ComplementIndexes
from .sharding import (
    SHARD_COUNT_ENV,
    SHARD_INDEX_ENV,
    iter_map_style_shard,
    runtime_shard,
    validate_shard,
    validated_shard_rows,
)

if TYPE_CHECKING:
    from ..dataset.cost.source import CostSource
    from ..dataset._costs import CostFn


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
_MAX_SOURCE_GROUP_INTERSECTION_SAMPLES = 4096
# Keep duplicate tracking exact while avoiding an eager O(selected-count)
# zero-fill when a lazy selection contains billions of indexes.  Pages are
# allocated only for positions observed from the source shuffle.
_SEEN_SELECTED_PAGE_BITS = 4096
_SEEN_SELECTED_PAGE_BYTES = _SEEN_SELECTED_PAGE_BITS // 8


def _sequence_digest_identity(indexes: Sequence[int]) -> dict[str, object]:
    """Hash one concrete sequence without materializing another index list."""

    digest = hashlib.sha256()
    for index in indexes:
        digest.update(str(index).encode("ascii"))
        digest.update(b"\0")
    return {
        "kind": "sequence_digest",
        "length": len(indexes),
        "sha256": digest.hexdigest(),
    }


def _index_sequence_identity(indexes: Sequence[int]) -> dict[str, object]:
    """Describe an immutable selected-index sequence exactly."""

    if isinstance(indexes, range):
        return {
            "kind": "range",
            "start": indexes.start,
            "stop": indexes.stop,
            "step": indexes.step,
        }
    if isinstance(indexes, ComplementIndexes):
        return {
            "kind": "complement",
            "expected": indexes.expected,
            "completed": _index_sequence_identity(indexes.completed),
        }
    if isinstance(indexes, CompactIndexes):
        return {
            "kind": "compact",
            "expected": indexes.expected,
            "length": len(indexes),
            "sha256": indexes.digest,
        }
    if isinstance(indexes, _SelectedIndexView):
        return {
            "kind": "selected_view",
            "indexes": indexes._indexes_identity,
            "positions": _index_sequence_identity(indexes.positions),
        }
    return _sequence_digest_identity(indexes)


def _cost_loader_sampler_identity(
    sampler: SelectedIndexSampler | SourceIndexSampler,
) -> str:
    """Return the rank-invariant ownership/order declaration for an internal sampler."""

    fields: dict[str, object] = {
        "schema_version": 1,
        "sampler": type(sampler).__name__,
        "num_shards": sampler.num_shards,
        "indexes": sampler._planner_identity_indexes,
    }
    if isinstance(sampler, SourceIndexSampler):
        fields.update(
            {
                "sample_count": sampler.sample_count,
                "seed": sampler.seed,
                "epoch": sampler.epoch,
            }
        )
    return json.dumps(
        fields,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )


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
        # Iterable datasets must opt into a source-native shard before worker
        # iteration.  Otherwise every worker would consume the stream from its
        # beginning just to discard modulo-mismatched rows.
        strict = shard.flat_count > 1 and isinstance(dataset, IterableDataset)
        yield from iter_shard(
            dataset,
            shard.flat_count,
            shard.flat_index,
            allow_scan_fallback=False if strict else None,
        )


class MapStyleSampleIndexDataset(Dataset):
    def __init__(
        self,
        dataset_factory: DatasetFactory,
        dataset: Any | None = None,
        sample_count: int | None = None,
    ) -> None:
        self.dataset_factory = dataset_factory
        self._dataset = dataset
        self.sample_count = _sample_count_cap(sample_count)

    def __getstate__(self) -> dict[str, Any]:
        return {
            "dataset_factory": self.dataset_factory,
            "sample_count": self.sample_count,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.dataset_factory = state["dataset_factory"]
        self.sample_count = _sample_count_cap(state["sample_count"])
        self._dataset = None

    @property
    def dataset(self) -> Any:
        if self._dataset is None:
            self._dataset = self.dataset_factory()
            if self.sample_count is not None:
                _wait_for_setup_sample_count(self._dataset, self.sample_count)
        return self._dataset

    def __len__(self) -> int:
        if self.sample_count is not None:
            return self.sample_count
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
        sample_count: int | None = None,
    ) -> None:
        self.dataset_factory = dataset_factory
        self._dataset = dataset
        self.sample_count = _sample_count_cap(sample_count)

    def __getstate__(self) -> dict[str, Any]:
        return {
            "dataset_factory": self.dataset_factory,
            "sample_count": self.sample_count,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.dataset_factory = state["dataset_factory"]
        self.sample_count = _sample_count_cap(state["sample_count"])
        self._dataset = None

    @property
    def dataset(self) -> _BatchDataset:
        if self._dataset is None:
            value = self.dataset_factory()
            if not isinstance(value, _BatchDataset):
                raise TypeError("cost-aware materialization requires MapStyleABC.")
            self._dataset = value
            if self.sample_count is not None:
                _wait_for_setup_sample_count(self._dataset, self.sample_count)
        return self._dataset

    def __len__(self) -> int:
        if self.sample_count is not None:
            return self.sample_count
        return len(self.dataset)

    @property
    def metadata(self) -> Metadata:
        metadata = cast(MetadataInput, self.dataset).metadata
        return (
            metadata
            if self.sample_count is None
            else metadata.select(range(self.sample_count))
        )

    def __getitem__(self, index: int) -> Any:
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

    def refresh(self) -> _Growth | None:
        if self._dataset is None and self.sample_count is not None:
            return None
        growth = self.dataset.refresh()
        if self.sample_count is not None:
            return None
        return growth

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


def _sample_count_cap(value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("sample_count must be an integer or None.")
    if value < 0:
        raise ValueError("sample_count must be non-negative.")
    return value


def resolve_setup_sample_count(dataset: Any, requested: int | None) -> int:
    """Capture one source planning prefix before constructing a sampler."""

    requested = _sample_count_cap(requested)
    if requested is not None:
        return requested
    planning = getattr(dataset, "_planning_length", None)
    if not callable(planning):
        return len(dataset)
    planned = planning()
    if isinstance(planned, bool) or not isinstance(planned, int):
        raise TypeError("dataset _planning_length() must return an integer.")
    if planned < 0:
        raise ValueError("dataset _planning_length() must be non-negative.")
    return planned


@dataclass(frozen=True)
class _SelectedIndexView(Sequence[int]):
    indexes: Sequence[int]
    positions: range
    _indexes_identity: dict[str, object] = field(repr=False, compare=False)

    def __len__(self) -> int:
        return len(self.positions)

    @overload
    def __getitem__(self, index: int) -> int: ...

    @overload
    def __getitem__(self, index: slice) -> _SelectedIndexView: ...

    def __getitem__(self, index: int | slice) -> int | _SelectedIndexView:
        if isinstance(index, slice):
            return _SelectedIndexView(
                self.indexes,
                self.positions[index],
                self._indexes_identity,
            )
        return self.indexes[self.positions[index]]

    def __iter__(self) -> Iterator[int]:
        for position in self.positions:
            yield self.indexes[position]


def _immutable_selected_indexes(indexes: Sequence[int]) -> Sequence[int]:
    """Snapshot caller-mutable selections while retaining compact built-ins."""

    if isinstance(indexes, (range, tuple, CompactIndexes)):
        return indexes
    if isinstance(indexes, ComplementIndexes):
        completed = indexes.completed
        if isinstance(completed, array):
            immutable_completed: Sequence[int] = CompactIndexes(
                indexes.expected,
                completed,
            )
        else:
            immutable_completed = _immutable_selected_indexes(completed)
        if immutable_completed is completed:
            return indexes
        return ComplementIndexes(indexes.expected, immutable_completed)
    if isinstance(indexes, _SelectedIndexView):
        immutable_indexes = _immutable_selected_indexes(indexes.indexes)
        if immutable_indexes is indexes.indexes:
            return indexes
        return _SelectedIndexView(
            immutable_indexes,
            indexes.positions,
            _index_sequence_identity(immutable_indexes),
        )
    return tuple(indexes)


def selected_index_prefix(
    indexes: Sequence[int],
    sample_count: int,
    *,
    changed: bool,
) -> Sequence[int]:
    """Cap sorted selected indexes without materializing a dense prefix."""

    if not changed:
        return indexes
    validator = SelectedIndexSampler(indexes, num_shards=1, shard_id=0)
    validated = validator.indexes
    if isinstance(validated, range):
        return validated[: bisect_left(validated, sample_count)]
    if isinstance(validated, ComplementIndexes):
        limit = min(validated.expected, sample_count)
        stop = limit - bisect_left(validated.completed, limit)
    else:
        stop = bisect_left(validated, sample_count)
    if stop == len(validated):
        return validated
    return _SelectedIndexView(
        validated,
        range(stop),
        validator._planner_identity_indexes,
    )


def _cap_selected_indexes(
    indexes: Sequence[int],
    sample_count: int,
    *,
    changed: bool,
) -> Sequence[int]:
    return selected_index_prefix(indexes, sample_count, changed=changed)


def _wait_for_setup_sample_count(dataset: Any, sample_count: int) -> None:
    """Wait for a live source that trails the captured setup prefix."""

    visible = len(dataset)
    if visible >= sample_count:
        return
    missing = object()
    sealed = getattr(dataset, "sealed", missing)
    if sealed is not missing:
        if type(sealed) is not bool:
            raise TypeError("dataset sealed must be a boolean when provided.")
        if sealed:
            raise ValueError(
                "materialization source is shorter than the setup sample_count: "
                f"expected at least {sample_count}, observed {visible}."
            )
    wait_until = getattr(dataset, "wait_until", None)
    if callable(wait_until):
        wait_until(sample_count)
        visible = len(dataset)
    if visible < sample_count:
        raise ValueError(
            "materialization source is shorter than the setup sample_count: "
            f"expected at least {sample_count}, observed {visible}."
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


@dataclass
class SelectedIndexSampler(Sampler[int]):
    indexes: Sequence[int]
    num_shards: int
    shard_id: int
    _planner_identity_indexes: dict[str, object] = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        validate_shard(self.num_shards, self.shard_id)
        self.indexes = _immutable_selected_indexes(self.indexes)
        if isinstance(self.indexes, range):
            if self.indexes.step <= 0:
                raise ValueError("sample indexes must be strictly increasing.")
            if self.indexes and self.indexes.start < 0:
                raise ValueError("sample indexes must be non-negative.")
            identity = _index_sequence_identity(self.indexes)
        elif isinstance(self.indexes, (ComplementIndexes, _SelectedIndexView)):
            identity = _index_sequence_identity(self.indexes)
        else:
            digest = hashlib.sha256()
            previous: int | None = None
            for position in range(len(self.indexes)):
                index = self.indexes[position]
                if isinstance(index, bool) or not isinstance(index, int):
                    raise ValueError("sample indexes must be integers.")
                if index < 0:
                    raise ValueError("sample indexes must be non-negative.")
                if previous is not None and index <= previous:
                    raise ValueError("sample indexes must be strictly increasing.")
                previous = index
                digest.update(str(index).encode("ascii"))
                digest.update(b"\0")
            identity = {
                "kind": "sequence_digest",
                "length": len(self.indexes),
                "sha256": digest.hexdigest(),
            }
        self._planner_identity_indexes = identity

    def __iter__(self) -> Iterator[int]:
        if isinstance(self.indexes, range):
            return iter(self.indexes[self.shard_id :: self.num_shards])
        if isinstance(self.indexes, (ComplementIndexes, _SelectedIndexView)):
            return (
                self.indexes[position]
                for position in range(self.shard_id, len(self.indexes), self.num_shards)
            )
        return islice(self.indexes, self.shard_id, None, self.num_shards)

    def __len__(self) -> int:
        if self.shard_id >= len(self.indexes):
            return 0
        return (len(self.indexes) - 1 - self.shard_id) // self.num_shards + 1

    def planner_identity(self) -> str:
        """Return the rank-invariant selection declaration for DDP planning."""

        return _cost_loader_sampler_identity(self)


@dataclass(frozen=True)
class _SelectedShard(Sequence[int]):
    indexes: Sequence[int]
    num_shards: int
    shard_id: int

    def __len__(self) -> int:
        if self.shard_id >= len(self.indexes):
            return 0
        return (len(self.indexes) - 1 - self.shard_id) // self.num_shards + 1

    @overload
    def __getitem__(self, index: int) -> int: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[int, ...]: ...

    def __getitem__(self, index: int | slice) -> int | tuple[int, ...]:
        if isinstance(index, slice):
            return tuple(
                self[position] for position in range(*index.indices(len(self)))
            )
        position = index
        if position < 0:
            position += len(self)
        if position < 0 or position >= len(self):
            raise IndexError("selected shard index out of range.")
        return self.indexes[self.shard_id + position * self.num_shards]

    def __iter__(self) -> Iterator[int]:
        for position in range(len(self)):
            yield self.indexes[self.shard_id + position * self.num_shards]


@dataclass
class SourceIndexSampler(Sampler[int]):
    """Filter source-owned shuffle groups onto one selected index set.

    ``_shuffle`` groups are a locality contract.  Keep the groups available to
    batch planners through :meth:`index_groups`; ``__iter__`` still exposes the
    flattened sampler view required by ordinary PyTorch ``DataLoader``
    consumers.
    """

    dataset: Any
    indexes: Sequence[int]
    sample_count: int
    num_shards: int
    shard_id: int
    seed: int = 0
    epoch: int = 0
    _planner_identity_indexes: dict[str, object] = field(
        init=False,
        repr=False,
        compare=False,
    )
    _planner_epoch_callback: Callable[[int], None] | None = field(
        init=False,
        default=None,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if isinstance(self.sample_count, bool) or not isinstance(
            self.sample_count, int
        ):
            raise TypeError("sample_count must be an integer.")
        if self.sample_count < 0:
            raise ValueError("sample_count must be non-negative.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer.")
        if isinstance(self.epoch, bool) or not isinstance(self.epoch, int):
            raise TypeError("epoch must be an integer.")
        if self.epoch < 0:
            raise ValueError("epoch must be non-negative.")
        validator = SelectedIndexSampler(self.indexes, num_shards=1, shard_id=0)
        self.indexes = validator.indexes
        self._planner_identity_indexes = validator._planner_identity_indexes
        if self.indexes and self.indexes[-1] >= self.sample_count:
            raise ValueError("sample index is outside sample_count.")
        validate_shard(self.num_shards, self.shard_id)

    def set_epoch(self, epoch: int) -> None:
        if isinstance(epoch, bool) or not isinstance(epoch, int):
            raise TypeError("epoch must be an integer.")
        if epoch < 0:
            raise ValueError("epoch must be non-negative.")
        self.epoch = epoch
        callback = self._planner_epoch_callback
        if callback is not None:
            callback(epoch)

    def _bind_planner_epoch(self, callback: Callable[[int], None]) -> None:
        """Let the owning batch planner observe direct sampler epoch updates."""

        if not callable(callback):
            raise TypeError("planner epoch callback must be callable.")
        self._planner_epoch_callback = callback

    def index_groups(self) -> Iterator[Sequence[int]]:
        """Yield rank-local selected groups without flattening locality."""

        source_shuffle = cast(
            Callable[..., Iterable[Sequence[int]]] | None,
            getattr(self.dataset, "_shuffle", None),
        )
        if not callable(source_shuffle):
            selected = _SelectedShard(
                self.indexes,
                self.num_shards,
                self.shard_id,
            )
            if selected:
                yield selected
            return
        with shuffle_prefix(self.sample_count):
            groups = source_shuffle(
                shuffle=True,
                seed=self.seed,
                epoch=self.epoch,
                num_replicas=1,
                rank=0,
            )
            yield from _selected_source_groups(
                groups,
                self.indexes,
                sample_count=self.sample_count,
                num_shards=self.num_shards,
                shard_id=self.shard_id,
            )

    def __iter__(self) -> Iterator[int]:
        for group in self.index_groups():
            yield from group

    def __len__(self) -> int:
        if self.shard_id >= len(self.indexes):
            return 0
        return (len(self.indexes) - 1 - self.shard_id) // self.num_shards + 1

    def planner_identity(self) -> str:
        """Return the current rank-invariant source-order declaration."""

        return _cost_loader_sampler_identity(self)


@dataclass(frozen=True)
class SourceBatchSampler(Sampler[list[int]]):
    """Split source-owned index groups without joining adjacent groups."""

    sampler: SourceIndexSampler
    batch_size: int

    def __post_init__(self) -> None:
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int):
            raise TypeError("batch_size must be an integer.")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")

    def __iter__(self) -> Iterator[list[int]]:
        for group in self.sampler.index_groups():
            for start in range(0, len(group), self.batch_size):
                yield list(group[start : start + self.batch_size])

    def __len__(self) -> int:
        raise TypeError("source batch count is unavailable before group planning.")


def _selected_source_groups(
    groups: Iterable[Sequence[int]],
    selected: Sequence[int],
    *,
    sample_count: int,
    num_shards: int,
    shard_id: int,
) -> Iterator[Sequence[int]]:
    """Intersect source groups and apply rank ownership at group boundaries."""

    if not selected:
        return
    matched = 0
    selected_position = 0
    selected_count = len(selected)
    # One bit per selected position gives exact duplicate detection without
    # expanding a lazy ComplementIndexes into Python integer objects.  Keep
    # the bitmap sparse: source groups are consumed in bounded chunks, so an
    # initial request does not have to allocate/zero-fill the whole selection.
    seen_pages: dict[int, bytearray] = {}
    for group in groups:
        # A custom source may expose one dataset-sized locality group without
        # routing it through ``shuffle_index_groups``.  Intersect that group in
        # bounded chunks so requesting the first selected batch cannot scan the
        # complete group.  Advancing ``selected_position`` per chunk preserves
        # the same flattened rank ownership as processing the group at once.
        source = iter(group)
        while chunk := tuple(islice(source, _MAX_SOURCE_GROUP_INTERSECTION_SAMPLES)):
            selected_group: list[int] = []
            for index in chunk:
                if isinstance(index, bool) or not isinstance(index, int):
                    raise ValueError("source shuffle indexes must be integers.")
                if index < 0 or index >= sample_count:
                    raise ValueError(
                        f"source shuffle index is outside sample_count: {index}."
                    )
                position = _selected_index_position(selected, index)
                if position is None:
                    continue
                page, local_position = divmod(position, _SEEN_SELECTED_PAGE_BITS)
                page_bits = seen_pages.get(page)
                if page_bits is None:
                    page_bits = bytearray(_SEEN_SELECTED_PAGE_BYTES)
                    seen_pages[page] = page_bits
                offset, bit = divmod(local_position, 8)
                mask = 1 << bit
                if page_bits[offset] & mask:
                    raise ValueError(
                        f"source shuffle returned a duplicate selected index: {index}."
                    )
                page_bits[offset] |= mask
                matched += 1
                if matched > selected_count:
                    raise ValueError("source shuffle returned excess selected indexes.")
                selected_group.append(index)
            if not selected_group:
                continue
            offset = (shard_id - selected_position) % num_shards
            selected_position += len(selected_group)
            if offset < len(selected_group):
                yield tuple(selected_group[offset::num_shards])
    if matched != selected_count:
        raise RuntimeError(
            "source shuffle did not cover every selected materialization index."
        )


def _selected_index_position(indexes: Sequence[int], index: int) -> int | None:
    if isinstance(indexes, range):
        if index not in indexes:
            return None
        return (index - indexes.start) // indexes.step
    if isinstance(indexes, ComplementIndexes):
        if index < 0 or index >= indexes.expected:
            return None
        position = bisect_left(indexes.completed, index)
        if position < len(indexes.completed) and indexes.completed[position] == index:
            return None
        return index - position
    position = bisect_left(indexes, index)
    if position >= len(indexes) or indexes[position] != index:
        return None
    return position


def iter_shard(
    dataset: Any,
    num_shards: int,
    shard_id: int,
    *,
    allow_scan_fallback: bool | None = None,
) -> Iterator[tuple[int, Any]]:
    validate_shard(num_shards, shard_id)
    if allow_scan_fallback is not None and not isinstance(allow_scan_fallback, bool):
        raise TypeError("allow_scan_fallback must be a bool or None.")
    iter_shard = getattr(dataset, "iter_shard", None)
    if callable(iter_shard):
        # An IterableDataset may expose ``__len__`` for an estimate or an
        # expensive source cardinality probe.  Runtime sharding must not invoke
        # that probe before the first native shard is yielded.
        defer_sample_count = not isinstance(
            dataset, IterableDataset
        ) and can_select_indexes(dataset)
        sample_count = None
        if not defer_sample_count and not isinstance(dataset, IterableDataset):
            sample_count = len(dataset) if can_select_indexes(dataset) else None
        method = cast(Callable[..., Any], iter_shard)
        # Canonical AnyDataset adapters expose a private native capability so
        # the runtime can avoid routing through their public ``iter_shard``
        # adapter.  That adapter performs its own direct-call tail validation;
        # using it here would cause a second deferred ``len(dataset)`` probe
        # after the outer validator below.  Generic datasets keep the public
        # method path and its established compatibility behavior.
        native_method = getattr(dataset, "_iter_native_shard_for_runtime", None)
        native_rows = None
        rows: Any = None
        if callable(native_method):
            native_rows = native_method(num_shards, shard_id)
        if native_rows is not None:
            rows = native_rows
        elif allow_scan_fallback is None and isinstance(dataset, IterableDataset):
            # A multi-worker iterable must prove source-native sharding before
            # iteration. A single shard is the ordinary full-stream path and
            # may retain the sequential compatibility fallback.
            allow_scan_fallback = num_shards == 1
        if native_rows is None:
            if allow_scan_fallback is False:
                rows = _strict_iter_shard(method, num_shards, shard_id)
            elif allow_scan_fallback is True:
                rows = _iter_shard_with_scan_fallback(method, num_shards, shard_id)
            else:
                # Map-style implementations may use the historical two-argument
                # method; iterable defaults were resolved above.
                rows = method(num_shards, shard_id)
        if defer_sample_count:
            # A map-style ``__len__`` may itself enumerate a remote catalog.
            # Let the native shard publish its first row before probing that
            # optional cardinality, then validate the final boundary after the
            # native iterator is exhausted.
            yield from _validated_deferred_map_shard_rows(
                rows,
                dataset=dataset,
                num_shards=num_shards,
                shard_id=shard_id,
                label="dataset iter_shard()",
            )
        else:
            yield from validated_shard_rows(
                rows,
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


def _validated_deferred_map_shard_rows(
    rows: Any,
    *,
    dataset: Any,
    num_shards: int,
    shard_id: int,
    label: str,
) -> Iterator[tuple[int, Any]]:
    """Validate a native map shard while deferring its length probe.

    Native map sharding can be useful for datasets whose cardinality is costly
    to discover.  The index stream already proves density while it is yielded;
    only the final tail check needs the dataset length, so perform that check
    after the first row has been made visible to the caller.
    """

    validate_shard(num_shards, shard_id)
    try:
        iterator = iter(rows)
    except TypeError as exc:
        raise TypeError(f"{label} must return an iterable.") from exc
    expected = shard_id
    last_index: int | None = None
    for entry in iterator:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise TypeError(f"{label} must yield (sample_index, value) tuples.")
        sample_index, value = entry
        if isinstance(sample_index, bool) or not isinstance(sample_index, int):
            raise TypeError(f"{label} sample indexes must be integers.")
        if sample_index != expected:
            raise ValueError(
                f"{label} must yield dense global sample indexes: "
                f"expected {expected}, got {sample_index}."
            )
        yield sample_index, value
        last_index = sample_index
        expected += num_shards

    sample_count = len(dataset)
    if last_index is not None and last_index >= sample_count:
        raise ValueError(
            f"{label} must stop before sample index {sample_count}; "
            f"got extra index {last_index}."
        )
    if expected < sample_count:
        raise ValueError(
            f"{label} must cover global shard indexes below {sample_count}; "
            f"stopped before index {expected}."
        )


def _strict_iter_shard(
    method: Callable[..., Any],
    num_shards: int,
    shard_id: int,
) -> Any:
    """Invoke a runtime shard method without permitting a scan fallback."""

    try:
        parameters = inspect.signature(method).parameters.values()
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            "runtime iterable sharding requires an inspectable "
            "iter_shard(..., allow_scan_fallback=False) method."
        ) from exc
    accepts_keyword = any(
        (
            parameter.name == "allow_scan_fallback"
            and parameter.kind
            in {
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            }
        )
        or parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )
    if not accepts_keyword:
        raise RuntimeError(
            "runtime iterable sharding requires a source-native "
            "iter_shard(..., allow_scan_fallback=False) contract; refusing "
            "a legacy method that may scan the complete stream."
        )
    return method(
        num_shards,
        shard_id,
        allow_scan_fallback=False,
    )


def _iter_shard_with_scan_fallback(
    method: Callable[..., Any],
    num_shards: int,
    shard_id: int,
) -> Any:
    """Opt into sequential modulo fallback when a method supports it."""

    try:
        parameters = inspect.signature(method).parameters.values()
    except (TypeError, ValueError):
        return method(num_shards, shard_id)
    accepts_keyword = any(
        (
            parameter.name == "allow_scan_fallback"
            and parameter.kind
            in {
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            }
        )
        or parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )
    if not accepts_keyword:
        return method(num_shards, shard_id)
    return method(
        num_shards,
        shard_id,
        allow_scan_fallback=True,
    )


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
    sample_count: int | None = None,
    sample_indexes: Sequence[int] | None = None,
    shuffle: bool = False,
    seed: int = 0,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int | None = None,
    start_method: StartMethod = "spawn",
    dataset: Any | None = None,
) -> DataLoader:
    shard = runtime_shard()
    indexed = MapStyleSampleIndexDataset(
        dataset_factory,
        dataset=dataset,
        sample_count=sample_count,
    )
    # An explicit count is enough for the deterministic, non-shuffled sampler.
    # Keep the source cold until the first sample is actually requested.
    if dataset is None and sample_count is not None and not shuffle:
        resolved_count = sample_count
        changed = False
    else:
        resolved_count = resolve_setup_sample_count(indexed.dataset, sample_count)
        _wait_for_setup_sample_count(indexed.dataset, resolved_count)
        changed = sample_count != resolved_count
    indexed.sample_count = resolved_count
    if sample_indexes is None:
        indexes: Sequence[int] = range(resolved_count)
    else:
        indexes = _cap_selected_indexes(
            sample_indexes,
            resolved_count,
            changed=changed,
        )
    if shuffle and callable(getattr(indexed.dataset, "_shuffle", None)):
        sampler: Sampler[int] = SourceIndexSampler(
            indexed.dataset,
            indexes,
            sample_count=resolved_count,
            num_shards=shard.rank_count,
            shard_id=shard.rank_index,
            seed=seed,
        )
    elif sample_indexes is None:
        sampler = GlobalIndexSampler(
            sample_count=resolved_count,
            num_shards=shard.rank_count,
            shard_id=shard.rank_index,
        )
    else:
        sampler = SelectedIndexSampler(
            indexes,
            num_shards=shard.rank_count,
            shard_id=shard.rank_index,
        )
    kwargs = _sample_index_loader_kwargs(
        dataset_factory,
        batch_size=batch_size,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        start_method=start_method,
    )
    if isinstance(sampler, SourceIndexSampler):
        del kwargs["batch_size"]
        return DataLoader(
            indexed,
            batch_sampler=SourceBatchSampler(sampler, batch_size),
            **kwargs,
        )
    return DataLoader(indexed, sampler=sampler, **kwargs)


def sample_index_loader(
    dataset_factory: DatasetFactory,
    *,
    dataset: Any | None = None,
    sample_count: int | None = None,
    sample_indexes: Sequence[int] | None = None,
    use_map_style_loader: bool | None = None,
    shuffle: bool = False,
    seed: int = 0,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int | None = None,
    start_method: StartMethod = "spawn",
) -> DataLoader:
    if dataset is None:
        # An explicit iterable choice does not need the source until the
        # runtime loader starts iterating.  In particular, do not probe a
        # potentially expensive source just because no count was supplied.
        if use_map_style_loader is None or (
            use_map_style_loader and sample_count is None
        ):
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
    return map_style_sample_index_loader(
        dataset_factory,
        sample_count=sample_count,
        sample_indexes=sample_indexes,
        shuffle=shuffle,
        seed=seed,
        batch_size=batch_size,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        start_method=start_method,
        dataset=dataset,
    )


def cost_aware_sample_index_loader(
    dataset_factory: DatasetFactory,
    *,
    costs: CostSource | CostFn | None,
    max_batch_memory: int,
    max_batch_samples: int | None,
    cost_batching: CostBatching | None = None,
    dataset: Any | None = None,
    sample_count: int | None = None,
    sample_indexes: Sequence[int] | None = None,
    shuffle: bool = False,
    seed: int = 0,
    num_workers: int,
    prefetch_factor: int | None = None,
    start_method: StartMethod = "spawn",
    plan_observer: Callable[[Sequence[int], Sequence[int], int, int], None]
    | None = None,
) -> DataLoader:
    """Load indexed materialization batches with the dataset cost planner."""

    defer_source = dataset is None and sample_count is not None and not shuffle
    if dataset is None and not defer_source:
        dataset = dataset_factory()
    batching = CostBatching() if cost_batching is None else cost_batching
    if not isinstance(batching, CostBatching):
        raise TypeError("cost_batching must be CostBatching or None.")
    if batching.drop_oversized:
        raise ValueError(
            "materialization cost loaders require drop_oversized=False because "
            "every input index must produce a committed output sample."
        )
    if defer_source:
        resolved_count = _sample_count_cap(sample_count)
        assert resolved_count is not None
        changed = False
    else:
        if not isinstance(dataset, _BatchDataset):
            raise TypeError("cost-aware materialization requires MapStyleABC.")
        resolved_count = resolve_setup_sample_count(dataset, sample_count)
        _wait_for_setup_sample_count(dataset, resolved_count)
        changed = sample_count != resolved_count
    shard = runtime_shard()
    indexes: Sequence[int]
    if sample_indexes is None:
        indexes = range(resolved_count)
    else:
        indexes = _cap_selected_indexes(
            sample_indexes,
            resolved_count,
            changed=changed,
        )
    indexed = CostAwareSampleIndexDataset(
        dataset_factory,
        dataset if isinstance(dataset, _BatchDataset) else None,
        sample_count=resolved_count,
    )
    sampler: Sampler[int]
    if shuffle:
        sampler = SourceIndexSampler(
            indexed,
            indexes,
            sample_count=len(indexed),
            num_shards=shard.rank_count,
            shard_id=shard.rank_index,
            seed=seed,
        )
    else:
        sampler = SelectedIndexSampler(
            indexes,
            num_shards=shard.rank_count,
            shard_id=shard.rank_index,
        )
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
        ordered=batching.ordered,
        drop_oversized=batching.drop_oversized,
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
    # ``dict.get`` evaluates its default eagerly.  Resolve the environment
    # override first so a caller-provided port never performs an unnecessary
    # socket bind (or fails in a socket-restricted runtime).
    port = master_port or os.environ.get("MASTER_PORT") or free_port()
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
    if start_method == "fork" and threading.active_count() > 1:
        raise RuntimeError(
            "fork is not allowed when multiple threads are active; use spawn "
            "or forkserver instead."
        )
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
