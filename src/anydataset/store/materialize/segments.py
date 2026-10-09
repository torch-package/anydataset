"""Append-only segment catalogs for online materialization.

The catalog root is the coordination address shared by one explicit producer
and any number of read-only consumers. Every catalog entry names an immutable
canonical store containing one dense delta segment. Fixed consumers capture one
catalog prefix; live consumers re-read it and append newly committed segments.
"""

from __future__ import annotations

import json
import os
import operator
import shutil
import time
import warnings
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Condition, Lock, RLock, Thread, current_thread
from types import TracebackType
from typing import Any, cast
from uuid import uuid4
from weakref import WeakSet

from ...dataset._segment import (
    DatasetSegment,
    _batch_segment_read,
    _batch_segment_sample_ids,
    shuffle_segment_groups,
)
from ...dataset._shuffle import (
    active_shuffle_prefix,
    planned_shuffle_length,
    shuffle_prefix,
)
from ...dataset._ddp import broadcast_rank_length
from ..._io.permissions import (
    active_permissions,
    make_directory,
    touch,
    use_permissions,
    validate_permissions,
)
from ..._io.files import StatFingerprint, stat_fingerprint
from ...dataset.abc import DatasetGrowth, MapStyleABC
from ...dataset.metadata import Column, Field, Indexes, Key, Metadata, Row
from .._metadata import MetadataCatalog, MetadataCatalogWriter
from .._metadata_capture import columns, open_store, sync_tree
from ...permissions import WritePermissions
from ...types.item import Modality, Role, Sample, Schema, View
from .._identity import (
    materialized_catalog_id,
    materialized_identity_error,
    materialized_identity_mismatches,
    materialized_universe_id,
    normalize_identity_ignore_keys,
)
from .._lifecycle import ResourceStack
from ..jsonio import read_json, write_json
from .._discovery import read_store_manifest
from ..manifest.io import sample_manifest_row_count
from ..manifest.schema import normalize_provenance
from ..._runtime.resume import CompactIndexes, index_batch_id
from ..._runtime.logging import write_warning
from ..part._fragments import (
    fragment_paths,
    read_fragment_indexes,
    read_fragment_layout,
)
from ..part.commit import commit_store_fragments
from ..payload.integrity import IntegrityLevel
from ..paths import dataset_ready_path
from ..reader import StoreDataset, read_store_dataset

CATALOG_SCHEMA_VERSION = 3
CATALOG_FILENAME = "catalog.json"
SEGMENTS_DIRNAME = "segments"
PRODUCER_LOCK_FILENAME = ".producer.lock"
PACKED_PREFIX_VALIDATION_FILENAME = ".packed-prefix-validation-required"
_MAX_OPEN_SEGMENT_STORES = 8
_SEGMENT_COUNT_WARNING_THRESHOLD = 1000
# ``_fragment_ranges`` stores a negative count for name-derived batch bounds.
# Keep a distinct marker for ranges obtained from fixed layout metadata so GC
# can avoid expanding a fixed fragment's virtual index range.
_FIXED_FRAGMENT_COUNT_MARKER = -2
# Catalogs are append-only and replaced atomically.  Keep only a small number
# of parsed snapshots so a live reader can refresh by ``stat`` without
# repeatedly decoding every segment entry, while avoiding unbounded retention
# when a process opens many materialization roots.
_MAX_PARSED_CATALOGS = 8


@contextmanager
def _use_catalog_permissions(
    permissions: WritePermissions | None,
) -> Iterator[None]:
    """Apply the catalog creation policy, including an inherited one."""

    selected = validate_permissions(permissions)
    if selected is None:
        selected = active_permissions()
    with use_permissions(selected):
        yield


@dataclass(frozen=True)
class SegmentEntry:
    revision: int
    start: int
    sample_count: int
    store_path: str

    @property
    def stop(self) -> int:
        return self.start + self.sample_count


@dataclass(frozen=True)
class SegmentCatalog:
    dataset_id: str
    split: str | None
    provenance: Mapping[str, str]
    entries: tuple[SegmentEntry, ...] = ()
    sealed: bool = False
    metadata_path: str | None = None

    @property
    def sample_count(self) -> int:
        return 0 if not self.entries else self.entries[-1].stop


def _identity_only_catalog(catalog: SegmentCatalog) -> SegmentCatalog:
    return SegmentCatalog(
        dataset_id=catalog.dataset_id,
        split=catalog.split,
        provenance=normalize_provenance(catalog.provenance),
    )


@dataclass
class _PooledStore:
    dataset: StoreDataset
    sample_count: int
    borrowers: int = 0


class _SegmentStorePool:
    """Bound actual store resources independently of catalog segment count."""

    def __init__(
        self,
        *,
        dataset_id: str,
        split: str | None,
        provenance: Mapping[str, str],
        views: tuple[tuple[Role, Modality, View], ...],
        max_open_stores: int = _MAX_OPEN_SEGMENT_STORES,
        cache_permissions: WritePermissions | None = None,
    ) -> None:
        self.dataset_id = dataset_id
        self.split = split
        self.provenance = normalize_provenance(provenance)
        self.views = views
        self.max_open_stores = max_open_stores
        self.cache_permissions = cache_permissions
        self._pid = os.getpid()
        self._stores: OrderedDict[Path, _PooledStore] = OrderedDict()
        self._closed = False
        self._lock = RLock()

    @contextmanager
    def borrow(self, path: Path, sample_count: int) -> Iterator[StoreDataset]:
        self._reset_after_fork()
        with self._lock:
            self._ensure_open()
            pooled = self._stores.get(path)
            if pooled is None:
                pooled = _PooledStore(
                    dataset=_validate_segment_store(
                        path,
                        dataset_id=self.dataset_id,
                        split=self.split,
                        provenance=self.provenance,
                        sample_count=sample_count,
                        views=self.views,
                        cache_permissions=self.cache_permissions,
                    ),
                    sample_count=sample_count,
                )
                self._stores[path] = pooled
            elif pooled.sample_count != sample_count:
                raise ValueError("Segment store sample_count changed between reads.")
            pooled.borrowers += 1
            self._stores.move_to_end(path)
            self._evict()
        try:
            yield pooled.dataset
        finally:
            with self._lock:
                pooled.borrowers -= 1
                self._evict()

    def universe_id(self, sample_count: int) -> str | None:
        self._ensure_open()
        return materialized_universe_id(
            self.dataset_id,
            self.split,
            self.provenance,
            sample_count,
            self.views,
        )

    def close(self) -> None:
        self._reset_after_fork()
        with self._lock:
            if self._closed:
                return
            self._closed = True
            stores = tuple(value.dataset for value in self._stores.values())
            self._stores.clear()
        _close_stores(stores)

    def bind_catalog(self, catalog: SegmentCatalog) -> None:
        """Use the catalog's observed identity for strict segment validation."""

        self.dataset_id = catalog.dataset_id
        self.split = catalog.split
        self.provenance = normalize_provenance(catalog.provenance)

    def __getstate__(self) -> dict[str, Any]:
        self._ensure_open()
        return {
            "dataset_id": self.dataset_id,
            "split": self.split,
            "provenance": self.provenance,
            "views": self.views,
            "max_open_stores": self.max_open_stores,
            "cache_permissions": self.cache_permissions,
        }

    def __setstate__(self, state: Mapping[str, Any]) -> None:
        self.__init__(
            dataset_id=state["dataset_id"],
            split=state["split"],
            provenance=state["provenance"],
            views=state["views"],
            max_open_stores=state["max_open_stores"],
            cache_permissions=state.get("cache_permissions"),
        )

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _evict(self) -> None:
        while len(self._stores) > self.max_open_stores:
            evicted: _PooledStore | None = None
            for path, candidate in self._stores.items():
                if candidate.borrowers == 0:
                    evicted = self._stores.pop(path)
                    break
            if evicted is None:
                return
            evicted.dataset.close()

    def _reset_after_fork(self) -> None:
        pid = os.getpid()
        if pid == self._pid:
            return
        inherited = tuple(value.dataset for value in self._stores.values())
        self._stores = OrderedDict()
        self._lock = RLock()
        self._pid = pid
        _close_stores(inherited)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Segment store pool is closed.")


class _LazySegmentStore(MapStyleABC):
    """A catalog-backed segment that opens its physical store on demand."""

    def __init__(
        self,
        pool: _SegmentStorePool,
        path: Path,
        sample_count: int,
    ) -> None:
        self._pool = pool
        self._path = path
        self._sample_count = sample_count

    @property
    def metadata(self) -> Metadata:
        return _PooledMetadata(self)

    def __len__(self) -> int:
        return self._sample_count

    def __getitem__(self, index: int) -> Sample:
        with self._pool.borrow(self._path, self._sample_count) as dataset:
            return dataset[index]

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        with self._pool.borrow(self._path, self._sample_count) as dataset:
            return dataset.__getitems__(indexes)

    def sample_id(self, index: int) -> str:
        with self._pool.borrow(self._path, self._sample_count) as dataset:
            return dataset.sample_id(index)

    def sample_ids(self, indexes: Sequence[int]) -> tuple[str, ...]:
        with self._pool.borrow(self._path, self._sample_count) as dataset:
            return dataset.sample_ids(indexes)

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        prefix = active_shuffle_prefix()
        sample_count = (
            self._sample_count
            if prefix is None
            else planned_shuffle_length(self._sample_count)
        )
        context = nullcontext() if prefix is None else shuffle_prefix(sample_count)
        with self._pool.borrow(self._path, self._sample_count) as dataset:
            with context:
                yield from dataset._shuffle(
                    shuffle=shuffle,
                    seed=seed,
                    epoch=epoch,
                    num_replicas=num_replicas,
                    rank=rank,
                )

    def universe_id(self) -> str | None:
        return self._pool.universe_id(self._sample_count)

    def close(self) -> None:
        # The owning segmented dataset closes the shared pool once.
        return None


class _PooledMetadata(Metadata):
    """Own gathers before returning the segment reader to its evictable pool."""

    def __init__(self, segment: _LazySegmentStore) -> None:
        self._segment = segment
        with segment._pool.borrow(segment._path, len(segment)) as dataset:
            self._fields = dataset.metadata.fields

    @property
    def fields(self) -> tuple[Field, ...]:
        return self._fields

    def __len__(self) -> int:
        return len(self._segment)

    def read_many(
        self, indexes: Indexes, *, fields: Sequence[Key] | None = None
    ) -> Mapping[Key, Column]:
        segment = self._segment
        with segment._pool.borrow(segment._path, len(segment)) as dataset:
            return dataset.metadata.read_many(indexes, fields=fields)


class SegmentDataset(MapStyleABC):
    """A fixed snapshot or growing view of committed materialization segments.

    ``follow=False`` captures the catalog at construction. ``follow=True``
    advances only on explicit refresh() or wait_until(). Observations and
    random access stay within the current committed snapshot.
    """

    def __init__(
        self,
        *,
        root: str | Path,
        dataset_id: str,
        split: str | None,
        provenance: Mapping[str, str],
        schema: Schema,
        timeout: float | None = None,
        poll_interval: float = 0.1,
        cache_permissions: WritePermissions | None = None,
        follow: bool = True,
        identity_ignore_keys: Collection[str] = (),
    ) -> None:
        if type(follow) is not bool:
            raise TypeError("segment follow must be a boolean.")
        self._root = Path(root).expanduser()
        self._dataset_id = dataset_id
        self._split = split
        self._provenance = normalize_provenance(provenance)
        self._views = _schema_views(schema)
        self._timeout = timeout
        self._poll_interval = poll_interval
        self._cache_permissions = cache_permissions
        self._follow = follow
        self._identity_ignore_keys = normalize_identity_ignore_keys(
            identity_ignore_keys
        )
        self._catalog_identity: SegmentCatalog | None = None
        self._snapshot: SegmentCatalog | None = None
        self._metadata_reader: MetadataCatalog | None = None
        self._metadata_readers: WeakSet[MetadataCatalog] = WeakSet()
        self._catalog_entries: tuple[SegmentEntry, ...] = ()
        self._segments: list[DatasetSegment] = []
        self._stops: list[int] = []
        self._sample_count = 0
        self._sealed = False
        self._catalog_sealed = False
        self._segment_count_warned = False
        self._closed = False
        self._resources = ResourceStack()
        self._pid = os.getpid()
        self._lock = Lock()
        self._pool = _SegmentStorePool(
            dataset_id=dataset_id,
            split=split,
            provenance=self._provenance,
            views=self._views,
            cache_permissions=self._cache_permissions,
        )
        self._refresh()

    def __getstate__(self) -> dict[str, Any]:
        self._reset_after_fork()
        return {
            "root": self._root,
            "dataset_id": self._dataset_id,
            "split": self._split,
            "provenance": self._provenance,
            "views": self._views,
            "timeout": self._timeout,
            "poll_interval": self._poll_interval,
            "cache_permissions": self._cache_permissions,
            "follow": self._follow,
            "identity_ignore_keys": self._identity_ignore_keys,
            "catalog_identity": self._catalog_identity,
            "snapshot": self._snapshot,
            "resources": self._resources,
            "closed": self._closed,
        }

    def __setstate__(self, state: object) -> None:
        legacy_fields = {
            "root",
            "dataset_id",
            "split",
            "provenance",
            "views",
            "timeout",
            "poll_interval",
            "cache_permissions",
            "follow",
            "resources",
            "closed",
        }
        compatibility_fields = legacy_fields | {"identity_ignore_keys"}
        current_fields = compatibility_fields | {"catalog_identity"}
        if not isinstance(state, dict) or frozenset(state) not in {
            frozenset(legacy_fields),
            frozenset(compatibility_fields),
            frozenset(current_fields),
            frozenset(current_fields | {"snapshot"}),
        }:
            raise TypeError("Invalid SegmentDataset pickle state.")
        resources = state["resources"]
        closed = state["closed"]
        follow = state["follow"]
        if not isinstance(resources, ResourceStack):
            raise TypeError("SegmentDataset pickle resources must be a ResourceStack.")
        if type(closed) is not bool:
            raise TypeError("SegmentDataset pickle closed state must be a boolean.")
        if type(follow) is not bool:
            raise TypeError("SegmentDataset pickle follow state must be a boolean.")
        self._root = state["root"]
        self._dataset_id = state["dataset_id"]
        self._split = state["split"]
        self._provenance = state["provenance"]
        self._views = state["views"]
        self._timeout = state["timeout"]
        self._poll_interval = state["poll_interval"]
        self._cache_permissions = state["cache_permissions"]
        self._follow = follow
        self._identity_ignore_keys = normalize_identity_ignore_keys(
            state.get("identity_ignore_keys", ())
        )
        if "catalog_identity" not in state and self._identity_ignore_keys:
            raise ValueError(
                "SegmentDataset compatibility pickle is missing its observed "
                "catalog identity; reopen the reader."
            )
        catalog_identity = state.get("catalog_identity")
        if catalog_identity is not None and not isinstance(
            catalog_identity,
            SegmentCatalog,
        ):
            raise TypeError(
                "SegmentDataset pickle catalog_identity must be SegmentCatalog or None."
            )
        if catalog_identity is not None:
            mismatches = materialized_identity_mismatches(
                expected_dataset_id=self._dataset_id,
                observed_dataset_id=catalog_identity.dataset_id,
                expected_split=self._split,
                observed_split=catalog_identity.split,
                expected_provenance=self._provenance,
                observed_provenance=catalog_identity.provenance,
                ignore_keys=self._identity_ignore_keys,
            )
            if mismatches:
                raise ValueError(
                    materialized_identity_error(
                        "SegmentDataset pickle catalog",
                        mismatches,
                    )
                )
            catalog_identity = _identity_only_catalog(catalog_identity)
        self._catalog_identity = catalog_identity
        self._snapshot = state.get("snapshot")
        self._metadata_reader = None
        self._metadata_readers = WeakSet()
        self._catalog_entries = ()
        self._segments = []
        self._stops = []
        self._sample_count = 0
        self._sealed = False
        self._catalog_sealed = False
        self._segment_count_warned = False
        self._closed = closed
        self._resources = resources
        self._pid = os.getpid()
        self._lock = Lock()
        pool_identity = self._catalog_identity
        self._pool = _SegmentStorePool(
            dataset_id=(
                self._dataset_id if pool_identity is None else pool_identity.dataset_id
            ),
            split=self._split if pool_identity is None else pool_identity.split,
            provenance=(
                self._provenance if pool_identity is None else pool_identity.provenance
            ),
            views=self._views,
            cache_permissions=self._cache_permissions,
        )
        if not self._closed:
            pinned_follow = self._follow
            if self._snapshot is not None:
                self._follow = False
            try:
                if self._snapshot is not None or "snapshot" not in state:
                    self._refresh()
            finally:
                self._follow = pinned_follow
                self._sealed = self._catalog_sealed or not pinned_follow
        else:
            self._pool.close()

    @property
    def metadata(self) -> Metadata:
        self._ensure_open()
        with self._lock:
            snapshot = self._snapshot
            if snapshot is None or snapshot.metadata_path is None:
                raise NotImplementedError(
                    "This materialization has no captured metadata; configure metadata_fields and metadata_fn."
                )
            path = self._root / snapshot.metadata_path
            reader = self._metadata_reader
            if (
                reader is None
                or reader.root != path.parent.resolve()
                or reader._snapshot != path.name
            ):
                candidate = MetadataCatalog(path.parent, snapshot=path.name)
                if (
                    len(candidate) != snapshot.sample_count
                    or candidate.sealed != snapshot.sealed
                ):
                    candidate.close()
                    raise ValueError(
                        "Published metadata and sample watermarks do not match."
                    )
                if reader is not None and candidate.fields != reader.fields:
                    candidate.close()
                    raise ValueError("Published metadata schema changed.")
                self._metadata_reader = candidate
                self._metadata_readers.add(candidate)
                reader = candidate
            return reader

    @property
    def follows_segment_growth(self) -> bool:
        return self._follow

    @property
    def segments(self) -> tuple[DatasetSegment, ...]:
        self._ensure_open()
        return tuple(self._segments)

    def _refresh(self) -> None:
        self._reset_after_fork()
        if self._sealed or self._closed:
            return
        with self._lock:
            if self._sealed or self._closed:
                return
            catalog = load_catalog(
                self._root,
                dataset_id=self._dataset_id,
                split=self._split,
                provenance=self._provenance,
                missing_ok=True,
                identity_ignore_keys=self._identity_ignore_keys,
            )
            if catalog is None:
                if self._catalog_identity is not None:
                    raise ValueError(
                        "Materialization catalog prefix changed between live reads."
                    )
                if not self._follow:
                    self._sealed = True
                return
            if self._catalog_identity is not None:
                mismatches = materialized_identity_mismatches(
                    expected_dataset_id=self._catalog_identity.dataset_id,
                    observed_dataset_id=catalog.dataset_id,
                    expected_split=self._catalog_identity.split,
                    observed_split=catalog.split,
                    expected_provenance=self._catalog_identity.provenance,
                    observed_provenance=catalog.provenance,
                )
                if mismatches:
                    raise ValueError(
                        materialized_identity_error(
                            "Materialization catalog",
                            mismatches,
                        )
                    )
            if not self._follow and self._snapshot is not None:
                pinned = self._snapshot
                if catalog.entries[: len(pinned.entries)] != pinned.entries:
                    raise ValueError("Pinned materialization catalog prefix changed.")
                catalog = pinned
            entries = catalog.entries
            loaded_entries = self._catalog_entries
            if entries is not loaded_entries and (
                len(entries) < len(loaded_entries)
                or entries[: len(loaded_entries)] != loaded_entries
            ):
                raise ValueError(
                    "Materialization catalog prefix changed between live reads."
                )
            if (
                self._snapshot is not None
                and self._snapshot.metadata_path is not None
                and catalog.metadata_path is None
            ):
                raise ValueError(
                    "Materialization metadata disappeared from its published catalog."
                )
            self._snapshot = catalog
            self._catalog_identity = _identity_only_catalog(catalog)
            self._pool.bind_catalog(catalog)
            loaded = len(self._segments)
            for entry in entries[loaded:]:
                if entry.start != self._sample_count:
                    raise ValueError(
                        "Materialization catalog prefix changed between live reads."
                    )
                self._segments.append(_dataset_segment(self._root, entry, self._pool))
                self._stops.append(entry.stop)
                self._sample_count = entry.stop
            self._catalog_entries = entries
            if (
                not self._segment_count_warned
                and len(catalog.entries) > _SEGMENT_COUNT_WARNING_THRESHOLD
            ):
                warnings.warn(
                    "Materialization catalog contains "
                    f"{len(catalog.entries)} segments; random access may incur "
                    "segment-store churn. Pack the catalog while its producer "
                    "lock is free with scripts/pack_materialization.py.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                self._segment_count_warned = True
            self._catalog_sealed = catalog.sealed
            self._sealed = catalog.sealed or not self._follow

    def _wait_for(self, target: int) -> None:
        if target <= self._sample_count:
            return
        if not self._follow:
            return
        warnings.warn(
            "Live segment position is not committed yet; waiting for the "
            f"producer to reach sample {target}.",
            RuntimeWarning,
            stacklevel=3,
        )
        deadline = None if self._timeout is None else time.monotonic() + self._timeout
        while True:
            time.sleep(self._poll_interval)
            self._refresh()
            if self._sample_count >= target:
                return
            if self._sealed:
                return
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Live segment did not commit sample {target} within timeout."
                )

    def wait_until(
        self,
        count: int,
        *,
        timeout: float | None = None,
    ) -> None:
        """Wait until at least ``count`` samples are committed."""

        self._ensure_open()
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            self._refresh()
            if self._sample_count >= count:
                return
            if self._sealed:
                raise IndexError(
                    f"Live segment is sealed at {self._sample_count}; cannot reach "
                    f"{count} committed samples."
                )
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Live segment did not commit {count} samples within timeout."
                )
            time.sleep(self._poll_interval)

    def refresh(self) -> DatasetGrowth | None:
        """Install the latest committed prefix without waiting for future rows."""
        self._ensure_open()
        previous = self._sample_count
        self._refresh()
        current = self._sample_count
        return DatasetGrowth(previous, current) if current > previous else None

    def __len__(self) -> int:
        self._ensure_open()
        return self._sample_count

    def _planning_length(self) -> int:
        length = len(self)
        return broadcast_rank_length(length) if self._follow else length

    def __getitem__(self, index: int) -> Sample:
        self._ensure_open()
        position = self._normalize_position(index, self._sample_count)
        segment, local_index = self._locate_position(position)
        return segment.dataset[local_index]

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        self._ensure_open()
        positions = tuple(
            self._normalize_position(index, self._sample_count) for index in indexes
        )
        return _batch_segment_read(self._segments, self._stops, positions)

    def sample_id(self, index: int) -> str:
        return self.sample_ids((index,))[0]

    def sample_ids(self, indexes: Sequence[int]) -> tuple[str, ...]:
        self._ensure_open()
        positions = tuple(
            self._normalize_position(index, self._sample_count) for index in indexes
        )
        return tuple(_batch_segment_sample_ids(self._segments, self._stops, positions))

    def global_index(self, index: int) -> int:
        self._ensure_open()
        return self._normalize_position(index, self._sample_count)

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        if self._follow:
            active_prefix = active_shuffle_prefix()
            planned_count = (
                self._planning_length() if active_prefix is None else active_prefix
            )
        else:
            planned_count = None
        if planned_count is not None and planned_count > len(self):
            self._wait_for(planned_count)
        yield from shuffle_segment_groups(
            self.segments,
            sample_count=planned_count,
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            num_replicas=num_replicas,
            rank=rank,
        )

    def universe_id(self) -> str | None:
        self._ensure_open()
        identity = self._catalog_identity
        if identity is None and self._identity_ignore_keys:
            return None
        return materialized_universe_id(
            self._dataset_id if identity is None else identity.dataset_id,
            self._split if identity is None else identity.split,
            self._provenance if identity is None else identity.provenance,
            self._sample_count,
            self._views,
        )

    def segment_catalog_id(self) -> str | None:
        self._ensure_open()
        identity = self._catalog_identity
        if identity is None and self._identity_ignore_keys:
            return None
        return materialized_catalog_id(
            self._dataset_id if identity is None else identity.dataset_id,
            self._split if identity is None else identity.split,
            self._provenance if identity is None else identity.provenance,
            self._views,
        )

    @property
    def sealed(self) -> bool:
        self._ensure_open()
        return self._sealed

    @property
    def catalog_sealed(self) -> bool:
        self._ensure_open()
        return self._catalog_sealed

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for reader in self._metadata_readers:
            reader.close()
        self._metadata_reader = None
        error: BaseException | None = None
        try:
            self._pool.close()
        except BaseException as exc:
            error = exc
        try:
            self._resources.close()
        except BaseException as exc:
            if error is None:
                error = exc
        if error is not None:
            raise error

    def __enter__(self) -> SegmentDataset:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _normalize_position(self, index: int, length: int) -> int:
        position = operator.index(index)
        if position < 0:
            position += length
        if position < 0 or position >= length:
            raise IndexError(
                "live segment index outside the current snapshot; call refresh() for published growth"
            )
        return position

    def _locate_position(self, position: int) -> tuple[DatasetSegment, int]:
        self._ensure_open()
        segment_index = bisect_right(self._stops, position)
        segment = self._segments[segment_index]
        return segment, position - segment.start

    def _ensure_open(self) -> None:
        self._reset_after_fork()
        if self._closed:
            raise RuntimeError("SegmentDataset is closed.")
        self._resources.ensure_active()

    def _reset_after_fork(self) -> None:
        pid = os.getpid()
        if pid == self._pid:
            return
        self._pid = pid
        self._lock = Lock()


FixedSegmentDataset = SegmentDataset
LiveSegmentDataset = SegmentDataset


class SegmentPublisher:
    """Commit durable dense fragment prefixes while a producer lease is held."""

    def __init__(
        self,
        root: str | Path,
        fragments_dir: str | Path,
        *,
        dataset_id: str,
        split: str | None,
        provenance: Mapping[str, str],
        schema: Schema,
        max_shard_samples: int | None,
        max_shard_bytes: int | None,
        completed: Collection[int],
        metadata_fields: tuple[Field, ...] | None = None,
        metadata_block_samples: int = 8192,
        payload_integrity_level: IntegrityLevel = "full",
        cache_permissions: WritePermissions | None = None,
        permissions: WritePermissions | None = None,
    ) -> None:
        self._metadata_fields = metadata_fields
        self._metadata_capacity = metadata_block_samples
        self._metadata_writer: MetadataCatalogWriter | None = None
        self.root: Path = Path(root).expanduser()
        self.fragments_dir: Path = Path(fragments_dir).expanduser()
        self.dataset_id = dataset_id
        self.split = split
        self.provenance: dict[str, str] = normalize_provenance(provenance)
        self.views: tuple[tuple[Role, Modality, View], ...] = _schema_views(schema)
        self.max_shard_samples = max_shard_samples
        self.max_shard_bytes = max_shard_bytes
        self.payload_integrity_level: IntegrityLevel = payload_integrity_level
        self.cache_permissions: WritePermissions | None = validate_permissions(
            cache_permissions
        )
        self.permissions: WritePermissions | None = validate_permissions(permissions)
        # Context variables do not cross thread boundaries.  Keep the
        # effective policy captured at construction so a lazy publisher
        # observes the same inherited/explicit permissions as the caller.
        self._background_permissions = (
            self.permissions if self.permissions is not None else active_permissions()
        )
        catalog = load_catalog(
            self.root,
            dataset_id=dataset_id,
            split=split,
            provenance=self.provenance,
            missing_ok=True,
        )
        if catalog is None:
            catalog = SegmentCatalog(
                dataset_id=dataset_id,
                split=split,
                provenance=self.provenance,
            )
            with _use_catalog_permissions(self.permissions):
                _initialize_catalog_root(
                    self.root, metadata=metadata_fields is not None
                )
                if metadata_fields is not None:
                    writer = self._open_metadata_writer(catalog)
                    catalog = SegmentCatalog(
                        dataset_id,
                        split,
                        self.provenance,
                        metadata_path=str(writer.snapshot().relative_to(self.root)),
                    )
                write_catalog(self.root, catalog, permissions=self.permissions)
        else:
            _validate_packed_catalog_prefix(self.root, catalog)
        if (catalog.metadata_path is None) != (metadata_fields is None):
            raise ValueError(
                "Materialization metadata capture configuration changed; rebuild explicitly."
            )
        if catalog.metadata_path is not None:
            path = self.root / catalog.metadata_path
            reader = MetadataCatalog(path.parent, snapshot=path.name)
            try:
                if (
                    reader.fields != metadata_fields
                    or reader.capacity != metadata_block_samples
                    or len(reader) != catalog.sample_count
                    or reader.sealed != catalog.sealed
                ):
                    raise ValueError(
                        "Materialization metadata configuration or watermark changed."
                    )
            finally:
                reader.close()
        self.catalog: SegmentCatalog = catalog
        self.commit_seconds: float = 0.0
        # ``compact_completed_fragment_indexes`` returns a packed sequence for
        # large materializations. Keep it packed and put only newly reported
        # batches in a Python set; expanding millions of completed indexes here
        # needlessly duplicates the resume state.
        if isinstance(completed, CompactIndexes):
            self._completed_compact: list[CompactIndexes] = [completed]
            self._completed_new: set[int] = set()
            self._dense_stop = _compact_dense_prefix(completed)
        else:
            self._completed_compact = []
            self._completed_new = set(completed)
            self._dense_stop = 0
        self._advance_dense_stop()
        # The catalog is the authoritative durable prefix. Variable staging
        # fragments may have been garbage-collected by a previous publisher
        # (or may be missing after a crash between catalog publication and GC),
        # so a resumed publisher must not require those old fragments to exist.
        # Fixed-layout prefix fragments are deliberately retained and are
        # validated at the explicit resume/commit boundary before they can
        # contribute new coverage.
        self._dense_stop = max(self._dense_stop, self.catalog.sample_count)
        self._advance_dense_stop()
        # Fragment directories are immutable once published.  Keep their
        # compact indexes in memory so each online segment commit can pass a
        # selected path set instead of rediscovering and validating every
        # sibling under ``fragments``.  The initial metadata-only reconcile is
        # also what makes a resumed publisher aware of fragments written by a
        # previous process.
        # Store only a compact range summary.  The commit helper reads the
        # exact index list from each selected fragment and performs the final
        # overlap filter; retaining every sample index here would duplicate
        # millions of Python integers for large materializations.
        self._fragment_ranges: dict[Path, tuple[int, int, int]] = {}
        self._fragment_inventory_stale = False
        self._condition = Condition(RLock())
        self._thread: Thread | None = None
        self._stop_requested = False
        self._seal_requested = False
        self._sealing = False
        self._closing = False
        self._closed = False
        self._error: BaseException | None = None
        self._refresh_fragment_inventory()
        # Reconcile leftovers from an interrupted prior GC before accepting
        # new producer work.  This is idempotent and only removes fragments
        # wholly below the catalog watermark.
        self._gc_committed_fragments(self.catalog.sample_count)

    def _open_metadata_writer(self, catalog: SegmentCatalog) -> MetadataCatalogWriter:
        if self._metadata_writer is not None:
            return self._metadata_writer
        fields = self._metadata_fields
        if fields is None:
            raise RuntimeError("Metadata capture is not configured.")
        root = self.root / "metadata" / uuid4().hex
        if catalog.metadata_path is None:
            writer = MetadataCatalogWriter(
                root, fields, capacity=self._metadata_capacity
            )
        else:
            path = self.root / catalog.metadata_path
            source = MetadataCatalog(path.parent, snapshot=path.name)
            try:
                writer = MetadataCatalogWriter.fork(root, source)
            finally:
                source.close()
        self._metadata_writer = writer
        return writer

    def _metadata_snapshot(
        self, catalog: SegmentCatalog, target: Path | None = None
    ) -> str | None:
        if self._metadata_fields is None:
            if target is not None and (target / "metadata").exists():
                raise ValueError(
                    "Fragments contain metadata but publisher has no schema."
                )
            return None
        writer = self._open_metadata_writer(catalog)
        if target is not None:
            manifest = read_store_manifest(target)
            reader = open_store(target, manifest.dataset_id, manifest.sample_count)
            try:
                if reader.fields != writer.fields:
                    raise ValueError("Fragment metadata schema changed.")
                for start in range(0, len(reader), 512):
                    writer.write(
                        reader.read_many(range(start, min(start + 512, len(reader))))
                    )
                count = writer.commit()
                if count != catalog.sample_count + len(reader):
                    raise ValueError("Metadata append does not match sample commit.")
            finally:
                reader.close()
        else:
            if writer.seal() != catalog.sample_count:
                raise ValueError("Metadata seal does not match sample watermark.")
        return str(writer.snapshot().relative_to(self.root))

    @property
    def sample_count(self) -> int:
        with self._condition:
            return self.catalog.sample_count

    def record(self, indexes: Sequence[int]) -> None:
        """Register durable completion and wake the lazy publisher thread."""

        with self._condition:
            self._raise_if_failed_locked()
            self._ensure_open_locked()
            if self._sealing:
                raise RuntimeError("Cannot record completion while sealing.")
            if self.catalog.sealed and indexes:
                extends_catalog = (
                    indexes[-1] >= self.catalog.sample_count
                    if isinstance(indexes, CompactIndexes)
                    else any(index >= self.catalog.sample_count for index in indexes)
                )
                if extends_catalog:
                    raise ValueError(
                        "Cannot append to a sealed materialization catalog."
                    )
            if isinstance(indexes, CompactIndexes):
                # A packed value comes from a fresh full fragment scan and is
                # the authoritative completion snapshot. Replace the older
                # snapshot and transient callback set instead of retaining
                # duplicate O(N) state for the rest of the run.
                dense_stop = max(
                    _compact_dense_prefix(indexes),
                    self.catalog.sample_count,
                )
                self._completed_compact = [indexes]
                self._completed_new.clear()
                self._dense_stop = dense_stop
            else:
                self._completed_new.update(
                    index for index in indexes if index >= self._dense_stop
                )
            self._register_fragment(indexes)
            self._advance_dense_stop()
            if self._dense_stop > self.catalog.sample_count:
                self._ensure_thread_locked()
                self._condition.notify_all()

    def _advance_dense_stop(self) -> None:
        while self._contains_completed(self._dense_stop):
            self._completed_new.discard(self._dense_stop)
            self._dense_stop += 1

    def _contains_completed(self, index: int) -> bool:
        return index in self._completed_new or any(
            index in compact for compact in self._completed_compact
        )

    def publish(self) -> None:
        """Wait until the dense watermark observed at entry is committed."""

        with self._condition:
            self._raise_if_failed_locked()
            self._ensure_open_locked()
            target = self._dense_stop
            if target <= self.catalog.sample_count:
                return
            if self.catalog.sealed:
                raise ValueError("Cannot append to a sealed materialization catalog.")
            if self._thread is None:
                # Constructor-provided completion belongs to resume setup. Commit it
                # inline so a later fork never inherits an idle publisher thread.
                try:
                    catalog = self.catalog
                    start = catalog.sample_count
                    fragment_paths = self._fragment_paths_for_range(start, target)
                    self.catalog = self._commit_segment(
                        catalog,
                        start,
                        target,
                        fragment_paths=fragment_paths,
                    )
                except BaseException as error:
                    self._remember_error_locked(error)
                    raise
                self._condition.notify_all()
                return
            self._ensure_thread_locked()
            self._condition.notify_all()
            while self.catalog.sample_count < target:
                self._condition.wait()
                self._raise_if_failed_locked()
                if (
                    self.catalog.sample_count < target
                    and self._thread is not None
                    and not self._thread.is_alive()
                ):
                    raise RuntimeError("Segment publisher stopped before publishing.")

    def close(self) -> None:
        """Drain pending commits, stop the publisher thread, and close it."""

        with self._condition:
            if self._closed:
                self._raise_if_failed_locked()
                return
            if not self._closing:
                if (
                    self._error is None
                    and self._dense_stop > self.catalog.sample_count
                    and not self.catalog.sealed
                ):
                    self._ensure_thread_locked()
                self._closing = True
                self._stop_requested = True
                self._condition.notify_all()
            thread = self._thread
        if thread is not None and thread is not current_thread():
            thread.join()
        with self._condition:
            if self._metadata_writer is not None:
                self._metadata_writer.close()
            self._closed = True
            self._closing = False
            self._condition.notify_all()
            self._raise_if_failed_locked()

    @contextmanager
    def _use_background_permissions(self) -> Iterator[None]:
        selected = self._background_permissions
        if selected is None:
            yield
            return
        with use_permissions(selected):
            yield

    def _ensure_thread_locked(self) -> None:
        if self._thread is not None:
            if self._thread.is_alive():
                return
            self._raise_if_failed_locked()
            raise RuntimeError("Segment publisher stopped unexpectedly.")
        if self._closed:
            raise RuntimeError("Segment publisher is closed.")
        thread = Thread(
            target=self._run,
            name=f"anydataset-segment-publisher-{self.dataset_id}",
            daemon=True,
        )
        thread.start()
        self._thread = thread

    def _run(self) -> None:
        try:
            while True:
                with self._condition:
                    while True:
                        catalog = self.catalog
                        start = catalog.sample_count
                        stop = self._dense_stop
                        if stop > start:
                            break
                        if self._seal_requested:
                            if stop != start:
                                raise ValueError(
                                    "Cannot seal an incomplete materialization catalog."
                                )
                            break
                        if self._stop_requested:
                            return
                        self._condition.wait()
                    sealing = self._seal_requested and stop == start
                    if sealing:
                        # Keep the request, catalog snapshot, and durable write
                        # under one lock.  If a caller is interrupted while
                        # waiting in ``seal()``, its cancellation cannot race a
                        # stale snapshot past a subsequent ``record()``.
                        sealed_catalog = SegmentCatalog(
                            dataset_id=catalog.dataset_id,
                            split=catalog.split,
                            provenance=catalog.provenance,
                            entries=catalog.entries,
                            sealed=True,
                            metadata_path=self._metadata_snapshot(catalog),
                        )
                        with self._use_background_permissions():
                            write_catalog(
                                self.root,
                                sealed_catalog,
                                permissions=self.permissions,
                            )
                        self.catalog = sealed_catalog
                        self._stop_requested = True
                        self._condition.notify_all()
                        return

                fragment_paths = self._fragment_paths_for_range(start, stop)
                committed = self._commit_segment(
                    catalog,
                    start,
                    stop,
                    fragment_paths=fragment_paths,
                )
                with self._condition:
                    if self.catalog.sample_count != start:
                        raise RuntimeError(
                            "Segment publisher catalog changed during commit."
                        )
                    self.catalog = committed
                    self._condition.notify_all()
        except BaseException as error:
            with self._condition:
                self._remember_error_locked(error)
                self._stop_requested = True
                self._condition.notify_all()

    def _commit_segment(
        self,
        catalog: SegmentCatalog,
        start: int,
        stop: int,
        *,
        fragment_paths: Sequence[Path],
    ) -> SegmentCatalog:
        started = time.perf_counter()
        try:
            with self._use_background_permissions():
                revision = len(catalog.entries)
                relative = f"{SEGMENTS_DIRNAME}/{revision:08d}-{start:012d}-{stop:012d}"
                target = self.root / relative
                count = stop - start
                if target.exists():
                    _validate_segment_store(
                        target,
                        dataset_id=self.dataset_id,
                        split=self.split,
                        provenance=self.provenance,
                        sample_count=count,
                        views=self.views,
                        cache_permissions=self.cache_permissions,
                    ).close()
                else:
                    commit_store_fragments(
                        target,
                        self.fragments_dir,
                        dataset_id=self.dataset_id,
                        split=self.split,
                        expected_sample_count=count,
                        sample_start=start,
                        max_shard_samples=self.max_shard_samples,
                        max_shard_bytes=self.max_shard_bytes,
                        provenance=self.provenance,
                        payload_integrity_level=self.payload_integrity_level,
                        fragment_paths=fragment_paths,
                        # Fragment stores are immutable once their writer has
                        # reported completion.  Reuse their payload shards by
                        # hardlink when the roots share a filesystem; the
                        # commit helper falls back to a copy for cross-device
                        # staging or explicit permission policies.  Manifests
                        # are still rewritten so the segment keeps dense local
                        # indexes and remains independently readable.
                        copy_payloads=False,
                        repack_payloads=False,
                    )
                metadata_path = self._metadata_snapshot(catalog, target)
                if metadata_path is not None:
                    sync_tree(target)
                entry = SegmentEntry(revision, start, count, relative)
                committed = SegmentCatalog(
                    dataset_id=catalog.dataset_id,
                    split=catalog.split,
                    provenance=catalog.provenance,
                    entries=catalog.entries + (entry,),
                    sealed=False,
                    metadata_path=metadata_path,
                )
                write_catalog(
                    self.root,
                    committed,
                    permissions=self.permissions,
                )
                # Publish the catalog first.  If the process dies during GC,
                # the next publisher construction retries against the durable
                # watermark and readers never depend on staging fragments.
                self._gc_committed_fragments(committed.sample_count)
                return committed
        finally:
            with self._condition:
                self.commit_seconds += time.perf_counter() - started

    def _raise_if_failed_locked(self) -> None:
        if self._error is not None:
            raise self._error

    def _remember_error_locked(self, error: BaseException) -> None:
        if self._error is None:
            self._error = error

    def _ensure_open_locked(self) -> None:
        if self._closing or self._closed:
            raise RuntimeError("Segment publisher is closed.")

    def _gc_committed_fragments(self, committed_stop: int) -> None:
        """Remove staging fragments fully covered by the catalog prefix."""

        if committed_stop <= 0:
            return
        with self._condition:
            candidates = tuple(
                (path, maximum)
                for path, (_minimum, maximum, _count) in self._fragment_ranges.items()
                # A fixed layout is deliberately retained as the reusable
                # physical prefix for a later same-K pack.  Only variable
                # delta fragments are eligible for staging GC.
                if _count != _FIXED_FRAGMENT_COUNT_MARKER
                if maximum < committed_stop
            )
        for path, _maximum in candidates:
            try:
                # The deterministic directory bound is only a fast candidate
                # filter.  Validate the authoritative metadata before deleting
                # so a fragment crossing the segment boundary is retained.
                indexes = read_fragment_indexes(
                    path,
                    dataset_id=self.dataset_id,
                    split=self.split,
                )
                if max(indexes) >= committed_stop:
                    continue
                shutil.rmtree(path)
            except FileNotFoundError:
                pass
            except (OSError, ValueError) as error:
                # Catalog publication already succeeded.  Leaving a fragment
                # behind is safe; a later producer will retry this idempotent
                # cleanup rather than turning a durable commit into a failed
                # materialization.
                write_warning(
                    "materializer",
                    f"could not GC committed staging fragment {path}: {error!r}",
                    event="materializer_fragment_gc_failed",
                    fields={"fragment": path, "catalog_stop": committed_stop},
                )
                continue
            with self._condition:
                self._fragment_ranges.pop(path, None)

    def _refresh_fragment_inventory(self) -> None:
        """Reconcile compact fragment metadata once (or after a miss)."""

        with self._condition:
            self._fragment_inventory_stale = False
        try:
            inventory = self._scan_fragment_inventory()
        except BaseException:
            with self._condition:
                self._fragment_inventory_stale = True
            raise
        with self._condition:
            # A deterministic fragment may have been registered while the
            # directory scan was in progress. Fragment directories are
            # immutable, so merging preserves both observations.
            inventory.update(self._fragment_ranges)
            self._fragment_ranges = inventory

    def _scan_fragment_inventory(self) -> dict[Path, tuple[int, int, int]]:
        if not self.fragments_dir.is_dir():
            return {}
        inventory: dict[Path, tuple[int, int, int]] = {}
        fixed_ranges = _fixed_fragment_ranges(self.fragments_dir)
        for path in fragment_paths(self.fragments_dir):
            fixed_range = fixed_ranges.get(path.name)
            if fixed_range is not None:
                inventory[path] = (
                    fixed_range[0],
                    fixed_range[1],
                    _FIXED_FRAGMENT_COUNT_MARKER,
                )
                continue
            # Materializer fragments use a deterministic id whose first two
            # fields are the exact batch bounds.  Avoid parsing a potentially
            # 10k-entry sample_indexes list just to build the overlap catalog.
            bounds = _materializer_fragment_bounds(path)
            if bounds is not None:
                minimum, maximum = bounds
                inventory[path] = (minimum, maximum, -1)
                continue
            indexes = read_fragment_indexes(
                path,
                dataset_id=self.dataset_id,
                split=self.split,
            )
            inventory[path] = (min(indexes), max(indexes), len(indexes))
        return inventory

    def _register_fragment(self, indexes: Sequence[int]) -> None:
        """Register a newly durable materializer fragment without a scan."""

        if not indexes:
            return
        # The built-in fragment writer derives this stable name from the exact
        # sorted index tuple. ``record(completed)`` at the end of a run passes
        # a packed aggregate rather than one fragment; avoid constructing a
        # candidate for that notification. Large ordinary tuples are still
        # valid fragment completions and must be registered.
        if isinstance(indexes, CompactIndexes):
            self._fragment_inventory_stale = True
            return
        normalized = tuple(indexes)
        candidate = self.fragments_dir / index_batch_id(normalized)
        if not candidate.is_dir() or not (candidate / "fragment.json").is_file():
            # Direct users may choose arbitrary fragment ids. Let the
            # publisher thread reconcile them so this callback remains cheap.
            self._fragment_inventory_stale = True
            return
        self._fragment_ranges[candidate] = (
            min(normalized),
            max(normalized),
            len(normalized),
        )

    def _fragment_paths_for_range(self, start: int, stop: int) -> tuple[Path, ...]:
        with self._condition:
            stale = self._fragment_inventory_stale
        if stale:
            self._refresh_fragment_inventory()
        selected = self._select_fragment_paths(start, stop)
        if not selected:
            # A fragment may have been created by an external writer between
            # callbacks.  Reconcile only on this exceptional miss, then keep
            # using the in-memory inventory for subsequent publishes.
            self._refresh_fragment_inventory()
            selected = self._select_fragment_paths(start, stop)
        return tuple(sorted(selected, key=lambda path: path.name))

    def _select_fragment_paths(self, start: int, stop: int) -> tuple[Path, ...]:
        with self._condition:
            inventory = tuple(self._fragment_ranges.items())
        return tuple(
            path
            for path, (minimum, maximum, _count) in inventory
            if minimum < stop and maximum >= start
        )

    def seal(self) -> None:
        """Drain the current dense prefix and seal it in the publisher thread."""

        with self._condition:
            self._raise_if_failed_locked()
            self._ensure_open_locked()
            if self._sealing:
                raise RuntimeError("Segment publisher seal is already in progress.")
            if not self.catalog.sealed:
                self._sealing = True
                self._seal_requested = True
                try:
                    self._ensure_thread_locked()
                    self._condition.notify_all()
                    while not self.catalog.sealed:
                        self._condition.wait()
                        self._raise_if_failed_locked()
                        if (
                            not self.catalog.sealed
                            and self._thread is not None
                            and not self._thread.is_alive()
                        ):
                            raise RuntimeError(
                                "Segment publisher stopped before sealing."
                            )
                finally:
                    if not self.catalog.sealed:
                        # An interrupted seal must not leave a request behind
                        # for a later publisher iteration.  The worker's
                        # sealing write is lock-protected above, so clearing
                        # this flag here is enough to make cancellation
                        # deterministic.
                        self._seal_requested = False
                        self._condition.notify_all()
                    self._sealing = False
            thread = self._thread
        if thread is not None and thread is not current_thread():
            thread.join()
        with self._condition:
            self._raise_if_failed_locked()


def _compact_dense_prefix(indexes: CompactIndexes) -> int:
    """Return the dense ``[0, stop)`` prefix without scanning all indexes."""

    low = 0
    high = len(indexes)
    while low < high:
        middle = (low + high) // 2
        if indexes[middle] == middle:
            low = middle + 1
        else:
            high = middle
    return low


def _materializer_fragment_bounds(path: Path) -> tuple[int, int] | None:
    """Read deterministic fragment bounds without opening fragment metadata."""

    parts = path.name.split("-", 3)
    if (
        len(parts) != 4
        or parts[0] != "batch"
        or len(parts[1]) != 12
        or len(parts[2]) != 12
        or not parts[1].isdigit()
        or not parts[2].isdigit()
        or len(parts[3]) != 16
        or any(character not in "0123456789abcdef" for character in parts[3])
    ):
        return None
    minimum = int(parts[1])
    maximum = int(parts[2])
    if minimum > maximum:
        return None
    return minimum, maximum


def _fixed_fragment_ranges(root: Path) -> dict[str, tuple[int, int, int]]:
    """Return fixed fragment ranges from layout metadata without expansion.

    ``fragment.json`` for a fixed fragment intentionally omits its full index
    list.  The layout already describes each contiguous range, so inventory
    and GC can derive ``[start, stop)`` directly and retain only O(fragment)
    metadata.
    """

    layout = read_fragment_layout(root)
    if layout is None:
        return {}
    raw_size = layout.get("fragment_samples")
    raw_total = layout.get("sample_count")
    raw_names = layout.get("fixed_fragments")
    if (
        type(raw_size) is not int
        or raw_size <= 0
        or type(raw_total) is not int
        or raw_total < 0
        or not isinstance(raw_names, list)
    ):
        # ``read_fragment_layout`` performs this validation.  Keep an explicit
        # guard here so this helper remains robust if its caller is changed to
        # pass a pre-parsed mapping in the future.
        raise ValueError("Invalid fixed fragment layout metadata.")
    ranges: dict[str, tuple[int, int, int]] = {}
    for ordinal, name in enumerate(raw_names):
        if not isinstance(name, str):
            raise ValueError("Fixed fragment layout names must be strings.")
        start = ordinal * raw_size
        stop = min(raw_total, start + raw_size)
        if stop <= start:
            raise ValueError("Fixed fragment layout contains an empty range.")
        ranges[name] = (start, stop - 1, stop - start)
    return ranges


def producer_lock_path(root: str | Path) -> Path:
    return Path(root).expanduser() / PRODUCER_LOCK_FILENAME


def open_live_segmented_dataset(
    root: str | Path,
    *,
    dataset_id: str,
    split: str | None,
    provenance: Mapping[str, str],
    schema: Schema,
    timeout: float | None = None,
    poll_interval: float = 0.1,
    cache_permissions: WritePermissions | None = None,
    identity_ignore_keys: Collection[str] = (),
) -> LiveSegmentDataset:
    """Open a growing materialized prefix backed by the append-only catalog."""

    return _open_segmented_dataset(
        root=root,
        dataset_id=dataset_id,
        split=split,
        provenance=provenance,
        schema=schema,
        timeout=timeout,
        poll_interval=poll_interval,
        cache_permissions=cache_permissions,
        identity_ignore_keys=identity_ignore_keys,
        follow=True,
    )


def open_segmented_dataset(
    root: str | Path,
    *,
    dataset_id: str,
    split: str | None,
    provenance: Mapping[str, str],
    schema: Schema,
    cache_permissions: WritePermissions | None = None,
    identity_ignore_keys: Collection[str] = (),
) -> FixedSegmentDataset:
    return _open_segmented_dataset(
        root=root,
        dataset_id=dataset_id,
        split=split,
        provenance=provenance,
        schema=schema,
        cache_permissions=cache_permissions,
        identity_ignore_keys=identity_ignore_keys,
        follow=False,
    )


def _open_segmented_dataset(
    root: str | Path,
    *,
    dataset_id: str,
    split: str | None,
    provenance: Mapping[str, str],
    schema: Schema,
    cache_permissions: WritePermissions | None,
    identity_ignore_keys: Collection[str],
    follow: bool,
    timeout: float | None = None,
    poll_interval: float = 0.1,
) -> SegmentDataset:
    path = Path(root).expanduser()
    if not follow and not (path / CATALOG_FILENAME).is_file() and path.exists():
        if not path.is_dir():
            raise ValueError(f"Materialization root is not a directory: {path}")
        unexpected = {
            item.name for item in path.iterdir() if item.name != PRODUCER_LOCK_FILENAME
        }
        if unexpected:
            raise ValueError(
                f"Materialization root exists without {CATALOG_FILENAME}: {path}"
            )
    return SegmentDataset(
        root=path,
        dataset_id=dataset_id,
        split=split,
        provenance=provenance,
        schema=schema,
        timeout=timeout,
        poll_interval=poll_interval,
        cache_permissions=cache_permissions,
        identity_ignore_keys=identity_ignore_keys,
        follow=follow,
    )


@lru_cache(maxsize=_MAX_PARSED_CATALOGS)
def _parse_catalog(
    path: str,
    fingerprint: StatFingerprint,
) -> SegmentCatalog:
    """Decode one immutable catalog snapshot, keyed by its file fingerprint."""

    del fingerprint  # The key is used for invalidation; the parser needs only path.
    return _catalog_from_dict(read_json(path))


def load_catalog(
    root: str | Path,
    *,
    dataset_id: str,
    split: str | None,
    provenance: Mapping[str, str],
    missing_ok: bool = False,
    identity_ignore_keys: Collection[str] = (),
) -> SegmentCatalog | None:
    path = Path(root).expanduser() / CATALOG_FILENAME
    if not path.is_file():
        if missing_ok:
            return None
        raise FileNotFoundError(path)
    fingerprint = stat_fingerprint(path.stat())
    catalog = _parse_catalog(str(path), fingerprint)
    mismatches = materialized_identity_mismatches(
        expected_dataset_id=dataset_id,
        observed_dataset_id=catalog.dataset_id,
        expected_split=split,
        observed_split=catalog.split,
        expected_provenance=normalize_provenance(provenance),
        observed_provenance=catalog.provenance,
        ignore_keys=identity_ignore_keys,
    )
    if mismatches:
        raise ValueError(
            materialized_identity_error("Materialization catalog", mismatches)
        )
    # ``SegmentCatalog`` is frozen but its provenance mapping is intentionally
    # a regular dictionary for compatibility.  Do not expose the cached object
    # itself to callers that could mutate that mapping.
    return SegmentCatalog(
        catalog.dataset_id,
        catalog.split,
        dict(catalog.provenance),
        catalog.entries,
        catalog.sealed,
        catalog.metadata_path,
    )


def write_catalog(
    root: str | Path,
    catalog: SegmentCatalog,
    *,
    permissions: WritePermissions | None = None,
) -> Path:
    path = Path(root).expanduser()
    with _use_catalog_permissions(permissions):
        make_directory(path, parents=True, exist_ok=True)
        write_json(
            path / CATALOG_FILENAME,
            _catalog_dict(catalog),
            default_mode=0o666,
        )
    return path / CATALOG_FILENAME


def backfill_catalog_metadata(
    *,
    root: str | Path,
    dataset: Any,
    dataset_id: str,
    split: str | None,
    provenance: Mapping[str, str],
    fields: tuple[Field, ...],
    metadata_fn: Callable[[Sample], Row],
    parent: Metadata | None = None,
    replace: bool = False,
    block_samples: int = 8192,
    batch_samples: int = 512,
    read_workers: int = 8,
    publish_interval: int = 1_000_000,
    permissions: WritePermissions | None = None,
) -> int:
    """Capture catalog metadata for rows committed by a pre-metadata producer.

    Live materialization capture requires the published metadata catalog to
    cover the complete sample watermark, so a resume that declares
    ``metadata_fields`` cannot start from a catalog whose rows were committed
    without capture. This reads each committed row once through ``dataset``
    on CPU, runs ``metadata_fn``, and publishes the catalog snapshot the
    resumed publisher then extends with live capture.

    The caller must hold the producer lease, and ``dataset`` must resolve the
    same rows the catalog committed (identity is validated upstream of this
    helper). ``parent`` carries inherited source metadata; its columns are
    merged into every captured row exactly like live capture. Payload reads
    run on ``read_workers`` threads (row order preserved; capture is I/O
    bound). Partial progress is committed and published every
    ``publish_interval`` rows, so an interrupted backfill resumes from its
    last published snapshot instead of starting over — unless ``replace``
    discards the existing snapshot and recaptures from zero. Returns the
    number of rows captured this run.
    """
    path = Path(root).expanduser()
    catalog = load_catalog(
        path, dataset_id=dataset_id, split=split, provenance=provenance
    )
    if catalog is None:
        return 0
    if fields is None or metadata_fn is None:
        raise ValueError("Metadata backfill requires fields and metadata_fn.")
    existing: MetadataCatalog | None = None
    start = 0
    if catalog.metadata_path is not None:
        snapshot_path = path / catalog.metadata_path
        existing = MetadataCatalog(snapshot_path.parent, snapshot=snapshot_path.name)
        if not replace and existing.sealed:
            existing.close()
            return 0
        if not replace and len(existing) >= catalog.sample_count:
            existing.close()
            return 0
        if not replace:
            start = len(existing)
        else:
            existing.close()
            existing = None
    started = time.time()
    writer_root = path / "metadata" / uuid4().hex
    writer = (
        MetadataCatalogWriter.fork(writer_root, existing)
        if existing is not None
        else MetadataCatalogWriter(writer_root, fields, capacity=block_samples)
    )
    if existing is not None:
        existing.close()
    written = 0
    snapshot = ""
    batch: list[Row] = []
    indexes: list[int] = []
    published = start

    def publish_snapshot() -> None:
        nonlocal snapshot
        snapshot = str(writer.snapshot().relative_to(path))
        write_catalog(
            path,
            SegmentCatalog(
                catalog.dataset_id,
                catalog.split,
                dict(catalog.provenance),
                catalog.entries,
                catalog.sealed,
                snapshot,
            ),
            permissions=permissions,
        )

    def flush() -> None:
        nonlocal written
        if not batch:
            return
        rows: list[Row] = batch
        if parent is not None:
            keys = [field.key for field in parent.fields]
            read = parent.read_many(indexes, fields=keys)
            rows = [
                {
                    **{
                        key: (
                            None
                            if column.valid is not None and not column.valid[position]
                            else column.values[position]
                        )
                        for key, column in read.items()
                    },
                    **row,
                }
                for position, row in enumerate(batch)
            ]
        writer.write(columns(fields, rows))
        written += len(rows)
        batch.clear()
        indexes.clear()

    try:
        from concurrent.futures import ThreadPoolExecutor

        workers = max(1, min(read_workers, batch_samples))

        def read_batch(lo: int) -> list[Sample]:
            hi = min(lo + batch_samples, catalog.sample_count)
            return [dataset[index] for index in range(lo, hi)]

        next_lo = start
        bounds = range(start, catalog.sample_count, batch_samples)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # map preserves batch order; `workers` batches stay in flight so
            # payload decode over NFS overlaps with capture.
            for rows in pool.map(read_batch, bounds):
                for position, sample in enumerate(rows):
                    batch.append(metadata_fn(sample))
                    indexes.append(next_lo + position)
                next_lo += len(rows)
                if len(batch) >= batch_samples:
                    flush()
                    if written - published >= publish_interval:
                        publish_snapshot()
                        published = written
                        print(
                            json.dumps(
                                {
                                    "event": "metadata_backfill_progress",
                                    "captured": written,
                                    "sample_count": catalog.sample_count,
                                    "elapsed_seconds": round(time.time() - started, 1),
                                },
                                sort_keys=True,
                            ),
                            flush=True,
                        )
        flush()
        count = writer.seal() if catalog.sealed else writer.commit()
        if count != catalog.sample_count:
            raise ValueError("Metadata backfill does not match the sample watermark.")
        publish_snapshot()
        writer.close()
    except BaseException:
        writer.close()
        raise
    sync_tree(path / "metadata")
    print(
        json.dumps(
            {
                "event": "metadata_backfill_done",
                "captured": written,
                "sample_count": catalog.sample_count,
                "elapsed_seconds": round(time.time() - started, 1),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return written


def _catalog_dict(catalog: SegmentCatalog) -> dict[str, Any]:
    return {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "metadata_path": catalog.metadata_path,
        "dataset_id": catalog.dataset_id,
        "split": catalog.split,
        "provenance": dict(catalog.provenance),
        "sealed": catalog.sealed,
        "entries": [
            {
                "revision": entry.revision,
                "start": entry.start,
                "sample_count": entry.sample_count,
                "store_path": entry.store_path,
            }
            for entry in catalog.entries
        ],
    }


def _catalog_from_dict(value: object) -> SegmentCatalog:
    if not isinstance(value, Mapping):
        raise TypeError("Materialization catalog must be a mapping.")
    expected_fields = {
        "schema_version",
        "dataset_id",
        "split",
        "provenance",
        "sealed",
        "entries",
    }
    version = value.get("schema_version")
    if version == 3:
        expected_fields.add("metadata_path")
    if set(value) != expected_fields:
        raise ValueError(
            "Materialization catalog fields do not match its versioned schema."
        )
    if type(version) is not int or version not in {2, 3}:
        raise ValueError("Unsupported materialization catalog schema_version.")
    dataset_id = value["dataset_id"]
    split = value["split"]
    sealed = value["sealed"]
    raw_entries = value["entries"]
    if not isinstance(dataset_id, str) or not dataset_id:
        raise ValueError("Materialization catalog dataset_id must be non-empty.")
    if split is not None and not isinstance(split, str):
        raise TypeError("Materialization catalog split must be a string or None.")
    if type(sealed) is not bool:
        raise TypeError("Materialization catalog sealed must be a boolean.")
    if not isinstance(raw_entries, list):
        raise TypeError("Materialization catalog entries must be a list.")
    provenance = normalize_provenance(cast(Mapping[str, str], value["provenance"]))
    entries: list[SegmentEntry] = []
    start = 0
    for revision, raw in enumerate(raw_entries):
        if not isinstance(raw, Mapping) or set(raw) != {
            "revision",
            "start",
            "sample_count",
            "store_path",
        }:
            raise ValueError("Materialization catalog entry fields are invalid.")
        entry = SegmentEntry(
            revision=_integer(raw["revision"], "revision", minimum=0),
            start=_integer(raw["start"], "start", minimum=0),
            sample_count=_integer(raw["sample_count"], "sample_count", minimum=1),
            store_path=_relative_store_path(raw["store_path"]),
        )
        if entry.revision != revision or entry.start != start:
            raise ValueError(
                "Materialization catalog entries must be a dense append-only prefix."
            )
        entries.append(entry)
        start = entry.stop
    metadata_path = None
    if version == 3 and value["metadata_path"] is not None:
        metadata_path = value["metadata_path"]
        if (
            not isinstance(metadata_path, str)
            or Path(metadata_path).is_absolute()
            or len(Path(metadata_path).parts) != 3
            or Path(metadata_path).parts[0] != "metadata"
            or ".." in Path(metadata_path).parts
            or not Path(metadata_path).name.startswith("snapshot-")
        ):
            raise ValueError("Invalid materialization metadata snapshot path.")
    return SegmentCatalog(
        dataset_id, split, provenance, tuple(entries), sealed, metadata_path
    )


def _validate_segment_store(
    path: Path,
    *,
    dataset_id: str,
    split: str | None,
    provenance: Mapping[str, str],
    sample_count: int,
    views: tuple[tuple[Role, Modality, View], ...],
    cache_permissions: WritePermissions | None = None,
) -> StoreDataset:
    dataset = read_store_dataset(
        path,
        views=views,
        legacy_policy="reject",
        cache_permissions=cache_permissions,
    )
    manifest = dataset.manifest
    try:
        mismatches = materialized_identity_mismatches(
            expected_dataset_id=dataset_id,
            observed_dataset_id=manifest.dataset_id,
            expected_split=split,
            observed_split=manifest.split,
            expected_provenance=normalize_provenance(provenance),
            observed_provenance=manifest.provenance,
        )
        if mismatches:
            raise ValueError(materialized_identity_error("Segment store", mismatches))
        if len(dataset) != sample_count:
            raise ValueError("Segment store sample_count does not match its catalog.")
        return dataset
    except BaseException:
        dataset.close()
        raise


def mark_packed_prefix_for_validation(root: str | Path) -> Path:
    """Require one length validation before appending to a packed catalog."""

    return touch(Path(root).expanduser() / PACKED_PREFIX_VALIDATION_FILENAME)


def _validate_packed_catalog_prefix(
    root: Path,
    catalog: SegmentCatalog,
) -> None:
    """Validate a packed durable prefix once before a producer appends."""

    marker = root / PACKED_PREFIX_VALIDATION_FILENAME
    if not marker.exists():
        return
    if not marker.is_file():
        raise ValueError(f"Packed-prefix validation marker is not a file: {marker}")
    for entry in catalog.entries:
        path = _entry_path(root, entry)
        manifest = read_store_manifest(path, legacy_policy="reject")
        mismatches = materialized_identity_mismatches(
            expected_dataset_id=catalog.dataset_id,
            observed_dataset_id=manifest.dataset_id,
            expected_split=catalog.split,
            observed_split=manifest.split,
            expected_provenance=normalize_provenance(catalog.provenance),
            observed_provenance=manifest.provenance,
        )
        if mismatches:
            raise ValueError(materialized_identity_error("Segment store", mismatches))
        if manifest.sample_count != entry.sample_count:
            raise ValueError("Segment store sample_count does not match its catalog.")
        actual = sample_manifest_row_count(path)
        if actual != manifest.sample_count:
            raise ValueError(
                "Segment store sample manifest row count does not match "
                "dataset.json sample_count."
            )
    marker.unlink()


def _dataset_segment(
    root: Path,
    entry: SegmentEntry,
    pool: _SegmentStorePool,
) -> DatasetSegment:
    return DatasetSegment(
        segment_id=f"materialized-{entry.revision}",
        start=entry.start,
        sample_count=entry.sample_count,
        dataset=_LazySegmentStore(
            pool,
            _entry_path(root, entry),
            entry.sample_count,
        ),
    )


def _close_stores(stores: Sequence[StoreDataset]) -> None:
    error: BaseException | None = None
    for store in reversed(stores):
        try:
            store.close()
        except BaseException as exc:
            if error is None:
                error = exc
    if error is not None:
        raise error


def _close_resources(resources: Sequence[object]) -> None:
    error: BaseException | None = None
    for resource in reversed(resources):
        close = getattr(resource, "close", None)
        if not callable(close):
            continue
        try:
            close()
        except BaseException as exc:
            if error is None:
                error = exc
    if error is not None:
        raise error


def _entry_path(root: Path, entry: SegmentEntry) -> Path:
    path = (root / entry.store_path).resolve()
    segments = (root / SEGMENTS_DIRNAME).resolve()
    if path.parent != segments:
        raise ValueError("Materialization segment store_path escapes segments/.")
    return path


def _relative_store_path(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("Segment store_path must be a non-empty string.")
    path = Path(value)
    if path.is_absolute() or path.parts[:1] != (SEGMENTS_DIRNAME,):
        raise ValueError("Segment store_path must be below segments/.")
    if len(path.parts) != 2 or path.parts[1] in {"", ".", ".."}:
        raise ValueError("Segment store_path must name one segments/ child.")
    return value


def _initialize_catalog_root(root: Path, *, metadata: bool = False) -> None:
    if dataset_ready_path(root).is_file():
        raise ValueError("A sealed canonical store cannot become a live catalog.")
    make_directory(root, parents=True, exist_ok=True)
    unexpected = {
        item.name
        for item in root.iterdir()
        if item.name
        not in (
            {PRODUCER_LOCK_FILENAME, SEGMENTS_DIRNAME}
            | ({"metadata"} if metadata else set())
        )
    }
    if unexpected:
        raise ValueError(f"Materialization root is not empty: {root}")


def _schema_views(schema: Schema) -> tuple[tuple[Role, Modality, View], ...]:
    return tuple(
        sorted(
            (
                (role, modality, view)
                for (role, modality), requirement in schema.items()
                for view in requirement.views
            ),
            key=lambda item: (item[0].value, item[1].value, item[2].value),
        )
    )


def _integer(value: object, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"Segment catalog {name} must be an integer.")
    if value < minimum:
        raise ValueError(f"Segment catalog {name} must be at least {minimum}.")
    return value


__all__ = [
    "SegmentCatalog",
    "FixedSegmentDataset",
    "LiveSegmentDataset",
    "SegmentDataset",
    "SegmentEntry",
    "SegmentPublisher",
    "backfill_catalog_metadata",
    "open_segmented_dataset",
    "producer_lock_path",
]
