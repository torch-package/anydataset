"""Append-only segment catalogs for online materialization.

The catalog root is the coordination address shared by one explicit producer
and any number of read-only consumers. Every catalog entry names an immutable
canonical store containing one dense delta segment. Fixed consumers capture one
catalog prefix; live consumers re-read it and append newly committed segments.
"""

from __future__ import annotations

import os
import operator
import time
import warnings
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock, RLock
from types import TracebackType
from typing import Any, cast

from ...dataset._segment import (
    DatasetSegment,
    SegmentedDataset,
    _batch_segment_read,
)
from ..._io.permissions import make_directory
from ...dataset.abc import MapStyleABC
from ...dataset.universe import SampleIdentity
from ...permissions import WritePermissions
from ...types.item import Modality, Role, Sample, Schema, View
from .._identity import materialized_catalog_id, materialized_universe_id
from .._lifecycle import ResourceStack
from ..jsonio import read_json, write_json
from ..manifest.schema import normalize_provenance
from ..part.commit import commit_store_fragments
from ..paths import dataset_ready_path
from ..reader import StoreDataset, read_store_dataset

CATALOG_SCHEMA_VERSION = 2
CATALOG_FILENAME = "catalog.json"
SEGMENTS_DIRNAME = "segments"
PRODUCER_LOCK_FILENAME = ".producer.lock"
_MAX_OPEN_SEGMENT_STORES = 8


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

    @property
    def sample_count(self) -> int:
        return 0 if not self.entries else self.entries[-1].stop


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

    def cost_row(self, index: int) -> Any:
        with self._pool.borrow(self._path, self._sample_count) as dataset:
            return dataset.cost_row(index)

    def universe_id(self) -> str | None:
        return self._pool.universe_id(self._sample_count)

    def close(self) -> None:
        # The owning segmented dataset closes the shared pool once.
        return None


class FixedSegmentDataset(SegmentedDataset):
    """A fixed map-style concatenation of immutable materialization segments."""

    def __init__(
        self,
        *,
        root: Path,
        catalog: SegmentCatalog,
        views: tuple[tuple[Role, Modality, View], ...],
        cache_permissions: WritePermissions | None = None,
    ) -> None:
        pool = _SegmentStorePool(
            dataset_id=catalog.dataset_id,
            split=catalog.split,
            provenance=catalog.provenance,
            views=views,
            cache_permissions=cache_permissions,
        )
        segments = tuple(
            _dataset_segment(root, entry, pool) for entry in catalog.entries
        )
        super().__init__(segments, sealed=catalog.sealed)
        self.root = root
        self.catalog = catalog
        self._views = views
        self._pool = pool
        self._resources = ResourceStack()

    def universe_id(self) -> str | None:
        self._ensure_open()
        return materialized_universe_id(
            self.catalog.dataset_id,
            self.catalog.split,
            self.catalog.provenance,
            len(self),
            self._views,
        )

    def segment_catalog_id(self) -> str | None:
        self._ensure_open()
        return materialized_catalog_id(
            self.catalog.dataset_id,
            self.catalog.split,
            self.catalog.provenance,
            self._views,
        )

    def _ensure_open(self) -> None:
        super()._ensure_open()
        self._resources.ensure_active()

    def close(self) -> None:
        if self._closed:
            return
        error: BaseException | None = None
        try:
            super().close()
        except BaseException as exc:
            error = exc
        try:
            self._pool.close()
        except BaseException as exc:
            if error is None:
                error = exc
        try:
            self._resources.close()
        except BaseException as exc:
            if error is None:
                error = exc
        if error is not None:
            raise error


class LiveSegmentDataset(MapStyleABC):
    """A growing map-style concatenation of committed materialization segments.

    Re-reads the catalog before each access, appends newly committed segments
    (append-only, never replays old ones), and freezes once the catalog is
    sealed. ``len()`` returns the current committed length without blocking.
    Indexing an already committed position returns immediately; indexing past
    the committed watermark emits a ``RuntimeWarning`` and blocks until the
    producer commits that position. A still-missing position after the catalog
    is sealed raises ``IndexError``.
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
    ) -> None:
        self._root = Path(root).expanduser()
        self._dataset_id = dataset_id
        self._split = split
        self._provenance = normalize_provenance(provenance)
        self._views = _schema_views(schema)
        self._timeout = timeout
        self._poll_interval = poll_interval
        self._cache_permissions = cache_permissions
        self._segments: list[DatasetSegment] = []
        self._stops: list[int] = []
        self._sample_count = 0
        self._sealed = False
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
            "resources": self._resources,
            "closed": self._closed,
        }

    def __setstate__(self, state: object) -> None:
        expected = {
            "root",
            "dataset_id",
            "split",
            "provenance",
            "views",
            "timeout",
            "poll_interval",
            "cache_permissions",
            "resources",
            "closed",
        }
        if not isinstance(state, dict) or set(state) != expected:
            raise TypeError("Invalid LiveSegmentDataset pickle state.")
        resources = state["resources"]
        closed = state["closed"]
        if not isinstance(resources, ResourceStack):
            raise TypeError(
                "LiveSegmentDataset pickle resources must be a ResourceStack."
            )
        if type(closed) is not bool:
            raise TypeError("LiveSegmentDataset pickle closed state must be a boolean.")
        self._root = state["root"]
        self._dataset_id = state["dataset_id"]
        self._split = state["split"]
        self._provenance = state["provenance"]
        self._views = state["views"]
        self._timeout = state["timeout"]
        self._poll_interval = state["poll_interval"]
        self._cache_permissions = state["cache_permissions"]
        self._segments = []
        self._stops = []
        self._sample_count = 0
        self._sealed = False
        self._closed = closed
        self._resources = resources
        self._pid = os.getpid()
        self._lock = Lock()
        self._pool = _SegmentStorePool(
            dataset_id=self._dataset_id,
            split=self._split,
            provenance=self._provenance,
            views=self._views,
            cache_permissions=self._cache_permissions,
        )
        if not self._closed:
            self._refresh()
        else:
            self._pool.close()

    @property
    def follows_segment_growth(self) -> bool:
        return True

    @property
    def segments(self) -> tuple[DatasetSegment, ...]:
        self._ensure_open()
        self._refresh()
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
            )
            if catalog is None:
                return
            loaded = len(self._segments)
            for entry in catalog.entries[loaded:]:
                if entry.start != self._sample_count:
                    raise ValueError(
                        "Materialization catalog prefix changed between live reads."
                    )
                self._segments.append(_dataset_segment(self._root, entry, self._pool))
                self._stops.append(entry.stop)
                self._sample_count = entry.stop
            self._sealed = catalog.sealed

    def _wait_for(self, target: int) -> None:
        if target <= self._sample_count:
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

    def __len__(self) -> int:
        self._ensure_open()
        self._refresh()
        return self._sample_count

    def __getitem__(self, index: int) -> Sample:
        self._ensure_open()
        position = operator.index(index)
        if position < 0:
            self._refresh()
            length = self._sample_count
            position += length
        elif position >= self._sample_count:
            self._refresh()
            length = self._sample_count
        else:
            length = self._sample_count
        if position < 0:
            raise IndexError("live segment index out of range")
        if position >= length:
            self._wait_for(position + 1)
            self._refresh()
            length = self._sample_count
        if position >= length:
            raise IndexError(
                f"Live segment index {position} is beyond the sealed committed "
                f"prefix of length {length}."
            )
        segment, local_index = self._locate_position(position)
        return segment.dataset[local_index]

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        self._ensure_open()
        raw = tuple(operator.index(index) for index in indexes)
        if any(position < 0 or position >= self._sample_count for position in raw):
            self._refresh()
        length = self._sample_count
        positions = tuple(self._normalize_position(index, length) for index in raw)
        if positions:
            self._wait_for(max(positions) + 1)
            self._refresh()
            length = self._sample_count
        if any(position >= length for position in positions):
            raise IndexError(
                "Live segment index is beyond the sealed committed prefix."
            )
        return _batch_segment_read(self._segments, self._stops, positions)

    def sample_id(self, index: int) -> str:
        self._ensure_open()
        position = operator.index(index)
        if position < 0:
            self._refresh()
            length = self._sample_count
            position += length
        elif position >= self._sample_count:
            self._refresh()
            length = self._sample_count
        else:
            length = self._sample_count
        if position < 0 or position >= length:
            raise IndexError("live segment index out of range")
        segment, local_index = self._locate_position(position)
        identity = cast(SampleIdentity, segment.dataset)
        value = identity.sample_id(local_index)
        if not isinstance(value, str) or not value:
            raise ValueError("live segment sample_id() must return a non-empty string.")
        return value

    def global_index(self, index: int) -> int:
        self._ensure_open()
        self._refresh()
        return self._normalize_position(index, self._sample_count)

    def cost_row(self, index: int) -> Any:
        self._ensure_open()
        position = operator.index(index)
        if position < 0:
            self._refresh()
            length = self._sample_count
            position += length
        elif position >= self._sample_count:
            self._refresh()
            length = self._sample_count
        else:
            length = self._sample_count
        if position < 0 or position >= length:
            raise IndexError("live segment index out of range")
        segment, local_index = self._locate_position(position)
        return segment.dataset.cost_row(local_index)

    def universe_id(self) -> str | None:
        self._ensure_open()
        self._refresh()
        return materialized_universe_id(
            self._dataset_id,
            self._split,
            self._provenance,
            self._sample_count,
            self._views,
        )

    def segment_catalog_id(self) -> str | None:
        self._ensure_open()
        return materialized_catalog_id(
            self._dataset_id,
            self._split,
            self._provenance,
            self._views,
        )

    @property
    def sealed(self) -> bool:
        self._ensure_open()
        self._refresh()
        return self._sealed

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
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

    def __enter__(self) -> LiveSegmentDataset:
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
        if position < 0:
            raise IndexError("live segment index out of range")
        return position

    def _locate_position(self, position: int) -> tuple[DatasetSegment, int]:
        self._ensure_open()
        segment_index = bisect_right(self._stops, position)
        segment = self._segments[segment_index]
        return segment, position - segment.start

    def _ensure_open(self) -> None:
        self._reset_after_fork()
        if self._closed:
            raise RuntimeError("LiveSegmentDataset is closed.")
        self._resources.ensure_active()

    def _reset_after_fork(self) -> None:
        pid = os.getpid()
        if pid == self._pid:
            return
        self._pid = pid
        self._lock = Lock()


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
        cache_permissions: WritePermissions | None = None,
    ) -> None:
        self.root = Path(root).expanduser()
        self.fragments_dir = Path(fragments_dir).expanduser()
        self.dataset_id = dataset_id
        self.split = split
        self.provenance = normalize_provenance(provenance)
        self.views = _schema_views(schema)
        self.max_shard_samples = max_shard_samples
        self.max_shard_bytes = max_shard_bytes
        self.cache_permissions = cache_permissions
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
            _initialize_catalog_root(self.root)
            write_catalog(self.root, catalog)
        else:
            validated = open_segmented_dataset(
                self.root,
                dataset_id=dataset_id,
                split=split,
                provenance=self.provenance,
                schema=schema,
                cache_permissions=self.cache_permissions,
            )
            validated.close()
        self.catalog: SegmentCatalog = catalog
        self.commit_seconds = 0.0
        self._completed = set(completed)
        self._dense_stop = 0
        while self._dense_stop in self._completed:
            self._dense_stop += 1
        if self.catalog.sample_count > self._dense_stop:
            raise ValueError(
                "Materialization catalog contains samples missing from staging."
            )

    @property
    def sample_count(self) -> int:
        return self.catalog.sample_count

    def record(self, indexes: Sequence[int]) -> None:
        self._completed.update(indexes)
        while self._dense_stop in self._completed:
            self._dense_stop += 1
        self.publish()

    def publish(self) -> None:
        """Publish every newly durable sample in the dense staging prefix."""

        start = self.catalog.sample_count
        stop = self._dense_stop
        if stop <= start:
            return
        if self.catalog.sealed:
            raise ValueError("Cannot append to a sealed materialization catalog.")
        started = time.perf_counter()
        try:
            revision = len(self.catalog.entries)
            relative = (
                f"{SEGMENTS_DIRNAME}/{revision:08d}-{start:012d}-{stop:012d}"
            )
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
                )
            entry = SegmentEntry(revision, start, count, relative)
            self.catalog = SegmentCatalog(
                dataset_id=self.catalog.dataset_id,
                split=self.catalog.split,
                provenance=self.catalog.provenance,
                entries=self.catalog.entries + (entry,),
                sealed=False,
            )
            write_catalog(self.root, self.catalog)
        finally:
            self.commit_seconds += time.perf_counter() - started

    def seal(self) -> None:
        if self.catalog.sealed:
            return
        self.publish()
        if self.catalog.sample_count != self._dense_stop:
            raise ValueError("Cannot seal an incomplete materialization catalog.")
        self.catalog = SegmentCatalog(
            dataset_id=self.catalog.dataset_id,
            split=self.catalog.split,
            provenance=self.catalog.provenance,
            entries=self.catalog.entries,
            sealed=True,
        )
        write_catalog(self.root, self.catalog)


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
) -> LiveSegmentDataset:
    """Open a growing materialized prefix backed by the append-only catalog."""

    return LiveSegmentDataset(
        root=root,
        dataset_id=dataset_id,
        split=split,
        provenance=provenance,
        schema=schema,
        timeout=timeout,
        poll_interval=poll_interval,
        cache_permissions=cache_permissions,
    )


def open_segmented_dataset(
    root: str | Path,
    *,
    dataset_id: str,
    split: str | None,
    provenance: Mapping[str, str],
    schema: Schema,
    cache_permissions: WritePermissions | None = None,
) -> FixedSegmentDataset:
    path = Path(root).expanduser()
    views = _schema_views(schema)
    catalog = load_catalog(
        path,
        dataset_id=dataset_id,
        split=split,
        provenance=provenance,
        missing_ok=True,
    )
    if catalog is None:
        if path.exists():
            if not path.is_dir():
                raise ValueError(f"Materialization root is not a directory: {path}")
            unexpected = {
                item.name
                for item in path.iterdir()
                if item.name != PRODUCER_LOCK_FILENAME
            }
            if unexpected:
                raise ValueError(
                    f"Materialization root exists without {CATALOG_FILENAME}: {path}"
                )
        catalog = SegmentCatalog(
            dataset_id=dataset_id,
            split=split,
            provenance=normalize_provenance(provenance),
        )
    return FixedSegmentDataset(
        root=path,
        catalog=catalog,
        views=views,
        cache_permissions=cache_permissions,
    )


def load_catalog(
    root: str | Path,
    *,
    dataset_id: str,
    split: str | None,
    provenance: Mapping[str, str],
    missing_ok: bool = False,
) -> SegmentCatalog | None:
    path = Path(root).expanduser() / CATALOG_FILENAME
    if not path.is_file():
        if missing_ok:
            return None
        raise FileNotFoundError(path)
    catalog = _catalog_from_dict(read_json(path))
    if catalog.dataset_id != dataset_id:
        raise ValueError("Materialization catalog dataset_id does not match.")
    if catalog.split != split:
        raise ValueError("Materialization catalog split does not match.")
    if dict(catalog.provenance) != normalize_provenance(provenance):
        raise ValueError("Materialization catalog provenance does not match.")
    return catalog


def write_catalog(root: str | Path, catalog: SegmentCatalog) -> Path:
    path = Path(root).expanduser()
    make_directory(path, parents=True, exist_ok=True)
    write_json(path / CATALOG_FILENAME, _catalog_dict(catalog))
    return path / CATALOG_FILENAME


def _catalog_dict(catalog: SegmentCatalog) -> dict[str, Any]:
    return {
        "schema_version": CATALOG_SCHEMA_VERSION,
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
    if set(value) != expected_fields:
        raise ValueError("Materialization catalog fields do not match schema v2.")
    if value["schema_version"] != CATALOG_SCHEMA_VERSION:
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
            sample_count=_integer(
                raw["sample_count"], "sample_count", minimum=1
            ),
            store_path=_relative_store_path(raw["store_path"]),
        )
        if entry.revision != revision or entry.start != start:
            raise ValueError(
                "Materialization catalog entries must be a dense append-only prefix."
            )
        entries.append(entry)
        start = entry.stop
    return SegmentCatalog(dataset_id, split, provenance, tuple(entries), sealed)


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
        if manifest.dataset_id != dataset_id or manifest.split != split:
            raise ValueError("Segment store identity does not match its catalog.")
        if dict(manifest.provenance) != normalize_provenance(provenance):
            raise ValueError("Segment store provenance does not match its catalog.")
        if len(dataset) != sample_count:
            raise ValueError("Segment store sample_count does not match its catalog.")
        return dataset
    except BaseException:
        dataset.close()
        raise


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


def _initialize_catalog_root(root: Path) -> None:
    if dataset_ready_path(root).is_file():
        raise ValueError("A sealed canonical store cannot become a live catalog.")
    make_directory(root, parents=True, exist_ok=True)
    unexpected = {
        item.name
        for item in root.iterdir()
        if item.name not in {PRODUCER_LOCK_FILENAME, SEGMENTS_DIRNAME}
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
    "SegmentEntry",
    "SegmentPublisher",
    "open_segmented_dataset",
    "producer_lock_path",
]
