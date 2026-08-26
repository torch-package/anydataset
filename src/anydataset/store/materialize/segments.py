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
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from threading import Lock, RLock
from types import TracebackType
from typing import Any, cast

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
    use_permissions,
    validate_permissions,
)
from ...dataset.abc import MapStyleABC
from ...dataset.universe import SampleIdentity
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
from ..manifest.schema import normalize_provenance
from ..._runtime.resume import CompactIndexes, index_batch_id
from ..part._fragments import fragment_paths, read_fragment_indexes
from ..part.commit import commit_store_fragments
from ..paths import dataset_ready_path
from ..reader import StoreDataset, read_store_dataset

CATALOG_SCHEMA_VERSION = 2
CATALOG_FILENAME = "catalog.json"
SEGMENTS_DIRNAME = "segments"
PRODUCER_LOCK_FILENAME = ".producer.lock"
_MAX_OPEN_SEGMENT_STORES = 8


@contextmanager
def _use_explicit_permissions(
    permissions: WritePermissions | None,
) -> Iterator[None]:
    selected = validate_permissions(permissions)
    if selected is None:
        yield
        return
    with use_permissions(selected):
        yield


@contextmanager
def _use_catalog_permissions(
    permissions: WritePermissions | None,
) -> Iterator[None]:
    """Apply an explicit catalog policy, including an inherited one."""

    selected = validate_permissions(permissions)
    if selected is None:
        selected = active_permissions()
    with use_permissions(selected, exact=selected is not None):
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

    def cost_row(self, index: int) -> Any:
        with self._pool.borrow(self._path, self._sample_count) as dataset:
            return dataset.cost_row(index)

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


class SegmentDataset(MapStyleABC):
    """A fixed snapshot or growing view of committed materialization segments.

    ``follow=False`` captures the catalog at construction. ``follow=True``
    refreshes the same append-only state before observations and waits beyond
    the current committed watermark.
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
        self._segments: list[DatasetSegment] = []
        self._stops: list[int] = []
        self._sample_count = 0
        self._sealed = False
        self._catalog_sealed = False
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
        self._segments = []
        self._stops = []
        self._sample_count = 0
        self._sealed = False
        self._catalog_sealed = False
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
            self._refresh()
        else:
            self._pool.close()

    @property
    def follows_segment_growth(self) -> bool:
        return self._follow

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
                identity_ignore_keys=self._identity_ignore_keys,
            )
            if catalog is None:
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
            self._catalog_identity = _identity_only_catalog(catalog)
            self._pool.bind_catalog(catalog)
            loaded = len(self._segments)
            for entry in catalog.entries[loaded:]:
                if entry.start != self._sample_count:
                    raise ValueError(
                        "Materialization catalog prefix changed between live reads."
                    )
                self._segments.append(_dataset_segment(self._root, entry, self._pool))
                self._stops.append(entry.stop)
                self._sample_count = entry.stop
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

    def __len__(self) -> int:
        self._ensure_open()
        self._refresh()
        return self._sample_count

    def _planning_length(self) -> int:
        length = len(self)
        if not self._follow:
            return length
        return broadcast_rank_length(length)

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
        target = 0 if not positions else max(positions) + 1
        if target > length:
            self._wait_for(target)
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

    def sample_ids(self, indexes: Sequence[int]) -> tuple[str, ...]:
        self._ensure_open()
        raw = tuple(operator.index(index) for index in indexes)
        if any(position < 0 or position >= self._sample_count for position in raw):
            self._refresh()
        length = self._sample_count
        positions = tuple(self._normalize_position(index, length) for index in raw)
        target = 0 if not positions else max(positions) + 1
        if target > length:
            self._wait_for(target)
            self._refresh()
            length = self._sample_count
        if any(position >= length for position in positions):
            raise IndexError(
                "Live segment identity index is beyond the sealed committed prefix."
            )
        return tuple(_batch_segment_sample_ids(self._segments, self._stops, positions))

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
        self._refresh()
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
        self._refresh()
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
        self._refresh()
        return self._sealed

    @property
    def catalog_sealed(self) -> bool:
        self._ensure_open()
        self._refresh()
        return self._catalog_sealed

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
        cache_permissions: WritePermissions | None = None,
        permissions: WritePermissions | None = None,
    ) -> None:
        self.root = Path(root).expanduser()
        self.fragments_dir = Path(fragments_dir).expanduser()
        self.dataset_id = dataset_id
        self.split = split
        self.provenance = normalize_provenance(provenance)
        self.views = _schema_views(schema)
        self.max_shard_samples = max_shard_samples
        self.max_shard_bytes = max_shard_bytes
        self.cache_permissions = validate_permissions(cache_permissions)
        self.permissions = validate_permissions(permissions)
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
                _initialize_catalog_root(self.root)
                write_catalog(self.root, catalog, permissions=self.permissions)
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
        self._refresh_fragment_inventory()
        if self.catalog.sample_count > self._dense_stop:
            raise ValueError(
                "Materialization catalog contains samples missing from staging."
            )

    @property
    def sample_count(self) -> int:
        return self.catalog.sample_count

    def record(self, indexes: Sequence[int]) -> None:
        if isinstance(indexes, CompactIndexes):
            # A packed value comes from a fresh full fragment scan and is the
            # authoritative completion snapshot. Replace the older snapshot
            # and transient callback set instead of retaining duplicate O(N)
            # state for the rest of the run.
            dense_stop = _compact_dense_prefix(indexes)
            if dense_stop < self.catalog.sample_count:
                raise ValueError(
                    "Materialization catalog contains samples missing from staging."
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
        self.publish()

    def _advance_dense_stop(self) -> None:
        while self._contains_completed(self._dense_stop):
            self._completed_new.discard(self._dense_stop)
            self._dense_stop += 1

    def _contains_completed(self, index: int) -> bool:
        return index in self._completed_new or any(
            index in compact for compact in self._completed_compact
        )

    def publish(self) -> None:
        """Publish every newly durable sample in the dense staging prefix."""

        with _use_explicit_permissions(self.permissions):
            start = self.catalog.sample_count
            stop = self._dense_stop
            if stop <= start:
                return
            if self.catalog.sealed:
                raise ValueError("Cannot append to a sealed materialization catalog.")
            started = time.perf_counter()
            try:
                revision = len(self.catalog.entries)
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
                        fragment_paths=self._fragment_paths_for_range(start, stop),
                    )
                entry = SegmentEntry(revision, start, count, relative)
                self.catalog = SegmentCatalog(
                    dataset_id=self.catalog.dataset_id,
                    split=self.catalog.split,
                    provenance=self.catalog.provenance,
                    entries=self.catalog.entries + (entry,),
                    sealed=False,
                )
                write_catalog(
                    self.root,
                    self.catalog,
                    permissions=self.permissions,
                )
            finally:
                self.commit_seconds += time.perf_counter() - started

    def _refresh_fragment_inventory(self) -> None:
        """Reconcile compact fragment metadata once (or after a miss)."""

        if not self.fragments_dir.is_dir():
            self._fragment_ranges = {}
            return
        inventory: dict[Path, tuple[int, int, int]] = {}
        for path in fragment_paths(self.fragments_dir):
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
        self._fragment_ranges = inventory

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
            return
        normalized = tuple(indexes)
        candidate = self.fragments_dir / index_batch_id(normalized)
        if not candidate.is_dir() or not (candidate / "fragment.json").is_file():
            # Direct users may choose arbitrary fragment ids.  Reconcile once
            # when a callback cannot be mapped to the deterministic id.
            self._refresh_fragment_inventory()
            return
        self._fragment_ranges[candidate] = (
            min(normalized),
            max(normalized),
            len(normalized),
        )

    def _fragment_paths_for_range(self, start: int, stop: int) -> tuple[Path, ...]:
        selected = tuple(
            path
            for path, (minimum, maximum, _count) in self._fragment_ranges.items()
            if minimum < stop and maximum >= start
        )
        if not selected:
            # A fragment may have been created by an external writer between
            # callbacks.  Reconcile only on this exceptional miss, then keep
            # using the in-memory inventory for subsequent publishes.
            self._refresh_fragment_inventory()
            selected = tuple(
                path
                for path, (minimum, maximum, _count) in self._fragment_ranges.items()
                if minimum < stop and maximum >= start
            )
        return tuple(sorted(selected, key=lambda path: path.name))

    def seal(self) -> None:
        with _use_explicit_permissions(self.permissions):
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
            write_catalog(
                self.root,
                self.catalog,
                permissions=self.permissions,
            )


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
    catalog = _catalog_from_dict(read_json(path))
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
    return catalog


def write_catalog(
    root: str | Path,
    catalog: SegmentCatalog,
    *,
    permissions: WritePermissions | None = None,
) -> Path:
    path = Path(root).expanduser()
    with _use_catalog_permissions(permissions):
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
            sample_count=_integer(raw["sample_count"], "sample_count", minimum=1),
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
    "LiveSegmentDataset",
    "SegmentDataset",
    "SegmentEntry",
    "SegmentPublisher",
    "open_segmented_dataset",
    "producer_lock_path",
]
