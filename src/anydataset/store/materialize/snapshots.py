"""Append-only snapshot catalogs for online materialization.

The catalog root is the coordination address shared by one explicit producer
and any number of read-only consumers.  Every catalog entry names an immutable
canonical store containing one dense delta segment.  A consumer opens the
catalog once and therefore observes a fixed prefix for its whole lifetime.
"""

from __future__ import annotations

import operator
import time
import warnings
from bisect import bisect_right
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from types import TracebackType
from typing import Any, cast

from ...dataset._snapshot import (
    SnapshotCatalogDataset,
    SnapshotSegment,
)
from ...dataset.abc import MapStyleABC
from ...dataset.universe import SampleIdentity
from ...types.item import Modality, Role, Sample, Schema, View
from .._identity import materialized_universe_id
from ..jsonio import read_json, write_json
from ..manifest.schema import normalize_provenance
from ..part.commit import commit_store_fragments
from ..paths import dataset_ready_path
from ..reader import StoreDataset, read_store_dataset

CATALOG_SCHEMA_VERSION = 1
CATALOG_FILENAME = "catalog.json"
SNAPSHOTS_DIRNAME = "snapshots"
PRODUCER_LOCK_FILENAME = ".producer.lock"


@dataclass(frozen=True)
class SnapshotEntry:
    revision: int
    start: int
    sample_count: int
    store_path: str

    @property
    def stop(self) -> int:
        return self.start + self.sample_count


@dataclass(frozen=True)
class SnapshotCatalog:
    dataset_id: str
    split: str | None
    provenance: Mapping[str, str]
    entries: tuple[SnapshotEntry, ...] = ()
    sealed: bool = False

    @property
    def sample_count(self) -> int:
        return 0 if not self.entries else self.entries[-1].stop


class SnapshotDataset(SnapshotCatalogDataset):
    """A fixed map-style concatenation of immutable materialization segments."""

    def __init__(
        self,
        *,
        root: Path,
        catalog: SnapshotCatalog,
        stores: tuple[StoreDataset, ...],
        views: tuple[tuple[Role, Modality, View], ...],
    ) -> None:
        segments = tuple(
            SnapshotSegment(
                snapshot_id=f"materialized-{entry.revision}",
                start=entry.start,
                sample_count=entry.sample_count,
                dataset=store,
            )
            for entry, store in zip(catalog.entries, stores)
        )
        super().__init__(segments, sealed=catalog.sealed)
        self.root = root
        self.catalog = catalog
        self._views = views

    def universe_id(self) -> str | None:
        self._ensure_open()
        return materialized_universe_id(
            self.catalog.dataset_id,
            self.catalog.split,
            self.catalog.provenance,
            len(self),
            self._views,
        )

class LiveSnapshotDataset(MapStyleABC):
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
    ) -> None:
        self._root = Path(root).expanduser()
        self._dataset_id = dataset_id
        self._split = split
        self._provenance = normalize_provenance(provenance)
        self._views = _schema_views(schema)
        self._timeout = timeout
        self._poll_interval = poll_interval
        self._segments: list[SnapshotSegment] = []
        self._stores: list[StoreDataset] = []
        self._stops: list[int] = []
        self._sample_count = 0
        self._sealed = False
        self._closed = False
        self._lock = Lock()
        self._refresh()

    def _refresh(self) -> None:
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
                store = _validate_segment_store(
                    _entry_path(self._root, entry),
                    dataset_id=self._dataset_id,
                    split=self._split,
                    provenance=self._provenance,
                    sample_count=entry.sample_count,
                    views=self._views,
                )
                try:
                    self._stores.append(store)
                    self._segments.append(
                        SnapshotSegment(
                            snapshot_id=f"materialized-{entry.revision}",
                            start=entry.start,
                            sample_count=entry.sample_count,
                            dataset=store,
                        )
                    )
                    self._stops.append(entry.stop)
                    self._sample_count = entry.stop
                except BaseException:
                    self._stores.pop()
                    store.close()
                    raise
            self._sealed = catalog.sealed

    def _wait_for(self, target: int) -> None:
        if target <= self._sample_count:
            return
        warnings.warn(
            "Live snapshot position is not committed yet; waiting for the "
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
                    f"Live snapshot did not commit sample {target} within timeout."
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
                    f"Live snapshot is sealed at {self._sample_count}; cannot reach "
                    f"{count} committed samples."
                )
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Live snapshot did not commit {count} samples within timeout."
                )
            time.sleep(self._poll_interval)

    def __len__(self) -> int:
        self._ensure_open()
        self._refresh()
        return self._sample_count

    def __getitem__(self, index: int) -> Sample:
        self._ensure_open()
        self._refresh()
        length = self._sample_count
        position = operator.index(index)
        if position < 0:
            position += length
        if position < 0:
            raise IndexError("live snapshot index out of range")
        if position >= length:
            self._wait_for(position + 1)
            self._refresh()
            length = self._sample_count
        if position >= length:
            raise IndexError(
                f"Live snapshot index {position} is beyond the sealed committed "
                f"prefix of length {length}."
            )
        segment, local_index = self._locate_position(position)
        return segment.dataset[local_index]

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        self._ensure_open()
        self._refresh()
        length = self._sample_count
        positions = tuple(
            self._normalize_position(index, length) for index in indexes
        )
        if positions:
            self._wait_for(max(positions) + 1)
            self._refresh()
            length = self._sample_count
        if any(position >= length for position in positions):
            raise IndexError(
                "Live snapshot index is beyond the sealed committed prefix."
            )
        if not positions:
            return []
        requests: dict[int, list[tuple[int, int]]] = {}
        for output_index, position in enumerate(positions):
            segment_index = bisect_right(self._stops, position)
            segment = self._segments[segment_index]
            requests.setdefault(segment_index, []).append(
                (output_index, position - segment.start)
            )
        output: list[Sample | None] = [None] * len(positions)
        for segment_index, selected in requests.items():
            dataset = self._segments[segment_index].dataset
            local_indexes = tuple(local for _output, local in selected)
            getitems = getattr(dataset, "__getitems__", None)
            if callable(getitems):
                resolved = getitems(local_indexes)
                if not isinstance(resolved, Sequence):
                    raise TypeError("snapshot batch read must return a sequence.")
                values = cast(Sequence[Sample], resolved)
            else:
                values = [dataset[index] for index in local_indexes]
            if len(values) != len(local_indexes):
                raise ValueError("snapshot batch read returned the wrong sample count.")
            for (output_index, _local), value in zip(selected, values):
                output[output_index] = value
        return [cast(Sample, value) for value in output]

    def sample_id(self, index: int) -> str:
        self._ensure_open()
        self._refresh()
        length = self._sample_count
        position = operator.index(index)
        if position < 0:
            position += length
        if position < 0 or position >= length:
            raise IndexError("live snapshot index out of range")
        segment, local_index = self._locate_position(position)
        identity = cast(SampleIdentity, segment.dataset)
        value = identity.sample_id(local_index)
        if not isinstance(value, str) or not value:
            raise ValueError("live snapshot sample_id() must return a non-empty string.")
        return value

    def global_index(self, index: int) -> int:
        self._ensure_open()
        self._refresh()
        return self._normalize_position(index, self._sample_count)

    def cost_row(self, index: int) -> Any:
        self._ensure_open()
        self._refresh()
        length = self._sample_count
        position = operator.index(index)
        if position < 0:
            position += length
        if position < 0 or position >= length:
            raise IndexError("live snapshot index out of range")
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
        for store in reversed(self._stores):
            try:
                store.close()
            except BaseException as exc:
                if error is None:
                    error = exc
        if error is not None:
            raise error

    def __enter__(self) -> LiveSnapshotDataset:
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
            raise IndexError("live snapshot index out of range")
        return position

    def _locate_position(self, position: int) -> tuple[SnapshotSegment, int]:
        self._ensure_open()
        segment_index = bisect_right(self._stops, position)
        segment = self._segments[segment_index]
        return segment, position - segment.start

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("LiveSnapshotDataset is closed.")


class SnapshotCommitter:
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
        commit_samples: int,
        max_shard_samples: int | None,
        max_shard_bytes: int | None,
        completed: Collection[int],
    ) -> None:
        if isinstance(commit_samples, bool) or not isinstance(commit_samples, int):
            raise TypeError("commit_samples must be an integer.")
        if commit_samples <= 0:
            raise ValueError("commit_samples must be positive.")
        self.root = Path(root).expanduser()
        self.fragments_dir = Path(fragments_dir).expanduser()
        self.dataset_id = dataset_id
        self.split = split
        self.provenance = normalize_provenance(provenance)
        self.views = _schema_views(schema)
        self.commit_samples = commit_samples
        self.max_shard_samples = max_shard_samples
        self.max_shard_bytes = max_shard_bytes
        catalog = load_catalog(
            self.root,
            dataset_id=dataset_id,
            split=split,
            provenance=self.provenance,
            missing_ok=True,
        )
        if catalog is None:
            catalog = SnapshotCatalog(
                dataset_id=dataset_id,
                split=split,
                provenance=self.provenance,
            )
            _initialize_catalog_root(self.root)
            write_catalog(self.root, catalog)
        else:
            validated = open_snapshot_dataset(
                self.root,
                dataset_id=dataset_id,
                split=split,
                provenance=self.provenance,
                schema=schema,
            )
            validated.close()
        self.catalog: SnapshotCatalog = catalog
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
        while self._dense_stop - self.sample_count >= self.commit_samples:
            self.commit(force=False)

    def commit(self, *, force: bool) -> None:
        start = self.catalog.sample_count
        available_stop = self._dense_stop
        if available_stop <= start:
            return
        if not force and available_stop - start < self.commit_samples:
            return
        stop = available_stop if force else start + self.commit_samples
        if self.catalog.sealed:
            raise ValueError("Cannot append to a sealed materialization catalog.")
        started = time.perf_counter()
        try:
            revision = len(self.catalog.entries)
            relative = (
                f"{SNAPSHOTS_DIRNAME}/{revision:08d}-{start:012d}-{stop:012d}"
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
            entry = SnapshotEntry(revision, start, count, relative)
            self.catalog = SnapshotCatalog(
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
        self.commit(force=True)
        if self.catalog.sample_count != self._dense_stop:
            raise ValueError("Cannot seal an incomplete materialization catalog.")
        self.catalog = SnapshotCatalog(
            dataset_id=self.catalog.dataset_id,
            split=self.catalog.split,
            provenance=self.catalog.provenance,
            entries=self.catalog.entries,
            sealed=True,
        )
        write_catalog(self.root, self.catalog)


def producer_lock_path(root: str | Path) -> Path:
    return Path(root).expanduser() / PRODUCER_LOCK_FILENAME


def open_live_snapshot_dataset(
    root: str | Path,
    *,
    dataset_id: str,
    split: str | None,
    provenance: Mapping[str, str],
    schema: Schema,
    timeout: float | None = None,
    poll_interval: float = 0.1,
) -> LiveSnapshotDataset:
    """Open a growing materialized prefix backed by the append-only catalog."""

    return LiveSnapshotDataset(
        root=root,
        dataset_id=dataset_id,
        split=split,
        provenance=provenance,
        schema=schema,
        timeout=timeout,
        poll_interval=poll_interval,
    )


def open_snapshot_dataset(
    root: str | Path,
    *,
    dataset_id: str,
    split: str | None,
    provenance: Mapping[str, str],
    schema: Schema,
) -> SnapshotDataset:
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
        catalog = SnapshotCatalog(
            dataset_id=dataset_id,
            split=split,
            provenance=normalize_provenance(provenance),
        )
    stores: list[StoreDataset] = []
    try:
        for entry in catalog.entries:
            store = _validate_segment_store(
                _entry_path(path, entry),
                dataset_id=dataset_id,
                split=split,
                provenance=provenance,
                sample_count=entry.sample_count,
                views=views,
            )
            stores.append(store)
    except BaseException:
        for store in stores:
            store.close()
        raise
    return SnapshotDataset(
        root=path,
        catalog=catalog,
        stores=tuple(stores),
        views=views,
    )


def load_catalog(
    root: str | Path,
    *,
    dataset_id: str,
    split: str | None,
    provenance: Mapping[str, str],
    missing_ok: bool = False,
) -> SnapshotCatalog | None:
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


def write_catalog(root: str | Path, catalog: SnapshotCatalog) -> Path:
    path = Path(root).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    write_json(path / CATALOG_FILENAME, _catalog_dict(catalog))
    return path / CATALOG_FILENAME


def _catalog_dict(catalog: SnapshotCatalog) -> dict[str, Any]:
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


def _catalog_from_dict(value: object) -> SnapshotCatalog:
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
        raise ValueError("Materialization catalog fields do not match schema v1.")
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
    entries: list[SnapshotEntry] = []
    start = 0
    for revision, raw in enumerate(raw_entries):
        if not isinstance(raw, Mapping) or set(raw) != {
            "revision",
            "start",
            "sample_count",
            "store_path",
        }:
            raise ValueError("Materialization catalog entry fields are invalid.")
        entry = SnapshotEntry(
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
    return SnapshotCatalog(dataset_id, split, provenance, tuple(entries), sealed)


def _validate_segment_store(
    path: Path,
    *,
    dataset_id: str,
    split: str | None,
    provenance: Mapping[str, str],
    sample_count: int,
    views: tuple[tuple[Role, Modality, View], ...],
) -> StoreDataset:
    dataset = read_store_dataset(path, views=views, legacy_policy="reject")
    manifest = dataset.manifest
    try:
        if manifest.dataset_id != dataset_id or manifest.split != split:
            raise ValueError("Snapshot store identity does not match its catalog.")
        if dict(manifest.provenance) != normalize_provenance(provenance):
            raise ValueError("Snapshot store provenance does not match its catalog.")
        if len(dataset) != sample_count:
            raise ValueError("Snapshot store sample_count does not match its catalog.")
        return dataset
    except BaseException:
        dataset.close()
        raise


def _entry_path(root: Path, entry: SnapshotEntry) -> Path:
    path = (root / entry.store_path).resolve()
    snapshots = (root / SNAPSHOTS_DIRNAME).resolve()
    if path.parent != snapshots:
        raise ValueError("Materialization snapshot store_path escapes snapshots/.")
    return path


def _relative_store_path(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("Snapshot store_path must be a non-empty string.")
    path = Path(value)
    if path.is_absolute() or path.parts[:1] != (SNAPSHOTS_DIRNAME,):
        raise ValueError("Snapshot store_path must be below snapshots/.")
    if len(path.parts) != 2 or path.parts[1] in {"", ".", ".."}:
        raise ValueError("Snapshot store_path must name one snapshots/ child.")
    return value


def _initialize_catalog_root(root: Path) -> None:
    if dataset_ready_path(root).is_file():
        raise ValueError("A sealed canonical store cannot become a live catalog.")
    root.mkdir(parents=True, exist_ok=True)
    unexpected = {
        item.name
        for item in root.iterdir()
        if item.name not in {PRODUCER_LOCK_FILENAME, SNAPSHOTS_DIRNAME}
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
        raise TypeError(f"Snapshot catalog {name} must be an integer.")
    if value < minimum:
        raise ValueError(f"Snapshot catalog {name} must be at least {minimum}.")
    return value


__all__ = [
    "SnapshotCatalog",
    "SnapshotDataset",
    "SnapshotEntry",
    "SnapshotCommitter",
    "open_snapshot_dataset",
    "producer_lock_path",
]
