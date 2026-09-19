"""Lazy sample/view manifest indexes backed by shared Parquet handles."""

from __future__ import annotations

from array import array
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from operator import attrgetter
from pathlib import Path
import threading
from typing import Any, overload

from ..._io.files import StatFingerprint, stat_fingerprint
from ..._runtime.cancellation import hold_lock
from ...types import item
from .._refs import validate_entry_ref, view_path
from ..paths import samples_parquet_path, view_manifest_parquet_path, view_ready_path
from .io import (
    ManifestParquetCache,
    ManifestRowGroupCache,
    manifest_parquet_cache,
    read_samples_manifest_row_group,
    # Kept as a module alias for callers/tests that introspect the legacy
    # eager-index helper.  New readers never invoke it during normal lookup.
    read_view_manifest_indexes,  # noqa: F401
    read_view_manifest_row_group,
    view_manifest_layout,
)
from .schema import SampleManifestEntry, ViewManifestEntry


def _validate_max_cached_groups(value: object) -> int:
    """Validate the per-index row-group LRU capacity."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("max_cached_groups must be an integer.")
    if value <= 0:
        raise ValueError("max_cached_groups must be positive.")
    return value


class SampleManifestSequence(Sequence[SampleManifestEntry]):
    def __init__(
        self,
        root: Path,
        *,
        count: int,
        row_groups: Sequence[int],
        fingerprint: StatFingerprint,
        max_cached_groups: int = 2,
        manifest_cache: ManifestParquetCache | None = None,
        row_group_cache: ManifestRowGroupCache | None = None,
    ) -> None:
        max_cached_groups = _validate_max_cached_groups(max_cached_groups)
        self.root = root
        self._count = count
        self._row_groups = tuple(row_groups)
        self._fingerprint = fingerprint
        self._offsets = offsets(self._row_groups)
        self._max_cached_groups = max_cached_groups
        self._manifest_cache = (
            manifest_parquet_cache() if manifest_cache is None else manifest_cache
        )
        self._row_group_cache = (
            ManifestRowGroupCache(max_groups=max_cached_groups)
            if row_group_cache is None
            else row_group_cache
        )
        # Validated entry tuples are the cached value handed to readers.
        # Re-running validate_sample_entry over a whole group (4096 rows) on
        # every random access dominated per-index storage round-trips; the
        # instance fingerprint pins the store revision this cache is valid
        # for, and a new revision constructs a new sequence.
        self._validated_groups: OrderedDict[int, tuple[SampleManifestEntry, ...]] = (
            OrderedDict()
        )
        self._lock = threading.RLock()

    def __len__(self) -> int:
        return self._count

    @overload
    def __getitem__(self, index: int) -> SampleManifestEntry: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[SampleManifestEntry, ...]: ...

    def __getitem__(
        self,
        index: int | slice,
    ) -> SampleManifestEntry | tuple[SampleManifestEntry, ...]:
        with hold_lock(self._lock):
            if isinstance(index, slice):
                start, stop, step = index.indices(len(self))
                return tuple(self[position] for position in range(start, stop, step))
            if index < 0:
                index += len(self)
            if index < 0 or index >= len(self):
                raise IndexError("sample manifest index out of range.")
            row_group = bisect_right(self._offsets, index) - 1
            rows = self._row_group(row_group)
            return rows[index - self._offsets[row_group]]

    def __iter__(self) -> Iterator[SampleManifestEntry]:
        # Never hold ``_lock`` across a yield: a suspended consumer would keep
        # it while another thread (for example the batch planner's cost
        # transport) needs the same sequence, deadlocking both. Each row group
        # is materialized under the lock and yielded outside it.
        for row_group in range(len(self._row_groups)):
            with self._lock:
                rows = self._row_group(row_group)
            yield from rows

    def __getstate__(self) -> dict[str, Any]:
        return {
            "root": self.root,
            "count": self._count,
            "row_groups": self._row_groups,
            "fingerprint": self._fingerprint,
            "max_cached_groups": self._max_cached_groups,
            "manifest_cache": self._manifest_cache,
            "row_group_cache": self._row_group_cache,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(
            state["root"],
            count=state["count"],
            row_groups=state["row_groups"],
            fingerprint=state.get(
                "fingerprint",
                stat_fingerprint(samples_parquet_path(state["root"]).stat()),
            ),
            max_cached_groups=state["max_cached_groups"],
            manifest_cache=state.get("manifest_cache"),
            row_group_cache=state.get("row_group_cache"),
        )

    def _row_group(self, row_group: int) -> tuple[SampleManifestEntry, ...]:
        cached = self._validated_groups.get(row_group)
        if cached is not None:
            return cached
        rows = read_samples_manifest_row_group(
            self.root,
            row_group,
            cache=self._manifest_cache,
            row_group_cache=self._row_group_cache,
            fingerprint=self._fingerprint,
        )
        start = self._offsets[row_group]
        for offset, sample in enumerate(rows):
            validate_sample_entry(sample, start + offset)
        self._validated_groups[row_group] = rows
        self._validated_groups.move_to_end(row_group)
        while len(self._validated_groups) > self._max_cached_groups:
            self._validated_groups.popitem(last=False)
        return rows


@dataclass(frozen=True)
class StoreView:
    view: tuple[item.Role, item.Modality, item.View]
    entries_by_index: ViewEntryIndex


class ViewEntryIndex:
    def __init__(
        self,
        root: Path,
        view: tuple[item.Role, item.Modality, item.View],
        *,
        sample_count: int,
        row_groups: Sequence[int],
        sample_indexes: Sequence[int] | None = None,
        row_group_bounds: Sequence[tuple[int, int] | None] | None = None,
        max_cached_groups: int = 2,
        manifest_cache: ManifestParquetCache | None = None,
        row_group_cache: ManifestRowGroupCache | None = None,
    ) -> None:
        max_cached_groups = _validate_max_cached_groups(max_cached_groups)
        self.root = root
        self.view = view
        self._sample_count = sample_count
        self._row_groups = tuple(row_groups)
        self._offsets = offsets(self._row_groups)
        # ``sample_indexes`` is retained for old pickles.  New indexes use
        # Parquet row-group statistics and load only the group containing a
        # requested sample.
        self._sample_indexes = (
            None if sample_indexes is None else array("q", sample_indexes)
        )
        self._row_group_bounds = (
            tuple(row_group_bounds)
            if row_group_bounds is not None
            else (None,) * len(self._row_groups)
        )
        if len(self._row_group_bounds) != len(self._row_groups):
            raise ValueError("View manifest row-group bounds do not match layout.")
        max_indexes = tuple(
            bound[1] for bound in self._row_group_bounds if bound is not None
        )
        self._max_indexes = (
            max_indexes
            if len(max_indexes) == len(self._row_groups)
            and all(left <= right for left, right in zip(max_indexes, max_indexes[1:]))
            else None
        )
        self._validated_groups: OrderedDict[int, tuple[ViewManifestEntry, ...]] = (
            OrderedDict()
        )
        self._max_cached_groups = max_cached_groups
        self._manifest_cache = (
            manifest_parquet_cache() if manifest_cache is None else manifest_cache
        )
        self._row_group_cache = (
            ManifestRowGroupCache(max_groups=max_cached_groups)
            if row_group_cache is None
            else row_group_cache
        )
        self._lock = threading.RLock()

    @classmethod
    def load(
        cls,
        root: Path,
        view: tuple[item.Role, item.Modality, item.View],
        *,
        sample_count: int,
        manifest_cache: ManifestParquetCache | None = None,
        row_group_cache: ManifestRowGroupCache | None = None,
        max_cached_groups: int = 2,
    ) -> ViewEntryIndex:
        max_cached_groups = _validate_max_cached_groups(max_cached_groups)
        if manifest_cache is None:
            manifest_cache = manifest_parquet_cache()
        path = view_manifest_parquet_path(root, view)
        fingerprint = stat_fingerprint(path.stat())
        with manifest_cache.activate():
            _row_count, row_groups = view_manifest_layout(root, view)
            row_group_bounds = _view_manifest_row_group_bounds(
                root,
                view,
                row_groups,
                cache=manifest_cache,
            )
        if stat_fingerprint(path.stat()) != fingerprint:
            raise ValueError("View manifest changed while loading index.")
        return cls(
            root,
            view,
            sample_count=sample_count,
            row_groups=row_groups,
            row_group_bounds=row_group_bounds,
            max_cached_groups=max_cached_groups,
            manifest_cache=manifest_cache,
            row_group_cache=row_group_cache,
        )

    def __len__(self) -> int:
        return self._sample_count

    def __getitem__(self, sample_index: int) -> ViewManifestEntry | None:
        with self._lock:
            if sample_index < 0:
                sample_index += self._sample_count
            if sample_index < 0 or sample_index >= self._sample_count:
                raise IndexError("view entry index out of range.")
            if self._sample_indexes is not None:
                position = bisect_left(self._sample_indexes, sample_index)
                if position >= len(self._sample_indexes):
                    return None
                if self._sample_indexes[position] != sample_index:
                    return None
                row_group = bisect_right(self._offsets, position) - 1
                rows = self._row_group(row_group)
                return rows[position - self._offsets[row_group]]

            if self._max_indexes is None:
                raise ValueError(
                    f"View {view_path(self.view)} has no usable row-group "
                    "sample_index statistics; rebuild the store manifest."
                )
            row_group = self._candidate_row_group(sample_index)
            for row_group_index in range(row_group, len(self._row_groups)):
                bounds = self._row_group_bounds[row_group_index]
                if bounds is not None:
                    lower, upper = bounds
                    if sample_index < lower:
                        return None
                    if sample_index > upper:
                        continue
                rows = self._row_group(row_group_index)
                position = bisect_left(
                    rows, sample_index, key=attrgetter("sample_index")
                )
                if position < len(rows):
                    entry = rows[position]
                    return entry if entry.sample_index == sample_index else None
                if bounds is not None and sample_index <= bounds[1]:
                    return None
            return None

    def validate_coverage(self, expected_indexes: Iterable[int]) -> None:
        with self._lock:
            actual_indexes = iter(self._iter_sample_indexes())
            for expected in expected_indexes:
                actual = next(actual_indexes, None)
                if actual is None:
                    raise_view_coverage_error(self.view, missing=expected, extra=None)
                    continue
                if actual < expected:
                    raise_view_coverage_error(self.view, missing=None, extra=actual)
                if actual > expected:
                    raise_view_coverage_error(self.view, missing=expected, extra=None)
            extra = next(actual_indexes, None)
            if extra is not None:
                raise_view_coverage_error(
                    self.view,
                    missing=None,
                    extra=extra,
                )

    def validate_entries(self) -> None:
        with self._lock:
            previous: int | None = None
            for index in self._iter_sample_indexes():
                if previous is not None:
                    if index == previous:
                        raise ValueError(
                            f"Duplicate view entry for sample_index {index}."
                        )
                    if index < previous:
                        raise ValueError(
                            "View manifest entries must be ordered by sample_index."
                        )
                previous = index

    def __getstate__(self) -> dict[str, Any]:
        return {
            "root": self.root,
            "view": self.view,
            "sample_count": self._sample_count,
            "row_groups": self._row_groups,
            "sample_indexes": self._sample_indexes,
            "row_group_bounds": self._row_group_bounds,
            "max_cached_groups": self._max_cached_groups,
            "manifest_cache": self._manifest_cache,
            "row_group_cache": self._row_group_cache,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(
            state["root"],
            state["view"],
            sample_count=state["sample_count"],
            row_groups=state["row_groups"],
            sample_indexes=state.get("sample_indexes"),
            row_group_bounds=state.get("row_group_bounds"),
            max_cached_groups=state["max_cached_groups"],
            manifest_cache=state.get("manifest_cache"),
            row_group_cache=state.get("row_group_cache"),
        )

    def _candidate_row_group(self, sample_index: int) -> int:
        if self._max_indexes is None:
            return 0
        return bisect_left(self._max_indexes, sample_index)

    def _iter_sample_indexes(self) -> Iterator[int]:
        previous: int | None = None
        for row_group in range(len(self._row_groups)):
            for entry in self._row_group(row_group):
                index = entry.sample_index
                if previous is not None and index <= previous:
                    if index == previous:
                        raise ValueError(
                            f"Duplicate view entry for sample_index {index}."
                        )
                    raise ValueError(
                        "View manifest entries must be ordered by sample_index."
                    )
                previous = index
                yield index

    def _row_group(self, row_group: int) -> tuple[ViewManifestEntry, ...]:
        rows = read_view_manifest_row_group(
            self.root,
            self.view,
            row_group,
            cache=self._manifest_cache,
            row_group_cache=self._row_group_cache,
        )
        # Keep the reader's fingerprint check on every access. Only the exact
        # immutable tuple already validated by this index can skip validation;
        # a changed manifest or a re-decoded group must pass all checks again.
        if self._validated_groups.get(row_group) is rows:
            self._validated_groups.move_to_end(row_group)
            return rows
        if len(rows) != self._row_groups[row_group]:
            raise ValueError(f"View {view_path(self.view)} changed while reading.")
        previous: int | None = None
        start = self._offsets[row_group]
        for offset, entry in enumerate(rows):
            validate_entry_ref(
                (entry.role, entry.modality, entry.view),
                self.view,
            )
            if entry.sample_index < 0 or entry.sample_index >= self._sample_count:
                raise ValueError(
                    f"View {view_path(self.view)} has sample_index outside dataset: "
                    f"{entry.sample_index}."
                )
            if previous is not None and entry.sample_index <= previous:
                if entry.sample_index == previous:
                    raise ValueError(
                        f"Duplicate view entry for sample_index {entry.sample_index}."
                    )
                raise ValueError(
                    "View manifest entries must be ordered by sample_index."
                )
            if self._sample_indexes is not None:
                try:
                    expected = int(self._sample_indexes[start + offset])
                except IndexError as exc:
                    raise ValueError(
                        f"View {view_path(self.view)} index changed while reading."
                    ) from exc
                if entry.sample_index != expected:
                    raise ValueError(
                        f"View {view_path(self.view)} index changed while reading."
                    )
            previous = entry.sample_index
        self._validated_groups[row_group] = rows
        self._validated_groups.move_to_end(row_group)
        while len(self._validated_groups) > self._max_cached_groups:
            self._validated_groups.popitem(last=False)
        return rows


class StoreViews(Mapping[tuple[item.Role, item.Modality, item.View], StoreView]):
    def __init__(
        self,
        root: Path,
        samples: SampleManifestSequence,
        views: Iterable[tuple[item.Role, item.Modality, item.View]],
        *,
        manifest_cache: ManifestParquetCache | None = None,
        max_cached_groups: int = 2,
    ) -> None:
        max_cached_groups = _validate_max_cached_groups(max_cached_groups)
        self.root = root
        self._max_cached_groups = max_cached_groups
        self.samples = samples
        self._manifest_cache = (
            samples._manifest_cache if manifest_cache is None else manifest_cache
        )
        self._row_group_cache = samples._row_group_cache
        self._views = tuple(views)
        self._view_set = frozenset(self._views)
        views_by_ref: dict[
            tuple[item.Role, item.Modality],
            list[tuple[item.Role, item.Modality, item.View]],
        ] = {}
        for view in self._views:
            views_by_ref.setdefault(view[:2], []).append(view)
        self._views_by_ref = {
            ref: tuple(ref_views) for ref, ref_views in views_by_ref.items()
        }
        self._cache: dict[tuple[item.Role, item.Modality, item.View], StoreView] = {}
        self._validated: set[tuple[item.Role, item.Modality, item.View]] = set()
        self._lock = threading.RLock()

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state.pop("_lock", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        state = dict(state)
        state.pop("_lock", None)
        self._lock = threading.RLock()
        self.__dict__.update(state)
        self._max_cached_groups = _validate_max_cached_groups(
            state.get("_max_cached_groups", 2)
        )
        cache = state.get("_manifest_cache", self.samples._manifest_cache)
        self.bind_manifest_cache(cache)

    def __getitem__(
        self,
        view: tuple[item.Role, item.Modality, item.View],
    ) -> StoreView:
        with self._lock:
            if view not in self._view_set:
                raise KeyError(view)
            return self._view(view, validate_coverage=False)

    def __iter__(self) -> Iterator[tuple[item.Role, item.Modality, item.View]]:
        yield from self._views

    def __len__(self) -> int:
        return len(self._views)

    def preload(self) -> None:
        with self._lock:
            for view in self._views:
                self._view(view, validate_coverage=True)

    def for_ref(
        self,
        ref: tuple[item.Role, item.Modality],
    ) -> Iterator[tuple[tuple[item.Role, item.Modality, item.View], StoreView]]:
        with self._lock:
            # Resolve under the lock, then yield outside it: a suspended
            # generator must not pin the view cache against other readers and
            # the cost transport.
            resolved = tuple(
                (view, self._view(view, validate_coverage=False))
                for view in self._views_by_ref.get(ref, ())
            )
        yield from resolved

    def bind_manifest_cache(self, cache: ManifestParquetCache) -> None:
        with self._lock:
            self._manifest_cache = cache
            self.samples._manifest_cache = cache
            for store_view in self._cache.values():
                store_view.entries_by_index._manifest_cache = cache

    def _view(
        self,
        view: tuple[item.Role, item.Modality, item.View],
        *,
        validate_coverage: bool,
    ) -> StoreView:
        cached = self._cache.get(view)
        if cached is None:
            cached = load_view(
                self.root,
                view,
                len(self.samples),
                manifest_cache=self._manifest_cache,
                row_group_cache=self._row_group_cache,
                max_cached_groups=getattr(self, "_max_cached_groups", 2),
            )
            self._cache[view] = cached
        if validate_coverage and view not in self._validated:
            cached.entries_by_index.validate_entries()
            cached.entries_by_index.validate_coverage(
                sample_indexes_for_ref(self.samples, view[:2])
            )
            self._validated.add(view)
        return cached


def offsets(counts: Sequence[int]) -> tuple[int, ...]:
    values = [0]
    for count in counts:
        values.append(values[-1] + count)
    return tuple(values)


def _view_manifest_row_group_bounds(
    root: Path,
    view: tuple[item.Role, item.Modality, item.View],
    row_groups: Sequence[int],
    *,
    cache: ManifestParquetCache,
) -> tuple[tuple[int, int] | None, ...]:
    """Read row-group min/max metadata without materializing the index column."""

    path = view_manifest_parquet_path(root, view)
    with cache.hold():
        parquet = cache.get(path)
        column_index = parquet.schema_arrow.get_field_index("sample_index")
        if column_index < 0:
            return (None,) * len(row_groups)
        metadata = parquet.metadata
        bounds: list[tuple[int, int] | None] = []
        for row_group in range(len(row_groups)):
            statistics = metadata.row_group(row_group).column(column_index).statistics
            if statistics is None or not statistics.has_min_max:
                bounds.append(None)
                continue
            try:
                lower = int(statistics.min)
                upper = int(statistics.max)
            except (TypeError, ValueError, OverflowError):
                bounds.append(None)
                continue
            bounds.append((lower, upper) if lower <= upper else None)
        return tuple(bounds)


def load_view(
    root: Path,
    view: tuple[item.Role, item.Modality, item.View],
    sample_count: int,
    *,
    manifest_cache: ManifestParquetCache | None = None,
    row_group_cache: ManifestRowGroupCache | None = None,
    max_cached_groups: int = 2,
) -> StoreView:
    if not view_ready_path(root, view).exists():
        raise ValueError(f"Store dataset view is not ready: {view_path(view)}.")
    return StoreView(
        view=view,
        entries_by_index=ViewEntryIndex.load(
            root,
            view,
            sample_count=sample_count,
            manifest_cache=manifest_cache,
            row_group_cache=row_group_cache,
            max_cached_groups=max_cached_groups,
        ),
    )


def validate_sample_entry(sample: SampleManifestEntry, index: int) -> None:
    if sample.sample_index != index:
        raise ValueError(
            f"Sample manifest row {index} has sample_index {sample.sample_index}."
        )
    refs: set[tuple[item.Role, item.Modality]] = set()
    for ref, _ in sample.items:
        if ref in refs:
            raise ValueError(f"Duplicate sample item ref {ref!r}.")
        refs.add(ref)


def validate_view_indexes(
    view: tuple[item.Role, item.Modality, item.View],
    indexes: Sequence[int],
    sample_count: int,
) -> None:
    previous: int | None = None
    for index in indexes:
        if index < 0 or index >= sample_count:
            raise ValueError(
                f"View {view_path(view)} has sample_index outside dataset: {index}."
            )
        if previous is not None:
            if index == previous:
                raise ValueError(f"Duplicate view entry for sample_index {index}.")
            if index < previous:
                raise ValueError(
                    "View manifest entries must be ordered by sample_index."
                )
        previous = index


def sample_indexes_for_ref(
    samples: Iterable[SampleManifestEntry],
    ref: tuple[item.Role, item.Modality],
) -> Iterator[int]:
    for sample in samples:
        if any(item_ref == ref for item_ref, _meta in sample.items):
            yield sample.sample_index


def raise_view_coverage_error(
    view: tuple[item.Role, item.Modality, item.View],
    *,
    missing: int | None,
    extra: int | None,
) -> None:
    details = []
    if missing is not None:
        details.append(f"missing sample_index {missing}")
    if extra is not None:
        details.append(f"unexpected sample_index {extra}")
    detail = ", ".join(details)
    raise ValueError(f"View {view_path(view)} sample coverage mismatch: {detail}.")
