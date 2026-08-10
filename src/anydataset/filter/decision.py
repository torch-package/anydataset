"""One-to-one filter decisions aligned to dataset-owned segments."""

from __future__ import annotations

import hashlib
import json
import operator
import time
from bisect import bisect_left
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from types import TracebackType
from typing import Any, cast

from typing_extensions import Unpack

from ..dataset._segment import DatasetSegment, GrowingSegmentPartitioned
from ..dataset._segment import dataset_segments as owned_dataset_segments
from ..dataset.abc import MapStyleABC
from ..dataset.universe import DatasetUniverse, SampleIdentity
from ..dataset.view import (
    Selection,
    SelectionView,
    _LiveSelectionView,
    live_selection,
    rebase_selection,
)
from ..cache import FileLock, anydataset_home
from ..store.jsonio import read_json, write_json
from ..types.item import Sample
from ._selection import selected_index
from .cache.generations import (
    FilterGeneration,
    lease_filter_generation,
    retain_filter_generation,
)
from .cache.identity import (
    filter_identity,
    filter_identity_key,
    filter_path,
    metadata,
)
from .cache.ready import ready_filter_generation
from .cache.storage import read_partitions
from .rules import normalized_labels, rule_cache_key, rule_identity
from .runtime.apply import FilterExecutionSession, apply_filter
from .runtime.options import options as apply_options
from .types import FilterApplyKwargs, FilterLabel, _Rule


@dataclass(frozen=True)
class DecisionStatus:
    """Published decision coverage over the input prefix visible at this call."""

    expected_samples: int
    completed_samples: int

    @property
    def complete(self) -> bool:
        return self.completed_samples == self.expected_samples

    @property
    def pending_samples(self) -> int:
        return self.expected_samples - self.completed_samples


_DECISION_CATALOG_SCHEMA_VERSION = 1
_DECISION_CATALOG_FILENAME = "catalog.json"
_DECISION_CATALOG_LOCK_FILENAME = ".catalog.lock"
_MAX_CACHED_DECISION_SEGMENTS = 8
_CATALOG_LOCK_TIMEOUT = 3600.0
_CATALOG_LOCK_POLL = 0.2


@dataclass(frozen=True)
class _DecisionCatalogEntry:
    revision: int
    segment_id: str
    start: int
    sample_count: int
    identity_key: str
    rule_key: str
    generation: str
    counts: tuple[tuple[str, int], ...]

    @property
    def stop(self) -> int:
        return self.start + self.sample_count

    def selected_count(self, labels: Sequence[str]) -> int:
        selected = frozenset(labels)
        return sum(count for label, count in self.counts if label in selected)


@dataclass(frozen=True)
class _DecisionCatalog:
    path: Path
    contract: Mapping[str, Any]
    entries: tuple[_DecisionCatalogEntry, ...]


@dataclass
class DecisionView:
    """One filter rule bound to a complete one-to-one sample universe.

    Input segments remain the semantic partition boundary. Large segments are
    divided into bounded immutable decision windows so readers can pin the
    longest committed prefix without observing the writer's private tail.
    """

    rule: _Rule
    dataset_factory: Any
    labels: tuple[str, ...] = ("accept",)
    input_id: str | None = None
    metrics: bool = False
    max_new_samples: int = 100_000
    _session: FilterExecutionSession = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.rule, _Rule):
            raise TypeError("rule must be a FilterRule.")
        if not callable(self.dataset_factory):
            raise TypeError("dataset_factory must be callable.")
        if not isinstance(self.labels, tuple) or not self.labels:
            raise ValueError("decision labels must be a non-empty tuple.")
        if any(not isinstance(label, str) or not label for label in self.labels):
            raise ValueError("decision labels must contain non-empty strings.")
        if self.input_id is not None and (
            not isinstance(self.input_id, str) or not self.input_id
        ):
            raise ValueError("input_id must be non-empty or None.")
        if type(self.metrics) is not bool:
            raise TypeError("metrics must be a boolean.")
        if isinstance(self.max_new_samples, bool) or not isinstance(
            self.max_new_samples,
            int,
        ):
            raise TypeError("max_new_samples must be an integer.")
        if self.max_new_samples <= 0:
            raise ValueError("max_new_samples must be positive.")
        self._session = FilterExecutionSession(self.rule)

    def select(self, *labels: FilterLabel) -> DecisionView:
        """Return another terminal label selection over the same decisions."""

        return DecisionView(
            rule=self.rule,
            dataset_factory=self.dataset_factory,
            labels=normalized_labels(labels),
            input_id=self.input_id,
            metrics=self.metrics,
            max_new_samples=self.max_new_samples,
        )

    def status(self) -> DecisionStatus:
        """Inspect published per-segment decisions without running the rule."""

        source, universe = _source(self.dataset_factory())
        try:
            segments = _segments(
                universe,
                input_id=self.input_id,
                max_new_samples=self.max_new_samples,
            )
            catalog = _load_decision_catalog(
                universe,
                self.rule,
                input_id=self.input_id,
                metrics=self.metrics,
                max_new_samples=self.max_new_samples,
                missing_ok=True,
            )
            entries = () if catalog is None else catalog.entries
            _validate_catalog_prefix(
                entries,
                segments,
                rule=self.rule,
                input_id=self.input_id,
            )
            return DecisionStatus(
                expected_samples=len(universe),
                completed_samples=_covered_samples(entries),
            )
        finally:
            _close(source)

    def produce(
        self,
        **kwargs: Unpack[FilterApplyKwargs],
    ) -> DecisionStatus:
        """Publish decisions for at most the next missing committed window."""

        source, universe = _source(self.dataset_factory())
        try:
            segments = _segments(
                universe,
                input_id=self.input_id,
                max_new_samples=self.max_new_samples,
            )
            catalog = _load_decision_catalog(
                universe,
                self.rule,
                input_id=self.input_id,
                metrics=self.metrics,
                max_new_samples=self.max_new_samples,
                missing_ok=True,
            )
            entries = () if catalog is None else catalog.entries
            _validate_catalog_prefix(
                entries,
                segments,
                rule=self.rule,
                input_id=self.input_id,
            )
            catalog = _decision_catalog(
                universe,
                self.rule,
                input_id=self.input_id,
                metrics=self.metrics,
                max_new_samples=self.max_new_samples,
                entries=entries,
            )
            while len(catalog.entries) < len(segments):
                target = segments[len(catalog.entries)]
                ready = _ready_generation(
                    target,
                    self.rule,
                    input_id=self.input_id,
                    metrics=self.metrics,
                )
                if ready is None:
                    break
                try:
                    entry = _catalog_entry(
                        target,
                        ready.path,
                        _partition_counts(ready.path),
                    )
                finally:
                    ready.lease.close()
                catalog = _publish_decision_entry(catalog, entry)
            if len(catalog.entries) < len(segments):
                target = segments[len(catalog.entries)]
                options = apply_options(kwargs)
                applied = apply_filter(
                    self._session.rule,
                    input_id=_segment_input_id(self.input_id, target),
                    metrics=self.metrics,
                    device=options["device"],
                    batch_size=options["batch_size"],
                    num_workers=options["num_workers"],
                    prefetch_factor=options["prefetch_factor"],
                    commit_samples=options["commit_samples"],
                    max_shard_samples=options["max_shard_samples"],
                    write_workers=options["write_workers"],
                    write_prefetch=options["write_prefetch"],
                    worker_timeout=options["worker_timeout"],
                    runtime=options["runtime"],
                    rebuild=options["rebuild"],
                    dataset_factory=_OpenedDatasetFactory(target.dataset),
                    allow_logical=True,
                )
                try:
                    entry = _catalog_entry(
                        target,
                        applied.generation.path,
                        {
                            label: len(indexes)
                            for label, indexes in applied.partitions.items()
                        },
                    )
                    catalog = _publish_decision_entry(catalog, entry)
                finally:
                    applied.generation.lease.close()
            return DecisionStatus(
                expected_samples=len(universe),
                completed_samples=_covered_samples(catalog.entries),
            )
        finally:
            _close(source)

    def open(self) -> SelectionView:
        """Open the fixed decision prefix and apply the configured labels.

        This fixed view returns a ``SelectionView`` that pins the
        longest contiguous published decision prefix visible at this call. It
        never grows; reopen (or call ``open_live()``) to observe newer
        publications.
        """

        source, universe = _source(self.dataset_factory())
        if live_selection(source) is not None:
            _close(source)
            raise TypeError(
                "DecisionView.open() requires a fixed source selection; use "
                "open_live() with a live source."
            )
        segments = _segments(
            universe,
            input_id=self.input_id,
            max_new_samples=self.max_new_samples,
        )
        try:
            catalog = _load_decision_catalog(
                universe,
                self.rule,
                input_id=self.input_id,
                metrics=self.metrics,
                max_new_samples=self.max_new_samples,
                missing_ok=True,
            )
            entries = () if catalog is None else catalog.entries
            _validate_catalog_prefix(
                entries,
                segments,
                rule=self.rule,
                input_id=self.input_id,
            )
            covered_samples = _covered_samples(entries)
            if segments and covered_samples == 0:
                raise FileNotFoundError(
                    f"No decision prefix is published for filter {self.rule.name!r}."
                )
            decision_universe = (
                source.universe
                if isinstance(source, SelectionView)
                else DatasetUniverse(universe)
            )
            selection = _DecisionSelection(
                universe=decision_universe,
                entries=entries,
                labels=self.labels,
                covered_samples=covered_samples,
            )
            if isinstance(source, SelectionView):
                return source.select(selection)
            return SelectionView(selection.universe, (selection,))
        except BaseException:
            _close(source)
            raise

    def open_live(
        self,
        *,
        timeout: float | None = None,
        poll_interval: float = 0.1,
    ) -> LiveDecisionView:
        """Open a growing decision prefix and apply the configured labels.

        This is the live view: the returned ``LiveDecisionView`` re-checks the
        source segment prefix and published decisions before each access. A
        growing source can append segments until it seals. ``len()`` returns the
        current published selection count without blocking; indexing past it
        emits a ``RuntimeWarning`` and blocks until the producer publishes that
        position (``timeout`` raises on expiry).
        """

        return LiveDecisionView(
            dataset_factory=self.dataset_factory,
            rule=self.rule,
            labels=self.labels,
            input_id=self.input_id,
            metrics=self.metrics,
            max_new_samples=self.max_new_samples,
            timeout=timeout,
            poll_interval=poll_interval,
        )


@dataclass(frozen=True)
class _OpenedDatasetFactory:
    dataset: MapStyleABC

    def __call__(self) -> MapStyleABC:
        return self.dataset


@dataclass(frozen=True)
class _SegmentWindow(MapStyleABC):
    """Read one immutable local range without owning the underlying dataset."""

    dataset: MapStyleABC
    start: int
    sample_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, MapStyleABC):
            raise TypeError("segment window dataset must be a MapStyleABC.")
        if not isinstance(self.dataset, SampleIdentity):
            raise TypeError("segment window dataset must provide sample_id().")
        if isinstance(self.start, bool) or not isinstance(self.start, int):
            raise TypeError("segment window start must be an integer.")
        if self.start < 0:
            raise ValueError("segment window start must be non-negative.")
        if isinstance(self.sample_count, bool) or not isinstance(
            self.sample_count,
            int,
        ):
            raise TypeError("segment window sample_count must be an integer.")
        if self.sample_count <= 0:
            raise ValueError("segment window sample_count must be positive.")
        if self.start + self.sample_count > len(self.dataset):
            raise ValueError("segment window exceeds the dataset length.")

    def __len__(self) -> int:
        return self.sample_count

    def __getitem__(self, index: int) -> Sample:
        return self.dataset[self.start + _position(index, len(self))]

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        local = tuple(self.start + _position(index, len(self)) for index in indexes)
        getitems = getattr(self.dataset, "__getitems__", None)
        if callable(getitems):
            values = getitems(local)
            if not isinstance(values, Sequence):
                raise TypeError("segment window batch read must return a sequence.")
            if len(values) != len(local):
                raise ValueError("segment window batch read returned the wrong count.")
            return list(cast(Sequence[Sample], values))
        return [self.dataset[index] for index in local]

    def sample_id(self, index: int) -> str:
        identity = cast(SampleIdentity, self.dataset)
        value = identity.sample_id(self.start + _position(index, len(self)))
        if not isinstance(value, str) or not value:
            raise ValueError("segment window sample_id() must be non-empty.")
        return value

    def global_index(self, index: int) -> int:
        return _position(index, len(self))

    def cost_row(self, index: int) -> Any:
        return self.dataset.cost_row(self.start + _position(index, len(self)))


class _DecisionIndex:
    """Lazy catalog index with bounded loaded decision segments."""

    def __init__(
        self,
        entries: Sequence[_DecisionCatalogEntry],
        labels: Sequence[str],
    ) -> None:
        self._entries: tuple[_DecisionCatalogEntry, ...] = ()
        self._labels = tuple(labels)
        self._segment_stops: tuple[int, ...] = ()
        self._selected_stops: tuple[int, ...] = ()
        self._cache: OrderedDict[int, tuple[int, ...]] = OrderedDict()
        self._lock = Lock()
        self.update(entries)

    @property
    def covered_samples(self) -> int:
        return 0 if not self._entries else self._entries[-1].stop

    def update(self, entries: Sequence[_DecisionCatalogEntry]) -> None:
        values = tuple(entries)
        if values[: len(self._entries)] != self._entries:
            raise ValueError("Decision catalog prefix changed between reads.")
        selected = 0
        stops: list[int] = []
        for entry in values:
            selected += entry.selected_count(self._labels)
            stops.append(selected)
        self._entries = values
        self._segment_stops = tuple(entry.stop for entry in values)
        self._selected_stops = tuple(stops)

    def contains(self, universe_index: int) -> bool:
        entry_index = bisect_left(self._segment_stops, universe_index + 1)
        entry = self._entries[entry_index]
        local = universe_index - entry.start
        indices = self._indices(entry_index)
        offset = bisect_left(indices, local)
        return offset < len(indices) and indices[offset] == local

    def selected_index(self, position: int) -> int:
        logical = _position(position, len(self))
        entry_index = bisect_left(self._selected_stops, logical + 1)
        previous = 0 if entry_index == 0 else self._selected_stops[entry_index - 1]
        entry = self._entries[entry_index]
        return entry.start + self._indices(entry_index)[logical - previous]

    def __len__(self) -> int:
        return 0 if not self._selected_stops else self._selected_stops[-1]

    def _indices(self, entry_index: int) -> tuple[int, ...]:
        with self._lock:
            cached = self._cache.get(entry_index)
            if cached is not None:
                self._cache.move_to_end(entry_index)
                return cached
            entry = self._entries[entry_index]
            generation = lease_filter_generation(_generation_path(entry))
            try:
                partitions = read_partitions(generation.path)
                values = tuple(selected_index(partitions, self._labels))
            finally:
                generation.lease.close()
            expected = entry.selected_count(self._labels)
            if len(values) != expected:
                raise ValueError(
                    "Decision catalog label counts do not match the filter generation."
                )
            self._cache[entry_index] = values
            while len(self._cache) > _MAX_CACHED_DECISION_SEGMENTS:
                self._cache.popitem(last=False)
            return values


class _DecisionSelection:
    def __init__(
        self,
        *,
        universe: DatasetUniverse,
        entries: Sequence[_DecisionCatalogEntry],
        labels: Sequence[str],
        covered_samples: int,
    ) -> None:
        if not isinstance(universe, DatasetUniverse):
            raise TypeError("decision universe must be a DatasetUniverse.")
        if covered_samples < 0 or covered_samples > len(universe):
            raise ValueError("decision covered_samples is outside the universe.")
        self.universe = universe
        self.covered_samples = covered_samples
        self._index = _DecisionIndex(entries, labels)
        if self._index.covered_samples != covered_samples:
            raise ValueError("decision catalog coverage does not match its selection.")

    def contains(self, universe_index: int) -> bool:
        position = _position(universe_index, len(self.universe))
        if position >= self.covered_samples:
            return False
        return self._index.contains(position)

    @property
    def sealed(self) -> bool:
        return self.covered_samples == len(self.universe)

    def selected_index(self, position: int) -> int:
        return self._index.selected_index(position)

    def __len__(self) -> int:
        return len(self._index)

    def rebase(self, universe: DatasetUniverse) -> Selection:
        return rebase_selection(self, universe)

    def close(self) -> None:
        pass


class _LiveDecisionSelection:
    """Published decision membership over one complete growing universe."""

    def __init__(
        self,
        *,
        universe: DatasetUniverse,
        decision_input: MapStyleABC,
        rule: _Rule,
        labels: tuple[str, ...],
        input_id: str | None,
        metrics: bool,
        max_new_samples: int,
        timeout: float | None,
        poll_interval: float,
    ) -> None:
        self._universe = universe
        self._decision_input = decision_input
        self._rule = rule
        self._labels = labels
        self._input_id = input_id
        self._metrics = metrics
        self._max_new_samples = max_new_samples
        self._timeout = timeout
        self._poll_interval = poll_interval
        self._segments: tuple[DatasetSegment, ...] = ()
        self._entries: tuple[_DecisionCatalogEntry, ...] = ()
        self._index = _DecisionIndex((), labels)
        self._covered = 0
        self._sealed = False
        self._closed = False
        self._lock = Lock()
        self._refresh()

    @property
    def universe(self) -> DatasetUniverse:
        return self._universe

    def _refresh(self) -> None:
        if self._sealed or self._closed:
            return
        with self._lock:
            if self._sealed or self._closed:
                return
            segments = _segments(
                self._decision_input,
                input_id=self._input_id,
                max_new_samples=self._max_new_samples,
            )
            _validate_segment_prefix(self._segments, segments)
            self._segments = segments
            catalog = _load_decision_catalog(
                self._decision_input,
                self._rule,
                input_id=self._input_id,
                metrics=self._metrics,
                max_new_samples=self._max_new_samples,
                missing_ok=True,
            )
            entries = () if catalog is None else catalog.entries
            _validate_catalog_prefix(
                entries,
                self._segments,
                rule=self._rule,
                input_id=self._input_id,
            )
            if entries[: len(self._entries)] != self._entries:
                raise ValueError("Decision catalog prefix changed between reads.")
            self._entries = entries
            self._index.update(entries)
            self._covered = self._index.covered_samples
            self._sealed = (
                _source_is_sealed(self._decision_input)
                and self._covered == len(self._universe)
            )

    def contains(self, universe_index: int) -> bool | None:
        self._ensure_open()
        position = operator.index(universe_index)
        if 0 <= position < self._covered:
            return self._index.contains(position)
        position = _position(position, len(self.universe))
        self._refresh()
        if position >= self._covered:
            return None
        return self._index.contains(position)

    def wait_decision(self, universe_index: int) -> bool:
        position = _position(universe_index, len(self.universe))
        deadline = None if self._timeout is None else time.monotonic() + self._timeout
        while True:
            state = self.contains(position)
            if state is not None:
                return state
            if self.sealed:
                raise IndexError(
                    f"Decision selection is sealed before universe index {position}."
                )
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Decision selection did not resolve universe index {position} "
                    "within timeout."
                )
            time.sleep(self._poll_interval)

    def wait_complete(self) -> None:
        deadline = None if self._timeout is None else time.monotonic() + self._timeout
        while not self.sealed:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Decision selection did not seal within timeout.")
            time.sleep(self._poll_interval)

    def selected_index(self, position: int) -> int:
        return self._index.selected_index(position)

    def __len__(self) -> int:
        self._ensure_open()
        self._refresh()
        return len(self._index)

    def rebase(self, universe: DatasetUniverse) -> Selection:
        return rebase_selection(self, universe)

    @property
    def sealed(self) -> bool:
        self._ensure_open()
        self._refresh()
        return self._sealed

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Live decision selection is closed.")


class LiveDecisionView(MapStyleABC):
    """A growing decision view over an append-only source universe.

    Re-checks source segments and published decisions before each access, then
    appends newly published selections without replaying old ones. ``len()``
    returns the current published selection count without blocking. Indexing
    past the published watermark emits a ``RuntimeWarning`` and blocks until
    the producer publishes that position; a still-missing position after the
    source seals and decisions fully cover it raises ``IndexError``.
    """

    def __init__(
        self,
        *,
        dataset_factory: Any,
        rule: _Rule,
        labels: tuple[str, ...],
        input_id: str | None,
        metrics: bool,
        max_new_samples: int,
        timeout: float | None = None,
        poll_interval: float = 0.1,
    ) -> None:
        source, decision_input = _source(dataset_factory())
        source_resource: object = source
        decision: _LiveDecisionSelection | None = None
        try:
            source_live = live_selection(source)
            if source_live is not None and not isinstance(
                source_live,
                _LiveSelectionView,
            ):
                raise TypeError("live selection reader returned an invalid view.")
            if isinstance(source, SelectionView):
                universe = source.universe
                upstream: tuple[Selection, ...] = (source,)
            elif source_live is not None:
                universe = source_live.universe
                upstream = (source_live,)
            else:
                universe = DatasetUniverse(decision_input)
                upstream = ()
                source_resource = universe
            decision = _LiveDecisionSelection(
                universe=universe,
                decision_input=decision_input,
                rule=rule,
                labels=labels,
                input_id=input_id,
                metrics=metrics,
                max_new_samples=max_new_samples,
                timeout=timeout,
                poll_interval=poll_interval,
            )
            self._view = _LiveSelectionView(
                universe,
                upstream + (decision,),
                resources=(source_resource, decision),
                timeout=timeout,
                poll_interval=poll_interval,
            )
        except BaseException:
            _close(decision)
            _close(source_resource)
            raise

    def _live_selection_view(self) -> _LiveSelectionView:
        return self._view

    def wait_until(self, count: int, *, timeout: float | None = None) -> None:
        self._view.wait_until(count, timeout=timeout)

    def __len__(self) -> int:
        return len(self._view)

    def __getitem__(self, index: int) -> Sample:
        return self._view[index]

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        return self._view.__getitems__(indexes)

    def sample_id(self, index: int) -> str:
        return self._view.sample_id(index)

    def global_index(self, index: int) -> int:
        return self._view.global_index(index)

    def cost_row(self, index: int) -> Any:
        return self._view.cost_row(index)

    def universe_id(self) -> str | None:
        return self._view.universe_id()

    @property
    def sealed(self) -> bool:
        return self._view.sealed

    def close(self) -> None:
        self._view.close()

    def __enter__(self) -> LiveDecisionView:
        self._view.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._view.__exit__(exc_type, exc, traceback)


def _source(dataset: object) -> tuple[MapStyleABC, MapStyleABC]:
    if isinstance(dataset, SelectionView):
        return dataset, dataset.universe.dataset
    selected = live_selection(dataset)
    if selected is not None:
        if not isinstance(selected, _LiveSelectionView):
            raise TypeError("live selection reader returned an invalid view.")
        if not isinstance(dataset, MapStyleABC):
            raise TypeError("live selection readers must be map-style datasets.")
        return dataset, selected.universe.dataset
    if not isinstance(dataset, MapStyleABC):
        raise TypeError("decision inputs require a map-style dataset.")
    return dataset, dataset


def _segments(
    dataset: MapStyleABC,
    *,
    input_id: str | None,
    max_new_samples: int,
) -> tuple[DatasetSegment, ...]:
    identity = _dataset_segment_id(dataset, input_id=input_id)
    source = owned_dataset_segments(
        dataset,
        fallback_segment_id=identity,
    )
    output: list[DatasetSegment] = []
    for segment in source:
        if segment.sample_count <= max_new_samples:
            output.append(segment)
            continue
        local_start = 0
        while local_start < segment.sample_count:
            count = min(max_new_samples, segment.sample_count - local_start)
            output.append(
                DatasetSegment(
                    segment_id=_window_segment_id(segment, local_start, count),
                    start=segment.start + local_start,
                    sample_count=count,
                    dataset=_SegmentWindow(segment.dataset, local_start, count),
                )
            )
            local_start += count
    return tuple(output)


def _validate_segment_prefix(
    previous: Sequence[DatasetSegment],
    current: Sequence[DatasetSegment],
) -> None:
    if len(current) < len(previous):
        raise ValueError("Decision source segment prefix changed between reads.")
    for old, new in zip(previous, current):
        if (
            old.segment_id != new.segment_id
            or old.start != new.start
            or old.sample_count != new.sample_count
        ):
            raise ValueError("Decision source segment prefix changed between reads.")


def _source_is_sealed(dataset: MapStyleABC) -> bool:
    if not isinstance(dataset, GrowingSegmentPartitioned):
        return True
    follows_growth = dataset.follows_segment_growth
    if type(follows_growth) is not bool:
        raise TypeError("source follows_segment_growth must be a boolean.")
    if not follows_growth:
        return True
    sealed = dataset.sealed
    if type(sealed) is not bool:
        raise TypeError("growing source sealed must be a boolean.")
    return sealed


def _window_segment_id(
    segment: DatasetSegment,
    local_start: int,
    sample_count: int,
) -> str:
    payload = json.dumps(
        {
            "schema": "anydataset-decision-window-v2",
            "segment_id": segment.segment_id,
            "segment_samples": segment.sample_count,
            "start": local_start,
            "sample_count": sample_count,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return f"decision-window-v2:{hashlib.sha256(payload).hexdigest()}"


def _dataset_segment_id(dataset: MapStyleABC, *, input_id: str | None) -> str:
    identity = getattr(dataset, "universe_id", None)
    value = identity() if callable(identity) else None
    if value is None:
        value = input_id
    if value is None:
        payload = {
            "type": f"{type(dataset).__module__}.{type(dataset).__qualname__}",
            "sample_count": len(dataset),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        value = f"logical:{hashlib.sha256(encoded).hexdigest()}"
    if not isinstance(value, str) or not value:
        raise ValueError("decision input universe_id must be non-empty or None.")
    return value


def _segment_input_id(base: str | None, segment: DatasetSegment) -> str:
    payload = json.dumps(
        {
            "schema": "anydataset-decision-segment-v2",
            "base": base,
            "segment_id": segment.segment_id,
            "sample_count": segment.sample_count,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return f"decision-segment-v2:{hashlib.sha256(payload).hexdigest()}"


def _ready_generation(
    segment: DatasetSegment,
    rule: _Rule,
    *,
    input_id: str | None,
    metrics: bool,
) -> FilterGeneration | None:
    resolved_input_id = _segment_input_id(input_id, segment)
    identity = filter_identity(segment.dataset, input_id=resolved_input_id)
    expected = metadata(identity, segment.sample_count, rule)
    generation, _reason = ready_filter_generation(
        filter_path(rule, identity),
        expected,
        metrics=metrics,
    )
    return generation


def _decision_catalog(
    dataset: MapStyleABC,
    rule: _Rule,
    *,
    input_id: str | None,
    metrics: bool,
    max_new_samples: int,
    entries: Sequence[_DecisionCatalogEntry],
) -> _DecisionCatalog:
    contract = _decision_contract(
        dataset,
        rule,
        input_id=input_id,
        metrics=metrics,
        max_new_samples=max_new_samples,
    )
    payload = json.dumps(
        contract,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    key = hashlib.sha256(payload).hexdigest()[:24]
    path = anydataset_home() / "cache" / "decisions" / key / _DECISION_CATALOG_FILENAME
    return _DecisionCatalog(path, contract, tuple(entries))


def _load_decision_catalog(
    dataset: MapStyleABC,
    rule: _Rule,
    *,
    input_id: str | None,
    metrics: bool,
    max_new_samples: int,
    missing_ok: bool,
) -> _DecisionCatalog | None:
    expected = _decision_catalog(
        dataset,
        rule,
        input_id=input_id,
        metrics=metrics,
        max_new_samples=max_new_samples,
        entries=(),
    )
    if not expected.path.is_file():
        if missing_ok:
            return None
        raise FileNotFoundError(expected.path)
    return _read_decision_catalog(expected.path, expected.contract)


def _read_decision_catalog(
    path: Path,
    expected_contract: Mapping[str, Any],
) -> _DecisionCatalog:
    value = read_json(path)
    if not isinstance(value, Mapping):
        raise TypeError("Decision catalog must be a mapping.")
    if set(value) != {"schema_version", "contract", "entries"}:
        raise ValueError("Decision catalog fields do not match schema v1.")
    if value["schema_version"] != _DECISION_CATALOG_SCHEMA_VERSION:
        raise ValueError("Unsupported decision catalog schema_version.")
    contract = value["contract"]
    if not isinstance(contract, Mapping) or dict(contract) != dict(expected_contract):
        raise ValueError("Decision catalog contract does not match this decision view.")
    raw_entries = value["entries"]
    if not isinstance(raw_entries, list):
        raise TypeError("Decision catalog entries must be a list.")
    entries: list[_DecisionCatalogEntry] = []
    start = 0
    segment_ids: set[str] = set()
    for revision, raw in enumerate(raw_entries):
        entry = _decision_catalog_entry(raw, revision=revision, start=start)
        if entry.segment_id in segment_ids:
            raise ValueError("Decision catalog segment ids must be unique.")
        segment_ids.add(entry.segment_id)
        entries.append(entry)
        start = entry.stop
    return _DecisionCatalog(path, dict(contract), tuple(entries))


def _decision_catalog_entry(
    value: object,
    *,
    revision: int,
    start: int,
) -> _DecisionCatalogEntry:
    if not isinstance(value, Mapping) or set(value) != {
        "revision",
        "segment_id",
        "start",
        "sample_count",
        "identity_key",
        "rule_key",
        "generation",
        "counts",
    }:
        raise ValueError("Decision catalog entry fields are invalid.")
    stored_revision = _catalog_integer(value["revision"], "revision", minimum=0)
    stored_start = _catalog_integer(value["start"], "start", minimum=0)
    sample_count = _catalog_integer(
        value["sample_count"],
        "sample_count",
        minimum=1,
    )
    if stored_revision != revision or stored_start != start:
        raise ValueError("Decision catalog entries must form a dense prefix.")
    segment_id = _catalog_string(value["segment_id"], "segment_id")
    identity_key = _catalog_digest(value["identity_key"], "identity_key", length=16)
    rule_key = _catalog_digest(value["rule_key"], "rule_key", length=16)
    generation = _catalog_digest(value["generation"], "generation", length=32)
    raw_counts = value["counts"]
    if not isinstance(raw_counts, Mapping):
        raise TypeError("Decision catalog counts must be a mapping.")
    counts: list[tuple[str, int]] = []
    for label, count in raw_counts.items():
        if not isinstance(label, str) or not label:
            raise ValueError("Decision catalog labels must be non-empty strings.")
        counts.append((label, _catalog_integer(count, f"count {label!r}", minimum=0)))
    if sum(count for _label, count in counts) != sample_count:
        raise ValueError("Decision catalog counts must cover every segment sample.")
    return _DecisionCatalogEntry(
        revision=revision,
        segment_id=segment_id,
        start=start,
        sample_count=sample_count,
        identity_key=identity_key,
        rule_key=rule_key,
        generation=generation,
        counts=tuple(sorted(counts)),
    )


def _decision_contract(
    dataset: MapStyleABC,
    rule: _Rule,
    *,
    input_id: str | None,
    metrics: bool,
    max_new_samples: int,
) -> dict[str, Any]:
    return {
        "source": {
            "type": f"{type(dataset).__module__}.{type(dataset).__qualname__}",
            "catalog_id": _decision_source_id(dataset, input_id=input_id),
            "input_id": input_id,
        },
        "rule": rule_identity(
            rule.name,
            rule.rule_id,
            rule.version,
            rule.content_id,
        ),
        "rule_key": rule_cache_key(
            rule.name,
            rule.rule_id,
            rule.version,
            rule.content_id,
        ),
        "metrics": metrics,
        "max_new_samples": max_new_samples,
    }


def _decision_source_id(dataset: MapStyleABC, *, input_id: str | None) -> str:
    catalog_identity = getattr(dataset, "segment_catalog_id", None)
    value = catalog_identity() if callable(catalog_identity) else None
    if value is None:
        value = input_id
    if value is None:
        universe_identity = getattr(dataset, "universe_id", None)
        value = universe_identity() if callable(universe_identity) else None
    if value is None:
        value = _dataset_segment_id(dataset, input_id=input_id)
    if not isinstance(value, str) or not value:
        raise ValueError("decision catalog identity must be non-empty.")
    return value


def _catalog_entry(
    segment: DatasetSegment,
    generation_path: Path,
    counts: Mapping[str, int],
) -> _DecisionCatalogEntry:
    path = Path(generation_path)
    if path.parent.name != "generations":
        raise ValueError("decision generation path is not a filter generation.")
    generation = _catalog_digest(path.name, "generation", length=32)
    rule_root = path.parent.parent
    identity_root = rule_root.parent
    normalized: list[tuple[str, int]] = []
    for label, count in counts.items():
        if not isinstance(label, str) or not label:
            raise ValueError("decision labels must be non-empty strings.")
        normalized.append((label, _catalog_integer(count, f"count {label!r}", minimum=0)))
    if sum(count for _label, count in normalized) != segment.sample_count:
        raise ValueError("filter partition counts do not cover the decision segment.")
    return _DecisionCatalogEntry(
        revision=-1,
        segment_id=segment.segment_id,
        start=segment.start,
        sample_count=segment.sample_count,
        identity_key=_catalog_digest(identity_root.name, "identity_key", length=16),
        rule_key=_catalog_digest(rule_root.name, "rule_key", length=16),
        generation=generation,
        counts=tuple(sorted(normalized)),
    )


def _publish_decision_entry(
    catalog: _DecisionCatalog,
    entry: _DecisionCatalogEntry,
) -> _DecisionCatalog:
    root = catalog.path.parent
    with FileLock(
        root / _DECISION_CATALOG_LOCK_FILENAME,
        wait_timeout=_CATALOG_LOCK_TIMEOUT,
        poll_interval=_CATALOG_LOCK_POLL,
    ):
        if catalog.path.is_file():
            current = _read_decision_catalog(catalog.path, catalog.contract)
        else:
            current = _DecisionCatalog(catalog.path, catalog.contract, ())
        covered = _covered_samples(current.entries)
        if entry.start < covered:
            existing = next(
                (item for item in current.entries if item.start == entry.start),
                None,
            )
            if existing is not None and existing == _DecisionCatalogEntry(
                revision=existing.revision,
                segment_id=entry.segment_id,
                start=entry.start,
                sample_count=entry.sample_count,
                identity_key=entry.identity_key,
                rule_key=entry.rule_key,
                generation=entry.generation,
                counts=entry.counts,
            ):
                return current
            raise ValueError("Decision catalog publication conflicts with its prefix.")
        if entry.start != covered:
            raise ValueError("Decision catalog publication is not the next dense segment.")
        published = _DecisionCatalogEntry(
            revision=len(current.entries),
            segment_id=entry.segment_id,
            start=entry.start,
            sample_count=entry.sample_count,
            identity_key=entry.identity_key,
            rule_key=entry.rule_key,
            generation=entry.generation,
            counts=entry.counts,
        )
        retain_filter_generation(_generation_path(published))
        updated = _DecisionCatalog(
            current.path,
            current.contract,
            current.entries + (published,),
        )
        root.mkdir(parents=True, exist_ok=True)
        write_json(updated.path, _decision_catalog_dict(updated))
        return updated


def _decision_catalog_dict(catalog: _DecisionCatalog) -> dict[str, Any]:
    return {
        "schema_version": _DECISION_CATALOG_SCHEMA_VERSION,
        "contract": dict(catalog.contract),
        "entries": [
            {
                "revision": entry.revision,
                "segment_id": entry.segment_id,
                "start": entry.start,
                "sample_count": entry.sample_count,
                "identity_key": entry.identity_key,
                "rule_key": entry.rule_key,
                "generation": entry.generation,
                "counts": dict(entry.counts),
            }
            for entry in catalog.entries
        ],
    }


def _generation_path(entry: _DecisionCatalogEntry) -> Path:
    return (
        anydataset_home()
        / "cache"
        / "filters"
        / entry.identity_key
        / entry.rule_key
        / "generations"
        / entry.generation
    )


def _partition_counts(path: Path) -> dict[str, int]:
    return {label: len(indices) for label, indices in read_partitions(path).items()}


def _validate_catalog_prefix(
    entries: Sequence[_DecisionCatalogEntry],
    segments: Sequence[DatasetSegment],
    *,
    rule: _Rule,
    input_id: str | None,
) -> None:
    if len(entries) > len(segments):
        raise ValueError("Decision catalog exceeds the source segment prefix.")
    for entry, segment in zip(entries, segments):
        identity = filter_identity(
            segment.dataset,
            input_id=_segment_input_id(input_id, segment),
        )
        if (
            entry.segment_id != segment.segment_id
            or entry.start != segment.start
            or entry.sample_count != segment.sample_count
            or entry.identity_key != filter_identity_key(identity)
            or entry.rule_key
            != rule_cache_key(
                rule.name,
                rule.rule_id,
                rule.version,
                rule.content_id,
            )
        ):
            raise ValueError("Decision catalog prefix changed between reads.")


def _covered_samples(entries: Sequence[_DecisionCatalogEntry]) -> int:
    return 0 if not entries else entries[-1].stop


def _catalog_integer(value: object, name: str, *, minimum: int) -> int:
    if type(value) is not int:
        raise TypeError(f"Decision catalog {name} must be an integer.")
    if value < minimum:
        raise ValueError(f"Decision catalog {name} must be at least {minimum}.")
    return value


def _catalog_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"Decision catalog {name} must be a non-empty string.")
    return value


def _catalog_digest(value: object, name: str, *, length: int) -> str:
    output = _catalog_string(value, name)
    if len(output) != length or any(character not in "0123456789abcdef" for character in output):
        raise ValueError(f"Decision catalog {name} is invalid.")
    return output


def _position(index: int, length: int) -> int:
    position = operator.index(index)
    if position < 0:
        position += length
    if position < 0 or position >= length:
        raise IndexError("decision selection index out of range")
    return position


def _close(dataset: object) -> None:
    close = getattr(dataset, "close", None)
    if callable(close):
        close()


__all__ = ["DecisionStatus", "DecisionView"]
