"""Internal helpers for composing cached filter partitions."""

from __future__ import annotations

import operator
import os
import time
from bisect import bisect_left
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from threading import Lock
from typing import cast

from ..dataset._segment import DatasetSegment
from ..dataset.abc import MapStyleABC
from ..dataset.universe import DatasetUniverse
from ..dataset.view import Selection, rebase_selection
from ._catalog import (
    _DecisionCatalogEntry,
    _covered_samples,
    _generation_path,
    _load_decision_catalog,
    _load_referenced_complete_generation,
    _load_referenced_decision_catalog,
    _position,
    _segments,
    _source_is_sealed,
    _validate_catalog_prefix,
    _validate_referenced_catalog,
    _validate_segment_prefix,
)
from .cache.generations import FilterGeneration, lease_filter_generation
from .cache.storage import merged_index, read_partitions
from .types import _Index, _Rule


_MAX_CACHED_DECISION_SEGMENTS = 8


def selected_index(
    partitions: Mapping[str, _Index],
    labels: Sequence[str],
) -> _Index:
    indexes = tuple(partitions[key] for key in labels if key in partitions)
    if len(indexes) == 1:
        return indexes[0]
    return merged_index(indexes)


class _DecisionIndex:
    """Lazy catalog index with bounded loaded decision segments."""

    def __init__(
        self,
        entries: Sequence[_DecisionCatalogEntry],
        labels: Sequence[str],
        *,
        covered_samples: int | None = None,
    ) -> None:
        self._entries: tuple[_DecisionCatalogEntry, ...] = ()
        self._labels = tuple(labels)
        if covered_samples is not None and (
            isinstance(covered_samples, bool)
            or not isinstance(covered_samples, int)
            or covered_samples < 0
        ):
            raise ValueError("decision index covered_samples must be non-negative.")
        self._covered_samples = covered_samples
        self._segment_stops: tuple[int, ...] = ()
        self._selected_stops: tuple[int, ...] = ()
        self._cache: OrderedDict[int, tuple[int, ...]] = OrderedDict()
        self._pid = os.getpid()
        self._lock = Lock()
        self.update(entries)

    def __getstate__(self) -> dict[str, object]:
        self._reset_after_fork()
        return {
            "entries": self._entries,
            "labels": self._labels,
            "covered_samples": self._covered_samples,
        }

    def __setstate__(self, state: object) -> None:
        if not isinstance(state, dict) or set(state) != {
            "entries",
            "labels",
            "covered_samples",
        }:
            raise TypeError("Invalid decision index pickle state.")
        entries = state["entries"]
        labels = state["labels"]
        if not isinstance(entries, tuple) or not isinstance(labels, tuple):
            raise TypeError("Decision index pickle entries and labels must be tuples.")
        covered_samples = state["covered_samples"]
        if covered_samples is not None and type(covered_samples) is not int:
            raise TypeError(
                "Decision index pickle covered_samples must be an integer or None."
            )
        self.__init__(entries, labels, covered_samples=covered_samples)

    @property
    def covered_samples(self) -> int:
        if self._covered_samples is not None:
            return self._covered_samples
        return 0 if not self._entries else self._entries[-1].stop

    def update(self, entries: Sequence[_DecisionCatalogEntry]) -> None:
        values = tuple(entries)
        if values[: len(self._entries)] != self._entries:
            raise ValueError("Decision catalog prefix changed between reads.")
        available = 0 if not values else values[-1].stop
        covered = available if self._covered_samples is None else self._covered_samples
        if covered > available:
            raise ValueError("decision index coverage exceeds its catalog entries.")
        if self._covered_samples is not None:
            values = tuple(entry for entry in values if entry.start < covered)
        self._entries = values
        self._segment_stops = tuple(entry.stop for entry in values)
        selected = 0
        stops: list[int] = []
        for entry_index, entry in enumerate(values):
            if entry.stop <= covered:
                selected += entry.selected_count(self._labels)
            else:
                local_stop = covered - entry.start
                selected += bisect_left(self._indices(entry_index), local_stop)
            stops.append(selected)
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
        self._reset_after_fork()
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
            previous = -1
            for value in values:
                if type(value) is not int:
                    raise TypeError("Decision indexes must contain integers.")
                if value <= previous:
                    raise ValueError("Decision indexes must be strictly increasing.")
                if value < 0 or value >= entry.sample_count:
                    raise ValueError("Decision index exceeds its catalog window.")
                previous = value
            self._cache[entry_index] = values
            while len(self._cache) > _MAX_CACHED_DECISION_SEGMENTS:
                self._cache.popitem(last=False)
            return values

    def _reset_after_fork(self) -> None:
        pid = os.getpid()
        if pid == self._pid:
            return
        self._pid = pid
        self._cache = OrderedDict()
        self._lock = Lock()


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
        self._index = _DecisionIndex(
            entries,
            labels,
            covered_samples=covered_samples,
        )
        if self._index.covered_samples != covered_samples:
            raise ValueError("decision catalog coverage does not match its selection.")

    def contains(self, universe_index: int) -> bool:
        position = _position(universe_index, len(self.universe))
        if position >= self.covered_samples:
            return False
        return self._index.contains(position)

    @property
    def sealed(self) -> bool:
        return True

    def selected_index(self, position: int) -> int:
        return self._index.selected_index(position)

    def __len__(self) -> int:
        return len(self._index)

    def resolved_length(self) -> int:
        return len(self)

    def rebase(self, universe: DatasetUniverse) -> Selection:
        return rebase_selection(self, universe)

    def close(self) -> None:
        pass


class _CompleteGenerationSelection:
    """One existing complete filter generation mapped onto an aligned universe."""

    def __init__(
        self,
        *,
        universe: DatasetUniverse,
        sample_count: int,
        index: _Index,
        generation: FilterGeneration,
        follow: bool,
        timeout: float | None,
        poll_interval: float,
    ) -> None:
        self._universe = universe
        self._sample_count = sample_count
        self._index = index
        self._generation = generation
        self._follow = follow
        self._timeout = timeout
        self._poll_interval = poll_interval
        self._closed = False

    @property
    def universe(self) -> DatasetUniverse:
        return self._universe

    def contains(self, universe_index: int) -> bool | None:
        self._ensure_open()
        position = _position(universe_index, len(self.universe))
        if position >= self._covered():
            return None if self._follow else False
        offset = bisect_left(self._index, position)
        return offset < len(self._index) and self._index[offset] == position

    def selected_index(self, position: int) -> int:
        self._ensure_open()
        return self._index[_position(position, len(self))]

    def __len__(self) -> int:
        self._ensure_open()
        return bisect_left(self._index, self._covered())

    def resolved_length(self) -> int:
        return len(self)

    def rebase(self, universe: DatasetUniverse) -> Selection:
        return rebase_selection(self, universe)

    @property
    def sealed(self) -> bool:
        self._ensure_open()
        if not self._follow:
            return True
        source_sealed = getattr(self.universe.dataset, "sealed", True)
        if type(source_sealed) is not bool:
            raise TypeError("decision target sealed must be a boolean.")
        return source_sealed and len(self.universe) <= self._sample_count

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

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._generation.lease.close()

    def _covered(self) -> int:
        return min(len(self.universe), self._sample_count)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("decision selection is closed.")


def _complete_generation_selection(
    *,
    universe: DatasetUniverse,
    identity: Mapping[str, object],
    rule: _Rule,
    labels: tuple[str, ...],
    metrics: bool,
    follow: bool,
    timeout: float | None,
    poll_interval: float,
) -> Selection | None:
    complete = _load_referenced_complete_generation(
        identity,
        rule,
        metrics=metrics,
    )
    if complete is None:
        return None
    try:
        partitions = read_partitions(complete.generation.path)
        return _CompleteGenerationSelection(
            universe=universe,
            sample_count=complete.sample_count,
            index=selected_index(partitions, labels),
            generation=complete.generation,
            follow=follow,
            timeout=timeout,
            poll_interval=poll_interval,
        )
    except BaseException:
        complete.generation.lease.close()
        raise


class _ReferencedDecisionSelection:
    """Decision index mapped directly onto an aligned materialized universe."""

    def __init__(
        self,
        *,
        universe: DatasetUniverse,
        source: Mapping[str, str | None],
        rule: _Rule,
        labels: tuple[str, ...],
        metrics: bool,
        max_new_samples: int,
        follow: bool,
        timeout: float | None,
        poll_interval: float,
    ) -> None:
        if not isinstance(universe, DatasetUniverse):
            raise TypeError("decision universe must be a DatasetUniverse.")
        if not isinstance(source, Mapping):
            raise TypeError("decision source identity must be a mapping.")
        if type(follow) is not bool:
            raise TypeError("decision follow must be a boolean.")
        self._universe = universe
        self._source = dict(source)
        self._rule = rule
        self._labels = labels
        self._metrics = metrics
        self._max_new_samples = max_new_samples
        self._follow = follow
        self._timeout = timeout
        self._poll_interval = poll_interval
        self._entries: tuple[_DecisionCatalogEntry, ...] = ()
        self._index = _DecisionIndex((), labels, covered_samples=0)
        self._covered = 0
        self._loaded = False
        self._closed = False
        self._pid = os.getpid()
        self._lock = Lock()
        self._refresh()
        if not follow and len(universe) > 0 and self._covered == 0:
            raise FileNotFoundError(
                f"No decision prefix is published for filter {rule.name!r}."
            )

    @property
    def universe(self) -> DatasetUniverse:
        return self._universe

    def _refresh(self) -> None:
        self._reset_after_fork()
        if self._closed or (not self._follow and self._loaded):
            return
        with self._lock:
            if self._closed or (not self._follow and self._loaded):
                return
            catalog = _load_referenced_decision_catalog(
                self._source,
                self._rule,
                metrics=self._metrics,
                max_new_samples=self._max_new_samples,
                missing_ok=True,
            )
            available = () if catalog is None else catalog.entries
            if available[: len(self._entries)] != self._entries:
                raise ValueError("Decision catalog prefix changed between reads.")
            target_count = len(self.universe)
            covered = min(target_count, _covered_samples(available))
            entries = tuple(entry for entry in available if entry.start < covered)
            if entries == self._entries and covered == self._covered:
                self._loaded = True
                return
            _validate_referenced_catalog(
                entries[len(self._entries) :],
                self._rule,
                metrics=self._metrics,
                max_new_samples=self._max_new_samples,
            )
            self._entries = entries
            self._covered = covered
            self._index = _DecisionIndex(
                entries,
                self._labels,
                covered_samples=covered,
            )
            self._loaded = True

    def contains(self, universe_index: int) -> bool | None:
        self._ensure_open()
        position = _position(universe_index, len(self.universe))
        if self._follow:
            self._refresh()
        if position >= self._covered:
            return None if self._follow else False
        return self._index.contains(position)

    def selected_index(self, position: int) -> int:
        self._ensure_open()
        if self._follow:
            self._refresh()
        return self._index.selected_index(position)

    def __len__(self) -> int:
        self._ensure_open()
        if self._follow:
            self._refresh()
        return len(self._index)

    def resolved_length(self) -> int:
        return len(self)

    def rebase(self, universe: DatasetUniverse) -> Selection:
        return rebase_selection(self, universe)

    @property
    def sealed(self) -> bool:
        self._ensure_open()
        if not self._follow:
            return True
        self._refresh()
        source = self.universe.dataset
        source_sealed = getattr(source, "sealed", True)
        if type(source_sealed) is not bool:
            raise TypeError("decision target sealed must be a boolean.")
        return source_sealed and self._covered == len(self.universe)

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

    def close(self) -> None:
        self._closed = True

    def _ensure_open(self) -> None:
        self._reset_after_fork()
        if self._closed:
            raise RuntimeError("decision selection is closed.")

    def _reset_after_fork(self) -> None:
        pid = os.getpid()
        if pid == self._pid:
            return
        self._pid = pid
        self._lock = Lock()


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
        self._pid = os.getpid()
        self._lock = Lock()
        self._refresh()

    def __getstate__(self) -> dict[str, object]:
        self._reset_after_fork()
        return {
            "universe": self._universe,
            "decision_input": self._decision_input,
            "rule": self._rule,
            "labels": self._labels,
            "input_id": self._input_id,
            "metrics": self._metrics,
            "max_new_samples": self._max_new_samples,
            "timeout": self._timeout,
            "poll_interval": self._poll_interval,
            "segments": self._segments,
            "entries": self._entries,
            "index": self._index,
            "covered": self._covered,
            "sealed": self._sealed,
            "closed": self._closed,
        }

    def __setstate__(self, state: object) -> None:
        expected = {
            "universe",
            "decision_input",
            "rule",
            "labels",
            "input_id",
            "metrics",
            "max_new_samples",
            "timeout",
            "poll_interval",
            "segments",
            "entries",
            "index",
            "covered",
            "sealed",
            "closed",
        }
        if not isinstance(state, dict) or set(state) != expected:
            raise TypeError("Invalid live decision selection pickle state.")
        index = state["index"]
        if not isinstance(index, _DecisionIndex):
            raise TypeError(
                "Live decision selection pickle index must be a decision index."
            )
        self._universe = cast(DatasetUniverse, state["universe"])
        self._decision_input = cast(MapStyleABC, state["decision_input"])
        self._rule = cast(_Rule, state["rule"])
        self._labels = cast(tuple[str, ...], state["labels"])
        self._input_id = cast(str | None, state["input_id"])
        self._metrics = cast(bool, state["metrics"])
        self._max_new_samples = cast(int, state["max_new_samples"])
        self._timeout = cast(float | None, state["timeout"])
        self._poll_interval = cast(float, state["poll_interval"])
        self._segments = cast(tuple[DatasetSegment, ...], state["segments"])
        self._entries = cast(tuple[_DecisionCatalogEntry, ...], state["entries"])
        self._index = index
        self._covered = cast(int, state["covered"])
        self._sealed = cast(bool, state["sealed"])
        self._closed = cast(bool, state["closed"])
        self._pid = os.getpid()
        self._lock = Lock()

    @property
    def universe(self) -> DatasetUniverse:
        return self._universe

    def _refresh(self) -> None:
        self._reset_after_fork()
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
            self._sealed = _source_is_sealed(
                self._decision_input
            ) and self._covered == len(self._universe)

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

    def resolved_length(self) -> int:
        return len(self)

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
        self._reset_after_fork()
        if self._closed:
            raise RuntimeError("Live decision selection is closed.")

    def _reset_after_fork(self) -> None:
        pid = os.getpid()
        if pid == self._pid:
            return
        self._pid = pid
        self._lock = Lock()


__all__: list[str] = []
