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
    _generation_path,
    _load_decision_catalog,
    _position,
    _segments,
    _source_is_sealed,
    _validate_catalog_prefix,
    _validate_segment_prefix,
)
from .cache.generations import lease_filter_generation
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
    ) -> None:
        self._entries: tuple[_DecisionCatalogEntry, ...] = ()
        self._labels = tuple(labels)
        self._segment_stops: tuple[int, ...] = ()
        self._selected_stops: tuple[int, ...] = ()
        self._cache: OrderedDict[int, tuple[int, ...]] = OrderedDict()
        self._pid = os.getpid()
        self._lock = Lock()
        self.update(entries)

    def __getstate__(self) -> dict[str, object]:
        self._reset_after_fork()
        return {"entries": self._entries, "labels": self._labels}

    def __setstate__(self, state: object) -> None:
        if not isinstance(state, dict) or set(state) != {"entries", "labels"}:
            raise TypeError("Invalid decision index pickle state.")
        entries = state["entries"]
        labels = state["labels"]
        if not isinstance(entries, tuple) or not isinstance(labels, tuple):
            raise TypeError(
                "Decision index pickle entries and labels must be tuples."
            )
        self.__init__(entries, labels)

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
