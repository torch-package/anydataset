"""Internal helpers for composing cached filter partitions."""

from __future__ import annotations

import math
import operator
import os
import time
from bisect import bisect_left
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from threading import Lock
from typing import TypeGuard, cast

from ..dataset._segment import DatasetSegment
from ..dataset.abc import AnyDataset, MapStyleABC
from ..dataset.universe import DatasetUniverse
from ..dataset.view import Selection, rebase_selection
from ._catalog import (
    _DecisionCatalog,
    _DecisionCatalogEntry,
    _covered_samples,
    _generation_path,
    _load_decision_catalog,
    _load_referenced_decision_catalog,
    _position,
    _read_decision_lineage,
    _segments,
    _source_is_sealed,
    _validate_catalog_prefix,
    _validate_decision_lineage_prefix,
    _validate_referenced_catalog,
)
from .cache.generations import lease_filter_generation
from .cache.storage import merged_index, read_partitions
from .types import _Index, _Rule


_MAX_CACHED_DECISION_SEGMENTS = 8

# A source-free join cannot discover an arbitrary target/sample-id mapping
# without reading both universes. Keep the default reader path bounded;
# callers that explicitly need complete validation can opt into a full scan.
_MAX_DECISION_ALIGNMENT_SCAN = 4096


def _read_lineage(
    catalog: _DecisionCatalog,
    entry: _DecisionCatalogEntry,
    *,
    allow_scan: bool,
) -> tuple[str, ...]:
    """Read a lineage sidecar while preserving the narrow legacy call shape."""

    if allow_scan:
        return _read_decision_lineage(catalog, entry, allow_scan=True)
    return _read_decision_lineage(catalog, entry)


_REFERENCED_SELECTION_STATE_FIELDS = frozenset(
    {
        "_universe",
        "_source",
        "_rule",
        "_labels",
        "_metrics",
        "_max_new_samples",
        "_follow",
        "_timeout",
        "_poll_interval",
        "_entries",
        "_index",
        "_covered",
        "_mapping_mode",
        "_alignment_checked",
        "_alignment_deferred",
        "_aligned_target_count",
        "_aligned_target_ids",
        "_aligned_source_ids",
        "_source_positions",
        "_target_ids",
        "_target_source_positions",
        "_source_target_positions",
        "_pending_target_positions",
        "_selected_targets",
        "_mapped_covered",
        "_mapped_target_count",
        "_fixed_target_count",
        "_allow_scan",
        "_loaded",
        "_closed",
    }
)
_REFERENCED_SELECTION_TRANSIENT_STATE_FIELDS = frozenset(
    {"_catalog", "_catalog_signature", "_pid", "_lock"}
)


def selected_index(
    partitions: Mapping[str, _Index],
    labels: Sequence[str],
) -> _Index:
    indexes = tuple(partitions[key] for key in labels if key in partitions)
    if len(indexes) == 1:
        return indexes[0]
    return merged_index(indexes)


def _catalog_delta(
    previous: tuple[_DecisionCatalogEntry, ...],
    current: Sequence[_DecisionCatalogEntry],
    *,
    allow_scan: bool = False,
    allow_rebind: bool = False,
) -> tuple[
    tuple[_DecisionCatalogEntry, ...],
    tuple[_DecisionCatalogEntry, ...],
]:
    """Bind one atomic append-only snapshot and return only its new suffix.

    Schema v1 has no prefix digest, so a growing publication deliberately
    trusts its immutable historical prefix.  The old tail and the dense new
    suffix are the bounded consistency boundary.
    """

    values = current if isinstance(current, tuple) else tuple(current)
    if values is previous:
        return values, ()
    previous_count = len(previous)
    value_count = len(values)
    if value_count < previous_count:
        raise ValueError("Decision catalog prefix changed between reads.")
    if value_count == 0:
        return values, ()
    if value_count == previous_count:
        if allow_scan:
            if values != previous:
                raise ValueError("Decision catalog prefix changed between reads.")
            # Preserve the old object so downstream cursors remain on the same
            # immutable snapshot after an explicitly validated rebind.
            return previous, ()
        if allow_rebind and (values[0] == previous[0] and values[-1] == previous[-1]):
            # A v1 catalog has no prefix digest.  A cold reader (for example a
            # restored worker) can therefore only bind an equal-length snapshot
            # at its tail boundary without replaying the complete history.
            return values, ()
        raise ValueError("Decision catalog prefix changed between reads.")
    if allow_scan and previous_count and values[:previous_count] != previous:
        raise ValueError("Decision catalog prefix changed between reads.")
    if previous_count and values[previous_count - 1] != previous[-1]:
        raise ValueError("Decision catalog prefix changed between reads.")

    suffix = values[previous_count:]
    revision = previous_count
    start = 0 if not previous else previous[-1].stop
    for entry in suffix:
        if entry.revision != revision or entry.start != start:
            raise ValueError("Decision catalog prefix changed between reads.")
        revision += 1
        start = entry.stop
    return values, suffix


def _same_segment(previous: DatasetSegment, current: DatasetSegment) -> bool:
    return (
        previous.segment_id == current.segment_id
        and previous.start == current.start
        and previous.sample_count == current.sample_count
    )


def _segment_delta(
    previous: tuple[DatasetSegment, ...],
    current: Sequence[DatasetSegment],
    *,
    strict_same_length: bool = False,
) -> tuple[tuple[DatasetSegment, ...], tuple[DatasetSegment, ...]]:
    """Return an append-only segment suffix without revisiting its history."""

    values = current if isinstance(current, tuple) else tuple(current)
    if values is previous:
        return values, ()
    previous_count = len(previous)
    if len(values) < previous_count:
        raise ValueError("Decision source segment prefix changed between reads.")
    if len(values) == previous_count:
        if not previous_count:
            return values, ()
        if strict_same_length:
            if any(
                not _same_segment(old, new)
                for old, new in zip(previous, values, strict=True)
            ):
                raise ValueError(
                    "Decision source segment prefix changed between reads."
                )
        elif not (
            _same_segment(previous[0], values[0])
            and _same_segment(previous[-1], values[-1])
        ):
            # Without a source-provided generation/digest, a same-length
            # publication can only be trusted at its bounded endpoints.  A
            # caller requiring complete mutation detection opts into the strict
            # scan explicitly.
            raise ValueError("Decision source segment prefix changed between reads.")
        return values, ()

    if previous_count:
        if strict_same_length:
            if any(
                not _same_segment(old, new)
                for old, new in zip(
                    previous,
                    values[:previous_count],
                    strict=True,
                )
            ):
                raise ValueError(
                    "Decision source segment prefix changed between reads."
                )
        elif not (
            _same_segment(previous[0], values[0])
            and _same_segment(previous[-1], values[previous_count - 1])
        ):
            raise ValueError("Decision source segment prefix changed between reads.")

    suffix = values[previous_count:]
    start = 0 if not previous else previous[-1].stop
    for segment in suffix:
        if segment.start != start:
            raise ValueError("Decision source segment prefix changed between reads.")
        start = segment.stop
    return values, suffix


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
        # These cursors grow with append-only catalog publications.  Keep them
        # mutable so extending a live index does not copy every historical stop
        # on each refresh (tuple concatenation would make polling O(history)).
        self._segment_stops: list[int] = []
        self._selected_stops: list[int] = []
        # Retain the immutable raw catalog snapshot even when a fixed index
        # clips its usable entry prefix.  Refreshes can then validate only a
        # publication boundary and its new suffix.
        self._catalog_snapshot: tuple[_DecisionCatalogEntry, ...] = ()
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
        snapshot = self._catalog_snapshot
        values, suffix = _catalog_delta(snapshot, entries)
        if not suffix:
            return
        available = 0 if not values else values[-1].stop
        covered = available if self._covered_samples is None else self._covered_samples
        if covered > available:
            raise ValueError("decision index coverage exceeds its catalog entries.")

        if self._covered_samples is None:
            # Every newly published entry is fully covered.  Counts in the
            # catalog are enough to extend both cursors; no historical index
            # sidecar needs to be opened or revisited.
            selected = self._selected_stops[-1] if self._selected_stops else 0
            new_segment_stops: list[int] = []
            new_selected_stops: list[int] = []
            for entry in suffix:
                selected += entry.selected_count(self._labels)
                new_segment_stops.append(entry.stop)
                new_selected_stops.append(selected)
            self._entries = values
            self._segment_stops.extend(new_segment_stops)
            self._selected_stops.extend(new_selected_stops)
            self._catalog_snapshot = values
            return

        # A fixed/terminal index keeps only the prefix through its requested
        # coverage.  Once that prefix is represented, later catalog entries are
        # irrelevant to this index and can be acknowledged in O(1).
        if (self._entries and self._entries[-1].stop >= covered) or (
            not self._entries and covered == 0
        ):
            self._catalog_snapshot = values
            return

        # Initial construction of a fixed index (or an unusually incomplete
        # prior state) still needs one complete build.  This path is not used
        # by steady-state live polling.
        filtered_values: list[_DecisionCatalogEntry] = []
        for entry in values:
            if entry.start >= covered:
                break
            filtered_values.append(entry)
        filtered = tuple(filtered_values)
        segment_stops: list[int] = []
        selected_stops: list[int] = []
        selected = 0
        # ``_indices`` resolves entries through ``self._entries``.  Publish the
        # clipped prefix before resolving a partially covered final entry.
        self._entries = filtered
        for entry_index, entry in enumerate(filtered):
            if entry.stop <= covered:
                selected += entry.selected_count(self._labels)
            else:
                local_stop = covered - entry.start
                selected += bisect_left(self._indices(entry_index), local_stop)
            segment_stops.append(entry.stop)
            selected_stops.append(selected)
        self._segment_stops = segment_stops
        self._selected_stops = selected_stops
        self._catalog_snapshot = values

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

    def selected_count_before(self, covered_samples: int) -> int:
        """Count selected positions in the prefix ``[0, covered_samples)``."""

        if type(covered_samples) is not int:
            raise TypeError("decision prefix coverage must be an integer.")
        if covered_samples <= 0 or not self._entries:
            return 0
        covered = min(covered_samples, self.covered_samples)
        if covered >= self.covered_samples:
            return len(self)
        entry_index = bisect_left(self._segment_stops, covered)
        previous = 0 if entry_index == 0 else self._selected_stops[entry_index - 1]
        entry = self._entries[entry_index]
        if covered <= entry.start:
            return previous
        return previous + bisect_left(
            self._indices(entry_index),
            covered - entry.start,
        )

    def selected_index_before(self, position: int, covered_samples: int) -> int:
        """Map a selected ordinal within a bounded prefix to its source index."""

        count = self.selected_count_before(covered_samples)
        logical = _position(position, count)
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
    def _indexed_decisions(self) -> bool:
        return True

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


def _migrate_referenced_selection_pickle_state(
    state: dict[str, object],
) -> dict[str, object]:
    """Fill fields introduced after the first referenced-selection state."""

    state.setdefault("_allow_scan", False)
    state.setdefault("_alignment_deferred", False)
    if "_source_target_positions" not in state:
        mapping_mode = state.get("_mapping_mode")
        if mapping_mode == "mapped":
            target_source_positions = state.get("_target_source_positions")
            if not isinstance(target_source_positions, list):
                raise TypeError(
                    "Referenced decision selection pickle mapped target positions "
                    "are invalid."
                )
            inverse: dict[int, list[int]] = {}
            for target_position, source_position in enumerate(target_source_positions):
                if source_position is not None:
                    inverse.setdefault(source_position, []).append(target_position)
            state["_source_target_positions"] = inverse
        else:
            state["_source_target_positions"] = None
    if "_pending_target_positions" not in state:
        mapping_mode = state.get("_mapping_mode")
        if mapping_mode == "mapped":
            target_ids = state.get("_target_ids")
            target_source_positions = state.get("_target_source_positions")
            if not isinstance(target_ids, list) or not isinstance(
                target_source_positions,
                list,
            ):
                raise TypeError(
                    "Referenced decision selection pickle mapped arrays are invalid."
                )
            pending: dict[str, list[int]] = {}
            for target_position, source_position in enumerate(target_source_positions):
                if source_position is None:
                    pending.setdefault(target_ids[target_position], []).append(
                        target_position
                    )
            state["_pending_target_positions"] = pending
        else:
            state["_pending_target_positions"] = None

    if "_fixed_target_count" in state:
        return state
    follow = state.get("_follow")
    if type(follow) is not bool:
        raise TypeError("Referenced decision selection pickle follow must be boolean.")
    if follow:
        state["_fixed_target_count"] = None
        return state
    mapping_mode = state.get("_mapping_mode")
    if mapping_mode == "mapped":
        fixed_target_count = state.get("_mapped_target_count")
    elif mapping_mode == "aligned":
        fixed_target_count = state.get("_aligned_target_count")
    else:
        raise TypeError("Referenced decision selection pickle mapping mode is invalid.")
    if type(fixed_target_count) is not int or fixed_target_count < 0:
        raise TypeError(
            "Referenced decision selection pickle target count must be "
            "a non-negative integer."
        )
    state["_fixed_target_count"] = fixed_target_count
    return state


def _validate_referenced_selection_pickle_state(
    values: Mapping[str, object],
) -> None:
    """Validate the durable invariants of a referenced selection state."""

    universe = values["_universe"]
    if not isinstance(universe, DatasetUniverse):
        raise TypeError(
            "Referenced decision selection pickle universe must be a DatasetUniverse."
        )

    source = values["_source"]
    if not isinstance(source, dict) or any(
        not isinstance(key, str)
        or not key
        or (value is not None and (not isinstance(value, str) or not value))
        for key, value in source.items()
    ):
        raise TypeError(
            "Referenced decision selection pickle source must map non-empty "
            "strings to strings or None."
        )

    rule = values["_rule"]
    if not isinstance(rule, _Rule):
        raise TypeError("Referenced decision selection pickle rule is invalid.")
    labels = values["_labels"]
    if (
        not isinstance(labels, tuple)
        or not labels
        or any(not isinstance(label, str) or not label for label in labels)
        or len(set(labels)) != len(labels)
    ):
        raise TypeError(
            "Referenced decision selection pickle labels must be a tuple of "
            "unique non-empty strings."
        )
    if type(values["_metrics"]) is not bool:
        raise TypeError("Referenced decision selection pickle metrics must be boolean.")
    if type(values["_allow_scan"]) is not bool:
        raise TypeError(
            "Referenced decision selection pickle allow_scan must be boolean."
        )
    if type(values["_alignment_deferred"]) is not bool:
        raise TypeError(
            "Referenced decision selection pickle alignment cursor must be boolean."
        )
    max_new_samples = values["_max_new_samples"]
    if type(max_new_samples) is not int or max_new_samples <= 0:
        raise ValueError(
            "Referenced decision selection pickle max_new_samples must be positive."
        )

    timeout_value = values["_timeout"]
    if timeout_value is not None:
        if type(timeout_value) not in (int, float):
            raise ValueError(
                "Referenced decision selection pickle timeout must be a "
                "non-negative finite number or None."
            )
        timeout = cast(int | float, timeout_value)
        if not _finite_number(timeout) or timeout < 0:
            raise ValueError(
                "Referenced decision selection pickle timeout must be a "
                "non-negative finite number or None."
            )
    poll_interval_value = values["_poll_interval"]
    if type(poll_interval_value) not in (int, float):
        raise ValueError(
            "Referenced decision selection pickle poll_interval must be a "
            "positive finite number."
        )
    poll_interval = cast(int | float, poll_interval_value)
    if not _finite_number(poll_interval) or poll_interval <= 0:
        raise ValueError(
            "Referenced decision selection pickle poll_interval must be a "
            "positive finite number."
        )

    entries_value = values["_entries"]
    if not isinstance(entries_value, tuple):
        raise TypeError("Referenced decision selection pickle entries must be a tuple.")
    entries = cast(tuple[_DecisionCatalogEntry, ...], entries_value)
    expected_start = 0
    for revision, entry in enumerate(entries):
        if not isinstance(entry, _DecisionCatalogEntry):
            raise TypeError("Referenced decision selection pickle entry is invalid.")
        if (
            type(entry.revision) is not int
            or entry.revision != revision
            or type(entry.start) is not int
            or entry.start != expected_start
            or type(entry.sample_count) is not int
            or entry.sample_count <= 0
        ):
            raise ValueError(
                "Referenced decision selection pickle entries must form a dense "
                "append-only prefix."
            )
        for name in ("segment_id", "identity_key", "rule_key", "generation"):
            if not isinstance(getattr(entry, name), str) or not getattr(entry, name):
                raise TypeError(
                    f"Referenced decision selection pickle entry {name} is invalid."
                )
        counts = entry.counts
        if not isinstance(counts, tuple):
            raise TypeError(
                "Referenced decision selection pickle entry counts are invalid."
            )
        seen_labels: set[str] = set()
        total = 0
        for pair in counts:
            if (
                not isinstance(pair, tuple)
                or len(pair) != 2
                or not isinstance(pair[0], str)
                or not pair[0]
                or pair[0] in seen_labels
                or type(pair[1]) is not int
                or pair[1] < 0
            ):
                raise ValueError(
                    "Referenced decision selection pickle entry counts are invalid."
                )
            seen_labels.add(pair[0])
            total += pair[1]
        if total != entry.sample_count:
            raise ValueError(
                "Referenced decision selection pickle entry counts do not cover "
                "the segment."
            )
        expected_start = entry.stop
    covered_value = values["_covered"]
    if (
        type(covered_value) is not int
        or covered_value < 0
        or covered_value != expected_start
    ):
        raise ValueError(
            "Referenced decision selection pickle covered samples do not match "
            "the entry prefix."
        )
    covered = cast(int, covered_value)

    index = values["_index"]
    if not isinstance(index, _DecisionIndex):
        raise TypeError(
            "Referenced decision selection pickle index must be a decision index."
        )
    if index._entries != entries or index._labels != labels:
        raise ValueError(
            "Referenced decision selection pickle index does not match entries."
        )
    if index.covered_samples != covered:
        raise ValueError(
            "Referenced decision selection pickle index coverage is invalid."
        )

    alignment_checked_value = values["_alignment_checked"]
    aligned_target_count_value = values["_aligned_target_count"]
    for name, value in (
        ("_alignment_checked", alignment_checked_value),
        ("_aligned_target_count", aligned_target_count_value),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(f"Referenced decision selection pickle {name} is invalid.")
    alignment_checked = cast(int, alignment_checked_value)
    aligned_target_count = cast(int, aligned_target_count_value)
    if alignment_checked > min(aligned_target_count, covered):
        raise ValueError(
            "Referenced decision selection pickle alignment coverage is invalid."
        )

    mapping_mode = values["_mapping_mode"]
    if mapping_mode not in ("aligned", "mapped"):
        raise ValueError(
            "Referenced decision selection pickle mapping mode is invalid."
        )
    aligned_target_ids = values["_aligned_target_ids"]
    aligned_source_ids = values["_aligned_source_ids"]
    if not _valid_id_set(aligned_target_ids) or not _valid_id_set(aligned_source_ids):
        raise TypeError(
            "Referenced decision selection pickle aligned ID sets are invalid."
        )
    if len(aligned_target_ids) > aligned_target_count or (
        not values["_allow_scan"]
        and len(aligned_target_ids) > _MAX_DECISION_ALIGNMENT_SCAN
    ):
        raise ValueError(
            "Referenced decision selection pickle aligned target IDs are inconsistent."
        )
    selected_targets = values["_selected_targets"]
    if (
        not isinstance(selected_targets, tuple)
        or any(type(position) is not int for position in selected_targets)
        or tuple(sorted(set(selected_targets))) != selected_targets
    ):
        raise ValueError(
            "Referenced decision selection pickle selected targets are invalid."
        )

    mapped_covered = values["_mapped_covered"]
    mapped_target_count = values["_mapped_target_count"]
    if mapping_mode == "aligned":
        if len(aligned_source_ids) > covered or (
            values["_allow_scan"] and len(aligned_source_ids) != covered
        ):
            raise ValueError(
                "Aligned decision selection pickle lineage coverage is invalid."
            )
        if (
            any(
                values[name] is not None
                for name in (
                    "_source_positions",
                    "_target_ids",
                    "_target_source_positions",
                    "_source_target_positions",
                    "_pending_target_positions",
                )
            )
            or selected_targets
        ):
            raise ValueError("Aligned decision selection pickle contains mapped state.")
        if mapped_covered != -1 or mapped_target_count != -1:
            raise ValueError(
                "Aligned decision selection pickle mapped counts are invalid."
            )
    else:
        source_positions = values["_source_positions"]
        target_ids = values["_target_ids"]
        target_source_positions = values["_target_source_positions"]
        source_target_positions = values["_source_target_positions"]
        pending_target_positions = values["_pending_target_positions"]
        if (
            not isinstance(source_positions, dict)
            or not isinstance(target_ids, list)
            or not isinstance(target_source_positions, list)
            or not isinstance(source_target_positions, dict)
            or not isinstance(pending_target_positions, dict)
            or type(mapped_covered) is not int
            or mapped_covered != covered
            or type(mapped_target_count) is not int
            or mapped_target_count < 0
            or len(target_ids) != mapped_target_count
            or len(target_source_positions) != mapped_target_count
            or len(set(target_ids)) != len(target_ids)
            or any(
                not isinstance(sample_id, str) or not sample_id
                for sample_id in target_ids
            )
            or any(
                not isinstance(sample_id, str)
                or not sample_id
                or type(position) is not int
                or position < 0
                or position >= covered
                for sample_id, position in source_positions.items()
            )
            or len(set(source_positions.values())) != len(source_positions)
            or len(source_positions) != covered
            or any(
                position is not None
                and (type(position) is not int or position < 0 or position >= covered)
                for position in target_source_positions
            )
            or any(
                position != source_positions.get(sample_id)
                for sample_id, position in zip(
                    target_ids,
                    target_source_positions,
                    strict=True,
                )
            )
        ):
            raise ValueError(
                "Mapped decision selection pickle arrays are inconsistent."
            )
        if any(
            type(source_position) is not int
            or source_position < 0
            or source_position >= covered
            or not isinstance(target_positions, list)
            or any(
                type(target_position) is not int
                or target_position < 0
                or target_position >= mapped_target_count
                for target_position in target_positions
            )
            for source_position, target_positions in source_target_positions.items()
        ):
            raise ValueError(
                "Mapped decision selection pickle inverse positions are invalid."
            )
        expected_inverse: dict[int, list[int]] = {}
        for target_position, source_position in enumerate(target_source_positions):
            if source_position is not None:
                expected_inverse.setdefault(source_position, []).append(target_position)
        if source_target_positions != expected_inverse:
            raise ValueError(
                "Mapped decision selection pickle inverse positions are inconsistent."
            )
        expected_pending: dict[str, list[int]] = {}
        for target_position, source_position in enumerate(target_source_positions):
            if source_position is None:
                expected_pending.setdefault(target_ids[target_position], []).append(
                    target_position
                )
        if pending_target_positions != expected_pending:
            raise ValueError(
                "Mapped decision selection pickle pending positions are inconsistent."
            )
        if any(
            position < 0 or position >= mapped_target_count
            for position in selected_targets
        ):
            raise ValueError(
                "Mapped decision selection pickle selected targets are invalid."
            )
        source_values = tuple(source_positions.values())
        if covered and (min(source_values) != 0 or max(source_values) != covered - 1):
            raise ValueError(
                "Mapped decision selection pickle source positions are not dense."
            )
        if aligned_target_ids or aligned_source_ids:
            raise ValueError("Mapped decision selection pickle contains aligned state.")

    fixed_target_count = values["_fixed_target_count"]
    if fixed_target_count is not None and (
        type(fixed_target_count) is not int or fixed_target_count < 0
    ):
        raise ValueError(
            "Referenced decision selection pickle fixed target count is invalid."
        )
    follow = values["_follow"]
    if follow:
        if fixed_target_count is not None:
            raise ValueError(
                "Growing decision selection pickle cannot have a fixed count."
            )
    else:
        expected_count = (
            mapped_target_count
            if mapping_mode == "mapped"
            else values["_aligned_target_count"]
        )
        if fixed_target_count != expected_count:
            raise ValueError(
                "Fixed decision selection pickle target count is inconsistent."
            )
    if type(values["_loaded"]) is not bool or type(values["_closed"]) is not bool:
        raise TypeError(
            "Referenced decision selection pickle lifecycle flags must be boolean."
        )


def _finite_number(value: int | float) -> bool:
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError):
        return False


def _valid_id_set(value: object) -> TypeGuard[set[str]]:
    return isinstance(value, set) and all(
        isinstance(item, str) and bool(item) for item in value
    )


class _ReferencedDecisionSelection:
    """Decision membership joined onto a target universe by stable sample ID."""

    def _indexed_decisions(self) -> bool:
        return True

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
        allow_scan: bool = False,
    ) -> None:
        if not isinstance(universe, DatasetUniverse):
            raise TypeError("decision universe must be a DatasetUniverse.")
        if not isinstance(source, Mapping):
            raise TypeError("decision source identity must be a mapping.")
        if type(follow) is not bool:
            raise TypeError("decision follow must be a boolean.")
        if type(allow_scan) is not bool:
            raise TypeError("decision allow_scan must be a boolean.")
        self._universe = universe
        self._source = dict(source)
        self._rule = rule
        self._labels = labels
        self._metrics = metrics
        self._max_new_samples = max_new_samples
        self._follow = follow
        self._timeout = timeout
        self._poll_interval = poll_interval
        self._allow_scan = allow_scan
        self._entries: tuple[_DecisionCatalogEntry, ...] = ()
        # Referenced catalogs grow by appending complete entries, so let the
        # index derive coverage from its entry prefix as it is updated.
        self._index = _DecisionIndex((), labels)
        self._covered = 0
        self._catalog: _DecisionCatalog | None = None
        self._catalog_signature: tuple[int, int, int] | None = None
        self._catalog_cold = False
        # Most downstream views preserve the source order exactly.  Keep that
        # common case as a positional projection and allocate the ID maps only
        # after an actual sparse/reordered target is observed.
        self._mapping_mode = "aligned"
        self._alignment_checked = 0
        self._alignment_deferred = False
        self._aligned_target_count = 0
        self._aligned_target_ids: set[str] = set()
        self._aligned_source_ids: set[str] = set()
        self._source_positions: dict[str, int] | None = None
        self._target_ids: list[str] | None = None
        self._target_source_positions: list[int | None] | None = None
        self._source_target_positions: dict[int, list[int]] | None = None
        self._pending_target_positions: dict[str, list[int]] | None = None
        self._selected_targets: tuple[int, ...] = ()
        self._mapped_covered = -1
        self._mapped_target_count = -1
        self._fixed_target_count: int | None = None
        self._loaded = False
        self._closed = False
        self._pid = os.getpid()
        self._lock = Lock()
        self._refresh()
        if not follow:
            self._fixed_target_count = (
                self._mapped_target_count
                if self._mapping_mode == "mapped"
                else self._aligned_target_count
            )
        if (
            not follow
            and self._fixed_target_count is not None
            and self._fixed_target_count > 0
            and self._covered == 0
        ):
            raise FileNotFoundError(
                f"No decision prefix is published for filter {rule.name!r}."
            )

    def __getstate__(self) -> dict[str, object]:
        """Serialize durable selection state without process-local resources."""

        self._reset_after_fork()
        return {
            field: getattr(self, field) for field in _REFERENCED_SELECTION_STATE_FIELDS
        }

    def __setstate__(self, state: object) -> None:
        """Restore current state and migrate the pre-fixed-count state shape."""

        if not isinstance(state, Mapping):
            raise TypeError("Invalid referenced decision selection pickle state.")
        values = dict(state)
        allowed = (
            _REFERENCED_SELECTION_STATE_FIELDS
            | _REFERENCED_SELECTION_TRANSIENT_STATE_FIELDS
        )
        unexpected = set(values) - allowed
        if unexpected:
            raise TypeError("Invalid referenced decision selection pickle state.")
        missing = set(_REFERENCED_SELECTION_STATE_FIELDS) - set(values)
        missing.discard("_fixed_target_count")
        # These fields were introduced for bounded mapping refreshes.  Older
        # pickles remain valid and can reconstruct the inverse map lazily.
        missing.discard("_allow_scan")
        missing.discard("_alignment_deferred")
        missing.discard("_source_target_positions")
        missing.discard("_pending_target_positions")
        if missing:
            raise TypeError("Invalid referenced decision selection pickle state.")
        values = _migrate_referenced_selection_pickle_state(values)

        follow = values["_follow"]
        if type(follow) is not bool:
            raise TypeError(
                "Referenced decision selection pickle follow must be boolean."
            )
        fixed_target_count = values["_fixed_target_count"]
        if fixed_target_count is not None and (
            type(fixed_target_count) is not int or fixed_target_count < 0
        ):
            raise TypeError(
                "Referenced decision selection pickle target count must be "
                "a non-negative integer or None."
            )
        if not follow and fixed_target_count is None:
            raise TypeError(
                "Fixed referenced decision selection pickle state must include "
                "a target count."
            )
        _validate_referenced_selection_pickle_state(values)

        for field in _REFERENCED_SELECTION_STATE_FIELDS:
            setattr(self, field, values[field])
        self._catalog = None
        self._catalog_signature = None
        self._catalog_cold = True
        self._pid = os.getpid()
        self._lock = Lock()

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
            cold_catalog = self._catalog_cold
            catalog = self._cached_catalog()
            available = () if catalog is None else catalog.entries
            entries, new_entries = _catalog_delta(
                self._entries,
                available,
                allow_scan=self._allow_scan,
                allow_rebind=cold_catalog,
            )
            self._catalog_cold = False
            entries_changed = bool(new_entries)
            covered = _covered_samples(entries)
            _validate_referenced_catalog(
                new_entries,
                self._rule,
                metrics=self._metrics,
                max_new_samples=self._max_new_samples,
                max_samples=(
                    None if self._allow_scan else _MAX_DECISION_ALIGNMENT_SCAN
                ),
            )
            lineages: dict[int, tuple[str, ...]] | None = None
            if catalog is not None and entries_changed:
                if self._mapping_mode == "mapped":
                    if not self._allow_scan:
                        samples = 0
                        for entry in new_entries:
                            if entry.sample_count > _MAX_DECISION_ALIGNMENT_SCAN:
                                raise RuntimeError(
                                    "decision mapping refresh requires reading an "
                                    "oversized lineage sidecar; pass "
                                    "allow_scan=True."
                                )
                            if (
                                samples
                                and samples + entry.sample_count
                                > _MAX_DECISION_ALIGNMENT_SCAN
                            ):
                                raise RuntimeError(
                                    "decision mapping refresh would require an "
                                    "unbounded sample_id scan; pass "
                                    "allow_scan=True."
                                )
                            samples += entry.sample_count
                    assert self._source_positions is not None
                    assert self._target_source_positions is not None
                    assert self._pending_target_positions is not None
                    assert self._source_target_positions is not None
                    for entry in new_entries:
                        for offset, sample_id in enumerate(
                            _read_lineage(
                                catalog,
                                entry,
                                allow_scan=self._allow_scan,
                            )
                        ):
                            position = entry.start + offset
                            previous = self._source_positions.get(sample_id)
                            if previous is not None and previous != position:
                                raise ValueError(
                                    f"duplicate decision sample_id {sample_id!r}."
                                )
                            self._source_positions[sample_id] = position
                            for target_position in self._pending_target_positions.pop(
                                sample_id,
                                (),
                            ):
                                self._target_source_positions[target_position] = (
                                    position
                                )
                                self._source_target_positions.setdefault(
                                    position,
                                    [],
                                ).append(target_position)
                else:
                    lineages = self._load_aligned_source_lineages(
                        catalog,
                        new_entries,
                        max_samples=(
                            None if self._allow_scan else _MAX_DECISION_ALIGNMENT_SCAN
                        ),
                    )
            if entries_changed:
                self._index.update(entries)
                self._entries = entries
                self._covered = covered
            elif covered != self._covered:
                # A catalog is append-only, so this is defensive rather than
                # expected.  Keep the index and coverage in sync if a custom
                # reader supplies an equivalent entry prefix.
                self._covered = covered
            self._refresh_target_mapping(catalog, lineages=lineages)
            self._loaded = True

    def _cached_catalog(self):
        """Reuse an immutable catalog while its publication file is unchanged."""

        cached = self._catalog
        if cached is not None:
            path = cached.path
            try:
                stat = path.stat()
            except FileNotFoundError:
                cached = None
            else:
                signature = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
                if signature == self._catalog_signature:
                    return cached
        catalog = _load_referenced_decision_catalog(
            self._source,
            self._rule,
            metrics=self._metrics,
            max_new_samples=self._max_new_samples,
            missing_ok=True,
        )
        self._catalog = catalog
        if catalog is None:
            self._catalog_signature = None
        else:
            try:
                stat = catalog.path.stat()
            except FileNotFoundError:
                # Test doubles and non-filesystem catalog providers may return
                # an in-memory catalog.  It remains usable, but cannot be
                # invalidated by a file signature.
                self._catalog_signature = None
            else:
                self._catalog_signature = (
                    stat.st_ino,
                    stat.st_size,
                    stat.st_mtime_ns,
                )
        return catalog

    def _refresh_target_mapping(
        self,
        catalog: _DecisionCatalog | None = None,
        *,
        lineages: Mapping[int, tuple[str, ...]] | None = None,
    ) -> None:
        if catalog is None:
            catalog = self._catalog
        if self._mapping_mode == "aligned":
            self._refresh_aligned_mapping(catalog, lineages=lineages)
            return
        self._refresh_mapped_mapping()

    def _load_aligned_source_lineages(
        self,
        catalog: _DecisionCatalog,
        entries: Sequence[_DecisionCatalogEntry],
        *,
        max_samples: int | None = None,
    ) -> dict[int, tuple[str, ...]]:
        """Validate a bounded published source-lineage prefix."""

        seen = set(self._aligned_source_ids)
        lineages: dict[int, tuple[str, ...]] = {}
        loaded = 0
        for entry in entries:
            if max_samples is not None and loaded >= max_samples:
                break
            if max_samples is not None and entry.sample_count > max_samples:
                # The v1 sidecar stores one JSON array per segment. Reading a
                # single oversized array would defeat the bounded refresh
                # contract, so defer its integrity check to an explicit scan.
                self._alignment_deferred = True
                break
            if (
                max_samples is not None
                and loaded
                and loaded + entry.sample_count > max_samples
            ):
                self._alignment_deferred = True
                break
            sample_ids = _read_lineage(
                catalog,
                entry,
                allow_scan=self._allow_scan,
            )
            for sample_id in sample_ids:
                if sample_id in seen:
                    raise ValueError(f"duplicate decision sample_id {sample_id!r}.")
                seen.add(sample_id)
            lineages[entry.revision] = sample_ids
            loaded += len(sample_ids)
        self._aligned_source_ids = seen
        return lineages

    def _refresh_aligned_mapping(
        self,
        catalog: _DecisionCatalog | None,
        *,
        lineages: Mapping[int, tuple[str, ...]] | None,
    ) -> None:
        """Validate only the newly available aligned prefix.

        An aligned target has the same stable ID at each source position.  The
        decision index already stores membership by that position, so retaining
        a source dictionary and a second target-position array would only add
        memory and work.  Lineage sidecars are immutable; rereading the small
        range that was temporarily unavailable is preferable to retaining all
        IDs while a growing target catches up.
        """

        target_count = len(self.universe)
        if target_count < self._aligned_target_count:
            raise ValueError("decision target sample universe shrank between reads.")
        target_sealed = getattr(self.universe.dataset, "sealed", True)
        if type(target_sealed) is not bool:
            raise TypeError("decision target sealed must be a boolean.")
        if target_count > self._aligned_target_count and (
            self._aligned_target_ids
            or not target_sealed
            or target_count > self._covered
        ):
            self._track_aligned_target_ids(
                target_count,
                max_count=(
                    None
                    if self._allow_scan or target_count <= _MAX_DECISION_ALIGNMENT_SCAN
                    else _MAX_DECISION_ALIGNMENT_SCAN
                ),
            )
        stop = min(target_count, self._covered)
        if not self._allow_scan and target_count > _MAX_DECISION_ALIGNMENT_SCAN:
            stop = min(
                stop,
                self._alignment_checked + _MAX_DECISION_ALIGNMENT_SCAN,
            )
        if stop <= self._alignment_checked:
            self._aligned_target_count = target_count
            return
        if catalog is None:
            raise ValueError("decision catalog coverage has no catalog lineage.")
        start = self._alignment_checked
        if not self._allow_scan:
            loaded = 0
            for entry in self._entries:
                if entry.stop <= start:
                    continue
                if entry.start >= stop:
                    break
                if entry.sample_count > _MAX_DECISION_ALIGNMENT_SCAN:
                    # v1 lineage sidecars are whole JSON arrays. Do not read
                    # an oversized array merely to validate a small prefix.
                    self._alignment_deferred = True
                    self._aligned_target_count = target_count
                    return
                if (
                    loaded
                    and loaded + entry.sample_count > _MAX_DECISION_ALIGNMENT_SCAN
                ):
                    self._alignment_deferred = True
                    self._aligned_target_count = target_count
                    return
                loaded += entry.sample_count
        source_ids = self._lineage_slice(catalog, start, stop, lineages=lineages)
        target_ids = self.universe.sample_ids(tuple(range(start, stop)))
        if len(source_ids) != len(target_ids):
            raise ValueError("decision lineage and target IDs have different lengths.")
        for position, (source_id, target_id) in enumerate(
            zip(source_ids, target_ids, strict=True),
            start=start,
        ):
            if source_id != target_id:
                self._switch_to_mapped(catalog)
                return
        self._alignment_checked = stop
        self._aligned_target_count = target_count
        if target_sealed and stop == target_count:
            self._aligned_target_ids.clear()

    def _track_aligned_target_ids(
        self,
        target_count: int,
        *,
        max_count: int | None = None,
    ) -> None:
        """Retain target IDs only while append validation needs them."""

        previous_count = self._aligned_target_count
        tracked_count = target_count
        if max_count is not None:
            tracked_count = min(target_count, previous_count + max_count)
        if (
            not self._aligned_target_ids
            and previous_count
            and (max_count is None or previous_count <= max_count)
        ):
            previous_ids = self.universe.sample_ids(tuple(range(previous_count)))
            previous_id_set = set(previous_ids)
            if len(previous_id_set) != len(previous_ids):
                raise ValueError("decision target sample_ids must be unique.")
            self._aligned_target_ids = previous_id_set
        new_ids = self.universe.sample_ids(tuple(range(previous_count, tracked_count)))
        new_id_set = set(new_ids)
        if len(new_id_set) != len(new_ids):
            raise ValueError("decision target sample_ids must be unique.")
        if self._aligned_target_ids.intersection(new_id_set):
            raise ValueError("decision target sample_ids must be append-only.")
        self._aligned_target_ids.update(new_id_set)

    def _lineage_slice(
        self,
        catalog: _DecisionCatalog,
        start: int,
        stop: int,
        *,
        lineages: Mapping[int, tuple[str, ...]] | None,
    ) -> tuple[str, ...]:
        values: list[str] = []
        for entry in self._entries:
            if entry.stop <= start:
                continue
            if entry.start >= stop:
                break
            sample_ids = (
                _read_lineage(
                    catalog,
                    entry,
                    allow_scan=self._allow_scan,
                )
                if lineages is None or entry.revision not in lineages
                else lineages[entry.revision]
            )
            local_start = max(start - entry.start, 0)
            local_stop = min(stop - entry.start, len(sample_ids))
            values.extend(sample_ids[local_start:local_stop])
        return tuple(values)

    def _switch_to_mapped(self, catalog: _DecisionCatalog) -> None:
        target_count = len(self.universe)
        if not self._allow_scan and (
            self._covered > _MAX_DECISION_ALIGNMENT_SCAN
            or target_count > _MAX_DECISION_ALIGNMENT_SCAN
        ):
            raise RuntimeError(
                "decision mapping requires a full source/target sample_id scan; "
                "pass allow_scan=True or provide an indexed source mapping."
            )
        source_positions: dict[str, int] = {}
        for entry in self._entries:
            for offset, sample_id in enumerate(
                _read_lineage(
                    catalog,
                    entry,
                    allow_scan=self._allow_scan,
                )
            ):
                position = entry.start + offset
                previous = source_positions.get(sample_id)
                if previous is not None and previous != position:
                    raise ValueError(f"duplicate decision sample_id {sample_id!r}.")
                source_positions[sample_id] = position
        target_ids = list(self.universe.sample_ids(tuple(range(target_count))))
        if len(set(target_ids)) != len(target_ids):
            raise ValueError("decision target sample_ids must be unique.")
        target_source_positions = [
            source_positions.get(sample_id) for sample_id in target_ids
        ]
        source_target_positions: dict[int, list[int]] = {}
        for target_position, source_position in enumerate(target_source_positions):
            if source_position is not None:
                source_target_positions.setdefault(source_position, []).append(
                    target_position
                )
        self._mapping_mode = "mapped"
        self._aligned_target_ids.clear()
        self._aligned_source_ids.clear()
        self._source_positions = source_positions
        self._target_ids = target_ids
        self._target_source_positions = target_source_positions
        self._source_target_positions = source_target_positions
        pending_target_positions: dict[str, list[int]] = {}
        for target_position, sample_id in enumerate(target_ids):
            if target_source_positions[target_position] is None:
                pending_target_positions.setdefault(sample_id, []).append(
                    target_position
                )
        self._pending_target_positions = pending_target_positions
        self._selected_targets = tuple(
            position
            for position, source_position in enumerate(target_source_positions)
            if source_position is not None
            and source_position < self._covered
            and self._index.contains(source_position)
        )
        self._mapped_covered = self._covered
        self._mapped_target_count = target_count

    def _refresh_mapped_mapping(self) -> None:
        source_positions = self._source_positions
        target_ids = self._target_ids
        target_source_positions = self._target_source_positions
        source_target_positions = self._source_target_positions
        pending_target_positions = self._pending_target_positions
        if (
            source_positions is None
            or target_ids is None
            or target_source_positions is None
            or source_target_positions is None
            or pending_target_positions is None
        ):
            raise RuntimeError("mapped decision selection state is incomplete.")
        target_count = len(self.universe)
        if target_count < len(target_ids):
            raise ValueError("decision target sample universe shrank between reads.")
        if target_count > len(target_ids):
            if (
                not self._allow_scan
                and target_count - len(target_ids) > _MAX_DECISION_ALIGNMENT_SCAN
            ):
                raise RuntimeError(
                    "decision target mapping would require an unbounded sample_id "
                    "scan; pass allow_scan=True or provide an indexed source "
                    "mapping."
                )
            new_ids = self.universe.sample_ids(
                tuple(range(len(target_ids), target_count))
            )
            if len(set(new_ids)) != len(new_ids):
                raise ValueError("decision target sample_ids must be unique.")
            for sample_id in new_ids:
                source_position = source_positions.get(sample_id)
                if sample_id in pending_target_positions or (
                    source_position is not None
                    and source_position in source_target_positions
                ):
                    raise ValueError("decision target sample_ids must be append-only.")
                target_position = len(target_ids)
                target_ids.append(sample_id)
                target_source_positions.append(source_position)
                if source_position is not None:
                    source_target_positions.setdefault(source_position, []).append(
                        target_position
                    )
                else:
                    pending_target_positions.setdefault(sample_id, []).append(
                        target_position
                    )

        source_changed = self._mapped_covered != self._covered
        target_changed = self._mapped_target_count != target_count
        if not source_changed and not target_changed:
            return
        previous_target_count = max(self._mapped_target_count, 0)
        selected = list(self._selected_targets)
        if source_changed:
            previous_covered = max(self._mapped_covered, 0)
            for source_position in range(previous_covered, self._covered):
                for target_position in source_target_positions.get(
                    source_position,
                    (),
                ):
                    if self._index.contains(source_position):
                        selected.append(target_position)
        if target_changed:
            for target_position in range(previous_target_count, target_count):
                source_position = target_source_positions[target_position]
                if source_position is not None and source_position < self._covered:
                    if self._index.contains(source_position):
                        selected.append(target_position)
            self._selected_targets = tuple(sorted(selected))
        elif source_changed:
            self._selected_targets = tuple(sorted(selected))
        self._mapped_covered = self._covered
        self._mapped_target_count = target_count

    def _target_count(self) -> int:
        """Return the target extent allowed by this selection's lifecycle."""

        current = len(self.universe)
        if self._follow:
            return current
        fixed = self._fixed_target_count
        if fixed is None:
            raise RuntimeError(
                "fixed decision target count is missing from the restored selection."
            )
        if current != fixed:
            raise ValueError(
                "fixed decision target universe changed after mapping was opened."
            )
        return fixed

    def refresh(self) -> None:
        self._ensure_open()
        self.universe.refresh()
        self._refresh()

    def contains(self, universe_index: int) -> bool | None:
        self._ensure_open()
        position = _position(universe_index, self._target_count())
        if self._mapping_mode == "aligned":
            self._check_alignment_until(position + 1)
            if position >= min(self._covered, len(self.universe)):
                return None if self._follow else False
            return self._index.contains(position)
        assert self._target_source_positions is not None
        source_position = self._target_source_positions[position]
        if source_position is None or source_position >= self._covered:
            return None if self._follow else False
        return self._index.contains(source_position)

    def selected_index(self, position: int) -> int:
        self._ensure_open()
        target_count = self._target_count()
        if self._mapping_mode == "aligned":
            self._require_complete_alignment(target_count)
            return self._index.selected_index_before(position, target_count)
        return self._selected_targets[_position(position, len(self._selected_targets))]

    def __len__(self) -> int:
        self._ensure_open()
        target_count = self._target_count()
        if self._mapping_mode == "aligned":
            self._require_complete_alignment(target_count)
            return self._index.selected_count_before(target_count)
        return len(self._selected_targets)

    def resolved_length(self) -> int:
        self._ensure_open()
        target_count = self._target_count()
        if self._mapping_mode == "aligned":
            if not self._alignment_deferred and (
                self._allow_scan
                or self._alignment_checked
                >= min(
                    target_count,
                    self._covered,
                )
            ):
                return self._index.selected_count_before(target_count)
            if self._allow_scan:
                return self._index.selected_count_before(target_count)
            # ``resolved_length`` is explicitly non-blocking. Expose only the
            # prefix whose target IDs have already been validated.
            return self._index.selected_count_before(self._alignment_checked)
        return len(self._selected_targets)

    def _check_alignment_until(self, stop: int) -> None:
        """Validate only the target prefix needed by one positional lookup."""

        if self._mapping_mode != "aligned" or stop <= self._alignment_checked:
            return
        if self._alignment_deferred and not self._allow_scan:
            raise RuntimeError(
                "decision alignment is deferred because its lineage sidecar is "
                "larger than the bounded prefix; pass allow_scan=True."
            )
        covered = min(stop, self._covered, len(self.universe))
        if covered <= self._alignment_checked:
            return
        if (
            not self._allow_scan
            and covered - self._alignment_checked > _MAX_DECISION_ALIGNMENT_SCAN
        ):
            raise RuntimeError(
                "decision alignment lookup would require an unbounded sample_id "
                "scan; pass allow_scan=True or use an indexed source mapping."
            )
        catalog = self._catalog
        if catalog is None:
            raise ValueError("decision catalog coverage has no catalog lineage.")
        start = self._alignment_checked
        loaded = 0
        for entry in self._entries:
            if entry.stop <= start:
                continue
            if entry.start >= covered:
                break
            if entry.sample_count > _MAX_DECISION_ALIGNMENT_SCAN or (
                loaded and loaded + entry.sample_count > _MAX_DECISION_ALIGNMENT_SCAN
            ):
                raise RuntimeError(
                    "decision alignment lookup would require reading an oversized "
                    "lineage sidecar; pass allow_scan=True."
                )
            loaded += entry.sample_count
        source_ids = self._lineage_slice(catalog, start, covered, lineages=None)
        target_ids = self.universe.sample_ids(tuple(range(start, covered)))
        if len(source_ids) != len(target_ids):
            raise ValueError("decision lineage and target IDs have different lengths.")
        for position, (source_id, target_id) in enumerate(
            zip(source_ids, target_ids, strict=True),
            start=start,
        ):
            if source_id != target_id:
                self._switch_to_mapped(catalog)
                return
        self._alignment_checked = covered

    def _require_complete_alignment(self, target_count: int) -> None:
        if self._alignment_deferred and not self._allow_scan:
            raise RuntimeError(
                "decision selection cardinality requires reading an oversized "
                "lineage sidecar; pass allow_scan=True."
            )
        if target_count <= self._covered:
            self._check_alignment_until(target_count)
        if self._mapping_mode == "aligned" and self._alignment_checked < min(
            target_count, self._covered
        ):
            raise RuntimeError(
                "decision selection cardinality requires complete sample_id "
                "alignment; pass allow_scan=True or use an indexed source mapping."
            )

    def rebase(self, universe: DatasetUniverse) -> Selection:
        return rebase_selection(self, universe)

    @property
    def sealed(self) -> bool:
        self._ensure_open()
        if not self._follow:
            if self._mapping_mode == "aligned":
                return not self._alignment_deferred and self._alignment_checked >= min(
                    self._target_count(), self._covered
                )
            assert self._target_source_positions is not None
            return len(self._target_source_positions) >= self._target_count() and all(
                position is not None for position in self._target_source_positions
            )
        source = self.universe.dataset
        source_sealed = getattr(source, "sealed", True)
        if type(source_sealed) is not bool:
            raise TypeError("decision target sealed must be a boolean.")
        if self._mapping_mode == "aligned":
            return (
                source_sealed
                and self._covered >= len(self.universe)
                and not self._alignment_deferred
                and self._alignment_checked >= min(self._covered, len(self.universe))
            )
        assert self._target_source_positions is not None
        return (
            source_sealed
            and self._covered >= len(self.universe)
            and len(self._target_source_positions) >= len(self.universe)
            and all(position is not None for position in self._target_source_positions)
        )

    def wait_decision(self, universe_index: int) -> bool:
        position = _position(universe_index, self._target_count())
        deadline = None if self._timeout is None else time.monotonic() + self._timeout
        while True:
            self.refresh()
            state = self.contains(position)
            if state is not None:
                return state
            if self.sealed:
                if self._mapping_mode == "aligned":
                    sample_id = self.universe.sample_id(position)
                else:
                    assert self._target_ids is not None
                    sample_id = self._target_ids[position]
                raise IndexError(
                    "Decision selection is sealed before target sample_id "
                    f"{sample_id!r}."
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
            self.refresh()
            if self.sealed:
                return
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

    def _indexed_decisions(self) -> bool:
        return True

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
        source: Mapping[str, str | None] | None,
        timeout: float | None,
        poll_interval: float,
        allow_scan: bool = False,
    ) -> None:
        if source is not None and not isinstance(source, Mapping):
            raise TypeError("decision catalog source must be a mapping or None.")
        self._universe = universe
        self._decision_input = decision_input
        self._rule = rule
        self._labels = labels
        self._input_id = input_id
        self._metrics = metrics
        self._max_new_samples = max_new_samples
        self._source = None if source is None else dict(source)
        self._timeout = timeout
        self._poll_interval = poll_interval
        if type(allow_scan) is not bool:
            raise TypeError("decision allow_scan must be a boolean.")
        self._allow_scan = allow_scan
        self._segments: tuple[DatasetSegment, ...] = ()
        self._entries: tuple[_DecisionCatalogEntry, ...] = ()
        # Catalog files are immutable between publications. Keep the parsed
        # snapshot and its publication fingerprint so live polling does not
        # repeatedly decode the complete catalog when nothing changed.
        self._catalog: _DecisionCatalog | None = None
        self._catalog_signature: tuple[int, int, int] | None = None
        self._index = _DecisionIndex((), labels)
        self._catalog_cold = False
        self._covered = 0
        self._lineage_checked_entries = 0
        self._lineage_deferred = False
        self._sealed = False
        self._closed = False
        self._pid = os.getpid()
        self._lock = Lock()
        # Keep opening a live decision reader non-blocking.  ``_refresh`` asks
        # for source length and would therefore prepare an unprepared physical
        # AnyDataset before the caller can hand production to a worker.
        if not (
            isinstance(self._decision_input, AnyDataset)
            and self._decision_input._dataset is None
        ):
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
            "source": self._source,
            "timeout": self._timeout,
            "poll_interval": self._poll_interval,
            "allow_scan": self._allow_scan,
            "lineage_checked_entries": self._lineage_checked_entries,
            "lineage_deferred": self._lineage_deferred,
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
            "source",
            "timeout",
            "poll_interval",
            "allow_scan",
            "lineage_checked_entries",
            "lineage_deferred",
            "segments",
            "entries",
            "index",
            "covered",
            "sealed",
            "closed",
        }
        if not isinstance(state, dict):
            raise TypeError("Invalid live decision selection pickle state.")
        # Pickles written before bounded lineage validation did not carry the
        # cursor.  Treat those snapshots as unvalidated and advance lazily.
        if (
            "allow_scan" not in state
            or "lineage_checked_entries" not in state
            or "lineage_deferred" not in state
        ):
            state = dict(state)
            state.setdefault("allow_scan", False)
            state.setdefault("lineage_checked_entries", 0)
            state.setdefault("lineage_deferred", False)
        if set(state) != expected:
            raise TypeError("Invalid live decision selection pickle state.")
        index = state["index"]
        if not isinstance(index, _DecisionIndex):
            raise TypeError(
                "Live decision selection pickle index must be a decision index."
            )
        source = state["source"]
        if source is not None and not isinstance(source, dict):
            raise TypeError(
                "Live decision selection pickle source must be a dict or None."
            )
        self._universe = cast(DatasetUniverse, state["universe"])
        self._decision_input = cast(MapStyleABC, state["decision_input"])
        self._rule = cast(_Rule, state["rule"])
        self._labels = cast(tuple[str, ...], state["labels"])
        self._input_id = cast(str | None, state["input_id"])
        self._metrics = cast(bool, state["metrics"])
        self._max_new_samples = cast(int, state["max_new_samples"])
        self._source = cast(dict[str, str | None] | None, source)
        self._timeout = cast(float | None, state["timeout"])
        self._poll_interval = cast(float, state["poll_interval"])
        allow_scan = state["allow_scan"]
        if type(allow_scan) is not bool:
            raise TypeError(
                "Live decision selection pickle allow_scan must be boolean."
            )
        self._allow_scan = allow_scan
        self._segments = cast(tuple[DatasetSegment, ...], state["segments"])
        entries = state["entries"]
        if not isinstance(entries, tuple):
            raise TypeError("Live decision selection pickle entries must be a tuple.")
        self._entries = cast(tuple[_DecisionCatalogEntry, ...], entries)
        self._index = index
        # Parsed catalog snapshots are intentionally process-local and omitted
        # from pickle state; workers reopen the immutable publication lazily.
        self._catalog = None
        self._catalog_signature = None
        self._catalog_cold = bool(self._entries)
        self._covered = cast(int, state["covered"])
        lineage_checked_entries = state["lineage_checked_entries"]
        if (
            type(lineage_checked_entries) is not int
            or lineage_checked_entries < 0
            or lineage_checked_entries > len(entries)
        ):
            raise TypeError(
                "Live decision selection pickle lineage cursor must be within "
                "the catalog entry prefix."
            )
        self._lineage_checked_entries = lineage_checked_entries
        lineage_deferred = state["lineage_deferred"]
        if type(lineage_deferred) is not bool:
            raise TypeError(
                "Live decision selection pickle lineage deferred state must be boolean."
            )
        self._lineage_deferred = lineage_deferred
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
            raw_segments = _segments(
                self._decision_input,
                input_id=self._input_id,
                max_new_samples=self._max_new_samples,
                allow_scan=self._allow_scan,
            )
            segments, new_segments = _segment_delta(
                self._segments,
                raw_segments,
                strict_same_length=self._allow_scan,
            )
            segments_changed = bool(new_segments)
            if segments_changed:
                self._segments = segments
            cold_catalog = self._catalog_cold
            catalog = self._cached_catalog()
            raw_entries = () if catalog is None else catalog.entries
            entries, new_entries = _catalog_delta(
                self._entries,
                raw_entries,
                allow_scan=self._allow_scan,
                allow_rebind=cold_catalog,
            )
            self._catalog_cold = False
            entries_changed = bool(new_entries)
            previous_entry_count = len(self._entries)
            if entries_changed:
                _validate_catalog_prefix(
                    new_entries,
                    segments[
                        previous_entry_count : previous_entry_count + len(new_entries)
                    ],
                    rule=self._rule,
                    input_id=self._input_id,
                    max_samples=(
                        None if self._allow_scan else _MAX_DECISION_ALIGNMENT_SCAN
                    ),
                )
            if catalog is not None and entries_changed:
                # The default reader never backtracks into an already
                # published prefix.  A legacy/cold pickle may carry a stale
                # lineage cursor; replaying that history here would turn one
                # append into an O(history) refresh.  Explicit full scans may
                # intentionally resume from the persisted cursor.
                lineage_start = (
                    min(self._lineage_checked_entries, previous_entry_count)
                    if self._allow_scan
                    else previous_entry_count
                )
                deferred_before = self._lineage_deferred
                lineage_stop = len(entries)
                if not self._allow_scan:
                    samples = 0
                    lineage_stop = lineage_start
                    while lineage_stop < len(entries):
                        entry = entries[lineage_stop]
                        if entry.sample_count > _MAX_DECISION_ALIGNMENT_SCAN:
                            self._lineage_deferred = True
                            break
                        if (
                            samples
                            and samples + entry.sample_count
                            > _MAX_DECISION_ALIGNMENT_SCAN
                        ):
                            self._lineage_deferred = True
                            break
                        samples += entry.sample_count
                        lineage_stop += 1
                if lineage_start < lineage_stop:
                    _validate_decision_lineage_prefix(
                        catalog,
                        entries[lineage_start:lineage_stop],
                        segments[lineage_start:lineage_stop],
                        allow_scan=self._allow_scan,
                    )
                    if self._allow_scan or not deferred_before:
                        self._lineage_checked_entries = lineage_stop
            if entries_changed:
                self._index.update(entries)
                self._entries = entries
            self._covered = self._index.covered_samples
            self._sealed = _source_is_sealed(
                self._decision_input
            ) and self._covered == len(self._universe)

    def _cached_catalog(self) -> _DecisionCatalog | None:
        """Reuse a catalog snapshot until its atomic publication changes."""

        cached = self._catalog
        if cached is not None:
            try:
                stat = cached.path.stat()
            except FileNotFoundError:
                cached = None
            else:
                signature = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
                if signature == self._catalog_signature:
                    return cached
        catalog = _load_decision_catalog(
            self._decision_input,
            self._rule,
            input_id=self._input_id,
            metrics=self._metrics,
            max_new_samples=self._max_new_samples,
            missing_ok=True,
            source=self._source,
        )
        self._catalog = catalog
        if catalog is None:
            self._catalog_signature = None
        else:
            try:
                stat = catalog.path.stat()
            except FileNotFoundError:
                self._catalog_signature = None
            else:
                self._catalog_signature = (
                    stat.st_ino,
                    stat.st_size,
                    stat.st_mtime_ns,
                )
        return catalog

    def refresh(self) -> None:
        self._ensure_open()
        self._decision_input.refresh()
        if self._decision_input is not self.universe.dataset:
            self.universe.refresh()
        self._refresh()

    def contains(self, universe_index: int) -> bool | None:
        self._ensure_open()
        position = operator.index(universe_index)
        if 0 <= position < self._covered:
            return self._index.contains(position)
        position = _position(position, len(self.universe))
        if position >= self._covered:
            return None
        return self._index.contains(position)

    def wait_decision(self, universe_index: int) -> bool:
        position = _position(universe_index, len(self.universe))
        deadline = None if self._timeout is None else time.monotonic() + self._timeout
        while True:
            self.refresh()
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
            self.refresh()
            if self.sealed:
                return
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Decision selection did not seal within timeout.")
            time.sleep(self._poll_interval)

    def selected_index(self, position: int) -> int:
        return self._index.selected_index(position)

    def __len__(self) -> int:
        self._ensure_open()
        return len(self._index)

    def resolved_length(self) -> int:
        return len(self)

    def rebase(self, universe: DatasetUniverse) -> Selection:
        return rebase_selection(self, universe)

    @property
    def sealed(self) -> bool:
        self._ensure_open()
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
