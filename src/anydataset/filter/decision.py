"""One-to-one filter decisions aligned to dataset-owned segments."""

from __future__ import annotations

import hashlib
import json
import operator
import time
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, replace
from threading import Lock
from typing import Any, cast

from typing_extensions import Unpack

from ..dataset._segment import DatasetSegment, GrowingSegmentPartitioned
from ..dataset._segment import dataset_segments as owned_dataset_segments
from ..dataset.abc import MapStyleABC
from ..dataset.universe import DatasetUniverse, SampleIdentity
from ..dataset.view import (
    LiveSelectionView,
    Selection,
    SelectionView,
    rebase_selection,
)
from ..types.item import Sample
from .api import FilterRule, normalized_labels, selected_index
from .cache.generations import GenerationLease
from .cache.identity import filter_identity, filter_path, metadata
from .cache.ready import ready_filter_generation
from .cache.storage import read_partitions
from .runtime.apply import apply_filter
from .runtime.options import options as apply_options
from .types import FilterApplyKwargs, FilterLabel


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


@dataclass(frozen=True)
class DecisionView:
    """One filter rule bound to a complete one-to-one sample universe.

    Input segments remain the semantic partition boundary. Large segments are
    divided into bounded immutable decision windows so readers can pin the
    longest committed prefix without observing the writer's private tail.
    """

    rule: FilterRule
    dataset_factory: Any
    labels: tuple[str, ...] = ("accept",)
    input_id: str | None = None
    metrics: bool = False
    max_new_samples: int = 100_000

    def __post_init__(self) -> None:
        if not isinstance(self.rule, FilterRule):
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

    def select(self, *labels: FilterLabel) -> DecisionView:
        """Return another terminal label selection over the same decisions."""

        return replace(self, labels=normalized_labels(labels))

    def status(self) -> DecisionStatus:
        """Inspect published per-segment decisions without running the rule."""

        source, universe = _source(self.dataset_factory())
        try:
            segments = _segments(
                universe,
                input_id=self.input_id,
                max_new_samples=self.max_new_samples,
            )
            completed_samples = 0
            for segment in segments:
                ready = _ready(
                    segment,
                    self.rule,
                    input_id=self.input_id,
                    metrics=self.metrics,
                )
                if ready is None:
                    break
                ready.close()
                completed_samples += segment.sample_count
            return DecisionStatus(
                expected_samples=len(universe),
                completed_samples=completed_samples,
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
            target: DatasetSegment | None = None
            for segment in segments:
                ready = _ready(
                    segment,
                    self.rule,
                    input_id=self.input_id,
                    metrics=self.metrics,
                )
                if ready is None:
                    target = segment
                    break
                ready.close()
            if target is not None:
                options = apply_options(kwargs)
                applied = apply_filter(
                    self.rule,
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
                applied.cache.close()
            completed_samples = 0
            for segment in segments:
                ready = _ready(
                    segment,
                    self.rule,
                    input_id=self.input_id,
                    metrics=self.metrics,
                )
                if ready is None:
                    break
                ready.close()
                completed_samples += segment.sample_count
            return DecisionStatus(
                expected_samples=len(universe),
                completed_samples=completed_samples,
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
        if isinstance(source, LiveSelectionView):
            source.close()
            raise TypeError(
                "DecisionView.open() requires a fixed source selection; use "
                "open_live() with a live source."
            )
        segments = _segments(
            universe,
            input_id=self.input_id,
            max_new_samples=self.max_new_samples,
        )
        leases: list[GenerationLease] = []
        try:
            selected, covered_samples, leases, _loaded = _published_selection(
                segments,
                rule=self.rule,
                labels=self.labels,
                input_id=self.input_id,
                metrics=self.metrics,
                start_loaded=0,
                start_covered=0,
            )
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
                indices=tuple(selected),
                covered_samples=covered_samples,
                leases=tuple(leases),
            )
            leases = []
            if isinstance(source, SelectionView):
                return source.select(selection)
            return SelectionView(selection.universe, (selection,))
        except BaseException:
            for lease in leases:
                lease.close()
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


@dataclass(frozen=True)
class _DecisionSelection:
    universe: DatasetUniverse
    indices: tuple[int, ...]
    covered_samples: int
    leases: tuple[GenerationLease, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.universe, DatasetUniverse):
            raise TypeError("decision universe must be a DatasetUniverse.")
        if not isinstance(self.indices, tuple):
            raise TypeError("decision indices must be a tuple.")
        if self.covered_samples < 0 or self.covered_samples > len(self.universe):
            raise ValueError("decision covered_samples is outside the universe.")
        previous = -1
        for index in self.indices:
            if type(index) is not int or index <= previous:
                raise ValueError("decision indices must be strictly increasing.")
            if index >= self.covered_samples:
                raise ValueError("decision index is outside published coverage.")
            previous = index

    def contains(self, universe_index: int) -> bool:
        position = _position(universe_index, len(self.universe))
        if position >= self.covered_samples:
            return False
        offset = bisect_left(self.indices, position)
        return offset < len(self.indices) and self.indices[offset] == position

    @property
    def sealed(self) -> bool:
        return self.covered_samples == len(self.universe)

    def selected_index(self, position: int) -> int:
        return self.indices[_position(position, len(self.indices))]

    def __len__(self) -> int:
        return len(self.indices)

    def rebase(self, universe: DatasetUniverse) -> Selection:
        return rebase_selection(self, universe)

    def close(self) -> None:
        for lease in self.leases:
            lease.close()


class _LiveDecisionSelection:
    """Published decision membership over one complete growing universe."""

    def __init__(
        self,
        *,
        universe: DatasetUniverse,
        decision_input: MapStyleABC,
        rule: FilterRule,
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
        self._loaded = 0
        self._indices: list[int] = []
        self._covered = 0
        self._leases: list[GenerationLease] = []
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
            selected, covered, new_leases, loaded = _published_selection(
                self._segments,
                rule=self._rule,
                labels=self._labels,
                input_id=self._input_id,
                metrics=self._metrics,
                start_loaded=self._loaded,
                start_covered=self._covered,
            )
            self._indices.extend(selected)
            self._covered = covered
            self._leases.extend(new_leases)
            self._loaded = loaded
            self._sealed = (
                _source_is_sealed(self._decision_input)
                and self._covered == len(self._universe)
            )

    def contains(self, universe_index: int) -> bool | None:
        self._ensure_open()
        position = operator.index(universe_index)
        if 0 <= position < self._covered:
            offset = bisect_left(self._indices, position)
            return offset < len(self._indices) and self._indices[offset] == position
        position = _position(position, len(self.universe))
        self._refresh()
        if position >= self._covered:
            return None
        offset = bisect_left(self._indices, position)
        return offset < len(self._indices) and self._indices[offset] == position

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
        logical = _position(position, len(self))
        return self._indices[logical]

    def __len__(self) -> int:
        self._ensure_open()
        self._refresh()
        return len(self._indices)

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
        error: BaseException | None = None
        for lease in reversed(self._leases):
            try:
                lease.close()
            except BaseException as exc:
                if error is None:
                    error = exc
        if error is not None:
            raise error

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Live decision selection is closed.")


class LiveDecisionView(LiveSelectionView):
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
        rule: FilterRule,
        labels: tuple[str, ...],
        input_id: str | None,
        metrics: bool,
        max_new_samples: int,
        timeout: float | None = None,
        poll_interval: float = 0.1,
    ) -> None:
        source, decision_input = _source(dataset_factory())
        if isinstance(source, (SelectionView, LiveSelectionView)):
            universe = source.universe
            upstream: tuple[Selection, ...] = (source,)
            source_resource: object = source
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
        super().__init__(
            universe,
            upstream + (decision,),
            resources=(source_resource, decision),
            timeout=timeout,
            poll_interval=poll_interval,
        )


def _source(dataset: object) -> tuple[MapStyleABC, MapStyleABC]:
    if isinstance(dataset, (SelectionView, LiveSelectionView)):
        return dataset, dataset.universe.dataset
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


def _ready(
    segment: DatasetSegment,
    rule: FilterRule,
    *,
    input_id: str | None,
    metrics: bool,
) -> GenerationLease | None:
    resolved_input_id = _segment_input_id(input_id, segment)
    identity = filter_identity(segment.dataset, input_id=resolved_input_id)
    expected = metadata(identity, segment.sample_count, rule)
    generation, _reason = ready_filter_generation(
        filter_path(rule, identity),
        expected,
        metrics=metrics,
    )
    return None if generation is None else generation.lease


def _published_selection(
    segments: Sequence[DatasetSegment],
    *,
    rule: FilterRule,
    labels: tuple[str, ...],
    input_id: str | None,
    metrics: bool,
    start_loaded: int,
    start_covered: int,
) -> tuple[list[int], int, list[GenerationLease], int]:
    """Scan segments from ``start_loaded`` onward, appending published labels.

    Shared by the fixed view (from the first segment) and the live view
    (incrementally from the loaded watermark). Returns
    ``(indices, covered_samples, leases, loaded_count)`` and stops at the first
    segment without a ready generation (the private writer tail).
    """

    selected: list[int] = []
    covered = start_covered
    leases: list[GenerationLease] = []
    loaded = start_loaded
    for segment in segments[start_loaded:]:
        if segment.start != covered:
            raise ValueError("Decision segment prefix changed between reads.")
        ready = _ready(
            segment,
            rule,
            input_id=input_id,
            metrics=metrics,
        )
        if ready is None:
            break
        partitions = read_partitions(ready.path)
        local_indexes = selected_index(partitions, labels)
        selected.extend(segment.start + index for index in local_indexes)
        covered += segment.sample_count
        leases.append(ready)
        loaded += 1
    return selected, covered, leases, loaded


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
