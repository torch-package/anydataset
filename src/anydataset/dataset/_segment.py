"""Routing for datasets assembled from immutable dense segments."""

from __future__ import annotations

import operator
from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any, Protocol, cast, overload, runtime_checkable

from ..types.item import Sample
from ._guards import require_prepared
from ._identity import SampleIdentity, resolve_sample_ids
from ._shuffle import (
    active_shuffle_prefix,
    planned_shuffle_length,
    rank_local_shuffle_groups,
    shuffle_prefix,
)
from .abc import MapStyleABC


@dataclass(frozen=True)
class DatasetSegment:
    """One immutable dense increment in a loaded dataset prefix."""

    segment_id: str
    start: int
    sample_count: int
    dataset: MapStyleABC
    # Segment construction validates the wrapped length.  Keep the historical
    # eager path available only through an explicit opt-in when the wrapped
    # dataset is an unprepared AnyDataset.
    allow_scan: bool = field(default=False, kw_only=True, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.segment_id, str) or not self.segment_id:
            raise ValueError("segment_id must be a non-empty string.")
        if isinstance(self.start, bool) or not isinstance(self.start, int):
            raise TypeError("segment start must be an integer.")
        if self.start < 0:
            raise ValueError("segment start must be non-negative.")
        if isinstance(self.sample_count, bool) or not isinstance(
            self.sample_count, int
        ):
            raise TypeError("segment sample_count must be an integer.")
        if self.sample_count <= 0:
            raise ValueError("segment sample_count must be positive.")
        if not isinstance(self.dataset, MapStyleABC):
            raise TypeError("segment dataset must be a MapStyleABC.")
        if not isinstance(self.dataset, SampleIdentity):
            raise TypeError("segment dataset must provide sample_id().")
        if type(self.allow_scan) is not bool:
            raise TypeError("allow_scan must be a boolean.")
        require_prepared(self.dataset, "DatasetSegment", allow_scan=self.allow_scan)
        if len(self.dataset) != self.sample_count:
            raise ValueError("segment dataset length does not match sample_count.")

    @property
    def stop(self) -> int:
        return self.start + self.sample_count


@runtime_checkable
class SegmentPartitioned(Protocol):
    """Expose immutable dense segments for one loaded logical dataset."""

    @property
    def segments(self) -> Sequence[DatasetSegment]: ...


@runtime_checkable
class GrowingSegmentPartitioned(SegmentPartitioned, Protocol):
    """Expose an append-only segment sequence that may grow after opening."""

    @property
    def follows_segment_growth(self) -> bool: ...

    @property
    def sealed(self) -> bool: ...


class SegmentedDataset(MapStyleABC):
    """A map-style concatenation of all increments in one loaded catalog.

    The constructor captures one catalog state. It never polls for later
    entries; callers reconstruct the owning resource to load the catalog again.
    """

    def __init__(
        self,
        segments: Sequence[DatasetSegment],
        *,
        sealed: bool,
        universe_id: str | None = None,
    ) -> None:
        values, start = _validated_segments(segments)
        if type(sealed) is not bool:
            raise TypeError("segment catalog sealed must be a boolean.")
        if universe_id is not None and (
            not isinstance(universe_id, str) or not universe_id
        ):
            raise ValueError("segment catalog universe_id must be non-empty or None.")
        self._segments = values
        self._stops = tuple(segment.stop for segment in values)
        self._sample_count = start
        self._sealed = sealed
        self._universe_id = universe_id
        self._closed = False

    @property
    def segments(self) -> tuple[DatasetSegment, ...]:
        self._ensure_open()
        return self._segments

    @property
    def segment_ids(self) -> tuple[str, ...]:
        return tuple(segment.segment_id for segment in self.segments)

    @property
    def segment_count(self) -> int:
        return len(self.segments)

    @property
    def sealed(self) -> bool:
        self._ensure_open()
        return self._sealed

    def __len__(self) -> int:
        self._ensure_open()
        return self._sample_count

    def __getitem__(self, index: int) -> Sample:
        segment, local_index = self._locate(index)
        return segment.dataset[local_index]

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        self._ensure_open()
        normalized = tuple(_position(index, len(self)) for index in indexes)
        return _batch_segment_read(self._segments, self._stops, normalized)

    def sample_id(self, index: int) -> str:
        segment, local_index = self._locate(index)
        identity = cast(SampleIdentity, segment.dataset)
        value = identity.sample_id(local_index)
        if not isinstance(value, str) or not value:
            raise ValueError("segment sample_id() must return a non-empty string.")
        return value

    def sample_ids(self, indexes: Sequence[int]) -> tuple[str, ...]:
        self._ensure_open()
        normalized = tuple(_position(index, len(self)) for index in indexes)
        return tuple(_batch_segment_sample_ids(self._segments, self._stops, normalized))

    def global_index(self, index: int) -> int:
        return _position(index, len(self))

    def universe_id(self) -> str | None:
        self._ensure_open()
        return self._universe_id

    def cost_row(self, index: int) -> Any:
        segment, local_index = self._locate(index)
        return segment.dataset.cost_row(local_index)

    def cost_rows(self, indexes: Sequence[int]) -> tuple[Any, ...]:
        self._ensure_open()
        normalized = tuple(_position(index, len(self)) for index in indexes)
        return tuple(_batch_segment_cost_rows(self._segments, self._stops, normalized))

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        self._ensure_open()
        yield from shuffle_segment_groups(
            self._segments,
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            num_replicas=num_replicas,
            rank=rank,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        error: BaseException | None = None
        for segment in reversed(self._segments):
            close = getattr(segment.dataset, "close", None)
            if not callable(close):
                continue
            try:
                close()
            except BaseException as exc:
                if error is None:
                    error = exc
        if error is not None:
            raise error

    def __enter__(self) -> SegmentedDataset:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _locate(self, index: int) -> tuple[DatasetSegment, int]:
        self._ensure_open()
        normalized = _position(index, len(self))
        segment_index = bisect_right(self._stops, normalized)
        segment = self._segments[segment_index]
        return segment, normalized - segment.start

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("SegmentedDataset is closed.")


def dataset_segments(
    dataset: MapStyleABC,
    *,
    fallback_segment_id: str,
    allow_scan: bool = False,
) -> tuple[DatasetSegment, ...]:
    """Return dataset-owned segments or adapt one map dataset as one segment."""

    if not isinstance(fallback_segment_id, str) or not fallback_segment_id:
        raise ValueError("fallback_segment_id must be a non-empty string.")
    require_prepared(dataset, "dataset_segments", allow_scan=allow_scan)
    if isinstance(dataset, SegmentPartitioned):
        if isinstance(dataset, GrowingSegmentPartitioned):
            follows_growth = dataset.follows_segment_growth
            if type(follows_growth) is not bool:
                raise TypeError("dataset follows_segment_growth must be a boolean.")
            if follows_growth:
                observed_length = len(dataset)
                segments, sample_count = _validated_segments(dataset.segments)
                if sample_count < observed_length:
                    raise ValueError(
                        "segments do not cover the complete logical dataset."
                    )
                return segments
        segments, sample_count = _validated_segments(dataset.segments)
        if sample_count != len(dataset):
            raise ValueError("segments do not cover the complete logical dataset.")
        return segments
    if len(dataset) == 0:
        return ()
    return (
        DatasetSegment(
            fallback_segment_id,
            0,
            len(dataset),
            dataset,
            allow_scan=allow_scan,
        ),
    )


def shuffle_segment_groups(
    segments: Sequence[DatasetSegment],
    *,
    sample_count: int | None = None,
    shuffle: bool,
    seed: int,
    epoch: int,
    num_replicas: int,
    rank: int,
) -> Iterator[Sequence[int]]:
    """Combine source-owned groups from dense segments into one plan."""

    total = 0 if not segments else segments[-1].stop
    if sample_count is not None:
        if isinstance(sample_count, bool) or not isinstance(sample_count, int):
            raise TypeError("sample_count must be an integer or None.")
        if sample_count < 0 or sample_count > total:
            raise ValueError("sample_count must be within the segment prefix.")
    prefix = active_shuffle_prefix()
    if sample_count is None:
        sample_count = total
    if prefix is not None:
        sample_count = min(sample_count, planned_shuffle_length(total))
    if not segments:
        return
    groups = _source_segment_groups(
        segments,
        sample_count=sample_count,
        prefix=prefix,
        shuffle=shuffle,
        seed=seed,
        epoch=epoch,
    )
    yield from rank_local_shuffle_groups(
        groups,
        shuffle=shuffle,
        sample_count=sample_count,
        seed=seed,
        epoch=epoch,
        num_replicas=num_replicas,
        rank=rank,
    )


def _source_segment_groups(
    segments: Sequence[DatasetSegment],
    *,
    sample_count: int,
    prefix: int | None,
    shuffle: bool,
    seed: int,
    epoch: int,
) -> Iterator[Sequence[int]]:
    for segment in segments:
        if segment.start >= sample_count:
            break
        local_count = min(segment.sample_count, sample_count - segment.start)
        source_shuffle = segment.dataset._shuffle
        context = nullcontext() if prefix is None else shuffle_prefix(local_count)
        with context:
            local_groups = source_shuffle(
                # A segment's source order is the canonical input to the
                # outer rank partition.  Epoch shuffle before that boundary
                # would move indexes between immutable producer scopes.
                shuffle=False,
                seed=seed,
                epoch=epoch,
                num_replicas=1,
                rank=0,
            )
            for local_group in local_groups:
                group = _SegmentIndexGroup(
                    local_group,
                    range(len(local_group)),
                    start=segment.start,
                    local_count=local_count,
                )
                group.validate()
                if group:
                    yield group


@dataclass(frozen=True)
class _SegmentIndexGroup(Sequence[int]):
    indexes: Sequence[int]
    positions: range
    start: int
    local_count: int

    @property
    def _preserves_lazy_slices(self) -> bool:
        """Tell the shuffle router that strided slices stay lazy."""

        return True

    def __len__(self) -> int:
        return len(self.positions)

    @overload
    def __getitem__(self, index: int) -> int: ...

    @overload
    def __getitem__(self, index: slice) -> _SegmentIndexGroup: ...

    def __getitem__(self, index: int | slice) -> int | _SegmentIndexGroup:
        if isinstance(index, slice):
            return _SegmentIndexGroup(
                self.indexes,
                self.positions[index],
                start=self.start,
                local_count=self.local_count,
            )
        return self.start + self._local(self.positions[index])

    def __iter__(self) -> Iterator[int]:
        for position in self.positions:
            yield self.start + self._local(position)

    def validate(self) -> None:
        if not self.positions:
            return
        if isinstance(self.indexes, range):
            first = self.indexes[self.positions[0]]
            last = self.indexes[self.positions[-1]]
            if min(first, last) < 0 or max(first, last) >= self.local_count:
                self._outside_prefix()
            return
        for position in self.positions:
            self._local(position)

    def _local(self, position: int) -> int:
        value = self.indexes[position]
        if isinstance(value, bool):
            raise ValueError("segment source shuffle indexes must be integers.")
        index = operator.index(value)
        if index < 0 or index >= self.local_count:
            self._outside_prefix()
        return index

    @staticmethod
    def _outside_prefix() -> None:
        raise ValueError(
            "segment source shuffle returned an index outside its planned prefix."
        )


def _batch_segment_read(
    segments: Sequence[DatasetSegment],
    stops: Sequence[int],
    positions: Sequence[int],
) -> list[Sample]:
    """Batch-read normalized logical positions across one loaded segment prefix.

    Shared by fixed and growing segmented datasets. ``positions`` must be
    normalized (non-negative).
    """

    if not positions:
        return []
    requests: dict[int, list[tuple[int, int]]] = {}
    for output_index, index in enumerate(positions):
        segment_index = bisect_right(stops, index)
        segment = segments[segment_index]
        requests.setdefault(segment_index, []).append(
            (output_index, index - segment.start)
        )
    output: list[Sample | None] = [None] * len(positions)
    for segment_index, selected in requests.items():
        dataset = segments[segment_index].dataset
        local_indexes = tuple(local for _output, local in selected)
        getitems = getattr(dataset, "__getitems__", None)
        if callable(getitems):
            resolved = getitems(local_indexes)
            if not isinstance(resolved, Sequence):
                raise TypeError("segment batch read must return a sequence.")
            values = cast(Sequence[Sample], resolved)
        else:
            values = [dataset[index] for index in local_indexes]
        if len(values) != len(local_indexes):
            raise ValueError("segment batch read returned the wrong sample count.")
        for (output_index, _local), value in zip(selected, values):
            output[output_index] = value
    return [cast(Sample, value) for value in output]


def _batch_segment_cost_rows(
    segments: Sequence[DatasetSegment],
    stops: Sequence[int],
    positions: Sequence[int],
) -> list[Any]:
    """Resolve cost rows in one batch per segment when the segment has it.

    Segments without a batch ``cost_rows`` accessor degrade to the historical
    per-row ``cost_row`` calls; output order always matches the request.
    """

    if not positions:
        return []
    requests: dict[int, list[tuple[int, int]]] = {}
    for output_index, index in enumerate(positions):
        segment_index = bisect_right(stops, index)
        requests.setdefault(segment_index, []).append(
            (output_index, index - segments[segment_index].start)
        )
    output: list[Any | None] = [None] * len(positions)
    for segment_index, selected in requests.items():
        dataset = segments[segment_index].dataset
        local_indexes = tuple(local for _output, local in selected)
        batch = getattr(dataset, "cost_rows", None)
        if callable(batch):
            read_rows = cast(Callable[[Sequence[int]], Iterable[Any]], batch)
            values = tuple(read_rows(local_indexes))
        else:
            values = tuple(dataset.cost_row(local) for local in local_indexes)
        for (output_index, _local), value in zip(selected, values, strict=True):
            output[output_index] = value
    if any(value is None for value in output):
        raise AssertionError("segment cost-row routing left an unresolved row.")
    return cast(list[Any], output)


def _batch_segment_sample_ids(
    segments: Sequence[DatasetSegment],
    stops: Sequence[int],
    positions: Sequence[int],
) -> list[str]:
    """Resolve normalized positions in one batch per immutable segment."""

    if not positions:
        return []
    requests: dict[int, list[tuple[int, int]]] = {}
    for output_index, index in enumerate(positions):
        segment_index = bisect_right(stops, index)
        segment = segments[segment_index]
        requests.setdefault(segment_index, []).append(
            (output_index, index - segment.start)
        )
    output: list[str | None] = [None] * len(positions)
    for segment_index, selected in requests.items():
        identity = cast(SampleIdentity, segments[segment_index].dataset)
        local_indexes = tuple(local for _output, local in selected)
        values = resolve_sample_ids(identity, local_indexes)
        for (output_index, _local), value in zip(selected, values, strict=True):
            output[output_index] = value
    if any(value is None for value in output):
        raise AssertionError("segment identity routing left an unresolved sample.")
    return cast(list[str], output)


def _validated_segments(
    segments: Sequence[DatasetSegment],
) -> tuple[tuple[DatasetSegment, ...], int]:
    values = tuple(segments)
    start = 0
    segment_ids: set[str] = set()
    for segment in values:
        if not isinstance(segment, DatasetSegment):
            raise TypeError("segments must contain DatasetSegment values.")
        if segment.start != start:
            raise ValueError("segments must form a dense prefix.")
        if segment.segment_id in segment_ids:
            raise ValueError("segment ids must be unique within one prefix.")
        segment_ids.add(segment.segment_id)
        start = segment.stop
    return values, start


def _position(index: int, length: int) -> int:
    position = operator.index(index)
    if position < 0:
        position += length
    if position < 0 or position >= length:
        raise IndexError("segment index out of range")
    return position


__all__: list[str] = []
