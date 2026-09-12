from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
import pickle

import pytest
import torch

from anydataset.dataset import (
    AudioWaveformView,
    DatasetSegment,
    NamespacedConcatDataset,
    SegmentedDataset,
)
from anydataset.dataset._segment import shuffle_segment_groups
from anydataset.dataset._shuffle import planned_shuffle_length, shuffle_prefix
from anydataset.dataset.abc import DatasetGrowth, MapStyleABC
from anydataset.dataset.morphology.utterance import AudioSource
from anydataset.filter import FilterRule
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    FileBytes,
    Modality,
    Role,
    Sample,
)


class _Dataset(MapStyleABC):
    def __init__(
        self,
        sample_ids: Sequence[str],
        *,
        sealed: bool = True,
    ) -> None:
        self.sample_ids = tuple(sample_ids)
        self._sealed = sealed
        self.batch_reads: list[tuple[int, ...]] = []
        self.close_calls = 0

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, index: int) -> Sample:
        return {
            (Role.SOURCE, Modality.AUDIO): AudioItem(
                views={AudioView.FILE: FileBytes(str(index).encode(), ".wav")},
                meta={AudioMeta.DURATION: 0.25},
            )
        }

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        positions = tuple(indexes)
        self.batch_reads.append(positions)
        return [self[index] for index in positions]

    def sample_id(self, index: int) -> str:
        return self.sample_ids[index]

    def global_index(self, index: int) -> int:
        return 100 + index

    def universe_id(self) -> str:
        return "source-v1"

    def cost_row(self, index: int) -> tuple[str, int]:
        return "cost", index

    def _planning_length(self) -> int:
        return max(0, len(self) - 1)

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        del seed, epoch, num_replicas, rank
        sample_count = planned_shuffle_length(len(self))
        indexes = range(sample_count)
        yield tuple(reversed(indexes) if shuffle else indexes)

    @property
    def sealed(self) -> bool:
        return self._sealed

    def close(self) -> None:
        self.close_calls += 1


class _GroupDataset(MapStyleABC):
    def __init__(self, count: int, groups: Sequence[Sequence[int]]) -> None:
        self.count = count
        self.groups = groups

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> Sample:
        del index
        return {}

    def sample_id(self, index: int) -> str:
        return f"sample-{index}"

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        del shuffle, seed, epoch, num_replicas, rank
        yield from self.groups


class _NoIterIndexes(Sequence[int]):
    def __init__(self, indexes: Sequence[int]) -> None:
        self.indexes = indexes

    def __len__(self) -> int:
        return len(self.indexes)

    def __getitem__(self, index: int | slice) -> int | Sequence[int]:
        return self.indexes[index]

    def __iter__(self) -> Iterator[int]:
        raise AssertionError("source group was iterated")


class _GrowingDataset(_Dataset):
    def refresh(self) -> DatasetGrowth:
        return DatasetGrowth(1, 2)

    def wait_until(self, count: int, *, timeout: float | None = None) -> None:
        self.waited = (count, timeout)


class _GrowingAudioDataset(MapStyleABC):
    def __init__(self) -> None:
        self._segments: list[tuple[str, _Dataset]] = []
        self._sealed = False

    @property
    def follows_segment_growth(self) -> bool:
        return True

    @property
    def segments(self) -> tuple[DatasetSegment, ...]:
        start = 0
        output: list[DatasetSegment] = []
        for segment_id, dataset in self._segments:
            output.append(DatasetSegment(segment_id, start, len(dataset), dataset))
            start += len(dataset)
        return tuple(output)

    @property
    def sealed(self) -> bool:
        return self._sealed

    def append(self, segment_id: str, sample_ids: Sequence[str]) -> None:
        self._segments.append((segment_id, _Dataset(sample_ids)))

    def __len__(self) -> int:
        return sum(len(dataset) for _segment_id, dataset in self._segments)

    def __getitem__(self, index: int) -> Sample:
        _segment_id, dataset, position = self._locate(index)
        return dataset[position]

    def sample_id(self, index: int) -> str:
        _segment_id, dataset, position = self._locate(index)
        return dataset.sample_id(position)

    def cost_row(self, index: int) -> tuple[str, int]:
        _segment_id, dataset, position = self._locate(index)
        return dataset.cost_row(position)

    def universe_id(self) -> str:
        return "growing-audio"

    def segment_catalog_id(self) -> str:
        return "growing-audio-catalog"

    def _locate(self, index: int) -> tuple[str, _Dataset, int]:
        position = index
        for segment_id, dataset in self._segments:
            if position < len(dataset):
                return segment_id, dataset, position
            position -= len(dataset)
        raise IndexError(index)


def test_namespaced_concat_routes_payload_batch_identity_cost_and_close() -> None:
    left = _Dataset(("same", "left-1"))
    right = _Dataset(("same",), sealed=False)
    dataset = NamespacedConcatDataset((("left", left), ("right", right)))

    assert len(dataset) == 3
    assert dataset.sample_id(0) == "left:same"
    assert dataset.sample_id(-1) == "right:same"
    assert dataset.global_index(-1) == 2
    assert dataset.cost_row(2) == ("cost", 0)
    assert not dataset.sealed
    assert dataset.__getitems__((2, 0, 1, 2)) == [right[0], left[0], left[1], right[0]]
    assert left.batch_reads == [(0, 1)]
    assert right.batch_reads == [(0, 0)]

    dataset.close()
    dataset.close()
    assert left.close_calls == 1
    assert right.close_calls == 1
    with pytest.raises(RuntimeError, match="closed"):
        len(dataset)


def test_namespaced_concat_requires_unique_safe_namespaces_and_identity() -> None:
    source = _Dataset(("row",))

    with pytest.raises(ValueError, match="at least one"):
        NamespacedConcatDataset(())
    with pytest.raises(ValueError, match="must not contain"):
        NamespacedConcatDataset((("bad:name", source),))
    with pytest.raises(ValueError, match="repeated"):
        NamespacedConcatDataset((("same", source), ("same", source)))
    with pytest.raises(TypeError, match=r"provide sample_id\(\)"):
        NamespacedConcatDataset((("plain", _NoIdentityDataset()),))


class _NoIdentityDataset(MapStyleABC):
    def __len__(self) -> int:
        return 0

    def __getitem__(self, index: int) -> Sample:
        raise IndexError(index)


def test_audio_waveform_view_decodes_selected_roles_and_preserves_contracts() -> None:
    source = _GrowingDataset(("row-0", "row-1"), sealed=False)
    payloads: list[FileBytes] = []

    def load(payload: AudioSource) -> tuple[torch.Tensor, int]:
        assert isinstance(payload, FileBytes)
        payloads.append(payload)
        return torch.arange(8, dtype=torch.float32).reshape(1, 8), 16

    dataset = AudioWaveformView(
        source,
        (Role.SOURCE,),
        sample_rate=16,
        channels=1,
        trim_to_duration=True,
        audio_loader=load,
    )

    sample = dataset[0]
    audio = sample[Role.SOURCE, Modality.AUDIO]
    assert isinstance(audio, AudioItem)
    waveform, sample_rate = audio.waveform()
    assert waveform.tolist() == [[0.0, 1.0, 2.0, 3.0]]
    assert sample_rate == 16
    assert AudioView.FILE not in audio.views
    assert audio.meta[AudioMeta.DURATION] == 0.25
    assert payloads == [FileBytes(b"0", ".wav")]

    assert dataset.sample_id(1) == "row-1"
    assert dataset.global_index(1) == 101
    assert dataset.universe_id() == "source-v1"
    assert dataset.cost_row(1) == ("cost", 1)
    assert dataset._planning_length() == 1
    assert tuple(
        dataset._shuffle(
            shuffle=True,
            seed=0,
            epoch=0,
            num_replicas=1,
            rank=0,
        )
    ) == ((1, 0),)
    assert dataset.refresh() == DatasetGrowth(1, 2)
    dataset.wait_until(2, timeout=1.5)
    assert source.waited == (2, 1.5)
    assert not dataset.sealed

    dataset.close()
    dataset.close()
    assert source.close_calls == 1


def test_segmented_dataset_preserves_child_shuffle_and_fixed_prefix() -> None:
    dataset = SegmentedDataset(
        (
            DatasetSegment("first", 0, 2, _Dataset(("row-0", "row-1"))),
            DatasetSegment("second", 2, 2, _Dataset(("row-2", "row-3"))),
        ),
        sealed=True,
    )

    with shuffle_prefix(3):
        groups = tuple(
            tuple(group)
            for group in dataset._shuffle(
                shuffle=True,
                seed=0,
                epoch=0,
                num_replicas=1,
                rank=0,
            )
        )

    assert sorted(index for group in groups for index in group) == [0, 1, 2]
    assert {frozenset(group) for group in groups} == {
        frozenset({0, 1}),
        frozenset({2}),
    }


def test_segmented_dataset_cost_rows_batches_per_segment() -> None:
    class _BatchCostRowsSource(_Dataset):
        def __init__(self, sample_ids: Sequence[str]) -> None:
            super().__init__(sample_ids)
            self.cost_rows_calls: list[tuple[int, ...]] = []
            self.cost_row_calls: list[int] = []

        def cost_row(self, index: int) -> str:
            self.cost_row_calls.append(index)
            return f"row-{self.sample_ids[index]}"

        def cost_rows(self, indexes: Sequence[int]) -> tuple[str, ...]:
            self.cost_rows_calls.append(tuple(indexes))
            return tuple(f"row-{self.sample_ids[index]}" for index in indexes)

    class _PerRowCostRowSource(_Dataset):
        def __init__(self, sample_ids: Sequence[str]) -> None:
            super().__init__(sample_ids)
            self.cost_row_calls: list[int] = []

        def cost_row(self, index: int) -> str:
            self.cost_row_calls.append(index)
            return f"row-{self.sample_ids[index]}"

    first = _BatchCostRowsSource(("a", "b"))
    second = _PerRowCostRowSource(("c", "d"))
    dataset = SegmentedDataset(
        (
            DatasetSegment("first", 0, 2, first),
            DatasetSegment("second", 2, 2, second),
        ),
        sealed=True,
    )

    rows = dataset.cost_rows((3, 0, -1))

    assert rows == ("row-d", "row-a", "row-d")
    assert first.cost_rows_calls == [(0,)]
    assert first.cost_row_calls == []
    assert second.cost_row_calls == [1, 1]


def test_segmented_dataset_shuffle_rejects_closed_dataset() -> None:
    dataset = SegmentedDataset((), sealed=True)
    dataset.close()

    with pytest.raises(RuntimeError, match="closed"):
        tuple(
            dataset._shuffle(
                shuffle=False,
                seed=0,
                epoch=0,
                num_replicas=1,
                rank=0,
            )
        )


def test_empty_segment_shuffle_validates_requested_prefix() -> None:
    options = {
        "shuffle": False,
        "seed": 0,
        "epoch": 0,
        "num_replicas": 1,
        "rank": 0,
    }

    assert tuple(shuffle_segment_groups((), sample_count=0, **options)) == ()
    with pytest.raises(ValueError, match="within the segment prefix"):
        tuple(shuffle_segment_groups((), sample_count=1, **options))
    with shuffle_prefix(1):
        with pytest.raises(ValueError, match="exceeds the source length"):
            tuple(shuffle_segment_groups((), **options))


def test_segment_shuffle_keeps_large_range_group_lazy() -> None:
    count = 1_000_000
    dataset = _GroupDataset(count, (range(count),))
    segment = DatasetSegment("large", 0, count, dataset)

    group = next(
        shuffle_segment_groups(
            (segment,),
            shuffle=False,
            seed=0,
            epoch=0,
            num_replicas=1,
            rank=0,
        )
    )

    assert not isinstance(group, tuple)
    assert len(group) == count
    assert group[0] == 0
    assert group[-1] == count - 1


def test_segment_shuffle_does_not_iterate_source_group() -> None:
    dataset = _GroupDataset(3, (_NoIterIndexes((2, 0, 1)),))
    segment = DatasetSegment("lazy", 0, 3, dataset)

    group = next(
        shuffle_segment_groups(
            (segment,),
            shuffle=False,
            seed=0,
            epoch=0,
            num_replicas=1,
            rank=0,
        )
    )

    assert tuple(group) == (2, 0, 1)


def test_segment_shuffle_rejects_boolean_indexes() -> None:
    dataset = _GroupDataset(1, ((True,),))
    segment = DatasetSegment("boolean", 0, 1, dataset)

    with pytest.raises(ValueError, match="source shuffle indexes must be integers"):
        tuple(
            shuffle_segment_groups(
                (segment,),
                shuffle=False,
                seed=0,
                epoch=0,
                num_replicas=1,
                rank=0,
            )
        )


def test_audio_waveform_view_batch_reads_and_keeps_existing_waveform() -> None:
    waveform = torch.tensor([[1.0, 2.0]])

    class ExistingWaveformDataset(_Dataset):
        def __getitem__(self, index: int) -> Sample:
            return {
                (Role.SOURCE, Modality.AUDIO): AudioItem(
                    views={AudioView.WAVEFORM: (waveform, 24_000)}
                )
            }

    source = ExistingWaveformDataset(("row-0", "row-1"))
    dataset = AudioWaveformView(
        source,
        (Role.SOURCE,),
        audio_loader=lambda _payload: pytest.fail("existing waveform was decoded"),
    )

    samples = dataset.__getitems__((1, 0, 1))

    assert source.batch_reads == [(1, 0, 1)]
    for sample in samples:
        audio = sample[Role.SOURCE, Modality.AUDIO]
        assert isinstance(audio, AudioItem)
        assert audio.waveform() == (waveform, 24_000)


def test_audio_waveform_view_pickles_ordinary_and_growing_sources() -> None:
    ordinary = AudioWaveformView(_Dataset(("row-0",)), (Role.SOURCE,))
    restored = pickle.loads(pickle.dumps(ordinary))

    assert type(restored) is AudioWaveformView
    assert restored.sample_id(0) == "row-0"

    growing_source = _GrowingAudioDataset()
    growing_source.append("first", ("row-0",))
    growing = AudioWaveformView(growing_source, (Role.SOURCE,))
    restored_growing = pickle.loads(pickle.dumps(growing))

    assert restored_growing.follows_segment_growth
    assert [segment.segment_id for segment in restored_growing.segments] == ["first"]


def test_audio_waveform_view_preserves_fixed_segments() -> None:
    source = SegmentedDataset(
        (
            DatasetSegment("first", 0, 1, _Dataset(("row-0",))),
            DatasetSegment("second", 1, 1, _Dataset(("row-1",))),
        ),
        sealed=False,
        universe_id="fixed-audio",
    )
    view = AudioWaveformView(source, (Role.SOURCE,))

    assert [segment.segment_id for segment in view.segments] == ["first", "second"]
    assert [segment.dataset.sample_id(0) for segment in view.segments] == [
        "row-0",
        "row-1",
    ]

    restored = pickle.loads(pickle.dumps(view))
    assert [segment.segment_id for segment in restored.segments] == ["first", "second"]


def test_audio_waveform_view_preserves_growing_segments_for_decisions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    source = _GrowingAudioDataset()
    source.append("first", ("row-0", "row-1"))

    def dataset_factory() -> AudioWaveformView:
        return AudioWaveformView(
            source,
            (Role.SOURCE,),
            audio_loader=lambda _payload: (torch.zeros(1, 4), 16),
        )

    view = FilterRule("growing-waveform", lambda: lambda _sample: True).bind(
        dataset_factory=dataset_factory,
        input_id="growing-waveform-input",
    )

    first = view.produce(device="cpu", num_workers=0, write_workers=0)

    assert (first.total_samples, first.completed_samples) == (2, 2)
    decoded = dataset_factory()
    try:
        assert decoded.follows_segment_growth
        assert not decoded.sealed
        assert decoded.segment_catalog_id() == "growing-audio-catalog"
        assert [segment.segment_id for segment in decoded.segments] == ["first"]
        # Filter fragments address rows inside each immutable decision segment.
        assert decoded.segments[0].dataset.global_index(1) == 1
    finally:
        decoded.close()

    source.append("second", ("row-2", "row-3"))
    decoded = dataset_factory()
    try:
        assert [segment.segment_id for segment in decoded.segments] == [
            "first",
            "second",
        ]
    finally:
        decoded.close()
    second = view.produce(device="cpu", num_workers=0, write_workers=0)

    assert (second.total_samples, second.completed_samples) == (4, 4)
    with view.open() as selected:
        assert [selected.sample_id(index) for index in range(len(selected))] == [
            "row-0",
            "row-1",
            "row-2",
            "row-3",
        ]


def test_audio_waveform_segments_follow_parent_lifecycle() -> None:
    source = _GrowingAudioDataset()
    source.append("first", ("row-0",))
    view = AudioWaveformView(
        source,
        (Role.SOURCE,),
        audio_loader=lambda _payload: (torch.zeros(1, 4), 16),
    )
    segment = view.segments[0].dataset

    view.close()

    with pytest.raises(RuntimeError, match="closed"):
        len(segment)
    with pytest.raises(RuntimeError, match="closed"):
        segment[0]
    with pytest.raises(RuntimeError, match="closed"):
        segment.sample_id(0)
    with pytest.raises(RuntimeError, match="closed"):
        segment.global_index(0)
    with pytest.raises(RuntimeError, match="closed"):
        segment.cost_row(0)


def test_audio_waveform_view_validates_missing_audio_and_duration() -> None:
    class InvalidDataset(_Dataset):
        def __getitem__(self, index: int) -> Sample:
            if index == 0:
                return {}
            return {
                (Role.SOURCE, Modality.AUDIO): AudioItem(
                    views={AudioView.FILE: FileBytes(b"audio", ".wav")}
                )
            }

    dataset = AudioWaveformView(
        InvalidDataset(("missing", "duration")),
        (Role.SOURCE,),
        trim_to_duration=True,
        audio_loader=lambda _payload: (torch.zeros(1, 4), 16),
    )

    with pytest.raises(TypeError, match="missing AudioItem"):
        dataset[0]
    with pytest.raises(ValueError, match="invalid duration metadata"):
        dataset[1]
