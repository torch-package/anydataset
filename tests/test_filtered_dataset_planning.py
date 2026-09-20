from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import cast

import numpy as np
from anydataset.dataset.metadata import Column, Field, Metadata

from anydataset import AnyDataset, FilterRule, Spec, register_source
from anydataset.dataset import MapStyleABC, SelectionView
from anydataset.dataset.source.registry import source_exists
from anydataset.filter import FilterPipeline
from anydataset.types import AudioItem, AudioView, Modality, Role, Sample


KEY = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM, "num_frames")

_SOURCE = "unit_test_filtered_dataset_planning"


class _PlanningRows(MapStyleABC):
    def __init__(self, values: Sequence[int]) -> None:
        self.values = tuple(values)
        self.payload_calls: list[int] = []
        self.cost_calls: list[int] = []

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int) -> Sample:
        self.payload_calls.append(index)
        return {
            (Role.DEFAULT, Modality.AUDIO): AudioItem(
                views={AudioView.WAVEFORM: self.values[index]},
            )
        }

    @property
    def metadata(self):
        return Metadata.from_columns(
            (Field(KEY),), {KEY: Column((np.asarray(self.values) + 1) * 10)}
        )

    def sample_id(self, index: int) -> str:
        return f"planning:{self.values[index]}"

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        if num_replicas != 1 or rank != 0:
            raise AssertionError("selection must request the complete base ordering")
        groups = (
            ((4, 5, 6, 7), (0, 1, 2, 3)) if shuffle else ((0, 1, 2, 3), (4, 5, 6, 7))
        )
        yield from groups


class _PlanningSource:
    def prepare(self, spec: Spec, cache_path: Path) -> _PlanningRows:
        del cache_path
        return _PlanningRows(spec.load_options["values"])


class _PlanningDataset(AnyDataset):
    @property
    def metadata(self):
        return self.dataset.metadata


def _dataset() -> AnyDataset:
    if not source_exists(_SOURCE):
        register_source(_SOURCE, _PlanningSource)
    return _PlanningDataset(
        Spec(
            source=_SOURCE,
            path="/tmp/filtered-planning",
            load_options={"values": list(range(8))},
        )
    )


def _value(sample: Sample) -> int:
    item = cast(AudioItem, sample[Role.DEFAULT, Modality.AUDIO])
    return item.views[AudioView.WAVEFORM]


def _selection_factory():
    return lambda sample: _value(sample) not in {2, 5}


def _edge_factory():
    return lambda sample: _value(sample) in {0, 3, 4, 7}


def _filtered(dataset: AnyDataset):
    dataset.prepare()
    return FilterRule("planning-selection", _selection_factory).apply(
        dataset_factory=lambda: dataset,
        device="cpu",
    )


def _groups(
    dataset,
    *,
    rank: int,
    epoch: int = 0,
) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(group)
        for group in dataset._shuffle(
            shuffle=True,
            seed=0,
            epoch=epoch,
            num_replicas=2,
            rank=rank,
        )
    )


def test_metadata_projects_without_reading_selected_payload(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    dataset = _dataset()
    filtered = _filtered(dataset)
    rows = dataset.dataset
    assert isinstance(rows, _PlanningRows)
    rows.payload_calls.clear()
    rows.cost_calls.clear()

    facts = filtered.metadata[2]

    assert facts == {KEY: 40}
    assert rows.payload_calls == []


def test_shuffle_preserves_groups_and_balances_selected_positions(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    filtered = _filtered(_dataset())

    first = _groups(filtered, rank=0)
    second = _groups(filtered, rank=1)

    first_indexes = {index for group in first for index in group}
    second_indexes = {index for group in second for index in group}

    # The selected view owns a fixed canonical logical interval per rank;
    # epoch-local shuffling only changes order within that interval.
    assert first_indexes == {0, 1, 2}
    assert second_indexes == {3, 4, 5}
    assert len(first_indexes) == len(second_indexes) == 3
    assert first_indexes.isdisjoint(second_indexes)
    assert {
        index for groups in (first, second) for group in groups for index in group
    } == set(range(len(filtered)))

    next_first = _groups(filtered, rank=0, epoch=1)
    next_second = _groups(filtered, rank=1, epoch=1)
    assert {index for group in next_first for index in group} == first_indexes
    assert {index for group in next_second for index in group} == second_indexes


def test_chained_filter_shuffle_uses_physical_index_space(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    dataset = _dataset()
    selection = FilterRule("planning-selection", _selection_factory)
    edge = FilterRule("planning-edge", _edge_factory)
    selection.bind(dataset_factory=lambda: dataset).produce(
        device="cpu",
        write_workers=0,
    )
    edge.bind(dataset_factory=lambda: dataset).produce(
        device="cpu",
        write_workers=0,
    )
    filtered = cast(
        SelectionView,
        FilterPipeline()
        .append(selection)
        .append(edge)
        .open(dataset_factory=lambda: dataset),
    )

    first = _groups(filtered, rank=0)
    second = _groups(filtered, rank=1)

    assert filtered.indices == (0, 3, 4, 7)
    first_indexes = {index for group in first for index in group}
    second_indexes = {index for group in second for index in group}

    # Rank ownership is defined over the filtered view's logical positions,
    # while payload lookup still resolves those positions in physical space.
    assert first_indexes == {0, 1}
    assert second_indexes == {2, 3}
    assert first_indexes.isdisjoint(second_indexes)
    assert {
        index for groups in (first, second) for group in groups for index in group
    } == {
        0,
        1,
        2,
        3,
    }
    assert {filtered.indices[index] for index in first_indexes} == {0, 3}
    assert {filtered.indices[index] for index in second_indexes} == {4, 7}

    next_first = _groups(filtered, rank=0, epoch=1)
    next_second = _groups(filtered, rank=1, epoch=1)
    assert {index for group in next_first for index in group} == first_indexes
    assert {index for group in next_second for index in group} == second_indexes
