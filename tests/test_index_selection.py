from __future__ import annotations

import pickle
from collections.abc import Iterator, Sequence

import pytest

from anydataset.dataset import (
    DatasetUniverse,
    IndexSelection,
    MapStyleABC,
    Selection,
    SelectionView,
)
from anydataset.types import AudioItem, AudioView, Modality, Role, Sample


class _Dataset(MapStyleABC):
    def __init__(
        self,
        values: Sequence[int],
        sample_ids: Sequence[str] | None = None,
    ) -> None:
        self.values = tuple(values)
        self.sample_ids = (
            tuple(f"sample-{value}" for value in values)
            if sample_ids is None
            else tuple(sample_ids)
        )

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int) -> Sample:
        return {
            (Role.DEFAULT, Modality.AUDIO): AudioItem(
                views={AudioView.WAVEFORM: self.values[index]}
            )
        }

    def sample_id(self, index: int) -> str:
        return self.sample_ids[index]

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        groups = ((2, 3), (0, 1), (4,)) if shuffle else ((0, 1), (2, 3), (4,))
        for group in groups:
            yield tuple(index for index in group if index % num_replicas == rank)


def _values(dataset: SelectionView) -> list[int]:
    return [
        sample[Role.DEFAULT, Modality.AUDIO].views[AudioView.WAVEFORM]
        for sample in dataset
    ]


def test_index_selection_is_membership_bound_to_one_universe() -> None:
    universe = DatasetUniverse(_Dataset(range(5)))
    selected = IndexSelection(universe, (1, 3, 4))

    assert isinstance(selected, Selection)
    assert not isinstance(selected, MapStyleABC)
    assert selected.universe is universe
    assert selected.indices == (1, 3, 4)
    assert len(selected) == 3
    assert selected.contains(1) is True
    assert selected.contains(2) is False
    assert selected.selected_index(1) == 3
    assert selected.selected_index(-1) == 4


def test_universe_select_constructs_the_only_payload_view() -> None:
    universe = DatasetUniverse(_Dataset(range(5)))
    selected = IndexSelection(universe, (1, 3, 4))

    view = universe.select(selected)

    assert isinstance(view, SelectionView)
    assert view.selections == (selected,)
    assert _values(view) == [1, 3, 4]


def test_empty_selection() -> None:
    universe = DatasetUniverse(_Dataset(range(3)))
    selected = IndexSelection(universe, ())

    assert len(selected) == 0
    assert selected.indices == ()
    assert list(universe.select(selected)) == []


@pytest.mark.parametrize("indices", [(1, 1), (2, 1), (-1,), (3,), (True,)])
def test_rejects_invalid_indices(indices: tuple[object, ...]) -> None:
    universe = DatasetUniverse(_Dataset(range(3)))
    with pytest.raises((TypeError, ValueError)):
        IndexSelection(universe, indices)  # type: ignore[arg-type]


def test_rejects_raw_dataset_instead_of_universe() -> None:
    with pytest.raises(TypeError, match="DatasetUniverse"):
        IndexSelection(_Dataset(range(3)), (1,))  # type: ignore[arg-type]


def test_pickle_round_trip() -> None:
    selected = IndexSelection(DatasetUniverse(_Dataset(range(5))), (1, 4))

    restored = pickle.loads(pickle.dumps(selected))

    assert restored.indices == (1, 4)
    assert _values(restored.universe.select(restored)) == [1, 4]


def test_rebase_uses_sample_lineage_and_target_order() -> None:
    source = DatasetUniverse(_Dataset((10, 20, 30), ("a", "b", "c")))
    target = DatasetUniverse(_Dataset((300, 100, 200), ("c", "a", "b")))
    selected = IndexSelection(source, (0, 2))

    rebased = selected.rebase(target)

    assert isinstance(rebased, IndexSelection)
    assert rebased.indices == (0, 1)
    assert _values(target.select(rebased)) == [300, 100]


def test_rebase_requires_one_to_one_lineage() -> None:
    source = DatasetUniverse(_Dataset((10, 20), ("a", "b")))
    target = DatasetUniverse(_Dataset((30, 40), ("a", "c")))

    with pytest.raises(ValueError, match="missing sample_id 'b'"):
        IndexSelection(source, (0,)).rebase(target)


def test_view_rejects_selection_from_another_universe() -> None:
    first = DatasetUniverse(_Dataset((1,), ("a",)))
    second = DatasetUniverse(_Dataset((2,), ("a",)))
    selection = IndexSelection(first, (0,))

    with pytest.raises(ValueError, match="this universe"):
        second.select(selection)
    with pytest.raises(ValueError, match="view universe"):
        second.select(IndexSelection(second, (0,))).select(selection)
