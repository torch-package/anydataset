from __future__ import annotations

import pickle
from collections.abc import Iterator, Sequence

import pytest
from torch.utils.data import Dataset

from anydataset.dataset import MapStyleABC, OrderedIndexView
from anydataset.types import AudioItem, AudioView, Modality, Role, Sample


class _Dataset(MapStyleABC):
    def __init__(self, values: Sequence[int]) -> None:
        self.values = tuple(values)

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int) -> Sample:
        return {
            (Role.DEFAULT, Modality.AUDIO): AudioItem(
                views={AudioView.WAVEFORM: self.values[index]}
            )
        }

    def cost_row(self, index: int) -> object:
        return {"cost_index": index}

    def global_index(self, index: int) -> int:
        return 100 + index

    def sample_id(self, index: int) -> str:
        return f"sample-{index}"

    def universe_id(self) -> str:
        return "ordered-index-test-v1"

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        del seed, epoch
        if num_replicas != 1 or rank != 0:
            raise AssertionError("view must request the complete base ordering")
        groups = ((2, 3), (0, 1), (4,)) if shuffle else ((0, 1), (2, 3), (4,))
        yield from groups


def _values(dataset: OrderedIndexView) -> list[int]:
    values: list[int] = []
    for sample in dataset:
        audio = sample[Role.DEFAULT, Modality.AUDIO]
        assert isinstance(audio, AudioItem)
        value = audio.views[AudioView.WAVEFORM]
        assert isinstance(value, int)
        values.append(value)
    return values


def _shuffled(dataset: OrderedIndexView, *, rank: int) -> tuple[int, ...]:
    return tuple(
        index
        for group in dataset._shuffle(
            shuffle=True,
            seed=0,
            epoch=0,
            num_replicas=2,
            rank=rank,
        )
        for index in group
    )


def test_preserves_explicit_order_and_delegates_rows() -> None:
    selected = OrderedIndexView(_Dataset(range(5)), (3, 0, 2))

    assert _values(selected) == [3, 0, 2]
    assert selected.indices == (3, 0, 2)
    assert selected.cost_row(1) == {"cost_index": 0}
    assert selected.global_index(2) == 102
    assert selected.sample_id(1) == "sample-0"
    assert selected.universe_id() == "ordered-index-test-v1"


@pytest.mark.parametrize("indices", [(1, 1), (-1,), (3,), (True,)])
def test_rejects_duplicate_or_out_of_range_indices(
    indices: tuple[object, ...],
) -> None:
    with pytest.raises((TypeError, ValueError, IndexError)):
        OrderedIndexView(_Dataset(range(3)), indices)  # type: ignore[arg-type]


def test_preserves_base_groups_and_distributes_positions() -> None:
    selected = OrderedIndexView(_Dataset(range(5)), (3, 0, 4, 2))

    first = _shuffled(selected, rank=0)
    second = _shuffled(selected, rank=1)

    assert first == (3, 1)
    assert second == (0, 2)
    assert set(first).isdisjoint(second)
    assert set(first) | set(second) == set(range(len(selected)))


def test_supports_plain_map_style_dataset() -> None:
    class _PlainDataset(Dataset[Sample]):
        def __len__(self) -> int:
            return 4

        def __getitem__(self, index: int) -> Sample:
            return _Dataset(range(4))[index]

    selected = OrderedIndexView(_PlainDataset(), (3, 1, 2))

    assert _values(selected) == [3, 1, 2]
    assert tuple(
        index
        for group in selected._shuffle(
            shuffle=False,
            seed=0,
            epoch=0,
            num_replicas=2,
            rank=0,
        )
        for index in group
    ) == (0, 2)


def test_pickle_round_trip() -> None:
    selected = OrderedIndexView(_Dataset(range(5)), (4, 1))

    restored = pickle.loads(pickle.dumps(selected))

    assert restored.indices == (4, 1)
    assert _values(restored) == [4, 1]


def test_context_manager_forwards_lifecycle_once() -> None:
    class _OwnedDataset(_Dataset):
        def __init__(self) -> None:
            super().__init__(range(3))
            self.enter_calls = 0
            self.close_calls = 0

        def __enter__(self) -> _OwnedDataset:
            self.enter_calls += 1
            return self

        def close(self) -> None:
            self.close_calls += 1

    owner = _OwnedDataset()
    selected = OrderedIndexView(owner, (2, 0))

    with selected as opened:
        assert opened is selected
        assert _values(opened) == [2, 0]

    selected.close()
    assert owner.enter_calls == 1
    assert owner.close_calls == 1
    with pytest.raises(RuntimeError, match="closed"):
        len(selected)
    with pytest.raises(RuntimeError, match="closed"):
        selected[0]
