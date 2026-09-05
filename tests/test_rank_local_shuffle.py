from __future__ import annotations

from collections.abc import Iterator, Sequence

from anydataset.dataset import (
    AnyDataset,
    DatasetSegment,
    MapStyleABC,
    OrderedIndexView,
    SegmentedDataset,
)
from anydataset.dataset._shuffle import (
    contiguous_rank_range,
    rank_local_index_shuffle_groups,
    rank_local_shuffle_groups,
    shuffle_prefix,
)
from anydataset.types import AudioItem, AudioView, Modality, Role, Sample, Source, Spec


def _flatten(groups: Iterator[Sequence[int]]) -> tuple[int, ...]:
    return tuple(index for group in groups for index in group)


def test_rank_local_shuffle_keeps_ownership_fixed_across_epochs() -> None:
    groups = (range(0, 4), range(4, 8), range(8, 12), range(12, 16))
    rank_indexes = []
    for rank in range(3):
        expected = set(contiguous_rank_range(16, 3, rank))
        epoch_indexes = []
        for seed, epoch in ((0, 0), (0, 1), (17, 4)):
            indexes = _flatten(
                rank_local_shuffle_groups(
                    groups,
                    sample_count=16,
                    shuffle=True,
                    seed=seed,
                    epoch=epoch,
                    num_replicas=3,
                    rank=rank,
                )
            )
            assert set(indexes) == expected
            assert len(indexes) == len(expected)
            epoch_indexes.append(set(indexes))
        assert epoch_indexes == [expected, expected, expected]
        rank_indexes.append(
            set(
                _flatten(
                    rank_local_shuffle_groups(
                        groups,
                        sample_count=16,
                        shuffle=True,
                        seed=0,
                        epoch=0,
                        num_replicas=3,
                        rank=rank,
                    )
                )
            )
        )

    assert rank_indexes[0].isdisjoint(rank_indexes[1])
    assert rank_indexes[0].isdisjoint(rank_indexes[2])
    assert rank_indexes[1].isdisjoint(rank_indexes[2])
    assert set.union(*rank_indexes) == set(range(16))


def test_interleaved_index_groups_use_canonical_rank_intervals() -> None:
    groups = (range(0, 6, 2), range(1, 6, 2))
    ranks = [
        {
            index
            for group in rank_local_index_shuffle_groups(
                groups,
                sample_count=6,
                shuffle=True,
                seed=7,
                epoch=epoch,
                num_replicas=2,
                rank=rank,
            )
            for index in group
        }
        for epoch in (0, 1)
        for rank in range(2)
    ]

    assert ranks[0] == ranks[2] == {0, 1, 2}
    assert ranks[1] == ranks[3] == {3, 4, 5}


class _MapDataset(MapStyleABC):
    def __init__(self) -> None:
        self.shuffle_calls: list[bool] = []

    def __len__(self) -> int:
        return 16

    def __getitem__(self, index: int) -> Sample:
        return {
            (Role.DEFAULT, Modality.AUDIO): AudioItem(views={AudioView.WAVEFORM: index})
        }

    def sample_id(self, index: int) -> str:
        return f"sample-{index}"


class _SegmentChild(_MapDataset):
    def __len__(self) -> int:
        return 8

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
        self.shuffle_calls.append(shuffle)
        yield range(8) if not shuffle else range(7, -1, -1)


def test_map_style_shuffle_uses_the_same_rank_shard_as_non_shuffle() -> None:
    dataset = _MapDataset()
    for rank in range(3):
        non_shuffle = set(
            _flatten(
                dataset._shuffle(
                    shuffle=False,
                    seed=0,
                    epoch=0,
                    num_replicas=3,
                    rank=rank,
                )
            )
        )
        for epoch in (0, 1, 8):
            shuffled = set(
                _flatten(
                    dataset._shuffle(
                        shuffle=True,
                        seed=31,
                        epoch=epoch,
                        num_replicas=3,
                        rank=rank,
                    )
                )
            )
            assert shuffled == non_shuffle


def test_ordered_view_shuffle_owns_logical_positions_before_epoch_order() -> None:
    dataset = OrderedIndexView(_MapDataset(), (3, 0, 4, 2))

    rank_indexes = [
        {
            index
            for group in dataset._shuffle(
                shuffle=True,
                seed=31,
                epoch=epoch,
                num_replicas=2,
                rank=rank,
            )
            for index in group
        }
        for epoch in (0, 1)
        for rank in range(2)
    ]

    assert rank_indexes[0] == rank_indexes[2] == {0, 1}
    assert rank_indexes[1] == rank_indexes[3] == {2, 3}


def test_index_grouped_any_dataset_honors_active_shuffle_prefix() -> None:
    class _GroupedSource:
        def __len__(self) -> int:
            return 16

        def iter_index_groups(self) -> Iterator[range]:
            yield range(16)

    dataset = AnyDataset(Spec(source=Source.HF, path="unused"))
    dataset._dataset = _GroupedSource()

    with shuffle_prefix(5):
        indexes = _flatten(
            dataset._shuffle(
                shuffle=True,
                seed=0,
                epoch=0,
                num_replicas=2,
                rank=0,
            )
        )

    assert set(indexes) == {0, 1, 2}


def test_segment_children_are_canonical_before_rank_local_shuffle() -> None:
    first = _SegmentChild()
    second = _SegmentChild()
    dataset = SegmentedDataset(
        (
            DatasetSegment("first", 0, 8, first),
            DatasetSegment("second", 8, 8, second),
        ),
        sealed=True,
    )

    ranks = [
        set(
            _flatten(
                dataset._shuffle(
                    shuffle=True,
                    seed=0,
                    epoch=epoch,
                    num_replicas=2,
                    rank=rank,
                )
            )
        )
        for epoch in (0, 1)
        for rank in range(2)
    ]

    assert first.shuffle_calls == [False] * 4
    assert second.shuffle_calls == [False] * 4
    assert ranks[0] == ranks[2] == set(range(8))
    assert ranks[1] == ranks[3] == set(range(8, 16))
