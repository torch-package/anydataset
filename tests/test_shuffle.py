from __future__ import annotations

from collections.abc import Iterator, Sequence

from anydataset.dataset._shuffle import shuffle_index_groups


def test_large_shuffle_streams_without_consuming_all_groups() -> None:
    consumed = 0

    def groups():
        nonlocal consumed
        for index in range(20_000):
            consumed += 1
            yield (index,)

    iterator = shuffle_index_groups(
        groups(),
        shuffle=True,
        seed=7,
        epoch=0,
        num_replicas=1,
        rank=0,
    )
    next(iterator)
    assert consumed <= 4_097


def test_large_single_group_is_sample_bounded() -> None:
    consumed = 0

    class CountingSequence(Sequence[int]):
        def __len__(self) -> int:
            return 1_000_000

        def __getitem__(self, index: int | slice) -> int | Sequence[int]:
            nonlocal consumed
            if isinstance(index, slice):
                start, stop, step = index.indices(len(self))
                return tuple(self[position] for position in range(start, stop, step))
            if index < 0:
                index += len(self)
            if index < 0 or index >= len(self):
                raise IndexError(index)
            consumed += 1
            return index

        def __iter__(self) -> Iterator[int]:
            for index in range(len(self)):
                yield self[index]

    iterator = shuffle_index_groups(
        (CountingSequence(),),
        shuffle=True,
        seed=7,
        epoch=0,
        num_replicas=1,
        rank=0,
    )
    first = next(iterator)

    # The first result is bounded by the sample planning window plus one
    # bounded chunk; it must not enumerate the million-item source group.
    assert len(first) <= 4096
    assert consumed < 100_000


def test_large_non_shuffle_group_is_sample_bounded() -> None:
    consumed = 0

    class CountingSequence(Sequence[int]):
        def __len__(self) -> int:
            return 1_000_000

        def __getitem__(self, index: int | slice) -> int | Sequence[int]:
            nonlocal consumed
            if isinstance(index, slice):
                start, stop, step = index.indices(len(self))
                return tuple(self[position] for position in range(start, stop, step))
            if index < 0:
                index += len(self)
            if index < 0 or index >= len(self):
                raise IndexError(index)
            consumed += 1
            return index

        def __iter__(self) -> Iterator[int]:
            for index in range(len(self)):
                yield self[index]

    iterator = shuffle_index_groups(
        (CountingSequence(),),
        shuffle=False,
        seed=7,
        epoch=0,
        num_replicas=1,
        rank=0,
    )
    first = next(iterator)

    assert len(first) <= 4096
    assert consumed <= 4096


def test_large_group_chunks_cover_every_index() -> None:
    count = 10_000
    groups = shuffle_index_groups(
        (range(count),),
        shuffle=True,
        seed=3,
        epoch=1,
        num_replicas=1,
        rank=0,
    )

    indexes = [index for group in groups for index in group]

    assert sorted(indexes) == list(range(count))
    assert len(indexes) == count


def test_small_shuffle_keeps_deterministic_order() -> None:
    groups = [(index,) for index in range(8)]
    first = list(
        shuffle_index_groups(
            groups,
            shuffle=True,
            seed=7,
            epoch=2,
            num_replicas=1,
            rank=0,
        )
    )
    second = list(
        shuffle_index_groups(
            groups,
            shuffle=True,
            seed=7,
            epoch=2,
            num_replicas=1,
            rank=0,
        )
    )
    assert first == second
