from __future__ import annotations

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
