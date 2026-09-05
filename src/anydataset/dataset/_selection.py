from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterator, Sequence
from itertools import islice
from typing import TYPE_CHECKING

from ._shuffle import (
    contiguous_rank_index_groups,
    contiguous_rank_range,
    shuffle_index_groups,
)

if TYPE_CHECKING:
    from .abc import MapStyleABC


_MAX_SELECTED_GROUP_SAMPLES = 4096


def selected_index_groups(
    dataset: MapStyleABC,
    indices: Sequence[int],
    *,
    shuffle: bool,
    seed: int,
    epoch: int,
    num_replicas: int,
    rank: int,
    indices_sorted: bool = False,
) -> Iterator[Sequence[int]]:
    """Map base index groups into a selected dataset's position space.

    ``OrderedIndexView`` accepts an arbitrary caller-defined order and thus
    needs the compatibility dictionary below.  Selection views, on the other
    hand, expose universe-order indexes; callers can opt into the sorted path
    so a large selected index list is searched logarithmically instead of being
    copied into another O(N) dictionary before the first source group arrives.
    """

    if type(indices_sorted) is not bool:
        raise TypeError("indices_sorted must be a boolean.")
    positions = (
        None
        if indices_sorted
        else {index: position for position, index in enumerate(indices)}
    )
    index_count = len(indices) if indices_sorted else 0
    owned = None
    if not shuffle:
        owned = contiguous_rank_range(len(indices), num_replicas, rank)
        if owned.stop <= owned.start:
            return
    groups = dataset._shuffle(
        # Stable rank ownership is assigned before epoch ordering.  Asking
        # the base for its unshuffled source groups gives this view one fixed
        # local shard; the selected shard is shuffled independently below.
        shuffle=False if shuffle else shuffle,
        seed=seed,
        epoch=epoch,
        num_replicas=1,
        rank=0,
    )

    def selected_groups() -> Iterator[Sequence[int]]:
        for group in groups:
            source = iter(group)
            while chunk := tuple(islice(source, _MAX_SELECTED_GROUP_SAMPLES)):
                if indices_sorted:
                    selected = []
                    for index in chunk:
                        position = bisect_left(indices, index, hi=index_count)
                        if position < index_count and indices[position] == index:
                            selected.append(position)
                else:
                    # ``positions`` is populated above whenever the
                    # compatibility (arbitrary-order) path is selected.
                    assert positions is not None
                    selected = [
                        positions[index] for index in chunk if index in positions
                    ]
                if selected:
                    yield selected

    # The source groups may be ordered by physical source index rather than
    # by the view's logical position (OrderedIndexView is the important case).
    # Assign rank ownership from the mapped positions themselves so a view's
    # rank-local shard remains the same as its canonical logical order.
    local = contiguous_rank_index_groups(
        selected_groups(),
        sample_count=len(indices),
        num_replicas=num_replicas,
        rank=rank,
    )
    if shuffle:
        yield from shuffle_index_groups(
            local,
            shuffle=True,
            seed=seed,
            epoch=epoch,
            num_replicas=1,
            rank=0,
        )
        return

    assert owned is not None
    yield from local


__all__: list[str] = []
