from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterator, Sequence
from itertools import islice
from typing import TYPE_CHECKING

from ._shuffle import contiguous_rank_range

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
    selected_position = 0
    owned = None
    if not shuffle:
        owned = contiguous_rank_range(len(indices), num_replicas, rank)
        if owned.stop <= owned.start:
            return
    groups = dataset._shuffle(
        shuffle=shuffle,
        seed=seed,
        epoch=epoch,
        num_replicas=1,
        rank=0,
    )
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
                # ``positions`` is populated above whenever the compatibility
                # (arbitrary-order) path is selected.
                assert positions is not None
                selected = [positions[index] for index in chunk if index in positions]
            if not selected:
                continue
            if shuffle:
                offset = (rank - selected_position) % num_replicas
                selected_position += len(selected)
                if offset < len(selected):
                    yield selected[offset::num_replicas]
            else:
                assert owned is not None
                start = max(owned.start - selected_position, 0)
                stop = min(owned.stop - selected_position, len(selected))
                selected_position += len(selected)
                if start < stop:
                    yield selected[start:stop]


__all__: list[str] = []
