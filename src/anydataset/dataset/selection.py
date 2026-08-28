from __future__ import annotations

import operator
from bisect import bisect_left
from collections.abc import Sequence

from .universe import DatasetUniverse
from .view import Selection


class IndexSelection:
    """Fixed index membership bound to one complete dataset universe."""

    __slots__ = ("_indices", "_universe")

    def __init__(
        self,
        universe: DatasetUniverse,
        indices: Sequence[int],
    ) -> None:
        if not isinstance(universe, DatasetUniverse):
            raise TypeError("universe must be a DatasetUniverse.")
        self._universe = universe
        self._indices = _indices(indices, len(universe))

    @property
    def universe(self) -> DatasetUniverse:
        return self._universe

    @property
    def indices(self) -> tuple[int, ...]:
        return self._indices

    def contains(self, universe_index: int) -> bool:
        position = _position(universe_index, len(self.universe))
        offset = bisect_left(self.indices, position)
        return offset < len(self.indices) and self.indices[offset] == position

    def selected_index(self, position: int) -> int:
        return self.indices[_position(position, len(self.indices))]

    def __len__(self) -> int:
        return len(self.indices)

    def resolved_length(self) -> int:
        """Return the already materialized selected cardinality."""

        return len(self._indices)

    @property
    def resolved_indices(self) -> tuple[int, ...]:
        """Return the already materialized selected positions."""

        return self._indices

    def rebase(self, universe: DatasetUniverse) -> Selection:
        if not isinstance(universe, DatasetUniverse):
            raise TypeError("universe must be a DatasetUniverse.")
        if universe is self.universe:
            return self

        target_positions = _sample_positions(universe)
        if len(self.universe) != len(universe):
            raise ValueError("universes do not have one-to-one sample lineage.")
        source_ids: set[str] = set()
        selected: list[int] = []
        for source_index in range(len(self.universe)):
            sample_id = self.universe.sample_id(source_index)
            if sample_id in source_ids:
                raise ValueError(
                    f"duplicate sample_id {sample_id!r} in source universe."
                )
            source_ids.add(sample_id)
            try:
                target_index = target_positions[sample_id]
            except KeyError as exc:
                raise ValueError(
                    f"target universe is missing sample_id {sample_id!r}."
                ) from exc
            if self.contains(source_index):
                selected.append(target_index)
        if len(source_ids) != len(target_positions):
            raise ValueError("universes do not have one-to-one sample lineage.")
        return IndexSelection(universe, tuple(sorted(selected)))


def _indices(values: Sequence[int], length: int) -> tuple[int, ...]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise TypeError("indices must be a sequence of integers.")
    output: list[int] = []
    previous = -1
    for position, value in enumerate(values):
        if type(value) is not int:
            raise TypeError(f"indices[{position}] must be an integer.")
        if value <= previous:
            raise ValueError("indices must be strictly increasing.")
        if value >= length:
            raise ValueError("index exceeds the universe length.")
        output.append(value)
        previous = value
    return tuple(output)


def _sample_positions(universe: DatasetUniverse) -> dict[str, int]:
    positions: dict[str, int] = {}
    for index in range(len(universe)):
        sample_id = universe.sample_id(index)
        if sample_id in positions:
            raise ValueError(f"duplicate sample_id {sample_id!r} in target universe.")
        positions[sample_id] = index
    return positions


def _position(index: int, length: int) -> int:
    position = operator.index(index)
    if position < 0:
        position += length
    if position < 0 or position >= length:
        raise IndexError("selection index out of range")
    return position


__all__ = ["IndexSelection"]
