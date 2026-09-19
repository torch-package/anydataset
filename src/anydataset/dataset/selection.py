from __future__ import annotations

import operator
from bisect import bisect_left
from collections.abc import Sequence

from .universe import DatasetUniverse
from .view import Selection, _sample_positions
from ._guards import require_prepared


class IndexSelection:
    """Fixed index membership bound to one complete dataset universe."""

    __slots__ = ("_allow_scan", "_indices", "_universe")

    def __init__(
        self,
        universe: DatasetUniverse,
        indices: Sequence[int],
        *,
        allow_scan: bool = False,
    ) -> None:
        if not isinstance(universe, DatasetUniverse):
            raise TypeError("universe must be a DatasetUniverse.")
        if type(allow_scan) is not bool:
            raise TypeError("allow_scan must be a boolean.")
        self._universe = universe
        self._allow_scan = allow_scan
        # An empty membership set needs no universe length; keep it usable as
        # a lazy projection over an unprepared physical source.
        if isinstance(indices, (str, bytes, bytearray)) or not isinstance(
            indices,
            Sequence,
        ):
            # Delegate validation and preserve the public TypeError contract.
            self._indices = _indices(indices, 0)
        elif len(indices) > 0:
            require_prepared(universe, "IndexSelection", allow_scan=allow_scan)
            self._indices = _indices(indices, len(universe))
        else:
            self._indices = ()

    @property
    def universe(self) -> DatasetUniverse:
        return self._universe

    @property
    def indices(self) -> tuple[int, ...]:
        return self._indices

    def _materialized_indices(
        self, *, allow_scan: bool, sample_count: int | None, cached_only: bool = False
    ) -> tuple[int, ...]:
        return self._indices

    def contains(self, universe_index: int) -> bool:
        require_prepared(
            self._universe,
            "IndexSelection",
            allow_scan=getattr(self, "_allow_scan", False),
        )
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

    def __setstate__(self, state: object) -> None:
        """Restore slot state while migrating pickles without ``_allow_scan``."""

        if isinstance(state, tuple) and len(state) == 2:
            namespace, values = state
            if namespace is not None or not isinstance(values, dict):
                raise TypeError("Invalid IndexSelection pickle state.")
        elif isinstance(state, dict):
            values = state
        else:
            raise TypeError("Invalid IndexSelection pickle state.")
        required = {"_indices", "_universe"}
        if not required.issubset(values):
            raise TypeError("Invalid IndexSelection pickle state.")
        self._indices = values["_indices"]
        self._universe = values["_universe"]
        self._allow_scan = values.get("_allow_scan", False)
        if not isinstance(self._indices, tuple) or type(self._allow_scan) is not bool:
            raise TypeError("Invalid IndexSelection pickle state.")
        if not isinstance(self._universe, DatasetUniverse):
            raise TypeError("Invalid IndexSelection pickle universe state.")

    def rebase(
        self,
        universe: DatasetUniverse,
        *,
        allow_scan: bool = False,
    ) -> Selection:
        if not isinstance(universe, DatasetUniverse):
            raise TypeError("universe must be a DatasetUniverse.")
        if type(allow_scan) is not bool:
            raise TypeError("allow_scan must be a boolean.")
        if universe is self.universe:
            return self
        # Identity-preserving rebases are a true no-op.  In particular, an
        # empty selection can be reused on an unprepared universe without
        # probing its physical source.  Only a cross-universe mapping needs
        # source lengths/IDs and therefore the preparation guard.
        require_prepared(self._universe, "IndexSelection.rebase", allow_scan=allow_scan)
        require_prepared(universe, "IndexSelection.rebase", allow_scan=allow_scan)

        target_positions = _sample_positions(universe, allow_scan=allow_scan)
        if len(self.universe) != len(universe):
            raise ValueError("universes do not have one-to-one sample lineage.")
        source_positions = _sample_positions(self.universe, allow_scan=allow_scan)
        source_ids: set[str] = set()
        selected: list[int] = []
        for sample_id, source_index in source_positions.items():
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
        return IndexSelection(
            universe,
            tuple(sorted(selected)),
            allow_scan=allow_scan,
        )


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


def _position(index: int, length: int) -> int:
    position = operator.index(index)
    if position < 0:
        position += length
    if position < 0 or position >= length:
        raise IndexError("selection index out of range")
    return position


__all__ = ["IndexSelection"]
