"""Typed, payload-free sample facts; cost interpretation belongs to callers.

Fields identify a canonical role/modality/view and one fact about that view.
Batch reads return independent arrays. Zero-copy access, where supported by a
backend, has a separate explicit lifetime and is not part of this protocol.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
import operator
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from ..types.item import Modality, Role, View


Key: TypeAlias = tuple[Role, Modality, View, str]
Array: TypeAlias = np.ndarray[tuple[int, ...], np.dtype[Any]]
Indexes: TypeAlias = (
    Sequence[int] | np.ndarray[tuple[int, ...], np.dtype[np.integer[Any]]]
)
Row: TypeAlias = Mapping[Key, int | float | bool | Array | None]

_DTYPES = frozenset(
    {
        "bool",
        "int8",
        "uint8",
        "int16",
        "uint16",
        "int32",
        "uint32",
        "int64",
        "uint64",
        "float32",
        "float64",
    }
)


@dataclass(frozen=True)
class Field:
    """One fixed-width fact, with explicit view identity and value semantics."""

    key: Key
    dtype: str = "int64"
    shape: tuple[int, ...] = ()
    unit: str | None = None
    nullable: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.key, tuple) or len(self.key) != 4:
            raise TypeError("Metadata key must be (role, modality, view, name).")
        role, modality, view, name = self.key
        if not isinstance(role, Role) or not isinstance(modality, Modality):
            raise TypeError("Metadata fields require canonical role and modality.")
        if not isinstance(view, modality.view_type()):
            raise TypeError("Metadata field view does not match its modality.")
        if not isinstance(name, str) or not name:
            raise ValueError("Metadata field name must be non-empty.")
        if not isinstance(self.dtype, str) or self.dtype not in _DTYPES:
            raise ValueError("Metadata dtype must be a supported fixed-width number.")
        if not isinstance(self.shape, tuple) or any(
            type(size) is not int or size <= 0 for size in self.shape
        ):
            raise ValueError("Metadata shape must be a tuple of positive integers.")
        if self.unit is not None and (not isinstance(self.unit, str) or not self.unit):
            raise ValueError("Metadata unit must be a non-empty string or None.")
        if type(self.nullable) is not bool:
            raise TypeError("Metadata nullable must be a boolean.")


@dataclass(frozen=True)
class Column:
    """Values shaped [N, *field.shape], with optional per-row validity [N].

    Invalid rows have no semantic value; callers must consult ``valid``.
    Output arrays cannot mutate persistent metadata, even if callers change
    their local array flags. Writer input validation belongs to the backend.
    """

    values: Array
    valid: NDArray[np.bool_] | None = None


class Metadata(ABC):
    """Read-only, payload-free facts aligned with a dataset's visible indexes."""

    @property
    @abstractmethod
    def fields(self) -> tuple[Field, ...]: ...

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def read_many(
        self,
        indexes: Indexes,
        *,
        fields: Sequence[Key] | None = None,
    ) -> Mapping[Key, Column]:
        """Read only requested fields, preserving index order and duplicates.

        Arrays own their data independently of this reader's lifetime. Missing
        fields raise KeyError; absent values use validity, never guessed facts.
        """

    def __getitem__(self, index: int) -> Row:
        result: dict[Key, int | float | bool | Array | None] = {}
        for key, column in self.read_many((index,)).items():
            if column.valid is not None and not column.valid[0]:
                result[key] = None
            elif column.values.ndim == 1:
                result[key] = column.values[0].item()
            else:
                result[key] = column.values[0].copy()
        return MappingProxyType(result)

    @staticmethod
    def from_columns(
        fields: Sequence[Field], columns: Mapping[Key, Column]
    ) -> Metadata:
        """Own immutable numeric facts for a bounded in-memory dataset/window."""
        return _Columns(tuple(fields), columns)

    def select(self, indexes: Sequence[int]) -> Metadata:
        """Create a fixed row projection; the caller retains the parent reader."""
        length = len(self)
        if isinstance(indexes, range) and (
            not indexes
            or (
                min(indexes[0], indexes[-1]) >= 0
                and max(indexes[0], indexes[-1]) < length
            )
        ):
            return _Selection(self, indexes)
        positions = []
        for index in indexes:
            if isinstance(index, (bool, np.bool_)):
                raise TypeError("Metadata indexes must be integers, not booleans.")
            position = operator.index(index)
            if position < 0:
                position += length
            if position < 0 or position >= length:
                raise IndexError("Metadata selection is outside the snapshot.")
            positions.append(position)
        return _Selection(self, tuple(positions))


class _Selection(Metadata):
    def __init__(self, parent: Metadata, indexes: tuple[int, ...] | range) -> None:
        self._parent = parent
        self._indexes = indexes

    @property
    def fields(self) -> tuple[Field, ...]:
        return self._parent.fields

    def __len__(self) -> int:
        return len(self._indexes)

    def read_many(
        self, indexes: Indexes, *, fields: Sequence[Key] | None = None
    ) -> Mapping[Key, Column]:
        positions = []
        for index in indexes:
            if isinstance(index, (bool, np.bool_)):
                raise TypeError("Metadata indexes must be integers, not booleans.")
            positions.append(self._indexes[operator.index(index)])
        return self._parent.read_many(positions, fields=fields)


def _positions(indexes: Indexes, length: int) -> NDArray[np.int64]:
    positions = []
    for index in indexes:
        if isinstance(index, (bool, np.bool_)):
            raise TypeError("Metadata indexes must be integers, not booleans.")
        position = operator.index(index)
        if position < 0:
            position += length
        if not 0 <= position < length:
            raise IndexError("Metadata index is outside the snapshot.")
        positions.append(position)
    return np.asarray(positions, dtype=np.int64)


class _Columns(Metadata):
    def __init__(
        self, fields: tuple[Field, ...], columns: Mapping[Key, Column]
    ) -> None:
        if (
            not fields
            or len({field.key for field in fields}) != len(fields)
            or set(columns) != {field.key for field in fields}
        ):
            raise ValueError(
                "Metadata columns require a nonempty, unique, matching schema."
            )
        self._fields = fields
        self._columns: dict[Key, Column] = {}
        count = None
        for field in fields:
            column = columns[field.key]
            values = np.asarray(column.values)
            if values.ndim != 1 + len(field.shape) or values.shape[1:] != field.shape:
                raise ValueError("Metadata column shape does not match its field.")
            if count is None:
                count = len(values)
            if len(values) != count or not np.can_cast(
                values.dtype, field.dtype, casting="safe"
            ):
                raise ValueError(
                    "Metadata columns must have aligned rows and safely matching dtypes."
                )
            valid = column.valid
            if valid is not None:
                if (
                    not field.nullable
                    or valid.dtype != np.bool_
                    or valid.shape != (count,)
                ):
                    raise ValueError(
                        "Metadata validity must be boolean [N] for a nullable field."
                    )
                valid = valid.copy()
                valid.flags.writeable = False
            elif field.nullable:
                valid = np.ones(count, dtype=np.bool_)
                valid.flags.writeable = False
            values = values.astype(field.dtype, copy=True)
            values.flags.writeable = False
            self._columns[field.key] = Column(values, valid)
        self._length = 0 if count is None else count

    @property
    def fields(self) -> tuple[Field, ...]:
        return self._fields

    def __len__(self) -> int:
        return self._length

    def read_many(
        self, indexes: Indexes, *, fields: Sequence[Key] | None = None
    ) -> Mapping[Key, Column]:
        positions = _positions(indexes, len(self))
        result = {}
        for key in self._columns if fields is None else fields:
            column = self._columns[key]
            values = column.values[positions]
            values.flags.writeable = False
            valid = None if column.valid is None else column.valid[positions]
            if valid is not None:
                valid.flags.writeable = False
            result[key] = Column(values, valid)
        return MappingProxyType(result)


def concatenate(parts: Sequence[Metadata]) -> Metadata:
    """Internal fixed composition; reject semantic schema mismatches explicitly."""
    return _Concatenation(tuple(parts))


class _Concatenation(Metadata):
    def __init__(self, parts: tuple[Metadata, ...]) -> None:
        if not parts:
            raise NotImplementedError("An empty composition has no metadata schema.")
        if any(part.fields != parts[0].fields for part in parts):
            raise ValueError("Concatenated metadata must have identical field schemas.")
        self._parts = parts
        self._stops = np.cumsum([len(part) for part in parts], dtype=np.int64)

    @property
    def fields(self) -> tuple[Field, ...]:
        return self._parts[0].fields

    def __len__(self) -> int:
        return int(self._stops[-1])

    def read_many(
        self, indexes: Indexes, *, fields: Sequence[Key] | None = None
    ) -> Mapping[Key, Column]:
        positions = _positions(indexes, len(self))
        by_key = {field.key: field for field in self.fields}
        selected = tuple(by_key) if fields is None else tuple(fields)
        result = {
            key: Column(
                np.empty((len(positions), *by_key[key].shape), dtype=by_key[key].dtype),
                np.empty(len(positions), dtype=np.bool_)
                if by_key[key].nullable
                else None,
            )
            for key in selected
        }
        groups = np.searchsorted(self._stops, positions, side="right")
        for group in np.unique(groups):
            slots = np.flatnonzero(groups == group)
            start = 0 if group == 0 else int(self._stops[group - 1])
            rows = self._parts[group].read_many(
                positions[slots] - start, fields=selected
            )
            for key, column in rows.items():
                result[key].values[slots] = column.values
                valid = result[key].valid
                if valid is not None:
                    valid[slots] = True if column.valid is None else column.valid
        for column in result.values():
            column.values.flags.writeable = False
            if column.valid is not None:
                column.valid.flags.writeable = False
        return MappingProxyType(result)


__all__ = ["Column", "Field", "Indexes", "Key", "Metadata", "Row"]
