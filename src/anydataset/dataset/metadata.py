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
from typing import Any, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

from ..types.item import Modality, Role, View


Key: TypeAlias = tuple[Role, Modality, View, str]
Array: TypeAlias = np.ndarray[tuple[int, ...], np.dtype[Any]]
Indexes: TypeAlias = (
    Sequence[int] | np.ndarray[tuple[int, ...], np.dtype[np.integer[Any]]]
)
Value: TypeAlias = int | float | bool | str | Array | Sequence["Value"] | None
Row: TypeAlias = Mapping[Key, Value]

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
    """One typed fact; None shape dimensions denote variable-length lists."""

    key: Key
    dtype: str = "int64"
    shape: tuple[int | None, ...] = ()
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
        if not isinstance(self.dtype, str) or self.dtype not in _DTYPES | {"utf8"}:
            raise ValueError("Metadata dtype must be a supported number or utf8.")
        if not isinstance(self.shape, tuple) or any(
            size is not None and (type(size) is not int or size <= 0)
            for size in self.shape
        ):
            raise ValueError(
                "Metadata shape dimensions must be positive integers or None."
            )
        if self.unit is not None and (not isinstance(self.unit, str) or not self.unit):
            raise ValueError("Metadata unit must be a non-empty string or None.")
        if type(self.nullable) is not bool:
            raise TypeError("Metadata nullable must be a boolean.")

    @property
    def variable(self) -> bool:
        """Whether values require offsets instead of a fixed numeric slot."""
        return self.dtype == "utf8" or None in self.shape

    def empty(self, count: int) -> Array:
        """Allocate an owned batch; variable rows use immutable Python values."""
        if self.variable:
            return np.empty(count, dtype=object)
        return np.empty((count, *cast(tuple[int, ...], self.shape)), dtype=self.dtype)

    def value(self, value: Value) -> Value:
        """Validate shape/type and freeze a variable row in its declared dtype."""

        def freeze(item: Value, depth: int) -> Value:
            if depth < len(self.shape):
                if isinstance(item, (str, bytes)) or not isinstance(
                    item, (Sequence, np.ndarray)
                ):
                    raise ValueError("Metadata value does not match its shape.")
                size = self.shape[depth]
                if size is not None and len(item) != size:
                    raise ValueError("Metadata value does not match its shape.")
                return tuple(freeze(child, depth + 1) for child in item)
            if self.dtype == "utf8":
                if not isinstance(item, str):
                    raise ValueError("UTF-8 metadata requires strings.")
                item.encode("utf-8")
                return item
            array = np.asarray(item)
            dtype = np.dtype(self.dtype)
            if array.shape != ():
                raise ValueError("Metadata value does not match its dtype.")
            if dtype.kind in "iu":
                limits = np.iinfo(dtype)
                if (
                    array.dtype.kind not in "iu"
                    or not limits.min <= int(array) <= limits.max
                ):
                    raise ValueError("Metadata integer is outside its declared dtype.")
            elif dtype.kind == "b":
                if array.dtype.kind != "b":
                    raise ValueError("Boolean metadata requires boolean values.")
            elif array.dtype.kind not in "iuf":
                raise ValueError("Floating metadata requires numeric values.")
            with np.errstate(over="ignore"):
                converted = array.astype(dtype)
            if dtype.kind == "f" and np.isfinite(array) and not np.isfinite(converted):
                raise ValueError("Metadata float is outside its declared dtype.")
            return converted.item()

        if value is None:
            if not self.nullable:
                raise ValueError("Non-nullable metadata value is missing.")
            return None
        return freeze(value, 0)


@dataclass(frozen=True)
class Column:
    """Numeric values shaped [N, *field.shape], with per-row validity [N].

    Variable fields use an object array [N] of strings or immutable nested tuples.
    Object arrays are a decoded batch interface, never the persisted format.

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
        result: dict[Key, Value] = {}
        for key, column in self.read_many((index,)).items():
            if column.valid is not None and not column.valid[0]:
                result[key] = None
            elif column.values.ndim == 1:
                value = column.values[0]
                result[key] = value.item() if isinstance(value, np.generic) else value
            else:
                result[key] = column.values[0].copy()
        return MappingProxyType(result)

    @staticmethod
    def from_columns(
        fields: Sequence[Field], columns: Mapping[Key, Column]
    ) -> Metadata:
        """Own immutable facts for a bounded in-memory dataset/window."""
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
            if (field.variable and values.ndim != 1) or (
                not field.variable
                and (
                    values.ndim != 1 + len(field.shape)
                    or values.shape[1:] != field.shape
                )
            ):
                raise ValueError("Metadata column shape does not match its field.")
            if count is None:
                count = len(values)
            if len(values) != count or (
                not field.variable
                and not np.can_cast(values.dtype, field.dtype, casting="safe")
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
            if field.variable:
                copied = field.empty(count)
                for index, value in enumerate(values):
                    if value is None and (valid is None or valid[index]):
                        raise ValueError("Null metadata rows require false validity.")
                    copied[index] = field.value(
                        None if valid is not None and not valid[index] else value
                    )
                values = copied
            else:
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
                by_key[key].empty(len(positions)),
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


__all__ = ["Column", "Field", "Indexes", "Key", "Metadata", "Row", "Value"]
