"""Internal fixed-capacity mmap metadata blocks with append-only publication.

A single coordinator owns a writer lease. Readers pin a committed prefix and
refresh explicitly; no payload decoding or cost computation occurs here. This
is the metadata storage primitive, not a replacement for DatasetWriter or the
store's payload transaction coordinator. Parent allocations remain immutable
and must be retained by their owning store while descendants reference them.
"""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import operator
import os
import shutil
import threading
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType, TracebackType
from typing import Any, BinaryIO, cast
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
from numpy.typing import NDArray

from .._io.atomic import replace_dir
from .._io.files import atomic_write_bytes, fsync_directory
from .._io.locking import FileLease
from .._io.permissions import (
    active_permissions,
    create_file,
    create_file_descriptor,
    make_directory,
)
from ..dataset.metadata import Array, Column, Field, Indexes, Key, Metadata
from ..types.item import Modality, Role


_VERSION = 1
_HEADER_SIZE = 64
_MAGIC = b"ANYMETA1"


def _integer(value: object, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return value


def _json(data: Mapping[str, Any]) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _read_json(path: Path, keys: set[str]) -> dict[str, Any]:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict) or value.keys() != keys:
        raise ValueError(f"Invalid metadata descriptor fields: {path}")
    return value


def _field(value: Mapping[str, Any]) -> Field:
    if not isinstance(value, dict) or value.keys() != {
        "key",
        "dtype",
        "shape",
        "unit",
        "nullable",
    }:
        raise ValueError("Invalid metadata field descriptor.")
    key = value["key"]
    if not isinstance(key, list) or len(key) != 4:
        raise ValueError("Invalid metadata field key.")
    modality = Modality(key[1])
    if not isinstance(value["shape"], list):
        raise ValueError("Invalid metadata field shape.")
    return Field(
        (Role(key[0]), modality, modality.view(key[2]), key[3]),
        dtype=value["dtype"],
        shape=tuple(value["shape"]),
        unit=value["unit"],
        nullable=value["nullable"],
    )


def _field_dict(field: Field) -> dict[str, Any]:
    role, modality, view, name = field.key
    return {
        "key": [role.value, modality.value, view.value, name],
        "dtype": field.dtype,
        "shape": list(field.shape),
        "unit": field.unit,
        "nullable": field.nullable,
    }


def _dtype(field: Field) -> np.dtype[Any]:
    return (
        np.dtype("<i8") if field.variable else np.dtype(field.dtype).newbyteorder("<")
    )


def _arrow_type(field: Field) -> pa.DataType:
    value = pa.string() if field.dtype == "utf8" else pa.from_numpy_dtype(field.dtype)
    for size in reversed(field.shape):
        value = pa.list_(value) if size is None else pa.list_(value, size)
    return value


@dataclass(frozen=True)
class _Layout:
    field: Field
    offset: int
    valid_offset: int | None


def _layout(
    fields: tuple[Field, ...], capacity: int, inherited: bool
) -> tuple[tuple[_Layout, ...], int | None, int]:
    offset = _HEADER_SIZE
    rows_offset = offset if inherited else None
    if inherited:
        offset += capacity * 8
    columns = []
    for field in fields:
        offset = (offset + 63) // 64 * 64
        start = offset
        offset += (
            capacity
            * (2 if field.variable else math.prod(cast(tuple[int, ...], field.shape)))
            * _dtype(field).itemsize
        )
        valid = offset if field.nullable else None
        if field.nullable:
            offset += capacity  # Independent bytes across arbitrary commit boundaries.
        columns.append(_Layout(field, start, valid))
    return tuple(columns), rows_offset, offset


def _header(descriptor: Mapping[str, Any]) -> bytes:
    digest = hashlib.sha256(_json(descriptor)).digest()
    return (_MAGIC + digest).ljust(_HEADER_SIZE, b"\0")


@dataclass(frozen=True)
class _State:
    generation: str
    revision: int
    count: int
    sealed: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": _VERSION,
            "generation": self.generation,
            "revision": self.revision,
            "count": self.count,
            "sealed": self.sealed,
        }


def _read_state(root: Path, generation: str, capacity: int) -> _State:
    value = _read_json(
        root / "commit.json", {"version", "generation", "revision", "count", "sealed"}
    )
    if type(value["version"]) is not int or value["version"] != _VERSION:
        raise ValueError(
            "Unsupported metadata commit version; explicit migration required."
        )
    if value["generation"] != generation:
        raise ValueError("Metadata block generation changed.")
    revision = _integer(value["revision"], "revision")
    count = _integer(value["count"], "count")
    if count > capacity or type(value["sealed"]) is not bool:
        raise ValueError("Invalid metadata committed prefix.")
    return _State(generation, revision, count, value["sealed"])


class _Allocation:
    def __init__(self, root: Path, *, writable: bool = False) -> None:
        self.root = root
        self.descriptor = _read_json(
            root / "block.json",
            {"version", "generation", "start", "capacity", "fields", "parent"},
        )
        desc = self.descriptor
        if type(desc["version"]) is not int or desc["version"] not in {1, 2}:
            raise ValueError(
                "Unsupported metadata block version; explicit migration required."
            )
        generation = desc["generation"]
        if not isinstance(generation, str) or not generation:
            raise ValueError("Invalid metadata block generation.")
        if desc["version"] == 1 and any(
            f.get("dtype") == "utf8" or None in f.get("shape", [])
            for f in desc["fields"]
        ):
            raise ValueError("Variable metadata requires block schema version 2.")
        self.generation = generation
        self.start = _integer(desc["start"], "start")
        self.capacity = _integer(desc["capacity"], "capacity", 1)
        if not isinstance(desc["fields"], list):
            raise ValueError("Invalid metadata fields.")
        self.fields = tuple(_field(field) for field in desc["fields"])
        if len({field.key for field in self.fields}) != len(self.fields):
            raise ValueError("Duplicate metadata fields.")
        self.layout, self.rows_offset, size = _layout(
            self.fields, self.capacity, desc["parent"] is not None
        )
        self.file: BinaryIO = (root / "metadata.bin").open("r+b" if writable else "rb")
        try:
            stat = os.fstat(self.file.fileno())
            self.identity = (stat.st_dev, stat.st_ino, stat.st_size)
            if stat.st_size != size or self.file.read(_HEADER_SIZE) != _header(desc):
                raise ValueError("Metadata allocation does not match its descriptor.")
            self.mapping = mmap.mmap(
                self.file.fileno(),
                size,
                access=mmap.ACCESS_WRITE if writable else mmap.ACCESS_READ,
            )
        except BaseException:
            self.file.close()
            raise

    def array(self, layout: _Layout) -> Array:
        field = layout.field
        return np.frombuffer(
            self.mapping,
            dtype=_dtype(field),
            offset=layout.offset,
            count=self.capacity
            * (2 if field.variable else math.prod(cast(tuple[int, ...], field.shape))),
        ).reshape(
            (
                self.capacity,
                *((2,) if field.variable else cast(tuple[int, ...], field.shape)),
            )
        )

    def write_chunk(
        self,
        columns: Sequence[tuple[_Layout, Array, NDArray[np.bool_] | None]],
        count: int,
    ) -> int:
        # Each immutable IPC allocation has its own offsets and byte extent.
        # No reader mapping is ever resized when later rows are published.
        number = int(uuid4().hex[:15], 16)
        names, arrays = [], []
        for layout, values, valid in columns:
            field = layout.field
            names.append(str(self.fields.index(field)))
            if any(
                value is None and (valid is None or valid[i])
                for i, value in enumerate(values)
            ):
                raise ValueError("Null metadata rows require false validity.")
            rows = [
                field.value(None if valid is not None and not valid[i] else values[i])
                for i in range(count)
            ]
            arrays.append(pa.array(rows, type=_arrow_type(field)))
        table = pa.Table.from_arrays(arrays, names=names)
        sink = pa.BufferOutputStream()
        with ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)
        atomic_write_bytes(
            self.root / f"values-{number:015x}.arrow", sink.getvalue().to_pybytes()
        )
        return number

    def read(self, layout: _Layout, rows: NDArray[np.int64]) -> Array:
        field = layout.field
        if not field.variable:
            return self.array(layout)[rows]
        references = self.array(layout)[rows]
        result = field.empty(len(rows))
        for chunk in np.unique(references[:, 0]):
            slots = np.flatnonzero(references[:, 0] == chunk)
            path = self.root / f"values-{int(chunk):015x}.arrow"
            with pa.memory_map(str(path), "r") as source:
                table = ipc.open_file(source).read_all()
                column = table.column(str(self.fields.index(field)))
                if column.type != _arrow_type(field):
                    raise ValueError(
                        "Variable metadata schema does not match its block."
                    )
                indexes = references[slots, 1]
                if np.any(indexes < 0) or np.any(indexes >= len(column)):
                    raise ValueError("Variable metadata row reference is out of range.")
                for slot, value in zip(
                    slots, column.take(pa.array(indexes)).to_pylist(), strict=True
                ):
                    result[slot] = field.value(value)
        return result

    def validity(self, layout: _Layout) -> NDArray[np.bool_] | None:
        if layout.valid_offset is None:
            return None
        return np.frombuffer(
            self.mapping,
            dtype=np.bool_,
            offset=layout.valid_offset,
            count=self.capacity,
        )

    def rows(self) -> NDArray[np.int64]:
        if self.rows_offset is None:
            raise RuntimeError("Metadata block has no parent row mapping.")
        return np.frombuffer(
            self.mapping, dtype="<i8", offset=self.rows_offset, count=self.capacity
        )

    def check_identity(self) -> None:
        stat = (self.root / "metadata.bin").stat()
        if self.identity != (stat.st_dev, stat.st_ino, stat.st_size):
            raise ValueError("Metadata allocation was replaced or resized; reopen it.")

    def close(self) -> None:
        self.mapping.close()
        self.file.close()


@dataclass(frozen=True)
class _Binding:
    allocation: _Allocation
    layout: _Layout
    # Ordered child -> ancestor row maps, resolved once when the block opens.
    maps: tuple[_Allocation, ...] = ()


def _indexes(indexes: Indexes, length: int) -> NDArray[np.int64]:
    if isinstance(indexes, np.ndarray):
        if indexes.ndim != 1 or indexes.dtype.kind not in "iu":
            raise TypeError("Metadata indexes must be a one-dimensional integer array.")
        if indexes.dtype.kind == "u" and np.any(indexes > np.iinfo(np.int64).max):
            raise IndexError("Metadata index out of range.")
        result = indexes.astype(np.int64, copy=True)
    else:
        values = []
        for index in indexes:
            if isinstance(index, (bool, np.bool_)):
                raise TypeError("Metadata indexes must be integers, not booleans.")
            values.append(operator.index(index))
        result = np.asarray(values, dtype=np.int64)
    result[result < 0] += length
    if np.any(result < 0) or np.any(result >= length):
        raise IndexError("Metadata index is outside the committed snapshot.")
    return result


class MetadataBlock(Metadata):
    """Read-only snapshot of one allocation, with explicit growth refresh.

    Parent references pin immutable prefixes, not mutable current lengths.
    Allocation handles are opened once and field inheritance is flattened.
    """

    def __init__(self, root: str | Path) -> None:
        self._open(Path(root).expanduser().resolve(), (), None)

    def _open(
        self,
        root: Path,
        ancestors: tuple[Path, ...],
        reference: Mapping[str, Any] | None,
    ) -> None:
        if root in ancestors:
            raise ValueError("Cyclic metadata inheritance.")
        self.root = root
        self._lock = threading.RLock()
        self._closed = False
        self._borrows = 0
        self._parent: MetadataBlock | None = None
        self._allocation = _Allocation(root)
        try:
            allocation = self._allocation
            self._state = _read_state(root, allocation.generation, allocation.capacity)
            self._pinned = reference is not None
            if reference is not None:
                count = _integer(reference["count"], "parent count")
                revision = _integer(reference["revision"], "parent revision")
                if (
                    reference["generation"] != allocation.generation
                    or count > self._state.count
                    or revision > self._state.revision
                ):
                    raise ValueError("Inherited metadata snapshot is unavailable.")
                self._state = _State(allocation.generation, revision, count, False)
            self._bindings = {
                layout.field.key: _Binding(allocation, layout)
                for layout in allocation.layout
            }
            parent_ref = allocation.descriptor["parent"]
            if parent_ref is not None:
                if (
                    not isinstance(parent_ref, dict)
                    or parent_ref.keys() != {"path", "generation", "revision", "count"}
                    or not isinstance(parent_ref["path"], str)
                ):
                    raise ValueError("Invalid parent metadata reference.")
                parent_root = (root / parent_ref["path"]).resolve()
                parent = MetadataBlock.__new__(MetadataBlock)
                parent._open(parent_root, (*ancestors, root), parent_ref)
                self._parent = parent
                for key, binding in parent._bindings.items():
                    if key in self._bindings:
                        raise ValueError(
                            "A derived field cannot overwrite inherited metadata."
                        )
                    self._bindings[key] = _Binding(
                        binding.allocation, binding.layout, (allocation, *binding.maps)
                    )
                self._validate_parent_rows(0, self._state.count)
        except BaseException:
            if self._parent is not None:
                self._parent.close()
            self._allocation.close()
            self._closed = True
            raise

    @property
    def fields(self) -> tuple[Field, ...]:
        return tuple(binding.layout.field for binding in self._bindings.values())

    @property
    def start(self) -> int:
        return self._allocation.start

    @property
    def capacity(self) -> int:
        return self._allocation.capacity

    @property
    def sealed(self) -> bool:
        return self._state.sealed

    def __len__(self) -> int:
        self._ensure_open()
        return self._state.count

    def refresh(self) -> int:
        """Adopt a complete commit; return the new visible local length."""
        with self._lock:
            self._ensure_open()
            if self._pinned:
                raise RuntimeError("Inherited metadata snapshots cannot refresh.")
            self._allocation.check_identity()
            state = _read_state(self.root, self._allocation.generation, self.capacity)
            previous = self._state
            if (
                state.revision < previous.revision
                or state.count < previous.count
                or (state.revision == previous.revision and state != previous)
                or (previous.sealed and state != previous)
            ):
                raise ValueError("Metadata commit history is not append-only.")
            self._validate_parent_rows(previous.count, state.count)
            self._state = state
            return state.count

    def read_many(
        self, indexes: Indexes, *, fields: Sequence[Key] | None = None
    ) -> Mapping[Key, Column]:
        with self._lock:
            self._ensure_open()
            positions = _indexes(indexes, len(self))
            selected = (
                tuple(self._bindings.items())
                if fields is None
                else tuple((key, self._bindings[key]) for key in fields)
            )
            result = {}
            for key, binding in selected:
                rows = positions
                for allocation in binding.maps:
                    rows = allocation.rows()[rows]
                values = binding.allocation.read(binding.layout, rows)
                valid_source = binding.allocation.validity(binding.layout)
                valid = None if valid_source is None else valid_source[rows]
                values.flags.writeable = False
                if valid is not None:
                    valid.flags.writeable = False
                result[key] = Column(values, valid)
            return MappingProxyType(result)

    @contextmanager
    def borrow(
        self, start: int, stop: int, *, fields: Sequence[Key] | None = None
    ) -> Iterator[Mapping[Key, Column]]:
        """Borrow local contiguous columns; inherited gathers use read_many.

        Escaped arrays retain mmap buffer exports, so close raises rather than
        unmapping memory still in use. Release every borrowed array before
        closing the reader. Refresh never changes the borrowed slice's extent.
        """
        with self._lock:
            self._ensure_open()
            _integer(start, "start")
            _integer(stop, "stop")
            if start > stop or stop > len(self):
                raise IndexError("Borrowed range is outside the committed snapshot.")
            selected = (
                tuple(self._bindings.items())
                if fields is None
                else tuple((key, self._bindings[key]) for key in fields)
            )
            if any(
                binding.maps or binding.layout.field.variable
                for _key, binding in selected
            ):
                raise ValueError(
                    "Inherited or variable columns require read_many, not borrow."
                )
            result = {}
            for key, binding in selected:
                values = binding.allocation.array(binding.layout)[start:stop]
                valid_source = binding.allocation.validity(binding.layout)
                valid = None if valid_source is None else valid_source[start:stop]
                result[key] = Column(values, valid)
            self._borrows += 1
        try:
            yield MappingProxyType(result)
        finally:
            with self._lock:
                self._borrows -= 1

    def _validate_parent_rows(self, start: int, stop: int) -> None:
        if self._parent is None:
            return
        rows = self._allocation.rows()[start:stop]
        invalid = np.any(rows < 0) or np.any(rows >= len(self._parent))
        del rows
        if invalid:
            raise ValueError(
                "Metadata row mapping is outside its pinned parent prefix."
            )

    def _reference(self, target: Path) -> dict[str, Any]:
        with self._lock:
            self._ensure_open()
            return {
                "path": os.path.relpath(self.root, target),
                "generation": self._state.generation,
                "revision": self._state.revision,
                "count": self._state.count,
            }

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Metadata block is closed.")

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._borrows:
                raise RuntimeError(
                    "Release borrowed metadata before closing the block."
                )
            try:
                self._allocation.close()
            except BufferError as exc:
                raise RuntimeError(
                    "Release escaped metadata arrays before closing the block."
                ) from exc
            if self._parent is not None:
                self._parent.close()
            self._closed = True

    def __enter__(self) -> MetadataBlock:
        self._ensure_open()
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


class MetadataBlockWriter:
    """Single-process, lease-owned writer; unpublished slots are recoverable.

    ``write`` stages rows, ``commit`` publishes them, ``seal`` closes the
    logical range. Closing never commits implicitly. After any publication
    failure, close and resume: the atomic rename may already have succeeded.
    """

    @classmethod
    def claim(
        cls,
        root: str | Path,
        fields: Sequence[Field],
        *,
        capacity: int,
        start: int = 0,
        parent: MetadataBlock | None = None,
    ) -> MetadataBlockWriter:
        root = Path(root).expanduser().resolve()
        _integer(capacity, "capacity", 1)
        _integer(start, "start")
        declared = tuple(fields)
        if any(not isinstance(field, Field) for field in declared):
            raise TypeError("Metadata fields must be Field instances.")
        if len({field.key for field in declared}) != len(declared):
            raise ValueError("Duplicate metadata fields.")
        if parent is not None and {f.key for f in declared} & {
            f.key for f in parent.fields
        }:
            raise ValueError("A derived field cannot overwrite inherited metadata.")
        reference = None if parent is None else parent._reference(root)
        descriptor = {
            "version": 2 if any(field.variable for field in declared) else _VERSION,
            "generation": uuid4().hex,
            "start": start,
            "capacity": capacity,
            "fields": [_field_dict(f) for f in declared],
            "parent": reference,
        }
        _columns, _rows, size = _layout(declared, capacity, parent is not None)
        lease = cls._lease(root)
        try:

            def initialize(staging: Path) -> None:
                fd = create_file_descriptor(
                    staging / "metadata.bin", default_mode=0o600
                )
                with os.fdopen(fd, "w+b") as file:
                    file.truncate(size)
                    file.write(_header(descriptor))
                    file.flush()
                    os.fsync(file.fileno())
                atomic_write_bytes(staging / "block.json", _json(descriptor))
                state = _State(descriptor["generation"], 0, 0, False)
                atomic_write_bytes(staging / "commit.json", _json(state.as_dict()))

            replace_dir(root, initialize)
            return cls(root, lease)
        except BaseException:
            lease.close()
            raise

    @classmethod
    def resume(cls, root: str | Path) -> MetadataBlockWriter:
        root = Path(root).expanduser().resolve()
        lease = cls._lease(root)
        try:
            return cls(root, lease)
        except BaseException:
            lease.close()
            raise

    @staticmethod
    def _lease(root: Path) -> FileLease:
        return FileLease(
            root.parent / f".{root.name}.metadata.lock",
            mode="exclusive",
            permissions=active_permissions(),
        ).acquire()

    def __init__(self, root: Path, lease: FileLease) -> None:
        self.root = root
        self._lease_handle = lease
        self._pid = os.getpid()
        self._lock = threading.RLock()
        self._closed = False
        self._failed = False
        self._allocation = _Allocation(root, writable=True)
        try:
            with MetadataBlock(root) as reader:
                self._state = reader._state
                if reader.sealed:
                    raise ValueError("Sealed metadata blocks cannot be resumed.")
                self._parent_count = (
                    None if reader._parent is None else len(reader._parent)
                )
            self._pending = self._state.count
        except BaseException:
            self._allocation.close()
            raise

    @property
    def capacity(self) -> int:
        return self._allocation.capacity

    @property
    def committed_count(self) -> int:
        return self._state.count

    @property
    def pending_count(self) -> int:
        return self._pending - self._state.count

    def write(
        self, columns: Mapping[Key, Column], *, parent_indexes: Indexes | None = None
    ) -> None:
        with self._lock:
            self._ensure_writable()
            allocation = self._allocation
            if set(columns) != {field.key for field in allocation.fields}:
                raise ValueError(
                    "Write must supply exactly the block's own metadata fields."
                )
            prepared: list[tuple[_Layout, Array, NDArray[np.bool_] | None]] = []
            count: int | None = None
            for layout in allocation.layout:
                field = layout.field
                column = columns[field.key]
                if not isinstance(column, Column) or not isinstance(
                    column.values, np.ndarray
                ):
                    raise TypeError(
                        "Metadata writes require Column values backed by arrays."
                    )
                values = column.values
                if (field.variable and values.ndim != 1) or (
                    not field.variable
                    and (
                        values.ndim != len(field.shape) + 1
                        or values.shape[1:] != field.shape
                    )
                ):
                    raise ValueError("Metadata values do not match the field shape.")
                if not field.variable and (
                    values.dtype.kind != _dtype(field).kind
                    or values.dtype.itemsize != _dtype(field).itemsize
                ):
                    raise ValueError("Metadata values do not match the declared dtype.")
                if count is None:
                    count = len(values)
                elif count != len(values):
                    raise ValueError("Metadata columns must have equal row counts.")
                valid = column.valid
                if valid is not None:
                    if not field.nullable:
                        raise ValueError(
                            "Validity is only allowed for nullable fields."
                        )
                    if (
                        not isinstance(valid, np.ndarray)
                        or valid.dtype != np.dtype("bool")
                        or valid.shape != (count,)
                    ):
                        raise ValueError(
                            "Validity must be a boolean array with one entry per row."
                        )
                prepared.append((layout, values, valid))
            rows = None
            if self._parent_count is not None:
                if parent_indexes is None:
                    raise ValueError("Derived writes require explicit parent_indexes.")
                rows = _indexes(parent_indexes, self._parent_count)
                if count is None:
                    count = len(rows)
                elif len(rows) != count:
                    raise ValueError(
                        "Parent indexes and metadata rows must have equal lengths."
                    )
            elif parent_indexes is not None:
                raise ValueError("This metadata block has no parent.")
            if count is None or count == 0:
                raise ValueError("A metadata write must contain at least one row.")
            stop = self._pending + count
            if stop > self.capacity:
                raise ValueError("Metadata write exceeds the claimed block capacity.")
            window = slice(self._pending, stop)
            try:
                variable = [
                    (layout, values, valid)
                    for layout, values, valid in prepared
                    if layout.field.variable
                ]
                chunk = None
                if variable:
                    chunk = allocation.write_chunk(variable, count)
                for layout, values, valid in prepared:
                    if layout.field.variable:
                        allocation.array(layout)[window] = np.column_stack(
                            (np.full(count, chunk), np.arange(count))
                        )
                    else:
                        allocation.array(layout)[window] = values
                    validity = allocation.validity(layout)
                    if validity is not None:
                        validity[window] = True if valid is None else valid
                if rows is not None:
                    allocation.rows()[window] = rows
                self._pending = stop
            except BaseException:
                self._failed = True
                raise

    def commit(self) -> int:
        with self._lock:
            self._ensure_writable()
            if self._pending != self._state.count:
                self._publish(sealed=False)
            return self._state.count

    def seal(self) -> int:
        with self._lock:
            self._ensure_writable()
            self._publish(sealed=True)
            return self._state.count

    def _publish(self, *, sealed: bool) -> None:
        state = _State(
            self._state.generation, self._state.revision + 1, self._pending, sealed
        )
        try:
            self._allocation.check_identity()
            self._allocation.mapping.flush()
            os.fsync(self._allocation.file.fileno())
            atomic_write_bytes(self.root / "commit.json", _json(state.as_dict()))
        except BaseException:
            self._failed = True
            raise
        self._state = state

    def _ensure_writable(self) -> None:
        if self._closed or self._pid != os.getpid():
            raise RuntimeError(
                "Metadata writer is closed or belongs to another process."
            )
        if self._failed:
            raise RuntimeError(
                "Metadata publication failed; close and resume the writer."
            )
        if self._state.sealed:
            raise RuntimeError("Metadata block is sealed.")

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            try:
                self._allocation.close()
            finally:
                self._lease_handle.close()
                self._closed = True

    def __enter__(self) -> MetadataBlockWriter:
        self._ensure_writable()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


class MetadataCatalog(Metadata):
    """Bounded, process-local block cache over an immutable catalog snapshot.

    Catalog entries pin individual block prefixes. A later block commit is
    invisible until the catalog itself publishes it. Serialization transfers
    the snapshot descriptor, never live mmaps or locks.
    """

    root: Path
    max_open_blocks: int

    def __init__(
        self, root: str | Path, *, max_open_blocks: int = 4, snapshot: str | None = None
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.max_open_blocks = _integer(max_open_blocks, "max_open_blocks", 1)
        if snapshot is not None and (
            Path(snapshot).name != snapshot or not snapshot.startswith("snapshot-")
        ):
            raise ValueError("Invalid metadata snapshot filename.")
        self._snapshot = snapshot
        self._load(
            _read_json(
                self.root / ("catalog.json" if snapshot is None else snapshot),
                {
                    "version",
                    "generation",
                    "fields",
                    "capacity",
                    "count",
                    "sealed",
                    "blocks",
                },
            )
        )
        self._initialize()

    def _load(self, descriptor: dict[str, Any]) -> None:
        if type(descriptor["version"]) is not int or descriptor["version"] not in {
            1,
            2,
        }:
            raise ValueError(
                "Unsupported metadata catalog version; migrate explicitly."
            )
        if (
            not isinstance(descriptor["generation"], str)
            or not descriptor["generation"]
        ):
            raise ValueError("Invalid metadata catalog generation.")
        capacity = _integer(descriptor["capacity"], "capacity", 1)
        count = _integer(descriptor["count"], "count")
        if type(descriptor["sealed"]) is not bool or not isinstance(
            descriptor["blocks"], list
        ):
            raise ValueError("Invalid metadata catalog state.")
        if not isinstance(descriptor["fields"], list):
            raise ValueError("Metadata catalog fields must be a list.")
        fields = tuple(_field(value) for value in descriptor["fields"])
        if descriptor["version"] == 1 and any(field.variable for field in fields):
            raise ValueError("Variable metadata requires catalog schema version 2.")
        if len({field.key for field in fields}) != len(fields):
            raise ValueError("Duplicate metadata catalog fields.")
        stops = []
        for number, entry in enumerate(descriptor["blocks"]):
            if not isinstance(entry, dict) or entry.keys() != {
                "generation",
                "revision",
                "count",
            }:
                raise ValueError("Invalid metadata catalog block entry.")
            if not isinstance(entry["generation"], str) or not entry["generation"]:
                raise ValueError("Invalid metadata block generation.")
            _integer(entry["revision"], "revision")
            length = _integer(entry["count"], "block count", 1)
            if length > capacity or (
                number < len(descriptor["blocks"]) - 1 and length != capacity
            ):
                raise ValueError(
                    "Only the last metadata block may be partially filled."
                )
            stops.append(number * capacity + length)
        if count != (stops[-1] if stops else 0):
            raise ValueError("Metadata catalog count does not match its blocks.")
        self._descriptor = descriptor
        self._fields = fields
        self._stops = tuple(stops)

    def _initialize(self) -> None:
        self._pid = os.getpid()
        self._lock = threading.RLock()
        self._cache: OrderedDict[int, MetadataBlock] = OrderedDict()
        self._closed = False

    def _process(self) -> None:
        if self._pid != os.getpid():
            for block in self._cache.values():
                # Catalogs never lend mapped arrays. Release inherited handles
                # without acquiring locks possibly held by a vanished thread.
                current: MetadataBlock | None = block
                while current is not None:
                    current._allocation.close()
                    current._closed = True
                    current = current._parent
            self._cache = OrderedDict()
            self._lock = threading.RLock()
            self._pid = os.getpid()
        if self._closed:
            raise RuntimeError("Metadata catalog is closed.")

    @property
    def fields(self) -> tuple[Field, ...]:
        return self._fields

    @property
    def capacity(self) -> int:
        return self._descriptor["capacity"]

    @property
    def sealed(self) -> bool:
        return self._descriptor["sealed"]

    def __len__(self) -> int:
        self._process()
        return self._descriptor["count"]

    def _block(self, number: int) -> MetadataBlock:
        block = self._cache.get(number)
        if block is None:
            block = MetadataBlock.__new__(MetadataBlock)
            block._open(
                self.root / f"{number:08d}", (), self._descriptor["blocks"][number]
            )
            if (
                block.start != number * self._descriptor["capacity"]
                or block.capacity != self._descriptor["capacity"]
                or block.fields != self.fields
            ):
                block.close()
                raise ValueError("Metadata block does not match its catalog layout.")
            self._cache[number] = block
        self._cache.move_to_end(number)
        while len(self._cache) > self.max_open_blocks:
            self._cache.popitem(last=False)[1].close()
        return block

    def read_many(
        self, indexes: Indexes, *, fields: Sequence[Key] | None = None
    ) -> Mapping[Key, Column]:
        self._process()
        with self._lock:
            positions = _indexes(indexes, len(self))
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
            groups = positions // self._descriptor["capacity"]
            for number in np.unique(groups):
                slots = np.flatnonzero(groups == number)
                rows = self._block(int(number)).read_many(
                    positions[slots] - int(number) * self._descriptor["capacity"],
                    fields=selected,
                )
                for key, column in rows.items():
                    result[key].values[slots] = column.values
                    valid = result[key].valid
                    if valid is not None:
                        valid[slots] = column.valid
            for column in result.values():
                column.values.flags.writeable = False
                if column.valid is not None:
                    column.valid.flags.writeable = False
            return MappingProxyType(result)

    def refresh(self) -> int:
        self._process()
        if self._snapshot is not None:
            return len(self)
        with self._lock:
            candidate = MetadataCatalog(self.root, max_open_blocks=self.max_open_blocks)
            try:
                old, new = self._descriptor, candidate._descriptor
                if old == new:
                    return len(self)
                if any(
                    old[key] != new[key] for key in ("generation", "fields", "capacity")
                ):
                    raise ValueError("Metadata catalog identity changed.")
                if new["count"] < old["count"] or (old["sealed"] and new != old):
                    raise ValueError("Metadata catalog is not append-only.")
                for number, previous in enumerate(old["blocks"]):
                    current = new["blocks"][number]
                    if (
                        previous["generation"] != current["generation"]
                        or previous["count"] > current["count"]
                        or previous["revision"] > current["revision"]
                        or (
                            previous["revision"] == current["revision"]
                            and previous != current
                        )
                        or (
                            previous["count"] == old["capacity"] and previous != current
                        )
                    ):
                        raise ValueError("Published metadata block prefix changed.")
                for block in self._cache.values():
                    block.close()
                self._cache.clear()
                self._load(new)
                return len(self)
            finally:
                candidate.close()

    def __getstate__(self) -> dict[str, Any]:
        self._process()
        with self._lock:
            return {
                "version": 2,
                "snapshot": self._snapshot,
                "root": str(self.root),
                "descriptor": self._descriptor,
                "max_open_blocks": self.max_open_blocks,
            }

    def __setstate__(self, state: dict[str, Any]) -> None:
        if state.get("version") == 1:
            state = {**state, "version": 2, "snapshot": None}
        if (
            state.keys()
            != {"version", "root", "descriptor", "max_open_blocks", "snapshot"}
            or state["version"] != 2
        ):
            raise ValueError("Invalid metadata catalog pickle version.")
        self._snapshot = state["snapshot"]
        self.root = Path(state["root"])
        self.max_open_blocks = _integer(state["max_open_blocks"], "max_open_blocks", 1)
        self._load(state["descriptor"])
        self._initialize()

    def close(self) -> None:
        if self._closed:
            return
        self._process()
        with self._lock:
            for block in self._cache.values():
                block.close()
            self._cache.clear()
            self._closed = True


class MetadataCatalogWriter:
    """Metadata-only catalog publisher; a store coordinator owns payload ordering."""

    def __init__(self, root: Path, fields: Sequence[Field], *, capacity: int) -> None:
        self.root = root
        self.fields = tuple(fields)
        self.capacity = _integer(capacity, "capacity", 1)
        if not self.fields or len({field.key for field in self.fields}) != len(
            self.fields
        ):
            raise ValueError("Catalog fields must be nonempty and unique.")
        self._lease = MetadataBlockWriter._lease(root)
        self._writer: MetadataBlockWriter | None = None
        self._closed = False
        self._failed = False
        self._pid = os.getpid()
        self._descriptor: dict[str, Any] = {
            "version": 2 if any(field.variable for field in self.fields) else 1,
            "generation": uuid4().hex,
            "fields": [_field_dict(field) for field in self.fields],
            "capacity": capacity,
            "count": 0,
            "sealed": False,
            "blocks": [],
        }
        try:
            replace_dir(
                root,
                lambda staging: atomic_write_bytes(
                    staging / "catalog.json", _json(self._descriptor)
                ),
            )
        except BaseException:
            self._lease.close()
            raise

    @classmethod
    def fork(cls, root: Path, source: MetadataCatalog) -> MetadataCatalogWriter:
        """Resume a coordinator-published snapshot without rewinding mapped bytes.

        Full blocks are immutable and hardlinked. Only the partial tail is
        copied into a fresh allocation. Old roots remain valid for old readers.
        The coordinator holds the producer lease and retains referenced roots.
        """
        if root.exists():
            raise FileExistsError(root)
        writer = cls(root, source.fields, capacity=source.capacity)
        try:
            for number, entry in enumerate(source._descriptor["blocks"]):
                if entry["count"] == source.capacity:
                    # Validate the pinned allocation before sharing its files.
                    source._block(number)
                    destination = root / f"{number:08d}"
                    make_directory(destination)
                    for path in (source.root / f"{number:08d}").iterdir():
                        target = destination / path.name
                        if active_permissions() is None:
                            try:
                                os.link(path, target)
                            except OSError:
                                shutil.copy2(path, target)
                        else:
                            create_file(target)
                            shutil.copyfile(path, target)
                        with target.open("rb") as file:
                            os.fsync(file.fileno())
                    fsync_directory(destination)
                    writer._descriptor["blocks"].append(dict(entry))
                    writer._descriptor["count"] += source.capacity
                else:
                    for start in range(number * source.capacity, len(source), 512):
                        writer.write(
                            source.read_many(
                                range(start, min(start + 512, len(source)))
                            )
                        )
            writer.commit()
            return writer
        except BaseException:
            writer.close()
            raise

    def snapshot(self) -> Path:
        """Persist a referenceable descriptor after commit/seal, before store publication."""
        if self._closed or self._failed or self._pid != os.getpid():
            raise RuntimeError("Cannot snapshot an inactive metadata writer.")
        path = self.root / f"snapshot-{uuid4().hex}.json"
        atomic_write_bytes(path, _json(self._descriptor))
        return path

    def write(self, columns: Mapping[Key, Column]) -> None:
        self._ensure_writable()
        if set(columns) != {field.key for field in self.fields}:
            raise ValueError("Metadata columns do not match the catalog schema.")
        counts = {len(column.values) for column in columns.values()}
        if len(counts) != 1:
            raise ValueError("Metadata columns must have equal row counts.")
        count = counts.pop()
        offset = 0
        try:
            while offset < count:
                if self._writer is None:
                    number = len(self._descriptor["blocks"])
                    self._writer = MetadataBlockWriter.claim(
                        self.root / f"{number:08d}",
                        self.fields,
                        capacity=self.capacity,
                        start=number * self.capacity,
                    )
                writer = self._writer
                available = (
                    self.capacity - writer.committed_count - writer.pending_count
                )
                take = min(available, count - offset)
                writer.write(
                    {
                        key: Column(
                            column.values[offset : offset + take],
                            None
                            if column.valid is None
                            else column.valid[offset : offset + take],
                        )
                        for key, column in columns.items()
                    }
                )
                offset += take
                if take == available:
                    writer.seal()
                    self._record()
                    writer.close()
                    self._writer = None
        except BaseException:
            self._failed = True
            raise

    def _record(self) -> None:
        writer = self._writer
        if writer is None or not writer.committed_count:
            return
        number = writer._allocation.start // self.capacity
        entry = {
            "generation": writer._state.generation,
            "revision": writer._state.revision,
            "count": writer.committed_count,
        }
        blocks = self._descriptor["blocks"]
        if number == len(blocks):
            blocks.append(entry)
        else:
            blocks[number] = entry
        self._descriptor["count"] = number * self.capacity + writer.committed_count

    def commit(self) -> int:
        self._ensure_writable()
        try:
            if self._writer is not None:
                self._writer.commit()
                self._record()
            atomic_write_bytes(self.root / "catalog.json", _json(self._descriptor))
        except BaseException:
            self._failed = True
            raise
        return self._descriptor["count"]

    def seal(self) -> int:
        self._ensure_writable()
        try:
            if self._writer is not None:
                self._writer.seal()
                self._record()
            self._descriptor["sealed"] = True
            atomic_write_bytes(self.root / "catalog.json", _json(self._descriptor))
        except BaseException:
            self._failed = True
            raise
        return self._descriptor["count"]

    def _ensure_writable(self) -> None:
        if self._closed or self._failed or self._pid != os.getpid():
            raise RuntimeError(
                "Metadata catalog writer is closed, failed or belongs to another process."
            )
        if self._descriptor["sealed"]:
            raise RuntimeError("Metadata catalog is sealed.")

    def close(self) -> None:
        if self._closed:
            return
        try:
            if self._writer is not None:
                self._writer.close()
        finally:
            self._lease.close()
            self._closed = True
