"""Capture immutable facts during payload writing and bind them to manifest rows."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from .._io.files import fsync_directory
from ..dataset.metadata import Column, Field, Key, Metadata, Row
from ..dataset.abc import MapStyleABC
from ..types.item import Modality, Role, Sample, View
from ._metadata import MetadataCatalog, MetadataCatalogWriter
from .jsonio import read_json, write_json


def validate_capture(
    fields: Sequence[Field] | None, extract: Callable[[Sample], Row] | None
) -> None:
    if (fields is None) != (extract is None):
        raise ValueError("metadata_fields and metadata_fn must be supplied together.")
    if fields is not None:
        if not fields or any(not isinstance(field, Field) for field in fields):
            raise TypeError(
                "metadata_fields must be a nonempty sequence of Field values."
            )
        if len({field.key for field in fields}) != len(fields):
            raise ValueError("metadata_fields must be unique.")
        if not callable(extract):
            raise TypeError("metadata_fn must be callable.")


def inheritance(
    source: object,
    fields: tuple[Field, ...] | None,
    enabled: bool,
    replaced_views: tuple[tuple[Role, Modality, View], ...] = (),
) -> tuple[tuple[Field, ...] | None, Metadata | None]:
    parent = None
    if enabled and isinstance(source, MapStyleABC):
        try:
            parent = source.metadata
        except NotImplementedError:
            pass
    if parent is None:
        return fields, None
    if any(field.key[:3] in replaced_views for field in parent.fields):
        raise ValueError(
            "Output replaces a view with inherited metadata; disable inheritance and capture the changed facts explicitly."
        )
    combined = parent.fields + (() if fields is None else fields)
    if len({field.key for field in combined}) != len(combined):
        raise ValueError(
            "Derived metadata cannot overwrite inherited fields; use a distinct view or disable inheritance for content changes."
        )
    return combined, parent


def bind_store(root: Path, dataset_id: str, count: int) -> None:
    stat = (root / "samples.parquet").stat()
    write_json(
        root / "metadata" / "store.json",
        {
            "version": 1,
            "dataset_id": dataset_id,
            "count": count,
            "samples_size": stat.st_size,
            "samples_mtime_ns": stat.st_mtime_ns,
        },
    )


def open_store(root: Path, dataset_id: str, count: int) -> MetadataCatalog:
    stat = (root / "samples.parquet").stat()
    expected = {
        "version": 1,
        "dataset_id": dataset_id,
        "count": count,
        "samples_size": stat.st_size,
        "samples_mtime_ns": stat.st_mtime_ns,
    }
    if read_json(root / "metadata" / "store.json") != expected:
        raise ValueError(
            "Store metadata no longer matches its sample manifest; rebuild explicitly."
        )
    reader = MetadataCatalog(root / "metadata")
    if not reader.sealed or len(reader) != count:
        reader.close()
        raise ValueError("Store metadata must cover the complete sealed sample range.")
    return reader


def sync_tree(root: Path) -> None:
    directories = []
    for directory, _children, files in os.walk(root):
        directories.append(Path(directory))
        for name in files:
            with (Path(directory) / name).open("rb") as file:
                os.fsync(file.fileno())
    for directory in reversed(directories):
        fsync_directory(directory)


def freeze_row(fields: tuple[Field, ...], row: Row) -> Row:
    if not isinstance(row, Mapping) or set(row) != {field.key for field in fields}:
        raise ValueError("metadata_fn must return exactly the declared fields.")
    result = {}
    for field in fields:
        value = row[field.key]
        result[field.key] = (
            field.value(value)
            if field.variable
            else value.copy()
            if isinstance(value, np.ndarray)
            else value
        )
    return result


class Capture:
    def __init__(
        self,
        root: Path,
        fields: tuple[Field, ...],
        extract: Callable[[Sample], Row] | None,
        capacity: int,
        inherited: Mapping[Key, Column] | None = None,
    ):
        self.root = root
        self.fields = fields
        self.extract = extract
        self.inherited = {} if inherited is None else inherited
        self.position = 0
        self.capacity = capacity
        self.writer = MetadataCatalogWriter(
            root / "metadata", fields, capacity=capacity
        )
        self.pending: list[Row] = []

    def add(self, sample: Sample) -> None:
        row = {} if self.extract is None else self.extract(sample)
        if not isinstance(row, Mapping) or set(row) != {
            field.key for field in self.fields if field.key not in self.inherited
        }:
            raise ValueError("metadata_fn must return exactly the declared fields.")
        inherited = {
            key: None
            if column.valid is not None and not column.valid[self.position]
            else column.values[self.position]
            for key, column in self.inherited.items()
        }
        row = {**inherited, **row}
        self.position += 1
        self.pending.append(freeze_row(self.fields, row))
        if len(self.pending) >= min(self.capacity, 512):
            self.flush()

    def flush(self) -> None:
        if self.pending:
            self.writer.write(columns(self.fields, self.pending))
            self.pending.clear()

    def finish(self, dataset_id: str, count: int) -> None:
        self.flush()
        if self.writer.seal() != count:
            raise ValueError("Metadata row count must match written samples.")
        bind_store(self.root, dataset_id, count)

    def close(self) -> None:
        self.writer.close()


def columns(fields: tuple[Field, ...], rows: Sequence[Row]) -> dict[Key, Column]:
    result = {}
    for field in fields:
        values = field.empty(len(rows))
        values[:] = None if field.variable else 0
        valid = np.ones(len(rows), dtype=np.bool_) if field.nullable else None
        for index, row in enumerate(rows):
            value = row[field.key]
            if value is None:
                if valid is None:
                    raise ValueError(
                        f"Non-nullable metadata field is missing: {field.key}"
                    )
                valid[index] = False
                continue
            if field.variable:
                values[index] = field.value(value)
                continue
            array = np.asarray(value)
            if array.shape != field.shape:
                raise ValueError(f"Metadata value has the wrong shape: {field.key}")
            if not np.can_cast(array.dtype, field.dtype, casting="safe"):
                raise ValueError(
                    f"Metadata value cannot be safely stored as {field.dtype}: {field.key}"
                )
            values[index] = array
        result[field.key] = Column(values, valid)
    return result
