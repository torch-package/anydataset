"""Publish additional immutable metadata without rewriting sample payloads.

A binding names one input revision and one metadata revision. Publications pin
metadata snapshots and source sample IDs. Readers expose only the published
prefix and combine new fields with the input's existing metadata.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast
from uuid import uuid4
from weakref import WeakSet

import numpy as np

from .._io.locking import FileLease, writer_active
from .._io.permissions import use_permissions, validate_permissions
from .._runtime.producer import start_producer
from .._validation import positive_int, optional_non_negative_float, positive_float
from ..dataset.abc import LiveMapStyleABC, MapStyleABC
from ..dataset._identity import resolve_sample_ids
from ..dataset.view import DatasetUniverse
from ..dataset.metadata import Column, Field, Indexes, Key, Metadata, Row
from ..permissions import WritePermissions
from ..runtime import ProducerHandle
from ..types.item import Modality, Role, Sample, TextView
from ._metadata import MetadataCatalog, MetadataCatalogWriter, _field_dict
from ._metadata_capture import columns, freeze_row
from .jsonio import read_json, write_json

_IDS: Key = (Role.DEFAULT, Modality.TEXT, TextView.TEXT, "__metadata_sample_id__")


@dataclass(frozen=True)
class MetadataStatus:
    completed_samples: int
    sealed: bool
    writer_active: bool = False


@dataclass(frozen=True)
class MetadataBinding:
    """One independently produced metadata extension; identities are versioned.

    ``dataset_factory`` returns an owned map-style reader with stable sample IDs.
    Changing source content or extraction semantics requires a new identity/root.
    ``metadata_fn`` runs only in produce/start, never during metadata reads.
    """

    output_dir: str | Path
    dataset_factory: Callable[[], MapStyleABC]
    input_id: str
    metadata_id: str
    fields: tuple[Field, ...]
    metadata_fn: Callable[[Sample], Row] | None = None
    block_samples: int = 8192
    permissions: WritePermissions | None = None

    def __post_init__(self) -> None:
        if not callable(self.dataset_factory):
            raise TypeError("dataset_factory must be callable.")
        if self.metadata_fn is not None and not callable(self.metadata_fn):
            raise TypeError("metadata_fn must be callable when provided.")
        if not isinstance(self.fields, tuple):
            raise TypeError("Metadata extension fields must be a tuple.")
        for name in ("input_id", "metadata_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{name} must name an explicit nonempty revision.")
        positive_int("block_samples", self.block_samples)
        validate_permissions(self.permissions)
        if not self.fields or any(
            not isinstance(field, Field) for field in self.fields
        ):
            raise ValueError("Metadata extension requires declared fields.")
        if len({field.key for field in self.fields}) != len(self.fields) or _IDS in {
            field.key for field in self.fields
        }:
            raise ValueError(
                "Metadata extension fields must be unique and non-reserved."
            )

    @property
    def _root(self) -> Path:
        return Path(self.output_dir).expanduser().resolve()

    def _contract(self) -> dict[str, Any]:
        return {
            "version": 1,
            "input_id": self.input_id,
            "metadata_id": self.metadata_id,
            "fields": [_field_dict(field) for field in self.fields],
            "block_samples": self.block_samples,
        }

    def _publication(self) -> dict[str, Any] | None:
        path = self._root / "extension.json"
        if not path.exists():
            return None
        value = dict(read_json(path))
        if (
            set(value) != {"contract", "snapshot"}
            or value["contract"] != self._contract()
        ):
            raise ValueError(
                "Metadata extension identity/schema changed; publish a new revision."
            )
        snapshot = value["snapshot"]
        if (
            not isinstance(snapshot, str)
            or len(Path(snapshot).parts) != 2
            or Path(snapshot).is_absolute()
            or any(part in {".", ".."} for part in Path(snapshot).parts)
        ):
            raise ValueError("Invalid metadata extension snapshot path.")
        return value

    def _open_metadata(self) -> MetadataCatalog | None:
        publication = self._publication()
        if publication is None:
            return None
        path = self._root / publication["snapshot"]
        reader = MetadataCatalog(path.parent, snapshot=path.name)
        if reader.fields != (*self.fields, Field(_IDS, dtype="utf8")):
            reader.close()
            raise ValueError("Metadata extension snapshot has a different schema.")
        return reader

    def status(self) -> MetadataStatus:
        """Inspect committed coverage and writer activity without opening samples."""
        reader = self._open_metadata()
        try:
            return MetadataStatus(
                0 if reader is None else len(reader),
                False if reader is None else reader.sealed,
                writer_active(self._root / ".producer.lock"),
            )
        finally:
            if reader is not None:
                reader.close()

    def produce(
        self, *, max_new_samples: int = 100_000, commit_samples: int = 512
    ) -> MetadataStatus:
        positive_int("max_new_samples", max_new_samples)
        positive_int("commit_samples", commit_samples)
        if self.metadata_fn is None:
            raise ValueError("Metadata production requires metadata_fn.")
        with (
            use_permissions(self.permissions),
            FileLease(
                self._root / ".producer.lock",
                mode="exclusive",
                permissions=self.permissions,
            ),
        ):
            source = DatasetUniverse(self.dataset_factory())
            prior = None
            writer = None
            try:
                source.refresh()
                if not source.dataset.sample_identity_stable:
                    raise ValueError("Metadata extensions require stable sample IDs.")
                _parent(source, self.fields)
                prior = self._open_metadata()
                count = 0 if prior is None else len(prior)
                _validate_ids(source, prior, 0)
                if prior is not None and prior.sealed:
                    if len(source) != count:
                        raise ValueError(
                            "Sealed metadata input changed; publish a new revision."
                        )
                    return MetadataStatus(count, True)
                root = self._root / f"generation-{uuid4().hex}"
                writer = (
                    MetadataCatalogWriter(
                        root,
                        (*self.fields, Field(_IDS, dtype="utf8")),
                        capacity=self.block_samples,
                    )
                    if prior is None
                    else MetadataCatalogWriter.fork(root, prior)
                )

                def publish() -> None:
                    snapshot = writer.snapshot()
                    write_json(
                        self._root / "extension.json",
                        {
                            "contract": self._contract(),
                            "snapshot": str(snapshot.relative_to(self._root)),
                        },
                    )

                stop = min(len(source), count + max_new_samples)
                for start in range(count, stop, commit_samples):
                    positions = tuple(range(start, min(start + commit_samples, stop)))
                    ids = resolve_sample_ids(source, positions)
                    rows = [
                        freeze_row(self.fields, self.metadata_fn(source[index]))
                        for index in positions
                    ]
                    batch = columns(self.fields, rows)
                    batch[_IDS] = Column(np.asarray(ids, dtype=object))
                    writer.write(batch)
                    writer.commit()
                    publish()
                sealed = getattr(source, "sealed", True)
                if type(sealed) is not bool:
                    raise TypeError("Metadata input sealed must be boolean.")
                if sealed and stop == len(source):
                    writer.seal()
                else:
                    writer.commit()
                publish()
                return MetadataStatus(stop, sealed and stop == len(source))
            finally:
                if writer is not None:
                    writer.close()
                if prior is not None:
                    prior.close()
                source.close()

    def start(
        self, *, max_new_samples: int = 100_000, commit_samples: int = 512
    ) -> ProducerHandle[MetadataStatus]:
        return start_producer(
            partial(
                self.produce,
                max_new_samples=max_new_samples,
                commit_samples=commit_samples,
            ),
            start_method="spawn",
            label="metadata",
        )

    def open(self) -> MetadataDataset:
        """Join inherited/new fields over a fixed published sample prefix."""
        return MetadataDataset(self, follow=False)

    def open_live(self, *, poll_interval: float = 0.1) -> MetadataDataset:
        """Open a reader whose prefix advances only on refresh or explicit wait."""
        return MetadataDataset(self, follow=True, poll_interval=poll_interval)


def _parent(source: MapStyleABC, fields: tuple[Field, ...]) -> Metadata | None:
    try:
        parent = source.metadata
    except NotImplementedError:
        return None
    if len(parent) < len(source):
        raise ValueError("Inherited metadata does not cover the input snapshot.")
    if {field.key for field in parent.fields} & {field.key for field in fields}:
        raise ValueError("Metadata extensions cannot overwrite inherited fields.")
    return parent


def _validate_ids(
    source: DatasetUniverse, reader: MetadataCatalog | None, start: int
) -> None:
    if reader is None:
        return
    if len(reader) > len(source):
        raise ValueError("Metadata input shrank below its published prefix.")
    for offset in range(start, len(reader), 512):
        indexes = tuple(range(offset, min(offset + 512, len(reader))))
        stored = reader.read_many(indexes, fields=(_IDS,))[_IDS].values.tolist()
        if stored != list(resolve_sample_ids(source, indexes)):
            raise ValueError("Metadata input sample ID/order changed.")


class _Overlay(Metadata):
    def __init__(
        self,
        fields: tuple[Field, ...],
        reader: MetadataCatalog | None,
        parent: Metadata | None,
    ):
        self._own_fields = fields
        self.reader = reader
        self.parent = parent

    @property
    def fields(self) -> tuple[Field, ...]:
        return (() if self.parent is None else self.parent.fields) + self._own_fields

    def __len__(self) -> int:
        return 0 if self.reader is None else len(self.reader)

    def read_many(
        self, indexes: Indexes, *, fields: Sequence[Key] | None = None
    ) -> Mapping[Key, Column]:
        from ..dataset.metadata import _positions

        positions = _positions(indexes, len(self))
        selected = (
            tuple(field.key for field in self.fields)
            if fields is None
            else tuple(fields)
        )
        own = {field.key for field in self._own_fields}
        available = {field.key for field in self.fields}
        for key in selected:
            if key not in available:
                raise KeyError(key)
        result = {}
        for parent, keys in (
            (self.reader, tuple(key for key in selected if key in own)),
            (self.parent, tuple(key for key in selected if key not in own)),
        ):
            if keys:
                if parent is None:
                    result.update(
                        {
                            field.key: Column(
                                field.empty(0),
                                np.empty(0, dtype=np.bool_) if field.nullable else None,
                            )
                            for field in self._own_fields
                            if field.key in keys
                        }
                    )
                else:
                    result.update(parent.read_many(positions, fields=keys))
        return MappingProxyType(result)


class MetadataDataset(LiveMapStyleABC):
    """Payload-delegating reader pinned to an extension's published prefix."""

    def __init__(
        self, binding: MetadataBinding, *, follow: bool, poll_interval: float = 0.1
    ):
        self.binding: MetadataBinding = binding
        self.source: DatasetUniverse = DatasetUniverse(binding.dataset_factory())
        self._follow = follow
        self._poll_interval = positive_float("poll_interval", poll_interval)
        self._closed = False
        self._snapshots: WeakSet[MetadataCatalog] = WeakSet()
        try:
            reader = binding._open_metadata()
            if reader is not None:
                self._snapshots.add(reader)
            _validate_ids(self.source, reader, 0)
            self._metadata = _Overlay(
                binding.fields, reader, _parent(self.source, binding.fields)
            )
        except BaseException:
            self.close()
            raise

    def __len__(self) -> int:
        self._ensure_open()
        return len(self._metadata)

    @property
    def metadata(self) -> Metadata:
        self._ensure_open()
        return self._metadata

    @property
    def sealed(self) -> bool:
        self._ensure_open()
        return not self._follow or (
            self._metadata.reader is not None and self._metadata.reader.sealed
        )

    def _refresh_impl(self) -> None:
        self._ensure_open()
        if not self._follow or self.sealed:
            return
        self.source.refresh()
        reader = self.binding._open_metadata()
        previous = self._metadata.reader
        try:
            if previous is not None and (reader is None or len(reader) < len(previous)):
                raise ValueError("Metadata extension published prefix shrank.")
            if (
                reader is not None
                and previous is not None
                and reader._descriptor == previous._descriptor
            ):
                reader.close()
                return
            _validate_ids(self.source, reader, 0)
            parent = _parent(self.source, self.binding.fields)
            self._metadata = _Overlay(self.binding.fields, reader, parent)
            if reader is not None:
                self._snapshots.add(reader)
        except BaseException:
            if reader is not None:
                reader.close()
            raise

    def __getitem__(self, index: int) -> Sample:
        return self.source[self._position(index)]

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        return self.source.__getitems__(
            tuple(self._position(index) for index in indexes)
        )

    def sample_id(self, index: int) -> str:
        return resolve_sample_ids(self.source, (self._position(index),))[0]

    def sample_ids(self, indexes: Sequence[int]) -> tuple[str, ...]:
        return resolve_sample_ids(
            self.source, tuple(self._position(index) for index in indexes)
        )

    def universe_id(self) -> str:
        return f"metadata:{self.binding.input_id}:{self.binding.metadata_id}"

    def wait_until(self, count: int, *, timeout: float | None = None) -> None:
        if type(count) is not int or count < 0:
            raise ValueError("count must be a non-negative integer.")
        timeout = optional_non_negative_float("timeout", timeout)
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            self.refresh()
            if len(self) >= count:
                return
            if self.sealed:
                raise IndexError("Metadata extension sealed before requested count.")
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Metadata extension did not reach requested count.")
            time.sleep(self._poll_interval)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Metadata dataset is closed.")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for reader in self._snapshots:
            reader.close()
        self.source.close()

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state.pop("_snapshots")
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        cast(dict[str, Any], self.__dict__).update(state)
        self._snapshots = WeakSet()
        if self._metadata.reader is not None:
            self._snapshots.add(self._metadata.reader)

    def __enter__(self) -> MetadataDataset:
        self._ensure_open()
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
