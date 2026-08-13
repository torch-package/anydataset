"""Inspect stable metadata for a sealed canonical AnyDataset store.

This read-only facade exposes dataset identity, split, sample count, schema
version, provenance and published view references without constructing a
``StoreDataset`` or exposing the private manifest representation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from .._immutable import Immutable
from ..types import Modality, Role, View
from ._discovery import read_store_manifest, read_store_views


@dataclass(init=False)
class StoreInfo(Immutable):
    """Stable read-only metadata for one sealed canonical store."""

    root: Path
    dataset_id: str
    split: str | None
    sample_count: int
    schema_version: int
    provenance: Mapping[str, str]
    views: tuple[tuple[Role, Modality, View], ...]

    def __init__(
        self,
        root: str | Path,
        dataset_id: str,
        split: str | None,
        sample_count: int,
        schema_version: int,
        provenance: Mapping[str, str],
        views: tuple[tuple[Role, Modality, View], ...],
    ) -> None:
        path = Path(root)
        if not path.is_absolute():
            raise ValueError("StoreInfo root must be absolute.")
        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("StoreInfo dataset_id must be non-empty.")
        if split is not None and not isinstance(split, str):
            raise TypeError("StoreInfo split must be a string or None.")
        if type(sample_count) is not int or sample_count < 0:
            raise ValueError("StoreInfo sample_count must be a non-negative integer.")
        if type(schema_version) is not int or schema_version < 1:
            raise ValueError("StoreInfo schema_version must be a positive integer.")
        if not isinstance(views, tuple):
            raise TypeError("StoreInfo views must be a tuple.")

        self.root = path
        self.dataset_id = dataset_id
        self.split = split
        self.sample_count = sample_count
        self.schema_version = schema_version
        self.provenance = MappingProxyType(dict(provenance))
        self.views = views
        self.seal()

    @property
    def sealed(self) -> bool:
        """Whether this inspected canonical store is durably published."""

        return True

    def __reduce__(self):
        return (
            StoreInfo,
            (
                self.root,
                self.dataset_id,
                self.split,
                self.sample_count,
                self.schema_version,
                dict(self.provenance),
                self.views,
            ),
        )


def inspect_store(
    root: str | Path,
    *,
    legacy_policy: str = "reject",
) -> StoreInfo:
    """Return stable metadata for one sealed store without opening its rows."""

    path = Path(root).expanduser().resolve()
    manifest = read_store_manifest(path, legacy_policy=legacy_policy)
    return StoreInfo(
        root=path,
        dataset_id=manifest.dataset_id,
        split=manifest.split,
        sample_count=manifest.sample_count,
        schema_version=manifest.schema_version,
        provenance=manifest.provenance,
        views=read_store_views(path),
    )


__all__ = ["StoreInfo", "inspect_store"]
