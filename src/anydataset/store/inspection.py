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
from .manifest.io import sample_manifest_row_count
from .manifest.schema import DatasetManifest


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
        manifest = DatasetManifest(
            dataset_id=dataset_id,
            sample_count=sample_count,
            schema_version=schema_version,
            split=split,
            provenance=provenance,
        )
        normalized_views = _normalize_views(views)

        self.root = path
        self.dataset_id = manifest.dataset_id
        self.split = manifest.split
        self.sample_count = manifest.sample_count
        self.schema_version = manifest.schema_version
        self.provenance = MappingProxyType(dict(manifest.provenance))
        self.views = normalized_views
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
    actual_sample_count = sample_manifest_row_count(path)
    if actual_sample_count != manifest.sample_count:
        raise ValueError(
            "sample manifest row count must match dataset.json sample_count."
        )
    return StoreInfo(
        root=path,
        dataset_id=manifest.dataset_id,
        split=manifest.split,
        sample_count=manifest.sample_count,
        schema_version=manifest.schema_version,
        provenance=manifest.provenance,
        views=read_store_views(path),
    )


def _normalize_views(
    values: tuple[tuple[Role, Modality, View], ...],
) -> tuple[tuple[Role, Modality, View], ...]:
    if not isinstance(values, tuple):
        raise TypeError("StoreInfo views must be a tuple.")
    normalized: list[tuple[Role, Modality, View]] = []
    for index, value in enumerate(values):
        if not isinstance(value, tuple) or len(value) != 3:
            raise TypeError(
                "StoreInfo views must contain (Role, Modality, View) tuples; "
                f"item {index} is invalid."
            )
        role, modality, view = value
        if not isinstance(role, Role):
            raise TypeError(f"StoreInfo view {index} role must be a Role.")
        if not isinstance(modality, Modality):
            raise TypeError(f"StoreInfo view {index} modality must be a Modality.")
        if not isinstance(view, modality.view_type()):
            raise TypeError(
                f"StoreInfo view {index} must use the {modality.value} view enum."
            )
        normalized.append((role, modality, view))

    ordered = tuple(
        sorted(
            normalized,
            key=lambda item: (item[0].value, item[1].value, item[2].value),
        )
    )
    if len(set(ordered)) != len(ordered):
        raise ValueError("StoreInfo views must not contain duplicates.")
    return ordered


__all__ = ["StoreInfo", "inspect_store"]
