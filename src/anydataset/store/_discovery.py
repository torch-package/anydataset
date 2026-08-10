"""Read lightweight store metadata without constructing dataset readers."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from .._legacy import legacy
from ..types import item
from ._refs import view_path
from .jsonio import read_json
from .manifest.io import samples_manifest_exists
from .manifest.schema import (
    LEGACY_STORE_SCHEMA_VERSION,
    DatasetManifest,
    dataset_manifest_from_dict,
    view_from_dict,
)
from .paths import dataset_json_path, dataset_ready_path


def read_store_manifest(
    root: str | Path,
    *,
    legacy_policy: str = "reject",
) -> DatasetManifest:
    root = Path(root).expanduser()
    validate_dataset_root(root)
    manifest = dataset_manifest_from_dict(read_json(dataset_json_path(root)))
    if manifest.schema_version == LEGACY_STORE_SCHEMA_VERSION:
        legacy(
            "store schema_version 2",
            legacy_policy=legacy_policy,
            warning=(
                "Reading store schema_version 2 without provenance. "
                "Compatibility is for legacy reads only; rematerialize "
                "to schema_version 3 before publishing the store or using it as "
                "the basis for cache-sensitive derived data."
            ),
            error=(
                "Store schema_version 2 is legacy and lacks provenance. "
                "Rematerialize the store to schema_version 3, or pass "
                "legacy_policy='allow' for an intentional legacy read."
            ),
            stacklevel=2,
        )
    return manifest


def read_store_views(
    root: str | Path,
) -> tuple[tuple[item.Role, item.Modality, item.View], ...]:
    root = Path(root).expanduser()
    validate_dataset_root(root)
    return discover_views(root)


def validate_dataset_root(root: Path) -> None:
    if not root.is_dir():
        raise FileNotFoundError(root)
    if not dataset_ready_path(root).is_file():
        raise ValueError(f"Store dataset is not ready: {root}")
    if not dataset_json_path(root).is_file():
        raise FileNotFoundError(dataset_json_path(root))
    if not samples_manifest_exists(root):
        raise FileNotFoundError(root / "samples.parquet")


def discover_views(
    root: Path,
) -> tuple[tuple[item.Role, item.Modality, item.View], ...]:
    views = []
    for path in _view_dirs(root):
        view = _view_from_dir(root, path)
        _validate_view_dir(path, view)
        views.append(view)
    return tuple(sorted(views, key=view_path))


def _view_from_dir(
    root: Path,
    path: Path,
) -> tuple[item.Role, item.Modality, item.View]:
    parts = path.relative_to(root).parts
    if len(parts) != 3:
        raise ValueError(f"Store dataset view path must have three parts: {path}")
    try:
        role, modality, key = parts
        return view_from_dict({"role": role, "modality": modality, "view": key})
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid store dataset view path: {path}") from exc


def _view_dirs(root: Path) -> Iterator[Path]:
    for path in root.glob("*/*/*"):
        if not path.is_dir():
            continue
        if any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        if any(
            (path / name).exists()
            for name in ("manifest.parquet", ".ready", "shards")
        ):
            yield path


def _validate_view_dir(
    path: Path,
    view: tuple[item.Role, item.Modality, item.View],
) -> None:
    if not (path / ".ready").is_file():
        raise ValueError(f"Store dataset view is not ready: {view_path(view)}.")
    if not (path / "manifest.parquet").is_file():
        raise FileNotFoundError(path / "manifest.parquet")


__all__ = [
    "discover_views",
    "read_store_manifest",
    "read_store_views",
    "validate_dataset_root",
]
