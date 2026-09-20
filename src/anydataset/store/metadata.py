"""Transactional item-metadata updates for canonical stores."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from .._io.files import fsync_directory, stat_fingerprint
from .._io.locking import FileLock
from .._io.permissions import use_permissions, validate_permissions
from ..permissions import WritePermissions
from ..types import Modality, Role
from .manifest.io import (
    ManifestParquetCache,
    read_samples_manifest,
    sample_manifest_layout,
    write_samples_manifest,
)
from .manifest.schema import SampleManifestEntry
from .paths import samples_parquet_path
from .reader import read_store_dataset

MetadataMismatch = Literal["error", "skip", "overwrite"]


@dataclass(frozen=True)
class ItemMetadataPatch:
    """One metadata update bound to a stable sample and canonical item ref."""

    sample_id: str
    sample_index: int
    ref: tuple[Role, Modality]
    values: Mapping[str, object]


@dataclass(frozen=True)
class MetadataPatchSummary:
    """Patch-level counts observed while validating and publishing an update."""

    sample_count: int
    patch_count: int
    updated: int
    skipped: int
    mismatched: int

    def to_dict(self) -> dict[str, int]:
        return {
            "sample_count": self.sample_count,
            "patch_count": self.patch_count,
            "updated": self.updated,
            "skipped": self.skipped,
            "mismatched": self.mismatched,
        }


@dataclass
class _PatchState:
    patch_count: int = 0
    updated: int = 0
    skipped: int = 0
    mismatched: int = 0


@dataclass(frozen=True)
class _Patch:
    sample_id: str
    sample_index: int
    ref: tuple[Role, Modality]
    values: Mapping[str, object]


def patch_item_metadata(
    root: str | Path,
    patches: Iterable[ItemMetadataPatch],
    *,
    on_mismatch: MetadataMismatch = "error",
    permissions: WritePermissions | None = None,
    cache_permissions: WritePermissions | None = None,
) -> MetadataPatchSummary:
    """Atomically merge an ordered item-metadata patch stream into a store.

    Patches must follow sample-manifest order. Missing keys are added. Existing
    equal values are skipped, while conflicting values follow ``on_mismatch``.
    Structural, JSON, or mismatch errors leave the original manifest unchanged.
    """

    selected = validate_permissions(permissions)
    selected_cache = validate_permissions(cache_permissions)
    with use_permissions(selected):
        return _patch_item_metadata(
            root,
            patches,
            on_mismatch=on_mismatch,
            cache_permissions=selected_cache,
        )


def _patch_item_metadata(
    root: str | Path,
    patches: Iterable[ItemMetadataPatch],
    *,
    on_mismatch: MetadataMismatch,
    cache_permissions: WritePermissions | None,
) -> MetadataPatchSummary:
    if on_mismatch not in {"error", "skip", "overwrite"}:
        raise ValueError("on_mismatch must be 'error', 'skip', or 'overwrite'.")
    store = Path(root).expanduser().resolve()
    if (store / "metadata").exists():
        raise NotImplementedError(
            "Item metadata patches require rebuilding this store's immutable mmap "
            "metadata; rewrite with DatasetWriter and explicit metadata capture."
        )
    path = samples_parquet_path(store)
    if not path.is_file():
        raise FileNotFoundError(path)

    lock = store / ".metadata-patch.lock"
    with FileLock(lock, wait_timeout=3600.0):
        with read_store_dataset(
            store,
            views=(),
            cache_permissions=cache_permissions,
        ) as dataset:
            sample_count = len(dataset)
        fingerprint = stat_fingerprint(path.stat())
        state = _PatchState()
        with TemporaryDirectory(prefix=".metadata-patch-", dir=store) as tmpdir:
            temporary = Path(tmpdir)
            write_samples_manifest(
                temporary,
                _patched_entries(
                    read_samples_manifest(store),
                    patches,
                    sample_count=sample_count,
                    on_mismatch=on_mismatch,
                    state=state,
                ),
            )
            _validate_temporary_manifest(
                store,
                temporary,
                sample_count=sample_count,
            )
            if stat_fingerprint(path.stat()) != fingerprint:
                raise RuntimeError("Sample manifest changed during metadata patching.")
            if state.updated:
                os.replace(samples_parquet_path(temporary), path)
                fsync_directory(store)

    return MetadataPatchSummary(
        sample_count=sample_count,
        patch_count=state.patch_count,
        updated=state.updated,
        skipped=state.skipped,
        mismatched=state.mismatched,
    )


def _patched_entries(
    entries: Iterable[SampleManifestEntry],
    patches: Iterable[ItemMetadataPatch],
    *,
    sample_count: int,
    on_mismatch: MetadataMismatch,
    state: _PatchState,
) -> Iterator[SampleManifestEntry]:
    patch_iter = iter(patches)
    patch = _next_patch(patch_iter)
    count = 0
    for position, entry in enumerate(entries):
        if position >= sample_count:
            raise ValueError("Sample manifest has more rows than dataset.json.")
        if entry.sample_index != position:
            raise ValueError(
                f"Sample manifest row {position} has sample_index {entry.sample_index}."
            )
        if patch is not None and patch.sample_index < position:
            raise ValueError("Metadata patches must follow sample-manifest order.")

        items: list[tuple[tuple[Role, Modality], Mapping[str, object]]] = []
        seen: set[tuple[Role, Modality]] = set()
        for ref, metadata in entry.items:
            if ref in seen:
                raise ValueError(
                    f"Sample {entry.sample_id!r} contains duplicate item ref {ref!r}."
                )
            seen.add(ref)
            values = _metadata(metadata, context="stored item metadata")
            if (
                patch is not None
                and patch.sample_index == position
                and patch.ref == ref
            ):
                if patch.sample_id != entry.sample_id:
                    raise ValueError(
                        f"Metadata patch sample_id {patch.sample_id!r} does not match "
                        f"manifest sample_id {entry.sample_id!r}."
                    )
                values = _apply_patch(
                    values,
                    patch,
                    on_mismatch=on_mismatch,
                    state=state,
                )
                patch = _next_patch(patch_iter)
            items.append((ref, values))

        if patch is not None and patch.sample_index == position:
            raise ValueError(
                f"Metadata patch item ref {patch.ref!r} is missing or out of order "
                f"for sample {entry.sample_id!r}."
            )
        count += 1
        yield SampleManifestEntry(
            sample_id=entry.sample_id,
            sample_index=entry.sample_index,
            items=tuple(items),
        )

    if count != sample_count:
        raise ValueError(
            f"Sample manifest row count {count} does not match dataset.json "
            f"sample_count {sample_count}."
        )
    if patch is not None:
        raise ValueError(
            f"Metadata patch sample_index {patch.sample_index} is outside the store."
        )


def _next_patch(patches: Iterator[ItemMetadataPatch]) -> _Patch | None:
    try:
        patch = next(patches)
    except StopIteration:
        return None
    if not isinstance(patch, ItemMetadataPatch):
        raise TypeError("patches must contain ItemMetadataPatch values.")
    if not isinstance(patch.sample_id, str) or not patch.sample_id:
        raise ValueError("metadata patch sample_id must be a non-empty string.")
    if type(patch.sample_index) is not int or patch.sample_index < 0:
        raise ValueError("metadata patch sample_index must be a non-negative integer.")
    if not isinstance(patch.ref, tuple) or len(patch.ref) != 2:
        raise TypeError("metadata patch ref must be a (Role, Modality) tuple.")
    role, modality = patch.ref
    if not isinstance(role, Role) or not isinstance(modality, Modality):
        raise TypeError("metadata patch ref must contain Role and Modality values.")
    values = _metadata(patch.values, context="metadata patch values")
    if not values:
        raise ValueError("metadata patch values must not be empty.")
    return _Patch(
        sample_id=patch.sample_id,
        sample_index=patch.sample_index,
        ref=(role, modality),
        values=values,
    )


def _apply_patch(
    metadata: dict[str, object],
    patch: _Patch,
    *,
    on_mismatch: MetadataMismatch,
    state: _PatchState,
) -> dict[str, object]:
    state.patch_count += 1
    conflicts = tuple(
        key
        for key, value in patch.values.items()
        if key in metadata and not _same_json(metadata[key], value)
    )
    if conflicts:
        state.mismatched += 1
        if on_mismatch == "error":
            raise ValueError(
                f"Metadata patch for sample {patch.sample_id!r} item "
                f"{patch.ref!r} conflicts at key {conflicts[0]!r}."
            )
        if on_mismatch == "skip":
            return metadata

    missing = any(key not in metadata for key in patch.values)
    if not conflicts and not missing:
        state.skipped += 1
        return metadata

    metadata.update(patch.values)
    state.updated += 1
    return metadata


def _metadata(value: object, *, context: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{context} must be a mapping.")
    output: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError(f"{context} keys must be strings.")
        output[key] = _json_value(item, context=context)
    return output


def _json_value(value: object, *, context: str) -> object:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{context} must not contain NaN or infinity.")
        return value
    if isinstance(value, Mapping):
        return _metadata(value, context=context)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_value(item, context=context) for item in value]
    raise TypeError(f"{context} must contain only JSON-compatible values.")


def _same_json(left: object, right: object) -> bool:
    options = {
        "allow_nan": False,
        "ensure_ascii": True,
        "separators": (",", ":"),
        "sort_keys": True,
    }
    return json.dumps(left, **options) == json.dumps(right, **options)


def _validate_temporary_manifest(
    source: Path,
    temporary: Path,
    *,
    sample_count: int,
) -> None:
    cache = ManifestParquetCache()
    try:
        actual_count, _row_groups = sample_manifest_layout(temporary, cache=cache)
        if actual_count != sample_count:
            raise ValueError(
                f"Patched sample manifest row count {actual_count} does not match "
                f"dataset.json sample_count {sample_count}."
            )
        source_entries = read_samples_manifest(source, cache=cache)
        patched_entries = read_samples_manifest(temporary, cache=cache)
        sentinel = object()
        for position, (original, patched) in enumerate(
            _zip_longest(source_entries, patched_entries, fillvalue=sentinel)
        ):
            if original is sentinel or patched is sentinel:
                raise ValueError("Patched sample manifest changed the sample count.")
            if not isinstance(original, SampleManifestEntry) or not isinstance(
                patched, SampleManifestEntry
            ):
                raise TypeError("sample manifest validation received an invalid row.")
            if (
                patched.sample_id != original.sample_id
                or patched.sample_index != original.sample_index
            ):
                raise ValueError(
                    f"Patched sample manifest changed identity at row {position}."
                )
            if tuple(ref for ref, _metadata in patched.items) != tuple(
                ref for ref, _metadata in original.items
            ):
                raise ValueError(
                    f"Patched sample manifest changed item refs at row {position}."
                )
            for _ref, metadata in patched.items:
                _metadata_value = _metadata(
                    metadata,
                    context="patched item metadata",
                )
    finally:
        cache.close()


def _zip_longest(
    left: Iterable[object],
    right: Iterable[object],
    *,
    fillvalue: object,
) -> Iterator[tuple[object, object]]:
    left_iter = iter(left)
    right_iter = iter(right)
    while True:
        left_value = next(left_iter, fillvalue)
        right_value = next(right_iter, fillvalue)
        if left_value is fillvalue and right_value is fillvalue:
            return
        yield left_value, right_value


__all__ = [
    "ItemMetadataPatch",
    "MetadataMismatch",
    "MetadataPatchSummary",
    "patch_item_metadata",
]
