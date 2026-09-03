"""Explicit packing helpers for materialization staging and segment catalogs.

Packing always writes a new root.  It never mutates an existing fragment or
catalog, which keeps active readers pinned to immutable data.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator, Mapping, Sequence
from heapq import merge
from pathlib import Path
from typing import cast

from ..._io.atomic import cleanup_dir, replace_dir
from ..._io.locking import FileLock
from ..._io.permissions import (
    create_file,
    make_directory,
    touch,
    use_permissions,
    validate_permissions,
)
from ..._runtime.resume import index_batch_id
from ..._validation import optional_positive_int, positive_int
from ...permissions import WritePermissions
from ..jsonio import read_json, write_json
from ..paths import dataset_ready_path
from ..reader import read_store_dataset
from ..config import DEFAULT_MAX_SHARD_SAMPLES
from ...types.item import Sample
from ..part._fragments import fragment_paths, read_fragment_indexes
from ..part.commit import commit_store_roots
from ..part.writer import write_sample_records
from ..payload.groups import write_payload_groups
from ..manifest.schema import normalize_provenance
from .segments import (
    SegmentCatalog,
    SegmentEntry,
    load_catalog,
    mark_packed_prefix_for_validation,
    producer_lock_path,
    write_catalog,
)


def pack_materializer_fragments(
    source: str | Path,
    output: str | Path,
    *,
    group_size: int = 8,
    max_shard_samples: int | None = None,
    max_shard_bytes: int | None = None,
    permissions: WritePermissions | None = None,
    cache_permissions: WritePermissions | None = None,
    cleanup_source: bool = False,
) -> Path:
    """Merge groups of staging fragments into a new resume directory.

    ``group_size`` is the maximum number of source fragments in one output
    fragment.  Sample indexes and inherited sample IDs are preserved.  The
    source is never modified unless ``cleanup_source=True``; ``output`` must
    be a new or empty directory.  When source cleanup is enabled it runs only
    after the packed root has been atomically published.  A cleanup failure is
    raised while leaving the published output and source available for retry.
    """

    group_size = positive_int("group_size", group_size)
    _validate_cleanup_source(cleanup_source)
    max_shard_samples = (
        positive_int("max_shard_samples", max_shard_samples)
        if max_shard_samples is not None
        else None
    )
    max_shard_bytes = optional_positive_int("max_shard_bytes", max_shard_bytes)
    source_path = Path(source).expanduser().resolve()
    output_path = Path(output).expanduser().resolve()
    _validate_pack_paths(source_path, output_path)
    paths = fragment_paths(source_path)
    if not paths:
        raise ValueError(f"No materialization fragments found: {source_path}")
    selected = validate_permissions(permissions)
    selected_cache = validate_permissions(cache_permissions)
    with use_permissions(selected):
        packed = replace_dir(
            output_path,
            lambda root: _pack_fragments_to(
                root,
                source_path,
                paths,
                group_size=group_size,
                max_shard_samples=max_shard_samples,
                max_shard_bytes=max_shard_bytes,
                cache_permissions=selected_cache,
            ),
        )
        if cleanup_source:
            _cleanup_source(source_path)
        return packed


def pack_materialization_segments(
    source: str | Path,
    output: str | Path,
    *,
    group_size: int = 8,
    max_shard_samples: int | None = None,
    max_shard_bytes: int | None = None,
    permissions: WritePermissions | None = None,
    cache_permissions: WritePermissions | None = None,
    cleanup_source: bool = False,
) -> Path:
    """Merge groups of materialization segments into a new root.

    The producer lock provides the snapshot boundary.  The source catalog may
    still be growing; its ``sealed`` state is preserved in the new root so a
    producer can resume from the packed prefix later.  The source is retained
    unless ``cleanup_source=True``; enabled cleanup runs after atomic publish
    while the source producer lock is still held.  A cleanup failure is raised
    while leaving both roots available for retry.
    """

    group_size = positive_int("group_size", group_size)
    _validate_cleanup_source(cleanup_source)
    max_shard_samples = (
        positive_int("max_shard_samples", max_shard_samples)
        if max_shard_samples is not None
        else None
    )
    max_shard_bytes = optional_positive_int("max_shard_bytes", max_shard_bytes)
    source_path = Path(source).expanduser().resolve()
    output_path = Path(output).expanduser().resolve()
    _validate_pack_paths(source_path, output_path)
    catalog_path = source_path / "catalog.json"
    if not catalog_path.is_file():
        raise FileNotFoundError(catalog_path)
    selected = validate_permissions(permissions)
    selected_cache = validate_permissions(cache_permissions)
    # Hold the same lock as ``ViewMaterializer.produce`` for the complete
    # source snapshot.  Keep this outside the output-permissions context: if a
    # legacy root has no lock file yet, its coordination file must not inherit
    # the mode requested for the new output.
    with FileLock(producer_lock_path(source_path)):
        with use_permissions(selected):
            raw = read_json(source_path / "catalog.json")
            if not isinstance(raw, Mapping):
                raise ValueError("Materialization catalog must be a mapping.")
            dataset_id = raw.get("dataset_id")
            split = raw.get("split")
            provenance = raw.get("provenance")
            if not isinstance(dataset_id, str) or not dataset_id:
                raise ValueError(
                    "Materialization catalog dataset_id must be non-empty."
                )
            if split is not None and not isinstance(split, str):
                raise ValueError(
                    "Materialization catalog split must be a string or None."
                )
            if not isinstance(provenance, Mapping):
                raise ValueError(
                    "Materialization catalog provenance must be a mapping."
                )
            catalog = load_catalog(
                source_path,
                dataset_id=dataset_id,
                split=split,
                provenance=cast(Mapping[str, str], provenance),
            )
            if catalog is None:
                raise FileNotFoundError(source_path / "catalog.json")
            packed = replace_dir(
                output_path,
                lambda root: _pack_segments_to(
                    root,
                    source_path,
                    catalog,
                    group_size=group_size,
                    max_shard_samples=max_shard_samples,
                    max_shard_bytes=max_shard_bytes,
                    cache_permissions=selected_cache,
                ),
            )
            if cleanup_source:
                _cleanup_source(source_path)
            return packed


def _pack_fragments_to(
    output_root: Path,
    source_root: Path,
    paths: Sequence[Path],
    *,
    group_size: int,
    max_shard_samples: int | None,
    max_shard_bytes: int | None,
    cache_permissions: WritePermissions | None,
) -> Path:
    ordered = sorted(paths, key=_fragment_sort_key)
    first_dataset_id, first_split, first_provenance = _fragment_identity(ordered[0])
    fragment_indexes: dict[Path, tuple[int, ...]] = {}
    for path in ordered:
        dataset_id, split, provenance = _fragment_identity(path)
        if (dataset_id, split, provenance) != (
            first_dataset_id,
            first_split,
            first_provenance,
        ):
            raise ValueError(
                f"Fragment {path} identity does not match the first fragment."
            )
        indexes = read_fragment_indexes(path, dataset_id=dataset_id, split=split)
        fragment_indexes[path] = indexes
        previous_index: int | None = None
        for index in indexes:
            if index < 0:
                raise ValueError(
                    "Materialization fragment indexes must be non-negative."
                )
            if previous_index is not None and index <= previous_index:
                raise ValueError(
                    "Materialization fragment indexes must be strictly increasing."
                )
            previous_index = index
    previous_index = None
    for index in merge(*(fragment_indexes[path] for path in ordered)):
        if index == previous_index:
            raise ValueError(f"Duplicate materialization fragment index {index}.")
        previous_index = index

    for start in range(0, len(ordered), group_size):
        group = ordered[start : start + group_size]
        indexes_tuple = tuple(
            sorted(index for path in group for index in fragment_indexes[path])
        )
        fragment_id = index_batch_id(indexes_tuple)
        target = output_root / fragment_id

        def write(root: Path) -> Path:
            commit_store_roots(
                root,
                tuple(group),
                dataset_id=first_dataset_id,
                split=first_split,
                provenance=first_provenance,
                dense=False,
                max_shard_samples=max_shard_samples or DEFAULT_MAX_SHARD_SAMPLES,
                max_shard_bytes=max_shard_bytes,
                copy_payloads=True,
            )
            write_json(
                root / "fragment.json",
                {
                    "dataset_id": first_dataset_id,
                    "split": first_split,
                    "fragment_id": fragment_id,
                    "sample_count": len(indexes_tuple),
                    "sample_indexes": list(indexes_tuple),
                },
            )
            return root

        replace_dir(target, write)

    resume = source_root / "resume.json"
    if resume.is_file():
        target = output_root / "resume.json"
        create_file(target)
        shutil.copyfile(resume, target)
    return output_root


def _pack_segments_to(
    output_root: Path,
    source_root: Path,
    catalog: SegmentCatalog,
    *,
    group_size: int,
    max_shard_samples: int | None,
    max_shard_bytes: int | None,
    cache_permissions: WritePermissions | None,
) -> Path:
    segments_root = output_root / "segments"
    make_directory(segments_root, parents=True, exist_ok=True)
    output_entries: list[SegmentEntry] = []
    for revision, start in enumerate(range(0, len(catalog.entries), group_size)):
        group = catalog.entries[start : start + group_size]
        group_start = group[0].start
        group_stop = group[-1].stop
        relative = f"segments/{revision:08d}-{group_start:012d}-{group_stop:012d}"
        target = output_root / relative

        def write(root: Path) -> Path:
            def records() -> Iterator[tuple[int, str, Sample]]:
                local_index = 0
                for entry in group:
                    source_store = source_root / entry.store_path
                    with read_store_dataset(
                        source_store,
                        legacy_policy="reject",
                        cache_permissions=cache_permissions,
                    ) as dataset:
                        if (
                            dataset.manifest.dataset_id != catalog.dataset_id
                            or dataset.manifest.split != catalog.split
                            or dict(dataset.manifest.provenance)
                            != dict(catalog.provenance)
                        ):
                            raise ValueError(
                                f"Segment {source_store} identity does not match "
                                "the materialization catalog."
                            )
                        if len(dataset) != entry.sample_count:
                            raise ValueError(
                                f"Segment {source_store} length does not match catalog."
                            )
                        for source_index in range(len(dataset)):
                            yield (
                                local_index,
                                dataset.sample_id(source_index),
                                dataset[source_index],
                            )
                            local_index += 1

            count, views = write_sample_records(
                root,
                records(),
                dataset_id=catalog.dataset_id,
                split=catalog.split,
                views=None,
                max_shard_samples=max_shard_samples or DEFAULT_MAX_SHARD_SAMPLES,
                max_shard_bytes=max_shard_bytes,
                provenance=catalog.provenance,
            )
            if count != group_stop - group_start:
                raise ValueError("Packed segment sample count does not match catalog.")
            write_payload_groups(root, views, count)
            touch(dataset_ready_path(root))
            return root

        replace_dir(target, write)
        output_entries.append(
            SegmentEntry(
                revision=revision,
                start=group_start,
                sample_count=group_stop - group_start,
                store_path=relative,
            )
        )
    write_catalog(
        output_root,
        SegmentCatalog(
            dataset_id=catalog.dataset_id,
            split=catalog.split,
            provenance=normalize_provenance(catalog.provenance),
            entries=tuple(output_entries),
            sealed=catalog.sealed,
        ),
    )
    # Keep a free coordination file in the new root so a later producer can
    # resume without creating it during its first lock acquisition.  The flag
    # asks that first resume to verify the packed prefix's physical lengths.
    touch(producer_lock_path(output_root))
    mark_packed_prefix_for_validation(output_root)
    return output_root


def _fragment_identity(path: Path) -> tuple[str, str | None, Mapping[str, str]]:
    from .._discovery import read_store_manifest

    manifest = read_store_manifest(path, legacy_policy="reject")
    return manifest.dataset_id, manifest.split, manifest.provenance


def _fragment_sort_key(path: Path) -> tuple[int, str]:
    dataset_id, split, _provenance = _fragment_identity(path)
    indexes = read_fragment_indexes(path, dataset_id=dataset_id, split=split)
    return min(indexes), path.name


def _validate_pack_paths(source: Path, output: Path) -> None:
    if source == output:
        raise ValueError("Pack output must differ from its source.")
    try:
        output.relative_to(source)
    except ValueError:
        return
    raise ValueError("Pack output must not be inside its source tree.")


def _validate_cleanup_source(value: bool) -> None:
    if type(value) is not bool:
        raise TypeError("cleanup_source must be a boolean.")


def _cleanup_source(source: Path) -> None:
    """Remove a packed source only after the replacement root is published."""

    try:
        cleanup_dir(source)
    except Exception as exc:
        raise RuntimeError(
            "Packed output was published, but source cleanup did not complete; "
            f"inspect or retry cleanup for {source}."
        ) from exc


__all__ = ["pack_materialization_segments", "pack_materializer_fragments"]
