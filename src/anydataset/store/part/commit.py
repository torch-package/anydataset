from __future__ import annotations

import json
import os
import shutil
from hashlib import sha256
from array import array
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from heapq import heappop, heappush
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from typing import TypeVar, cast

from ..._io.atomic import cleanup_dir, replace_dir
from ..._io.locking import FileLock
from ..._io.permissions import (
    active_permissions,
    create_file,
    make_directory,
    touch,
)
from ..._runtime.logging import process_max_rss_bytes, write_warning
from ..._runtime.resume import (
    CompactIndexes,
    compact_completed_index_entries,
)
from ..._runtime.sharding import validate_shard
from ..._validation import optional_positive_int, positive_int
from ...types.item import Modality, Role, Sample, View
from .._refs import validate_entry_ref, view_path
from ..config import DEFAULT_MAX_SHARD_SAMPLES
from ..payload.integrity import IntegrityLevel, validate_store_payloads
from .._discovery import read_store_manifest, read_store_views
from ..reader import read_store_dataset
from ..payload.groups import write_payload_groups
from ._fragments import (
    fragment_metadata,
    fragment_paths,
    read_fragment_indexes,
    read_fragment_layout,
)
from .writer import (
    DatasetPartWriter,
    fragment_json_path,
    part_json_path as _part_json_path,
    write_sample_records,
)
from .sample_write import UniqueSampleIds
from ..jsonio import read_json, write_json
from ..manifest.schema import (
    DatasetManifest,
    SampleManifestEntry,
    STORE_SCHEMA_VERSION,
    ViewManifestEntry,
    dataset_manifest_dict,
    normalize_provenance,
)
from ..manifest.io import (
    ManifestParquetCache,
    read_samples_manifest,
    read_samples_manifest_range,
    read_view_manifest,
    read_view_manifest_range,
    sample_manifest_row_count,
    sample_manifest_writer,
    view_manifest_writer,
)
from ..paths import (
    dataset_json_path,
    dataset_ready_path,
    view_ready_path,
    view_shard_index_path,
    view_shard_path,
    view_shards_dir,
)
from ..payload.archive import (
    Payload,
    PayloadCache,
    read_payload_bytes,
    write_payload_index,
)
from .viewwriter import ViewWriter

T = TypeVar("T")
CommitProgress = Callable[[str, int], None]
_MERGE_FAN_IN = 64
_PROGRESS_BATCH_SIZE = 1024
_FRAGMENT_VALIDATION_VERSION = 3
_FRAGMENT_VALIDATION_FILENAME = ".payload-validation.json"
_FRAGMENT_VALIDATION_LOCK_DIRNAME = ".validation-locks"
_FRAGMENT_VALIDATION_LOCK_TIMEOUT = 3600.0
_MAX_COMMIT_PATHS = 1_000_000


@dataclass(frozen=True)
class _FragmentInfo:
    path: Path
    dataset_id: str
    split: str | None
    sample_count: int
    minimum: int
    maximum: int
    provenance: Mapping[str, str]
    index_digest: str
    # Variable fragments use a compact tuple only while validating one input;
    # fixed fragments can expose a lazy range so strict validation never
    # expands a large dense interval into millions of Python integers.
    indexes: Sequence[int] | None = None
    payloads_validated: bool = False


@dataclass(frozen=True)
class _PartInfo:
    path: Path
    metadata: Mapping[str, object]


def _common_provenance(
    inputs: Iterable[tuple[Path, Mapping[str, str]]],
    *,
    kind: str,
) -> dict[str, str] | None:
    expected: dict[str, str] | None = None
    expected_path: Path | None = None
    for path, provenance in inputs:
        current = dict(provenance)
        if expected is None:
            expected = current
            expected_path = path
        elif current != expected:
            raise ValueError(
                f"{kind} {path} provenance does not match {expected_path}."
            )
    return expected


def _commit_provenance(
    input_provenance: Mapping[str, str] | None,
    explicit: Mapping[str, str] | None,
) -> dict[str, str]:
    if explicit is None:
        return {} if input_provenance is None else dict(input_provenance)
    normalized = normalize_provenance(explicit)
    if input_provenance is not None and normalized != input_provenance:
        raise ValueError("Explicit commit provenance does not match input provenance.")
    return normalized


def commit_store_parts(
    output_dir: str | Path,
    parts_dir: str | Path,
    *,
    dataset_id: str,
    split: str | None = None,
    provenance: Mapping[str, str] | None = None,
    progress: CommitProgress | None = None,
) -> Path:
    part_infos = _part_infos(parts_dir)
    _put_progress(progress, "scan", len(part_infos))
    if not part_infos:
        raise ValueError(f"No materialized parts found: {parts_dir}")
    input_provenance = _validate_parts(
        part_infos,
        dataset_id,
        split,
        progress=progress,
    )
    commit_provenance = _commit_provenance(input_provenance, provenance)
    parts = tuple(info.path for info in part_infos)
    views = _store_views(parts)
    validate_store_payloads(parts)
    with _bounded_store_roots(
        output_dir,
        parts,
        dataset_id=dataset_id,
        split=split,
        provenance=commit_provenance,
        progress=progress,
    ) as roots:
        return replace_dir(
            output_dir,
            lambda tmp: _commit_roots_to_tmp(
                tmp,
                roots,
                dataset_id=dataset_id,
                split=split,
                views=views,
                provenance=commit_provenance,
                progress=progress,
            ),
        )


def commit_store_roots(
    output_dir: str | Path,
    stores: Sequence[str | Path],
    *,
    dataset_id: str,
    split: str | None = None,
    provenance: Mapping[str, str] | None = None,
    dense: bool = True,
    expected_sample_count: int | None = None,
    sample_start: int = 0,
    max_shard_samples: int | None = None,
    max_shard_bytes: int | None = None,
    shard_prefix: str = "",
    copy_payloads: bool = True,
    progress: CommitProgress | None = None,
) -> Path:
    """Commit existing canonical roots into one new store.

    This internal primitive is used by maintenance packers.  The input roots
    are read-only; the output is atomically replaced after manifests and
    payloads have been validated and repacked.
    """

    roots = tuple(Path(path).expanduser() for path in stores)
    if not roots:
        raise ValueError("At least one store root is required.")
    commit_provenance = normalize_provenance(provenance)
    with _bounded_store_roots(
        output_dir,
        roots,
        dataset_id=dataset_id,
        split=split,
        provenance=commit_provenance,
        progress=progress,
    ) as bounded:
        return replace_dir(
            output_dir,
            lambda tmp: _commit_roots_to_tmp(
                tmp,
                bounded,
                dataset_id=dataset_id,
                split=split,
                provenance=commit_provenance,
                expected_sample_count=expected_sample_count,
                sample_start=sample_start,
                dense=dense,
                repack_max_shard_samples=max_shard_samples,
                repack_max_shard_bytes=max_shard_bytes,
                shard_prefix=shard_prefix,
                progress=progress,
                copy_payloads=copy_payloads,
            ),
        )


def commit_store_fragments(
    output_dir: str | Path,
    fragments_dir: str | Path,
    *,
    dataset_id: str,
    split: str | None = None,
    expected_sample_count: int | None = None,
    sample_start: int = 0,
    max_shard_samples: int | None = None,
    max_shard_bytes: int | None = None,
    provenance: Mapping[str, str] | None = None,
    payload_integrity_level: IntegrityLevel = "full",
    validate_manifests: bool = False,
    fragment_paths: Sequence[str | Path] | None = None,
    progress: CommitProgress | None = None,
) -> Path:
    if payload_integrity_level not in {"fast", "normal", "full"}:
        raise ValueError(
            "payload_integrity_level must be 'fast', 'normal', or 'full', "
            f"got {payload_integrity_level!r}."
        )
    if isinstance(sample_start, bool) or not isinstance(sample_start, int):
        raise TypeError("sample_start must be an integer.")
    if sample_start < 0:
        raise ValueError("sample_start must be non-negative.")
    if expected_sample_count is not None and expected_sample_count < 0:
        raise ValueError("expected_sample_count must be non-negative.")
    if sample_start and expected_sample_count is None:
        raise ValueError(
            "expected_sample_count is required when sample_start is non-zero."
        )
    if max_shard_samples is not None:
        max_shard_samples = positive_int(
            "max_shard_samples",
            max_shard_samples,
        )
    max_shard_bytes = optional_positive_int(
        "max_shard_bytes",
        max_shard_bytes,
    )
    fragments_root = Path(fragments_dir).expanduser()
    if fragment_paths is None:
        fragment_infos = (
            _fragment_infos(
                fragments_root,
                dataset_id=dataset_id,
                split=split,
                validate_manifests=validate_manifests,
                progress=progress,
            )
            if fragments_root.is_dir()
            else ()
        )
    else:
        selected_paths = _selected_fragment_paths(fragments_root, fragment_paths)
        _put_progress(progress, "scan", len(selected_paths))
        fragment_infos = _fragment_infos_from_paths(
            selected_paths,
            dataset_id=dataset_id,
            split=split,
            validate_manifests=validate_manifests,
            progress=progress,
        )
    if expected_sample_count is not None:
        sample_stop = sample_start + expected_sample_count
        fragment_infos = tuple(
            info
            for info in fragment_infos
            if info.minimum < sample_stop and info.maximum >= sample_start
        )
        partial_fragments = any(
            info.minimum < sample_start or info.maximum >= sample_stop
            for info in fragment_infos
        )
    else:
        partial_fragments = False
    # Apply the expensive payload walk only after the optional range filter.
    # In a live segment commit, most sibling fragments are outside the newly
    # published range and must not be opened merely because they exist.
    fragment_infos = tuple(
        _validate_fragment_payloads(info, level=payload_integrity_level)
        for info in fragment_infos
    )
    fragments = tuple(info.path for info in fragment_infos)
    if not fragments:
        raise ValueError(f"No materialized fragments found: {fragments_dir}")
    input_provenance = _common_provenance(
        ((info.path, info.provenance) for info in fragment_infos),
        kind="Fragment",
    )
    commit_provenance = _commit_provenance(input_provenance, provenance)
    fixed_layout = read_fragment_layout(fragments_root)
    if fixed_layout is not None:
        return replace_dir(
            output_dir,
            lambda tmp: _commit_fixed_layout_fragments_to_tmp(
                tmp,
                fragment_infos,
                dataset_id=dataset_id,
                split=split,
                expected_sample_count=expected_sample_count,
                sample_start=sample_start,
                max_shard_samples=max_shard_samples,
                max_shard_bytes=max_shard_bytes,
                provenance=commit_provenance,
                progress=progress,
            ),
        )
    views = _store_views(fragments)
    with _bounded_store_roots(
        output_dir,
        fragments,
        dataset_id=dataset_id,
        split=split,
        provenance=commit_provenance,
        progress=progress,
    ) as roots:
        return replace_dir(
            output_dir,
            lambda tmp: _commit_roots_to_tmp(
                tmp,
                roots,
                dataset_id=dataset_id,
                split=split,
                expected_sample_count=expected_sample_count,
                sample_start=sample_start,
                views=views,
                repack_max_shard_samples=(
                    DEFAULT_MAX_SHARD_SAMPLES
                    if partial_fragments
                    and max_shard_samples is None
                    and max_shard_bytes is None
                    else max_shard_samples
                ),
                repack_max_shard_bytes=max_shard_bytes,
                shard_prefix="part-00000-",
                provenance=commit_provenance,
                progress=progress,
                copy_payloads=True,
            ),
        )


def commit_fragment_part(
    output_dir: str | Path,
    fragments: Sequence[str | Path],
    *,
    dataset_id: str,
    shard_id: int,
    num_shards: int,
    split: str | None = None,
    max_shard_samples: int | None = None,
    max_shard_bytes: int | None = None,
    provenance: Mapping[str, str] | None = None,
    validate_manifests: bool = False,
    progress: CommitProgress | None = None,
) -> Path:
    validate_shard(num_shards, shard_id)
    _guard_commit_count(len(fragments), "explicit fragment paths")
    if max_shard_samples is not None:
        max_shard_samples = positive_int(
            "max_shard_samples",
            max_shard_samples,
        )
    max_shard_bytes = optional_positive_int(
        "max_shard_bytes",
        max_shard_bytes,
    )
    fragment_infos, roots = _fragment_info_roots(
        tuple(Path(path) for path in fragments),
        dataset_id=dataset_id,
        split=split,
        validate_manifests=validate_manifests,
        progress=progress,
        validate_payloads=True,
    )
    input_provenance = _common_provenance(
        ((info.path, info.provenance) for info in fragment_infos),
        kind="Fragment",
    )
    commit_provenance = _commit_provenance(input_provenance, provenance)
    if not roots:
        return DatasetPartWriter(
            output_dir,
            dataset_id=dataset_id,
            shard_id=shard_id,
            num_shards=num_shards,
            split=split,
            max_shard_samples=max_shard_samples or DEFAULT_MAX_SHARD_SAMPLES,
            max_shard_bytes=max_shard_bytes,
            provenance=commit_provenance,
        ).write(())
    views = _store_views(roots)
    sample_count = sum(fragment.sample_count for fragment in fragment_infos)

    with _bounded_store_roots(
        output_dir,
        roots,
        dataset_id=dataset_id,
        split=split,
        provenance=commit_provenance,
        progress=progress,
    ) as merged:

        def write(root: Path) -> Path:
            _commit_roots_to_tmp(
                root,
                merged,
                dataset_id=dataset_id,
                split=split,
                views=views,
                dense=False,
                repack_max_shard_samples=max_shard_samples,
                repack_max_shard_bytes=max_shard_bytes,
                shard_prefix=f"part-{shard_id:05d}-",
                provenance=commit_provenance,
                progress=progress,
                copy_payloads=True,
            )
            write_json(
                _part_json_path(root),
                {
                    "dataset_id": dataset_id,
                    "split": split,
                    "num_shards": num_shards,
                    "shard_id": shard_id,
                    "sample_count": sample_count,
                },
            )
            return root

        return replace_dir(output_dir, write)


def compact_completed_fragment_indexes(
    fragments_dir: str | Path,
    *,
    dataset_id: str,
    expected: int,
    split: str | None = None,
    validate_manifests: bool = False,
    validate_lengths: bool = False,
) -> CompactIndexes:
    root = Path(fragments_dir)
    if not root.is_dir():
        return CompactIndexes(expected, array("q"))
    layout = read_fragment_layout(root)
    if layout is not None:
        if layout.get("mode") != "fixed":
            raise ValueError("Unsupported fragment layout mode.")
        packed = layout.get("sample_count")
        if type(packed) is not int:
            raise ValueError("Fixed fragment layout sample_count must be an integer.")
        if packed > expected:
            raise ValueError(
                "Fixed fragment layout sample_count exceeds the expected sample count."
            )
        _validate_fixed_fragment_sources(
            root,
            layout,
            dataset_id=dataset_id,
            split=split,
            validate_lengths=validate_lengths,
        )
        delta_paths = fragment_paths(root, include_fixed=False)
        if not delta_paths:
            return CompactIndexes.with_prefix(expected, packed)
        delta_entries = (
            (
                path.name,
                _read_length_checked_fragment(
                    path,
                    dataset_id=dataset_id,
                    split=split,
                )[0]
                if validate_lengths
                else read_fragment_indexes(path, dataset_id=dataset_id, split=split),
            )
            for path in delta_paths
        )
        delta = compact_completed_index_entries(delta_entries, expected=expected)
        overlap = next((index for index in delta if index < packed), None)
        if overlap is not None:
            raise ValueError(
                f"Variable fragment index overlaps the fixed prefix: {overlap}."
            )
        return CompactIndexes.with_prefix(expected, packed, delta)
    paths = fragment_paths(root)
    if validate_manifests:

        def strict_entries() -> Iterator[tuple[str, Sequence[int]]]:
            for path in paths:
                indexes = _validated_fragment_info(
                    path,
                    dataset_id=dataset_id,
                    split=split,
                    validate_manifest=True,
                ).indexes
                if indexes is None:
                    raise RuntimeError("Strict fragment validation lost exact indexes.")
                yield path.name, indexes

        entries: Iterable[tuple[str, Sequence[int]]] = strict_entries()
    elif validate_lengths:

        def length_checked_entries() -> Iterator[tuple[str, Sequence[int]]]:
            for path in paths:
                indexes, _manifest = _read_length_checked_fragment(
                    path,
                    dataset_id=dataset_id,
                    split=split,
                )
                yield path.name, indexes

        entries = length_checked_entries()
    else:
        # Resume only needs the compact index in fragment.json.  In
        # particular, do not open store manifests or iterate samples.parquet
        # here; a full consistency check is an explicit maintenance action.
        entries = (
            (
                path.name,
                read_fragment_indexes(
                    path,
                    dataset_id=dataset_id,
                    split=split,
                ),
            )
            for path in paths
        )
    return compact_completed_index_entries(entries, expected=expected)


def _validate_fixed_fragment_sources(
    root: Path,
    layout: Mapping[str, object],
    *,
    dataset_id: str,
    split: str | None,
    validate_lengths: bool = False,
) -> None:
    """Require physical evidence for every fixed prefix range.

    ``layout.json`` lets resume avoid expanding a large dense prefix, but it
    cannot by itself prove that the corresponding payload still exists. Fixed
    fragments are retained for incremental packing, so a missing range is a
    corrupt staging root rather than an implicitly completed sample range.
    """

    raw_size = layout.get("fragment_samples")
    raw_total = layout.get("sample_count")
    raw_names = layout.get("fixed_fragments")
    if (
        type(raw_size) is not int
        or raw_size <= 0
        or type(raw_total) is not int
        or raw_total < 0
        or not isinstance(raw_names, list)
    ):
        raise ValueError("Invalid fixed fragment layout metadata.")
    for ordinal, name in enumerate(raw_names):
        if not isinstance(name, str) or not name:
            raise ValueError("Fixed fragment layout names must be strings.")
        path = root / name
        if not path.is_dir():
            raise ValueError(f"Fixed fragment listed by layout is missing: {path}")
        metadata_path = fragment_json_path(path)
        if not metadata_path.is_file():
            raise ValueError(
                f"Fixed fragment listed by layout is missing metadata: {path}"
            )
        metadata = fragment_metadata(path)
        if "sample_indexes" in metadata:
            raise ValueError(
                "Fixed fragment metadata must use sample_start/sample_count "
                f"instead of sample_indexes: {path}"
            )
        expected_start = ordinal * raw_size
        expected_count = min(raw_size, raw_total - expected_start)
        if metadata.get("dataset_id") != dataset_id:
            raise ValueError(
                f"Fixed fragment {path} dataset_id does not match {dataset_id!r}."
            )
        if metadata.get("split") != split:
            raise ValueError(f"Fixed fragment {path} split does not match {split!r}.")
        if metadata.get("fragment_id") != name:
            raise ValueError(
                f"Fixed fragment metadata id does not match its name: {path}"
            )
        if (
            type(metadata.get("sample_start")) is not int
            or metadata.get("sample_start") != expected_start
        ):
            raise ValueError(
                f"Fixed fragment metadata start does not match layout: {path}"
            )
        if (
            type(metadata.get("sample_count")) is not int
            or metadata.get("sample_count") != expected_count
        ):
            raise ValueError(
                f"Fixed fragment metadata count does not match layout: {path}"
            )
        # The layout is only an index-coverage summary; it is not sufficient
        # evidence that the canonical fragment store is still readable.  A
        # cheap manifest check prevents resume from treating a directory with
        # forged range metadata as permanently completed.  Full row-count
        # validation remains opt-in below, matching the asynchronous resume
        # contract.
        manifest = read_store_manifest(path, legacy_policy="reject")
        if manifest.dataset_id != dataset_id:
            raise ValueError(
                f"Fixed fragment store manifest dataset_id does not match "
                f"metadata: {path}"
            )
        if manifest.split != split:
            raise ValueError(
                f"Fixed fragment store manifest split does not match metadata: {path}"
            )
        if manifest.sample_count != expected_count:
            raise ValueError(
                f"Fixed fragment store sample count does not match layout: {path}"
            )
        if validate_lengths:
            _validate_manifest_sample_count(path, expected_count, kind="Fixed fragment")


def validate_fragment_manifests(
    fragments_dir: str | Path,
    *,
    dataset_id: str,
    split: str | None = None,
    progress: CommitProgress | None = None,
) -> tuple[Path, ...]:
    """Validate fragment metadata against every row in its sample manifest.

    Normal materialization and resume paths intentionally trust the compact
    ``fragment.json`` index.  Call this explicit maintenance helper when a
    full manifest consistency check is required.
    """

    root = Path(fragments_dir).expanduser()
    if not root.is_dir():
        return ()
    infos = _fragment_infos(
        root,
        dataset_id=dataset_id,
        split=split,
        progress=progress,
        validate_manifests=True,
    )
    return tuple(info.path for info in infos)


def store_fragments(
    fragments_dir: str | Path,
    *,
    dataset_id: str,
    split: str | None = None,
    shard_id: int | None = None,
    num_shards: int | None = None,
    validate_manifests: bool = False,
) -> tuple[Path, ...]:
    if (shard_id is None) != (num_shards is None):
        raise ValueError("shard_id and num_shards must be provided together.")
    if shard_id is not None and num_shards is not None:
        validate_shard(num_shards, shard_id)
        root = Path(fragments_dir).expanduser()
        if not root.is_dir():
            return ()
        paths = fragment_paths(root)
        keyed: list[tuple[tuple[int, str], Path]] = []
        for path in paths:
            key = _materializer_fragment_sort_key(path)
            if key is None:
                return _fragment_roots(
                    root,
                    dataset_id=dataset_id,
                    split=split,
                    validate_manifests=validate_manifests,
                )[shard_id::num_shards]
            keyed.append((key, path))
        ordered = tuple(path for _key, path in sorted(keyed, key=lambda item: item[0]))
        paths = ordered[shard_id::num_shards]
        return tuple(
            info.path
            for info in _fragment_infos_from_paths(
                paths,
                dataset_id=dataset_id,
                split=split,
                validate_manifests=validate_manifests,
            )
        )
    return _fragment_roots(
        fragments_dir,
        dataset_id=dataset_id,
        split=split,
        validate_manifests=validate_manifests,
    )


@contextmanager
def _bounded_store_roots(
    output_dir: str | Path,
    stores: tuple[Path, ...],
    *,
    dataset_id: str,
    split: str | None,
    provenance: Mapping[str, str],
    progress: CommitProgress | None,
) -> Iterator[tuple[Path, ...]]:
    if len(stores) <= _MERGE_FAN_IN:
        yield stores
        return

    output = Path(output_dir)
    make_directory(output.parent, parents=True, exist_ok=True)
    tmpdir = Path(
        mkdtemp(
            prefix=f".{output.name}-merge-",
            dir=str(output.parent),
        )
    )
    try:
        current = stores
        level = 0
        while len(current) > _MERGE_FAN_IN:
            merged: list[Path] = []
            for run, start in enumerate(range(0, len(current), _MERGE_FAN_IN)):
                batch = current[start : start + _MERGE_FAN_IN]
                path = tmpdir / f"level-{level:03d}-run-{run:06d}"

                def write(root: Path, batch: tuple[Path, ...] = batch) -> Path:
                    return _commit_roots_to_tmp(
                        root,
                        batch,
                        dataset_id=dataset_id,
                        split=split,
                        views=_store_views(batch),
                        dense=False,
                        provenance=provenance,
                        progress=_merge_run_progress(progress),
                        copy_payloads=True,
                    )

                merged.append(replace_dir(path, write))
            current = tuple(merged)
            level += 1
        yield current
    finally:
        try:
            cleanup_dir(tmpdir)
        except OSError as exc:
            write_warning(
                "store",
                "merge temporary directory cleanup failed; leaving it in place: "
                f"path={tmpdir!s} error={exc!r}",
                event="merge_cleanup_failed",
                fields={"path": tmpdir, "error": repr(exc)},
            )


def _commit_roots_to_tmp(
    root: Path,
    stores: tuple[Path, ...],
    *,
    dataset_id: str,
    split: str | None,
    provenance: Mapping[str, str],
    expected_sample_count: int | None = None,
    sample_start: int = 0,
    views: tuple[tuple[Role, Modality, View], ...] | None = None,
    dense: bool = True,
    repack_max_shard_samples: int | None = None,
    repack_max_shard_bytes: int | None = None,
    shard_prefix: str = "",
    progress: CommitProgress | None = None,
    copy_payloads: bool = False,
) -> Path:
    selected_views = views if views is not None else _store_views(stores)
    sample_count = _write_ordered_samples_manifest(
        root,
        stores,
        expected_sample_count=expected_sample_count,
        sample_start=sample_start,
        dense=dense,
        progress=progress,
    )
    _write_committed_view_manifests(
        root,
        stores,
        views=selected_views,
        repack_max_shard_samples=repack_max_shard_samples,
        repack_max_shard_bytes=repack_max_shard_bytes,
        shard_prefix=shard_prefix,
        sample_start=sample_start,
        sample_stop=(sample_start + sample_count if dense else None),
        progress=progress,
        copy_payloads=copy_payloads,
    )
    if dense:
        write_payload_groups(root, selected_views, sample_count)
    _write_committed_dataset_manifest(
        root,
        dataset_id=dataset_id,
        split=split,
        sample_count=sample_count,
        provenance=provenance,
    )
    touch(dataset_ready_path(root))
    return root


def _commit_fixed_layout_fragments_to_tmp(
    root: Path,
    fragment_infos: Sequence[_FragmentInfo],
    *,
    dataset_id: str,
    split: str | None,
    expected_sample_count: int | None,
    sample_start: int,
    max_shard_samples: int | None,
    max_shard_bytes: int | None,
    provenance: Mapping[str, str],
    progress: CommitProgress | None,
) -> Path:
    """Commit fixed-layout fragments by translating global ranges to local rows.

    A fixed fragment's canonical store is dense in its own root (its manifest
    indexes start at zero), while ``fragment.json`` carries the global
    ``sample_start``.  The normal root merger intentionally does not infer that
    coordinate transform, so fixed layouts use this explicit streaming path.
    It touches only the selected fragments and never expands the packed prefix
    into an in-memory index table.
    """

    fixed_infos = tuple(
        info
        for info in fragment_infos
        if "sample_start" in fragment_metadata(info.path)
    )
    if not fixed_infos:
        return _commit_roots_to_tmp(
            root,
            tuple(info.path for info in fragment_infos),
            dataset_id=dataset_id,
            split=split,
            provenance=provenance,
            expected_sample_count=expected_sample_count,
            sample_start=sample_start,
            views=None,
            dense=True,
            repack_max_shard_samples=(max_shard_samples or DEFAULT_MAX_SHARD_SAMPLES),
            repack_max_shard_bytes=max_shard_bytes,
            progress=progress,
            copy_payloads=True,
        )

    # Convert only fixed stores to global-index temporary roots. Variable
    # staging fragments already carry global indexes and can be merged directly.
    with TemporaryDirectory(
        prefix=f".{root.name}-normalize-",
        dir=str(root.parent),
    ) as temporary:
        normalized: list[Path] = []
        fixed_paths = frozenset(info.path for info in fixed_infos)
        for ordinal, info in enumerate(fragment_infos):
            if info.path not in fixed_paths:
                normalized.append(info.path)
                continue
            metadata = fragment_metadata(info.path)
            offset_value = metadata.get("sample_start")
            if type(offset_value) is not int or offset_value < 0:
                raise ValueError(
                    f"Fixed fragment {info.path} sample_start must be non-negative."
                )
            offset = offset_value
            indexes = read_fragment_indexes(
                info.path,
                dataset_id=dataset_id,
                split=split,
            )
            target = Path(temporary) / f"fixed-{ordinal:08d}"
            with read_store_dataset(info.path, legacy_policy="reject") as dataset:
                if len(dataset) != len(indexes):
                    raise ValueError(
                        f"Fragment {info.path} sample count does not match metadata."
                    )

                def records() -> Iterator[tuple[int, str, Sample]]:
                    for local, global_index in enumerate(indexes):
                        actual_index = dataset.cost_row(local).sample_index
                        expected_local = global_index - offset
                        if actual_index != expected_local:
                            raise ValueError(
                                f"Fragment {info.path} manifest index does not "
                                f"match metadata at row {local}: expected "
                                f"{expected_local}, got {actual_index}."
                            )
                        yield (
                            global_index,
                            dataset.sample_id(local),
                            dataset[local],
                        )

                count, _views = write_sample_records(
                    target,
                    records(),
                    dataset_id=dataset_id,
                    split=split,
                    views=None,
                    max_shard_samples=(max_shard_samples or DEFAULT_MAX_SHARD_SAMPLES),
                    max_shard_bytes=max_shard_bytes,
                    provenance=provenance,
                )
                del count, _views
                # The temporary root is passed through the normal store
                # discovery/merge helpers, which require the same readiness
                # marker as a published root.  Its manifest remains global
                # (non-dense) by design; the final commit writes the dense
                # payload-group sidecar.
                touch(dataset_ready_path(target))
            normalized.append(target)

        # Normalized fixed roots are still a potentially large fan-in.  Route
        # them through the same bounded merge tree as ordinary roots instead
        # of handing every temporary store to one Parquet merge at once.
        with _bounded_store_roots(
            root,
            tuple(normalized),
            dataset_id=dataset_id,
            split=split,
            provenance=provenance,
            progress=progress,
        ) as bounded:
            return _commit_roots_to_tmp(
                root,
                bounded,
                dataset_id=dataset_id,
                split=split,
                provenance=provenance,
                expected_sample_count=expected_sample_count,
                sample_start=sample_start,
                views=None,
                dense=True,
                repack_max_shard_samples=(
                    max_shard_samples or DEFAULT_MAX_SHARD_SAMPLES
                ),
                repack_max_shard_bytes=max_shard_bytes,
                progress=progress,
                copy_payloads=True,
            )


def _write_committed_view_manifests(
    root: Path,
    stores: tuple[Path, ...],
    *,
    views: tuple[tuple[Role, Modality, View], ...] | None,
    repack_max_shard_samples: int | None,
    repack_max_shard_bytes: int | None,
    shard_prefix: str,
    sample_start: int,
    sample_stop: int | None,
    progress: CommitProgress | None,
    copy_payloads: bool,
) -> None:
    selected_views = views if views is not None else _store_views(stores)
    if not selected_views:
        return
    for view in selected_views:
        # Scan the canonical sample manifest for this view only.  Keeping a
        # generator per view avoids retaining one index list (or a run table)
        # for every role/modality across the whole commit.  A fresh scan is
        # intentional when several views share the same item reference: the
        # readers stay bounded and are closed as soon as that view finishes.
        sample_indexes = _sample_indexes_for_ref(root, view[:2])
        try:
            if (
                repack_max_shard_samples is not None
                or repack_max_shard_bytes is not None
            ):
                repack = True
                view_count, expected_view_count = _write_repacked_view_manifest(
                    root,
                    stores,
                    view,
                    sample_indexes,
                    max_shard_samples=repack_max_shard_samples,
                    max_shard_bytes=repack_max_shard_bytes,
                    shard_prefix=shard_prefix,
                    sample_start=sample_start,
                    sample_stop=sample_stop,
                    progress=progress,
                )
                shards: Mapping[str, int] = {}
            else:
                repack = False
                view_count, expected_view_count, shards = _write_ordered_view_manifest(
                    root,
                    stores,
                    view,
                    sample_indexes,
                    sample_start=sample_start,
                    sample_stop=sample_stop,
                    progress=progress,
                )
            if view_count != expected_view_count:
                raise ValueError(
                    f"View {view_path(view)} sample count {view_count} "
                    f"does not match item count {expected_view_count}."
                )
            if not repack:
                for store in stores:
                    _copy_view_shards(
                        store,
                        root,
                        view,
                        shards=shards,
                        progress=progress,
                        copy_payloads=copy_payloads,
                    )
                _validate_copied_view_shards(root, view, shards)
            touch(view_ready_path(root, view))
        finally:
            _close_commit_iterator(sample_indexes)


def _write_committed_dataset_manifest(
    root: Path,
    *,
    dataset_id: str,
    split: str | None,
    sample_count: int,
    provenance: Mapping[str, str],
) -> None:
    write_json(
        dataset_json_path(root),
        dataset_manifest_dict(
            DatasetManifest(
                dataset_id=dataset_id,
                schema_version=STORE_SCHEMA_VERSION,
                split=split,
                sample_count=sample_count,
                provenance=provenance,
            )
        ),
    )


def _write_ordered_samples_manifest(
    root: Path,
    stores: tuple[Path, ...],
    *,
    expected_sample_count: int | None,
    sample_start: int = 0,
    dense: bool = True,
    progress: CommitProgress | None = None,
) -> int:
    writer = sample_manifest_writer(root)
    previous_index: int | None = None
    count = 0
    pending = 0
    sample_ids = UniqueSampleIds(root)
    try:
        source_stop = (
            None
            if expected_sample_count is None
            else sample_start + expected_sample_count
        )
        for entry in _merged_sample_entries(
            stores,
            start_index=sample_start,
            stop_index=source_stop,
        ):
            if previous_index is not None:
                if entry.sample_index == previous_index:
                    raise ValueError(f"Duplicate sample_index {entry.sample_index}.")
                if entry.sample_index < previous_index:
                    raise ValueError(
                        "Sample manifests must be ordered by sample_index."
                    )
            previous_index = entry.sample_index
            if entry.sample_index < sample_start:
                continue
            if (
                expected_sample_count is not None
                and entry.sample_index >= sample_start + expected_sample_count
            ):
                break
            if expected_sample_count is not None and count >= expected_sample_count:
                raise ValueError(
                    "Materialized fragments coverage mismatch: "
                    f"unexpected sample_index {entry.sample_index}"
                )
            expected_index = sample_start + count
            if dense and entry.sample_index != expected_index:
                if expected_sample_count is not None:
                    raise ValueError(
                        "Materialized fragments coverage mismatch: "
                        f"missing sample_index {expected_index}"
                    )
                raise ValueError(
                    "Sample manifests must be dense by sample_index: "
                    f"missing sample_index {expected_index}."
                )
            sample_ids.add(entry.sample_id)
            writer.write(
                SampleManifestEntry(
                    sample_id=entry.sample_id,
                    sample_index=count if dense else entry.sample_index,
                    items=entry.items,
                )
            )
            count += 1
            pending += 1
            if pending >= _PROGRESS_BATCH_SIZE:
                _put_progress(progress, "merge-samples", pending)
                pending = 0
        if expected_sample_count is not None and count != expected_sample_count:
            raise ValueError(
                "Materialized fragments coverage mismatch: "
                f"missing sample_index {sample_start + count}"
            )
        writer.close()
        _put_progress(progress, "merge-samples", pending)
    except Exception:
        writer.abort()
        raise
    finally:
        sample_ids.close()
    return count


def _write_ordered_view_manifest(
    root: Path,
    stores: tuple[Path, ...],
    view: tuple[Role, Modality, View],
    sample_indexes: Iterable[int],
    *,
    sample_start: int,
    sample_stop: int | None,
    progress: CommitProgress | None,
) -> tuple[int, int, Mapping[str, int]]:
    writer = view_manifest_writer(root, view)
    entries = iter(
        _unique_view_entries(
            _merged_view_entries(
                stores,
                view,
                start_index=sample_start,
                stop_index=sample_stop,
            )
        )
    )
    current: ViewManifestEntry | None = None
    count = 0
    expected_count = 0
    pending = 0
    shards: dict[str, int] = {}
    try:
        current = _next_entry(entries)
        for sample_index in sample_indexes:
            source_index = sample_start + sample_index
            expected_count += 1
            while current is not None and current.sample_index < source_index:
                current = _next_entry(entries)
            if current is None:
                raise ValueError(
                    f"View {view_path(view)} is missing sample_index {source_index}."
                )
            if current.sample_index != source_index:
                raise ValueError(
                    f"View {view_path(view)} is missing sample_index {source_index}."
                )
            writer.write(
                ViewManifestEntry(
                    role=current.role,
                    modality=current.modality,
                    view=current.view,
                    sample_index=sample_index,
                    shard=current.shard,
                    key=current.key,
                )
            )
            shards[current.shard] = shards.get(current.shard, 0) + 1
            count += 1
            pending += 1
            if pending >= _PROGRESS_BATCH_SIZE:
                _put_progress(progress, "merge-views", pending)
                pending = 0
            current = _next_entry(entries)
        if sample_start == 0 and expected_count == 0 and current is not None:
            raise ValueError(
                f"View {view_path(view)} has unexpected sample_index "
                f"{current.sample_index}."
            )
        writer.close()
        _put_progress(progress, "merge-views", pending)
    except Exception:
        writer.abort()
        raise
    finally:
        _close_commit_iterator(entries)
    return count, expected_count, shards


def _write_repacked_view_manifest(
    root: Path,
    stores: tuple[Path, ...],
    view: tuple[Role, Modality, View],
    sample_indexes: Iterable[int],
    *,
    sample_start: int,
    max_shard_samples: int | None,
    max_shard_bytes: int | None,
    shard_prefix: str,
    progress: CommitProgress | None,
    sample_stop: int | None,
) -> tuple[int, int]:
    indexes = iter(sample_indexes)
    try:
        first_index = next(indexes)
    except StopIteration:
        first_index = None

    entries = iter(
        _unique_sourced_view_entries(
            _merged_sourced_view_entries(
                stores,
                view,
                start_index=sample_start,
                stop_index=sample_stop,
            )
        )
    )
    try:
        current = _next_sourced_entry(entries)
    except BaseException:
        _close_commit_iterator(entries)
        raise
    if first_index is None:
        try:
            if sample_start == 0 and current is not None:
                raise ValueError(
                    f"View {view_path(view)} has unexpected sample_index "
                    f"{current[1].sample_index}."
                )
            writer = view_manifest_writer(root, view)
            writer.close()
            return 0, 0
        finally:
            _close_commit_iterator(entries)

    writer = ViewWriter(
        root,
        view,
        max_shard_samples=max_shard_samples,
        max_shard_bytes=max_shard_bytes,
        shard_prefix=shard_prefix,
    )
    payloads = PayloadCache()
    count = 0
    expected_count = 0
    pending = 0
    try:
        for sample_index in chain((first_index,), indexes):
            source_index = sample_start + sample_index
            expected_count += 1
            while current is not None and current[1].sample_index < source_index:
                current = _next_sourced_entry(entries)
            if current is None:
                raise ValueError(
                    f"View {view_path(view)} is missing sample_index {source_index}."
                )
            source, entry = current
            if entry.sample_index != source_index:
                raise ValueError(
                    f"View {view_path(view)} is missing sample_index {source_index}."
                )
            writer.write_payload(
                sample_index,
                Payload(
                    entry.key,
                    read_payload_bytes(source, view, entry, cache=payloads),
                ),
            )
            count += 1
            pending += 1
            if pending >= _PROGRESS_BATCH_SIZE:
                _put_progress(progress, "merge-views", pending)
                _put_progress(progress, "publish-payloads", pending)
                pending = 0
            current = _next_sourced_entry(entries)
        if sample_start == 0 and expected_count == 0 and current is not None:
            raise ValueError(
                f"View {view_path(view)} has unexpected sample_index "
                f"{current[1].sample_index}."
            )
        writer.close()
        _put_progress(progress, "merge-views", pending)
        _put_progress(progress, "publish-payloads", pending)
    except Exception:
        writer.abort()
        raise
    finally:
        payloads.close()
        _close_commit_iterator(entries)
    return count, expected_count


def _sample_indexes_for_ref(
    root: Path,
    item_ref: tuple[Role, Modality],
) -> Iterator[int]:
    """Yield sample indexes containing ``item_ref`` with constant heap use."""

    samples = iter(read_samples_manifest(root))
    try:
        for entry in samples:
            # ``items`` should contain one entry per ref, but ``any`` also
            # preserves the historical de-duplication behavior for malformed
            # rows that repeat a ref within one sample.
            if any(ref == item_ref for ref, _meta in entry.items):
                yield entry.sample_index
    finally:
        _close_commit_iterator(samples)


def _close_commit_iterator(value: object | None) -> None:
    """Close an owned iterator without masking the commit result."""

    if value is None:
        return
    try:
        close = getattr(value, "close", None)
    except BaseException:
        return
    if not callable(close):
        return
    try:
        close()
    except BaseException:
        # Reader cleanup is defensive.  A native close failure must not hide
        # a manifest or payload validation error already in flight.
        pass


def _merged_sample_entries(
    stores: tuple[Path, ...],
    *,
    start_index: int = 0,
    stop_index: int | None = None,
) -> Iterator[SampleManifestEntry]:
    cache = ManifestParquetCache(max_open_files=max(1, len(stores)))
    try:
        readers = (
            read_samples_manifest(store, cache=cache)
            if start_index == 0 and stop_index is None
            else read_samples_manifest_range(
                store,
                start_index,
                stop_index,
                cache=cache,
            )
            for store in stores
        )
        yield from _merged_iterators(
            readers,
            _sample_entry_key,
        )
    finally:
        cache.close()


def _merged_view_entries(
    stores: tuple[Path, ...],
    view: tuple[Role, Modality, View],
    *,
    start_index: int = 0,
    stop_index: int | None = None,
) -> Iterator[ViewManifestEntry]:
    selected = tuple(store for store in stores if view_ready_path(store, view).exists())
    cache = ManifestParquetCache(max_open_files=max(1, len(selected)))
    try:
        entries = (
            _validated_view_entries(
                (
                    read_view_manifest(store, view, cache=cache)
                    if start_index == 0 and stop_index is None
                    else read_view_manifest_range(
                        store,
                        view,
                        start_index,
                        stop_index,
                        cache=cache,
                    )
                ),
                view,
            )
            for store in selected
        )
        yield from _merged_iterators(entries, _view_entry_key)
    finally:
        cache.close()


def _merged_sourced_view_entries(
    stores: tuple[Path, ...],
    view: tuple[Role, Modality, View],
    *,
    start_index: int = 0,
    stop_index: int | None = None,
) -> Iterator[tuple[Path, ViewManifestEntry]]:
    selected = tuple(store for store in stores if view_ready_path(store, view).exists())
    cache = ManifestParquetCache(max_open_files=max(1, len(selected)))
    try:
        entries = (
            _sourced_view_entries(
                store,
                _validated_view_entries(
                    (
                        read_view_manifest(store, view, cache=cache)
                        if start_index == 0 and stop_index is None
                        else read_view_manifest_range(
                            store,
                            view,
                            start_index,
                            stop_index,
                            cache=cache,
                        )
                    ),
                    view,
                ),
            )
            for store in selected
        )
        yield from _merged_iterators(
            entries,
            lambda item: _view_entry_key(item[1]),
        )
    finally:
        cache.close()


def _sourced_view_entries(
    source: Path,
    entries: Iterable[ViewManifestEntry],
) -> Iterator[tuple[Path, ViewManifestEntry]]:
    for entry in entries:
        yield source, entry


def _unique_sourced_view_entries(
    entries: Iterator[tuple[Path, ViewManifestEntry]],
) -> Iterator[tuple[Path, ViewManifestEntry]]:
    previous_index: int | None = None
    for source, entry in entries:
        if entry.sample_index == previous_index:
            raise ValueError(
                f"Duplicate view entry for sample_index {entry.sample_index}."
            )
        if previous_index is not None and entry.sample_index < previous_index:
            raise ValueError("View manifests must be ordered by sample_index.")
        previous_index = entry.sample_index
        yield source, entry


def _unique_view_entries(
    entries: Iterator[ViewManifestEntry],
) -> Iterator[ViewManifestEntry]:
    previous_index: int | None = None
    for entry in entries:
        if entry.sample_index == previous_index:
            raise ValueError(
                f"Duplicate view entry for sample_index {entry.sample_index}."
            )
        if previous_index is not None and entry.sample_index < previous_index:
            raise ValueError("View manifests must be ordered by sample_index.")
        previous_index = entry.sample_index
        yield entry


def _merged_iterators(
    entries: Iterable[Iterable[T]],
    key: Callable[[T], int],
) -> Iterator[T]:
    loaded = [iter(items) for items in entries]
    heap: list[tuple[int, int, T]] = []
    for store_index, iterator in enumerate(loaded):
        try:
            entry = next(iterator)
        except StopIteration:
            continue
        heappush(heap, (key(entry), store_index, entry))
    while heap:
        _entry_key, store_index, entry = heappop(heap)
        yield entry
        try:
            next_entry = next(loaded[store_index])
        except StopIteration:
            continue
        heappush(heap, (key(next_entry), store_index, next_entry))


def _validated_view_entries(
    entries: Iterable[ViewManifestEntry],
    view: tuple[Role, Modality, View],
) -> Iterator[ViewManifestEntry]:
    for entry in entries:
        validate_entry_ref((entry.role, entry.modality, entry.view), view)
        yield entry


def _sample_entry_key(entry: SampleManifestEntry) -> int:
    return entry.sample_index


def _view_entry_key(entry: ViewManifestEntry) -> int:
    return entry.sample_index


def _next_entry(entries: Iterator[ViewManifestEntry]) -> ViewManifestEntry | None:
    try:
        return next(entries)
    except StopIteration:
        return None


def _next_sourced_entry(
    entries: Iterator[tuple[Path, ViewManifestEntry]],
) -> tuple[Path, ViewManifestEntry] | None:
    try:
        return next(entries)
    except StopIteration:
        return None


def _store_views(stores: tuple[Path, ...]) -> tuple[tuple[Role, Modality, View], ...]:
    views: set[tuple[Role, Modality, View]] = set()
    for store in stores:
        views.update(read_store_views(store))
    return tuple(sorted(views, key=view_path))


def _part_infos(parts_dir: str | Path) -> tuple[_PartInfo, ...]:
    root = Path(parts_dir).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(root)
    return tuple(
        sorted(
            (
                _PartInfo(
                    path=path,
                    metadata=_read_metadata(_part_json_path(path), "Part"),
                )
                for path in root.iterdir()
                if _part_json_path(path).is_file()
            ),
            key=lambda info: (
                _metadata_integer(info.metadata, "shard_id", kind="Part"),
                info.path.name,
            ),
        )
    )


def _fragment_roots(
    fragments_dir: str | Path,
    *,
    dataset_id: str,
    split: str | None,
    progress: CommitProgress | None = None,
    validate_manifests: bool = False,
) -> tuple[Path, ...]:
    root = Path(fragments_dir).expanduser()
    if not root.is_dir():
        return ()
    return tuple(
        info.path
        for info in _fragment_infos(
            root,
            dataset_id=dataset_id,
            split=split,
            validate_manifests=validate_manifests,
            progress=progress,
        )
    )


def _fragment_infos(
    root: Path,
    *,
    dataset_id: str,
    split: str | None,
    progress: CommitProgress | None = None,
    validate_manifests: bool = False,
    validate_payloads: bool = False,
) -> tuple[_FragmentInfo, ...]:
    fragments = fragment_paths(root)
    _put_progress(progress, "scan", len(fragments))
    return _fragment_infos_from_paths(
        fragments,
        dataset_id=dataset_id,
        split=split,
        validate_manifests=validate_manifests,
        progress=progress,
        validate_payloads=validate_payloads,
    )


def _selected_fragment_paths(
    root: Path,
    paths: Sequence[str | Path],
) -> tuple[Path, ...]:
    """Normalize an explicitly supplied fragment set without discovering siblings.

    The online publisher keeps a small in-memory fragment inventory and passes
    only the fragments that can contribute to the requested dense range.  Keep
    this boundary strict so an accidental path outside the staging directory
    cannot be pulled into a commit.
    """

    if not root.is_dir():
        return ()
    root_resolved = root.resolve()
    selected: list[Path] = []
    seen: set[str] = set()
    for raw in paths:
        if len(selected) >= _MAX_COMMIT_PATHS:
            _guard_commit_count(len(selected) + 1, "explicit fragment paths")
        path = Path(raw).expanduser()
        if path.is_absolute():
            candidates = (path,)
        else:
            # Accept a cwd-relative path, a direct child name (``fragment-a``),
            # and a path relative to the parent of ``root``
            # (``fragments/fragment-a``). Resolve before checking containment
            # so ``..`` and symlinks cannot escape the staging root.
            candidates = (path, root / path, root.parent / path)
        resolved: Path | None = None
        for candidate in candidates:
            candidate_resolved = candidate.resolve()
            if candidate_resolved.parent == root_resolved:
                resolved = candidate_resolved
                break
        if resolved is None:
            raise ValueError(f"Fragment path must be a direct child of {root}: {path}")
        if resolved.name in seen:
            raise ValueError(f"Duplicate fragment path: {path}")
        seen.add(resolved.name)
        if not resolved.is_dir() or not fragment_json_path(resolved).is_file():
            raise ValueError(f"Materialized fragment does not exist: {path}")
        selected.append(resolved)
    return tuple(sorted(selected, key=lambda path: path.name))


def _materializer_fragment_sort_key(path: Path) -> tuple[int, str] | None:
    parts = path.name.split("-", 3)
    if (
        len(parts) != 4
        or parts[0] != "batch"
        or len(parts[1]) != 12
        or len(parts[2]) != 12
        or not parts[1].isdigit()
        or not parts[2].isdigit()
        or not parts[3]
    ):
        return None
    return int(parts[1]), path.name


def _fragment_infos_from_paths(
    fragments: tuple[Path, ...],
    *,
    dataset_id: str,
    split: str | None,
    progress: CommitProgress | None = None,
    validate_manifests: bool = False,
    validate_payloads: bool = False,
) -> tuple[_FragmentInfo, ...]:
    _guard_commit_count(len(fragments), "fragment paths")
    infos: list[_FragmentInfo] = []
    for fragment in fragments:
        info = _validated_fragment_info(
            fragment,
            dataset_id=dataset_id,
            split=split,
            validate_manifest=validate_manifests,
            validate_payloads=validate_payloads,
        )
        # Exact sample indexes are needed only while validating one fragment.
        # Keep the aggregate inventory summary-only so a ten-million-sample
        # run does not retain a second Python tuple of every index.
        infos.append(replace(info, indexes=None))
        _put_progress(progress, "validate", 1)
    return tuple(sorted(infos, key=lambda info: (info.minimum, info.path.name)))


def _fragment_info_roots(
    fragments: tuple[Path, ...],
    *,
    dataset_id: str,
    split: str | None,
    progress: CommitProgress | None = None,
    validate_manifests: bool = False,
    validate_payloads: bool = False,
) -> tuple[tuple[_FragmentInfo, ...], tuple[Path, ...]]:
    infos = _fragment_infos_from_paths(
        fragments,
        dataset_id=dataset_id,
        split=split,
        validate_manifests=validate_manifests,
        progress=progress,
        validate_payloads=validate_payloads,
    )
    return infos, tuple(info.path for info in infos)


def _guard_commit_count(count: int, context: str) -> None:
    if count <= _MAX_COMMIT_PATHS:
        return
    try:
        write_warning(
            "store",
            f"{context} exceeds bounded retention: count={count} "
            f"limit={_MAX_COMMIT_PATHS}",
            event="commit_retention_limit",
            fields={
                "context": context,
                "observed_count": count,
                "retention_limit": _MAX_COMMIT_PATHS,
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": True,
                "process_max_rss_bytes": process_max_rss_bytes(),
            },
        )
    except BaseException:
        pass
    raise ValueError(
        f"{context} exceeds the supported limit of {_MAX_COMMIT_PATHS} items."
    )


def _read_metadata(path: Path, kind: str) -> Mapping[str, object]:
    data = read_json(path)
    if not isinstance(data, Mapping):
        raise ValueError(f"{kind} metadata must be a JSON object.")
    return data


def _metadata_integer(
    data: Mapping[str, object],
    name: str,
    *,
    kind: str,
) -> int:
    value = data.get(name)
    if type(value) is not int:
        raise ValueError(f"{kind} {name} must be an integer.")
    return value


def _validate_parts(
    parts: tuple[_PartInfo, ...],
    dataset_id: str,
    split: str | None,
    *,
    progress: CommitProgress | None = None,
) -> dict[str, str]:
    num_shards: int | None = None
    shard_ids: set[int] = set()
    provenances: list[tuple[Path, Mapping[str, str]]] = []
    for info in parts:
        part = info.path
        data = info.metadata
        manifest = read_store_manifest(part, legacy_policy="reject")
        provenances.append((part, manifest.provenance))
        if data.get("dataset_id") != dataset_id:
            raise ValueError(f"Part {part} dataset_id does not match {dataset_id!r}.")
        if data.get("split") != split:
            raise ValueError(f"Part {part} split does not match {split!r}.")
        if manifest.dataset_id != data.get("dataset_id"):
            raise ValueError(
                f"Part {part} store manifest dataset_id does not match metadata."
            )
        if manifest.split != data.get("split"):
            raise ValueError(
                f"Part {part} store manifest split does not match metadata."
            )
        sample_count = _metadata_integer(data, "sample_count", kind="Part")
        if manifest.sample_count != sample_count:
            raise ValueError(
                f"Part {part} store manifest sample_count does not match metadata."
            )
        _validate_manifest_sample_count(part, manifest.sample_count, kind="Part")
        part_num_shards = _metadata_integer(data, "num_shards", kind="Part")
        shard_id = _metadata_integer(data, "shard_id", kind="Part")
        validate_shard(part_num_shards, shard_id)
        if num_shards is None:
            num_shards = part_num_shards
        elif num_shards != part_num_shards:
            raise ValueError("Materialized parts disagree on num_shards.")
        if shard_id in shard_ids:
            raise ValueError(f"Duplicate materialized part for shard_id {shard_id}.")
        shard_ids.add(shard_id)
        _put_progress(progress, "validate", 1)
    if num_shards is not None and len(shard_ids) != num_shards:
        # Do not construct ``set(range(num_shards))`` from untrusted metadata;
        # a corrupt part can otherwise turn validation into an OOM allocation.
        missing = next(
            (shard_id for shard_id in range(num_shards) if shard_id not in shard_ids),
            None,
        )
        if missing is None:
            raise ValueError("Materialized parts contain an unexpected shard set.")
        raise ValueError(f"Missing materialized part for shard_id {missing}.")
    provenance = _common_provenance(provenances, kind="Part")
    if provenance is None:
        raise RuntimeError("Part validation requires at least one input.")
    return provenance


def _read_fragment_info(
    path: Path,
    *,
    dataset_id: str,
    split: str | None,
    validate_manifest: bool = False,
) -> _FragmentInfo:
    # Fixed fragments carry a dense global range in ``fragment.json`` instead
    # of an expanded ``sample_indexes`` list.  Keep the inventory summary
    # compact on the normal commit path; the exact row-by-row index check is
    # still available through ``validate_manifest=True`` and the fixed commit
    # writer performs its own local-to-global check while reading samples.
    metadata = fragment_metadata(path)
    if "sample_indexes" in metadata and "sample_start" in metadata:
        raise ValueError(
            "Fixed fragment metadata cannot contain both sample_indexes and "
            f"sample_start: {path}"
        )
    if "sample_indexes" not in metadata and "sample_start" in metadata:
        return _read_fixed_fragment_info(
            path,
            metadata,
            dataset_id=dataset_id,
            split=split,
            validate_manifest=validate_manifest,
        )

    indexes, manifest = _read_length_checked_fragment(
        path,
        dataset_id=dataset_id,
        split=split,
    )

    if validate_manifest:
        _validate_fragment_sample_manifest(path, indexes)
    return _FragmentInfo(
        path=path,
        dataset_id=manifest.dataset_id,
        split=manifest.split,
        sample_count=len(indexes),
        minimum=min(indexes),
        maximum=max(indexes),
        provenance=manifest.provenance,
        index_digest=_fragment_index_digest(indexes),
        indexes=indexes,
    )


def _read_fixed_fragment_info(
    path: Path,
    metadata: Mapping[str, object],
    *,
    dataset_id: str,
    split: str | None,
    validate_manifest: bool,
) -> _FragmentInfo:
    if metadata.get("dataset_id") != dataset_id:
        raise ValueError(f"Fragment {path} dataset_id does not match metadata.")
    if metadata.get("split") != split:
        raise ValueError(f"Fragment {path} split does not match metadata.")
    if metadata.get("fragment_id") != path.name:
        raise ValueError(f"Fragment {path} id does not match its directory name.")
    start = metadata.get("sample_start")
    count = metadata.get("sample_count")
    if type(start) is not int or start < 0:
        raise ValueError(
            f"Fragment {path} sample_start must be a non-negative integer."
        )
    if type(count) is not int or count <= 0:
        raise ValueError(f"Fragment {path} sample_count must be positive.")

    manifest = read_store_manifest(path, legacy_policy="reject")
    if manifest.dataset_id != dataset_id:
        raise ValueError(
            f"Fragment {path} store manifest dataset_id does not match metadata."
        )
    if manifest.split != split:
        raise ValueError(
            f"Fragment {path} store manifest split does not match metadata."
        )
    if manifest.sample_count != count:
        raise ValueError(f"Fragment {path} sample count does not match its metadata.")
    _validate_manifest_sample_count(path, count, kind="Fragment")

    indexes: range | None = None
    if validate_manifest:
        indexes = range(start, start + count)
        _validate_fragment_sample_manifest(path, indexes)
    return _FragmentInfo(
        path=path,
        dataset_id=manifest.dataset_id,
        split=manifest.split,
        sample_count=count,
        minimum=start,
        maximum=start + count - 1,
        provenance=manifest.provenance,
        index_digest=_fragment_index_digest_range(start, count),
        indexes=indexes,
    )


def _read_length_checked_fragment(
    path: Path,
    *,
    dataset_id: str,
    split: str | None,
) -> tuple[tuple[int, ...], DatasetManifest]:
    indexes = tuple(
        read_fragment_indexes(
            path,
            dataset_id=dataset_id,
            split=split,
        )
    )
    manifest = read_store_manifest(path, legacy_policy="reject")
    if manifest.dataset_id != dataset_id:
        raise ValueError(
            f"Fragment {path} store manifest dataset_id does not match metadata."
        )
    if manifest.split != split:
        raise ValueError(
            f"Fragment {path} store manifest split does not match metadata."
        )
    if manifest.sample_count != len(indexes):
        raise ValueError(f"Fragment {path} sample indexes do not match its metadata.")
    _validate_manifest_sample_count(path, manifest.sample_count, kind="Fragment")
    return indexes, manifest


def _validated_fragment_info(
    path: Path,
    *,
    dataset_id: str,
    split: str | None,
    validate_manifest: bool = False,
    validate_payloads: bool = False,
) -> _FragmentInfo:
    if not validate_manifest:
        cached = _cached_fragment_info(path, dataset_id=dataset_id, split=split)
        if cached is not None:
            return cached

    info = _read_fragment_info(
        path,
        dataset_id=dataset_id,
        split=split,
        validate_manifest=validate_manifest,
    )
    if validate_payloads:
        return _validate_fragment_payloads(info)
    return info


def _validate_fragment_payloads(
    info: _FragmentInfo,
    *,
    level: IntegrityLevel = "full",
) -> _FragmentInfo:
    """Validate a fragment once, then reuse its immutable certificate.

    A fragment is atomically published and immutable after that point. Keep the
    certificate inside the fragment so replacing a fragment at the same name
    cannot reuse an old certificate. Normal commits intentionally trust that
    contract; an out-of-band in-place edit must be caught by the explicit
    integrity maintenance APIs.
    """

    if info.payloads_validated:
        return info

    cached = _cached_fragment_info(
        info.path,
        dataset_id=info.dataset_id,
        split=info.split,
    )
    if cached is not None and _fragment_info_matches(info, cached):
        return replace(info, indexes=None, payloads_validated=True)

    with FileLock(
        _fragment_validation_lock_path(info.path),
        wait_timeout=_FRAGMENT_VALIDATION_LOCK_TIMEOUT,
    ):
        # Another process may have issued the certificate while we waited.
        cached = _cached_fragment_info(
            info.path,
            dataset_id=info.dataset_id,
            split=info.split,
        )
        if cached is not None and _fragment_info_matches(info, cached):
            return replace(info, indexes=None, payloads_validated=True)

        # The caller may have read metadata before waiting for the lock. Read
        # it again so the certificate describes the fragment we validated.
        certified = _read_fragment_info(
            info.path,
            dataset_id=info.dataset_id,
            split=info.split,
        )
        validate_store_payloads((certified.path,), level=level)
        certified = replace(certified, payloads_validated=True)
        # The certificate format records that the historical default full
        # validation completed, but not which weaker policy was used.  Do not
        # persist fast/normal results: otherwise a later full commit could
        # incorrectly treat a weaker certificate as sufficient.
        if level == "full":
            record = _fragment_validation_record(certified)
            write_json(
                _fragment_validation_path(certified.path),
                {**record, "record_id": _fragment_validation_record_id(record)},
            )
        return replace(certified, indexes=None)


def _fragment_info_matches(left: _FragmentInfo, right: _FragmentInfo) -> bool:
    return (
        left.path == right.path
        and left.dataset_id == right.dataset_id
        and left.split == right.split
        and left.sample_count == right.sample_count
        and left.minimum == right.minimum
        and left.maximum == right.maximum
        and left.provenance == right.provenance
        and left.index_digest == right.index_digest
    )


def _cached_fragment_info(
    path: Path,
    *,
    dataset_id: str,
    split: str | None,
) -> _FragmentInfo | None:
    try:
        data = read_json(_fragment_validation_path(path))
    except (OSError, TypeError, ValueError):
        return None
    try:
        return _fragment_info_from_validation_record(
            data,
            path=path,
            dataset_id=dataset_id,
            split=split,
        )
    except (TypeError, ValueError):
        return None


def _fragment_info_from_validation_record(
    data: object,
    *,
    path: Path,
    dataset_id: str,
    split: str | None,
) -> _FragmentInfo:
    record = _fragment_validation_record_data(data)
    if record["fragment_id"] != path.name:
        raise ValueError("Cached fragment id does not match its path.")
    if record["dataset_id"] != dataset_id:
        raise ValueError(f"Fragment {path} dataset_id does not match {dataset_id!r}.")
    if record["split"] != split:
        raise ValueError(f"Fragment {path} split does not match {split!r}.")
    provenance = record["provenance"]
    if not isinstance(provenance, Mapping):
        raise RuntimeError("Validated fragment cache record was not normalized.")
    sample_count = cast(int, record["sample_count"])
    minimum = cast(int, record["minimum"])
    maximum = cast(int, record["maximum"])
    index_digest = cast(str, record["index_digest"])
    return _FragmentInfo(
        path=path,
        dataset_id=dataset_id,
        split=split,
        sample_count=sample_count,
        minimum=minimum,
        maximum=maximum,
        provenance=provenance,
        index_digest=index_digest,
        payloads_validated=True,
    )


def _fragment_validation_record_data(data: object) -> Mapping[str, object]:
    if not isinstance(data, Mapping) or set(data) != {
        "version",
        "fragment_id",
        "dataset_id",
        "split",
        "sample_count",
        "minimum",
        "maximum",
        "provenance",
        "index_digest",
        "record_id",
    }:
        raise ValueError("Fragment validation cache has invalid fields.")
    record = {key: value for key, value in data.items() if key != "record_id"}
    if data.get("record_id") != _fragment_validation_record_id(record):
        raise ValueError("Fragment validation cache record does not match its digest.")
    if (
        type(record.get("version")) is not int
        or record["version"] != _FRAGMENT_VALIDATION_VERSION
    ):
        raise ValueError("Fragment validation cache has an unsupported version.")
    if not isinstance(record.get("fragment_id"), str):
        raise ValueError("Fragment validation cache fragment_id must be a string.")
    if record.get("split") is not None and not isinstance(record["split"], str):
        raise ValueError("Fragment validation cache split must be a string or null.")
    if not isinstance(record.get("dataset_id"), str):
        raise ValueError("Fragment validation cache dataset_id must be a string.")
    sample_count = record.get("sample_count")
    minimum = record.get("minimum")
    maximum = record.get("maximum")
    if type(sample_count) is not int or sample_count <= 0:
        raise ValueError("Fragment validation cache sample_count must be positive.")
    if type(minimum) is not int or type(maximum) is not int or minimum > maximum:
        raise ValueError("Fragment validation cache index bounds are invalid.")
    index_digest = record.get("index_digest")
    if (
        not isinstance(index_digest, str)
        or len(index_digest) != 64
        or any(character not in "0123456789abcdef" for character in index_digest)
    ):
        raise ValueError("Fragment validation cache index_digest is invalid.")
    provenance = record.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("Fragment validation cache provenance must be a mapping.")
    return {
        **record,
        "provenance": normalize_provenance(provenance),
    }


def _fragment_validation_record(info: _FragmentInfo) -> dict[str, object]:
    return {
        "version": _FRAGMENT_VALIDATION_VERSION,
        "fragment_id": info.path.name,
        "dataset_id": info.dataset_id,
        "split": info.split,
        "sample_count": info.sample_count,
        "minimum": info.minimum,
        "maximum": info.maximum,
        "provenance": dict(info.provenance),
        "index_digest": info.index_digest,
    }


def _fragment_index_digest(indexes: Sequence[int]) -> str:
    encoded = ",".join(str(index) for index in indexes).encode("ascii")
    return sha256(encoded).hexdigest()


def _fragment_index_digest_range(start: int, count: int) -> str:
    """Hash a dense range without allocating its complete index tuple."""

    digest = sha256()
    for offset in range(count):
        if offset:
            digest.update(b",")
        digest.update(str(start + offset).encode("ascii"))
    return digest.hexdigest()


def _fragment_validation_record_id(record: Mapping[str, object]) -> str:
    encoded = json.dumps(
        record,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def _fragment_validation_path(path: Path) -> Path:
    return path / _FRAGMENT_VALIDATION_FILENAME


def _fragment_validation_lock_path(path: Path) -> Path:
    return path.parent / _FRAGMENT_VALIDATION_LOCK_DIRNAME / f"{path.name}.lock"


def _validate_manifest_sample_count(path: Path, expected: int, *, kind: str) -> None:
    actual = sample_manifest_row_count(path)
    if actual != expected:
        raise ValueError(
            f"{kind} {path} sample manifest row count {actual} "
            f"does not match declared sample_count {expected}."
        )


def _validate_fragment_sample_manifest(
    path: Path,
    indexes: Iterable[int],
) -> None:
    """Perform the opt-in row-by-row fragment/sample index check."""

    samples = iter(read_samples_manifest(path))
    try:
        for expected in indexes:
            try:
                sample = next(samples)
            except StopIteration as exc:
                raise ValueError(
                    f"Fragment {path} sample indexes do not match its metadata."
                ) from exc
            if sample.sample_index != expected:
                raise ValueError(
                    f"Fragment {path} sample indexes do not match its metadata."
                )
        try:
            next(samples)
        except StopIteration:
            return
        raise ValueError(f"Fragment {path} sample indexes do not match its metadata.")
    finally:
        _close_commit_iterator(samples)


def _validate_copied_view_shards(
    root: Path,
    view: tuple[Role, Modality, View],
    shards: Iterable[str],
) -> None:
    for shard in shards:
        path = view_shard_path(root, view, shard)
        if not path.is_file():
            raise FileNotFoundError(
                f"View {view_path(view)} is missing copied shard {path}."
            )


def _copy_view_shards(
    source_root: Path,
    target_root: Path,
    view: tuple[Role, Modality, View],
    *,
    shards: Mapping[str, int],
    progress: CommitProgress | None,
    copy_payloads: bool,
) -> None:
    source_dir = view_shards_dir(source_root, view)
    if not source_dir.is_dir():
        return
    sources = sorted(
        (path for path in source_dir.iterdir() if path.name in shards),
        key=lambda path: path.name,
    )
    for source in sources:
        if not source.is_file():
            continue
        shard = source.name
        target = view_shard_path(target_root, view, shard)
        if target.exists():
            raise ValueError(f"Duplicate view shard {shard!r} for {view_path(view)}.")
        make_directory(target.parent, parents=True, exist_ok=True)
        if copy_payloads:
            _copy_file(source, target)
        else:
            _link_or_copy(source, target)
        if not target.is_file():
            raise FileNotFoundError(target)
        source_index = view_shard_index_path(source_root, view, shard)
        target_index = view_shard_index_path(target_root, view, shard)
        if source_index.is_file():
            if copy_payloads:
                _copy_file(source_index, target_index)
            else:
                _link_or_copy(source_index, target_index)
        else:
            write_payload_index(target_root, view, shard)
        _put_progress(progress, "publish-payloads", shards[shard])


def _link_or_copy(source: Path, target: Path) -> None:
    if active_permissions() is not None:
        _copy_file(source, target)
        return
    try:
        os.link(source, target)
    except OSError:
        _copy_file(source, target)


def _copy_file(source: Path, target: Path) -> None:
    if active_permissions() is None:
        shutil.copy2(source, target)
    else:
        create_file(target)
        shutil.copyfile(source, target)


def _put_progress(
    progress: CommitProgress | None,
    stage: str,
    count: int,
) -> None:
    if progress is None or count <= 0:
        return
    progress(stage, count)


def _merge_run_progress(
    progress: CommitProgress | None,
) -> CommitProgress | None:
    if progress is None:
        return None

    def put(stage: str, count: int) -> None:
        if stage == "merge-samples":
            progress("merge-runs", count)

    return put
