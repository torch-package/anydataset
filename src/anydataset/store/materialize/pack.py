"""Explicit packing helpers for materialization staging and segment catalogs.

Packing always writes a new root.  It never mutates an existing fragment or
catalog, which keeps active readers pinned to immutable data.
"""

from __future__ import annotations

import os
import hashlib
import json
import sqlite3
import shutil
import tempfile
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from heapq import heappop, heappush, merge
from pathlib import Path
from typing import Literal, cast
from uuid import uuid4

from .._metadata import MetadataCatalog, MetadataCatalogWriter
from .._metadata_capture import bind_store, open_store

from ..._io.atomic import cleanup_dir, replace_dir, validate_empty_target
from ..._io.files import fsync_directory
from ..._io.locking import FileLock
from ..._io.permissions import (
    active_permissions,
    create_file,
    make_directory,
    touch,
    use_permissions,
    validate_permissions,
)
from ..._runtime.resume import index_batch_id
from ..._runtime.logging import process_max_rss_bytes, write_info, write_warning
from ..._validation import optional_positive_int, positive_int
from ...permissions import WritePermissions
from ...types.item import Modality, Role, View
from ..jsonio import read_json, write_json
from ..config import DEFAULT_MAX_SHARD_SAMPLES
from ..part._fragments import (
    FRAGMENT_LAYOUT_SCHEMA_VERSION,
    fragment_metadata,
    fragment_layout_path,
    fragment_paths,
    read_fragment_indexes,
    read_fragment_layout,
)
from .._discovery import read_store_manifest, read_store_views
from ..part.commit import StoreSlice, commit_store_roots, commit_store_slices
from ..manifest.schema import normalize_provenance
from ..manifest.io import sample_manifest_row_count
from ..paths import view_shards_dir
from ..payload.files import lease_store_files
from ..payload.integrity import validate_store_payloads
from .segments import (
    SegmentCatalog,
    SegmentEntry,
    load_catalog,
    mark_packed_prefix_for_validation,
    producer_lock_path,
    write_catalog,
)


# Materializer packs can contain a large number of staging fragments.  Keep
# complete index inventories on temporary SQLite files and retain only the
# current output group's indexes in Python.  The limits also protect durable
# metadata fields such as ``sample_indexes`` and output fan-in.
_MAX_PACK_GROUP_INDEXES = 1_000_000
_MAX_PACK_GROUP_SIZE = 4096
_MAX_PACK_FRAGMENT_PATHS = 1_000_000
_MAX_PACK_FIXED_CHUNK_PATHS = 4096
_PACK_INDEX_SPOOL_CACHE_KIB = 1024
_PACK_INDEX_SPOOL_COMMIT_INTERVAL = 4096
_MAX_PACK_SAMPLE_INDEX = (1 << 63) - 1
_PACK_STATE_SCHEMA_VERSION = 1
_PACK_STATE_FILENAME = "pack-state.json"
_PACK_LOCK_FILENAME = ".pack.lock"
_PACK_STAGING_SCHEMA_VERSION = 1
_PACK_PROGRESS_DIRNAME = ".pack-progress"

PayloadPackMode = Literal["reuse", "repack"]


@dataclass(frozen=True)
class _SegmentPackPolicy:
    group_size: int
    target_segment_samples: int | None
    payload_mode: PayloadPackMode
    max_shard_samples: int | None
    max_shard_bytes: int | None


@dataclass(frozen=True)
class _PackedSegmentEntry:
    start: int
    sample_count: int
    source_entries: int


@dataclass(frozen=True)
class _SegmentPackState:
    policy: _SegmentPackPolicy
    entries: tuple[_PackedSegmentEntry, ...]
    open_tail: bool


@dataclass(frozen=True)
class _SegmentPackUnit:
    root: Path
    entry: SegmentEntry
    source_entries: int


class _FixedSourceInventory:
    """Disk-backed source/index inventory for fixed-layout packing.

    Source paths and indexes are intentionally not retained in a Python
    mapping. The inventory only materializes the paths intersecting the output
    range currently being written; raw store slices then translate fixed local
    indexes without decoding samples.
    """

    def __init__(self, temporary_root: Path):
        self._temporary = tempfile.TemporaryDirectory(
            prefix=".fixed-index-",
            dir=str(temporary_root),
        )
        self._closed = False
        self._connection: sqlite3.Connection | None = None
        try:
            database = Path(self._temporary.name) / "indexes.sqlite3"
            self._connection = sqlite3.connect(database)
            self._connection.execute("PRAGMA journal_mode=OFF")
            self._connection.execute("PRAGMA synchronous=OFF")
            self._connection.execute("PRAGMA temp_store=FILE")
            self._connection.execute(
                f"PRAGMA cache_size={-_PACK_INDEX_SPOOL_CACHE_KIB}"
            )
            self._connection.execute("PRAGMA mmap_size=0")
            self._connection.execute(
                "CREATE TABLE fragment_sources ("
                "ordinal INTEGER PRIMARY KEY, "
                "path TEXT NOT NULL UNIQUE, "
                "minimum INTEGER NOT NULL, "
                "maximum INTEGER NOT NULL, "
                "sample_count INTEGER NOT NULL"
                ")"
            )
            self._connection.execute(
                "CREATE TABLE fragment_indexes ("
                "fragment_ordinal INTEGER NOT NULL, "
                "position INTEGER NOT NULL, "
                "sample_index INTEGER NOT NULL, "
                "PRIMARY KEY (fragment_ordinal, position), "
                "FOREIGN KEY (fragment_ordinal) REFERENCES fragment_sources(ordinal)"
                ")"
            )
            self._connection.execute(
                "CREATE INDEX fragment_indexes_sample_index "
                "ON fragment_indexes(sample_index, fragment_ordinal, position)"
            )
            self._connection.execute(
                "CREATE INDEX fragment_sources_range "
                "ON fragment_sources(minimum, maximum, ordinal)"
            )
            self._connection.commit()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._connection is not None:
            try:
                self._connection.close()
            except BaseException as error:
                _pack_diagnostic(
                    write_warning,
                    "fixed materialization pack index spool cleanup failed",
                    event="materialization_pack_fixed_index_spool_cleanup_error",
                    fields={
                        "retention_backend": "sqlite_tempfile",
                        "retention_bounded": True,
                        "memory_retention_bounded": True,
                        "disk_retention_bounded": False,
                        "error_type": type(error).__name__[:128],
                        "process_max_rss_bytes": _pack_rss(),
                    },
                )
        try:
            self._temporary.cleanup()
        except BaseException as error:
            _pack_diagnostic(
                write_warning,
                "fixed materialization pack index spool temporary cleanup failed",
                event="materialization_pack_fixed_index_spool_cleanup_error",
                fields={
                    "retention_backend": "sqlite_tempfile",
                    "retention_bounded": True,
                    "memory_retention_bounded": True,
                    "disk_retention_bounded": False,
                    "error_type": type(error).__name__[:128],
                    "process_max_rss_bytes": _pack_rss(),
                },
            )

    @property
    def connection(self) -> sqlite3.Connection:
        connection = self._connection
        if connection is None:
            raise RuntimeError("Fixed inventory SQLite connection is closed.")
        return connection

    def add(self, ordinal: int, path: Path, indexes: Sequence[int]) -> None:
        count = len(indexes)
        _pack_index_limit(
            count,
            context=f"fixed fragment indexes for {path}",
        )
        if count == 0:
            raise ValueError(f"Fragment {path} indexes must not be empty.")
        minimum = indexes[0]
        maximum = indexes[-1]
        _pack_group_index_value(minimum)
        _pack_group_index_value(maximum)
        self.connection.execute(
            "INSERT INTO fragment_sources "
            "(ordinal, path, minimum, maximum, sample_count) VALUES (?, ?, ?, ?, ?)",
            (ordinal, str(path), minimum, maximum, count),
        )
        pending: list[tuple[int, int, int]] = []
        for position, index in enumerate(indexes):
            _pack_group_index_value(index)
            pending.append((ordinal, position, index))
            if len(pending) >= _PACK_INDEX_SPOOL_COMMIT_INTERVAL:
                self.connection.executemany(
                    "INSERT INTO fragment_indexes "
                    "(fragment_ordinal, position, sample_index) VALUES (?, ?, ?)",
                    pending,
                )
                pending.clear()
        if pending:
            self.connection.executemany(
                "INSERT INTO fragment_indexes "
                "(fragment_ordinal, position, sample_index) VALUES (?, ?, ?)",
                pending,
            )

    def finish(self) -> None:
        self.connection.commit()

    def total_count(self) -> int:
        row = self.connection.execute(
            "SELECT COALESCE(SUM(sample_count), 0) FROM fragment_sources"
        ).fetchone()
        return int(row[0]) if row is not None else 0

    def max_index(self) -> int:
        row = self.connection.execute(
            "SELECT MAX(maximum) FROM fragment_sources"
        ).fetchone()
        if row is None or row[0] is None:
            raise ValueError("At least one materialization fragment is required.")
        return int(row[0])

    def paths_for_range(self, start: int, stop: int) -> tuple[Path, ...]:
        cursor = self.connection.execute(
            "SELECT DISTINCT fragment_sources.path "
            "FROM fragment_sources "
            "JOIN fragment_indexes ON "
            "fragment_indexes.fragment_ordinal = fragment_sources.ordinal "
            "WHERE fragment_indexes.sample_index >= ? "
            "AND fragment_indexes.sample_index < ? "
            "ORDER BY fragment_sources.ordinal",
            (start, stop),
        )
        paths: list[Path] = []
        try:
            for row in cursor:
                paths.append(Path(row[0]))
                if len(paths) > _MAX_PACK_FIXED_CHUNK_PATHS:
                    _pack_path_limit(
                        len(paths),
                        context="fixed output chunk source fan-in",
                        limit=_MAX_PACK_FIXED_CHUNK_PATHS,
                    )
        finally:
            try:
                cursor.close()
            except BaseException:
                pass
        return tuple(paths)

    def iter_indexes_sorted(self) -> Iterator[int]:
        cursor = self.connection.execute(
            "SELECT sample_index FROM fragment_indexes "
            "ORDER BY sample_index, fragment_ordinal, position"
        )
        try:
            for row in cursor:
                yield int(row[0])
        finally:
            try:
                cursor.close()
            except BaseException:
                pass


def _pack_diagnostic(
    writer: object,
    message: str,
    *,
    event: str,
    fields: Mapping[str, object],
) -> None:
    """Emit pack retention telemetry without changing pack control flow."""

    try:
        if callable(writer):
            writer("materializer", message, event=event, fields=fields)
    except BaseException:
        # Diagnostics must never replace a source validation or commit error.
        pass


def _pack_rss() -> int | None:
    try:
        return process_max_rss_bytes()
    except BaseException:
        return None


def _pack_index_limit(
    count: int,
    *,
    context: str,
    limit: int | None = None,
) -> None:
    if limit is None:
        limit = _MAX_PACK_GROUP_INDEXES
    if count <= limit:
        return
    _pack_diagnostic(
        write_warning,
        f"{context} exceeds bounded retention: count={count} limit={limit}",
        event="materialization_pack_index_retention_limit",
        fields={
            "context": context,
            "observed_count": count,
            "retention_limit": limit,
            "retention_bounded": True,
            "memory_retention_bounded": True,
            # The SQLite spool is intentionally allowed to grow with the
            # source snapshot; only Python heap retention is bounded here.
            "disk_retention_bounded": False,
            "retention_backend": "sqlite_tempfile",
            "process_max_rss_bytes": _pack_rss(),
        },
    )
    raise ValueError(f"{context} exceeds the supported limit of {limit} items.")


def _pack_path_limit(
    count: int,
    *,
    context: str,
    limit: int | None = None,
) -> None:
    if limit is None:
        limit = _MAX_PACK_FRAGMENT_PATHS
    if count <= limit:
        return
    _pack_diagnostic(
        write_warning,
        f"{context} exceeds bounded retention: count={count} limit={limit}",
        event="materialization_pack_path_retention_limit",
        fields={
            "context": context,
            "observed_count": count,
            "retention_limit": limit,
            "retention_bounded": True,
            "memory_retention_bounded": True,
            "disk_retention_bounded": True,
            "process_max_rss_bytes": _pack_rss(),
        },
    )
    raise ValueError(f"{context} exceeds the supported limit of {limit} items.")


def _pack_group_indexes(
    connection: sqlite3.Connection,
    ordinals: Sequence[int],
) -> list[int]:
    """Read one output group's sorted indexes with a bounded heap window."""

    cursors = [
        connection.execute(
            "SELECT sample_index FROM fragment_indexes "
            "WHERE fragment_ordinal = ? ORDER BY position",
            (ordinal,),
        )
        for ordinal in ordinals
    ]
    indexes: list[int] = []
    try:
        streams = ((int(row[0]) for row in cursor) for cursor in cursors)
        for index in merge(*streams):
            _pack_group_index_value(index)
            _pack_index_limit(
                len(indexes) + 1,
                context="materialization pack output group indexes",
            )
            indexes.append(index)
    finally:
        for cursor in cursors:
            try:
                cursor.close()
            except BaseException:
                pass
    return indexes


def _pack_group_index_value(index: int) -> None:
    if index < 0:
        raise ValueError("Materialization fragment indexes must be non-negative.")
    if index > _MAX_PACK_SAMPLE_INDEX:
        _pack_diagnostic(
            write_warning,
            "materialization fragment index exceeds SQLite's bounded integer domain",
            event="materialization_pack_index_value_limit",
            fields={
                "observed_index_bits": int.bit_length(index),
                "index_value_limit": _MAX_PACK_SAMPLE_INDEX,
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": True,
                "process_max_rss_bytes": _pack_rss(),
            },
        )
        raise ValueError(
            "Materialization fragment indexes must fit a signed 64-bit integer."
        )


def pack_store(
    source: str | Path,
    output: str | Path,
    *,
    max_shard_samples: int = DEFAULT_MAX_SHARD_SAMPLES,
    max_shard_bytes: int | None = None,
    permissions: WritePermissions | None = None,
    cache_permissions: WritePermissions | None = None,
) -> Path:
    """Repack a canonical store in sample order into a new independent root.

    Copy encoded payload bytes without decoding samples. Preserve sample IDs,
    metadata and provenance; readers of the source remain valid.
    """
    max_shard_samples = positive_int("max_shard_samples", max_shard_samples)
    max_shard_bytes = optional_positive_int("max_shard_bytes", max_shard_bytes)
    permissions = validate_permissions(permissions)
    cache_permissions = validate_permissions(cache_permissions)
    source_path = Path(source).expanduser().resolve()
    output_path = Path(output).expanduser().resolve()
    _validate_pack_paths(source_path, output_path)
    validate_empty_target(output_path)
    with (
        use_permissions(permissions),
        lease_store_files(source_path, cache_permissions=cache_permissions),
    ):
        manifest = read_store_manifest(source_path, legacy_policy="reject")
        validate_store_payloads((source_path,))
        return commit_store_roots(
            output_path,
            (source_path,),
            dataset_id=manifest.dataset_id,
            split=manifest.split,
            provenance=manifest.provenance,
            expected_sample_count=manifest.sample_count,
            max_shard_samples=max_shard_samples,
            max_shard_bytes=max_shard_bytes,
        )


def pack_materializer_fragments(
    source: str | Path,
    output: str | Path,
    *,
    group_size: int = 8,
    layout: str = "auto",
    fragment_samples: int | None = None,
    max_shard_samples: int | None = None,
    max_shard_bytes: int | None = None,
    payload_mode: PayloadPackMode = "repack",
    permissions: WritePermissions | None = None,
    cache_permissions: WritePermissions | None = None,
    cleanup_source: bool = False,
) -> Path:
    """Pack materializer fragments into a new resume directory.

    ``layout="variable"`` preserves the historical behavior: ``group_size``
    is the maximum number of source fragments merged into one output fragment.
    ``layout="fixed"`` uses ``fragment_samples`` as the output fragment size,
    validates a dense sample-index prefix, and records the layout in
    ``layout.json``.  A fixed root may contain a variable delta written after
    its last pack; packing it again with the same size only rewrites the old
    tail and that delta.  Changing the size performs a full repartition and
    emits a performance warning.

    Variable fragments default to raw-byte ``payload_mode="repack"``.  The
    ``"reuse"`` mode keeps immutable payload shards and rewrites only manifests;
    it is incompatible with explicit shard limits and fixed repartitioning.

    The source is never modified unless ``cleanup_source=True``; ``output``
    must be a new or empty directory.  When source cleanup is enabled it runs
    only after the packed root has been atomically published.
    """

    group_size = positive_int("group_size", group_size)
    payload_mode = _validate_payload_mode(payload_mode)
    layout = _validate_fragment_layout(layout)
    if layout == "fixed":
        if fragment_samples is None:
            raise ValueError("fragment_samples is required when layout='fixed'.")
        fragment_samples = positive_int("fragment_samples", fragment_samples)
    elif fragment_samples is not None:
        fragment_samples = positive_int("fragment_samples", fragment_samples)
    _validate_cleanup_source(cleanup_source)
    max_shard_samples = (
        positive_int("max_shard_samples", max_shard_samples)
        if max_shard_samples is not None
        else None
    )
    max_shard_bytes = optional_positive_int("max_shard_bytes", max_shard_bytes)
    if payload_mode == "reuse" and (
        max_shard_samples is not None or max_shard_bytes is not None
    ):
        raise ValueError(
            "max_shard_samples/max_shard_bytes require payload_mode='repack'."
        )
    source_path = Path(source).expanduser().resolve()
    output_path = Path(output).expanduser().resolve()
    _validate_pack_paths(source_path, output_path)
    source_layout = read_fragment_layout(source_path)
    paths = fragment_paths(source_path)
    if layout == "auto":
        layout = "fixed" if source_layout is not None else "variable"
        if layout == "fixed" and fragment_samples is None:
            fragment_samples = _layout_fragment_samples(source_layout)
    elif layout == "variable" and source_layout is not None:
        raise ValueError(
            "Cannot pack a fixed-layout fragment root as variable; "
            "repartition it with layout='fixed' instead."
        )
    if layout == "fixed" and fragment_samples is None:
        raise ValueError("fragment_samples is required when layout='fixed'.")
    if layout == "fixed" and payload_mode == "reuse":
        raise ValueError(
            "payload_mode='reuse' is supported only for variable fragments."
        )
    # A fixed layout may have its listed physical directories damaged or
    # missing; let the fixed validator report the precise range instead of
    # collapsing the error into a generic empty-source failure.  Variable
    # roots still require at least one discoverable fragment.
    if not paths and source_layout is None:
        raise ValueError(f"No materialization fragments found: {source_path}")
    selected = validate_permissions(permissions)
    selected_cache = validate_permissions(cache_permissions)
    shard_policy_explicit = max_shard_samples is not None or max_shard_bytes is not None

    def write(root: Path) -> Path:
        if layout == "fixed":
            return _pack_fixed_fragments_to(
                root,
                source_path,
                fragment_samples=cast(int, fragment_samples),
                max_shard_samples=max_shard_samples,
                max_shard_bytes=max_shard_bytes,
                cache_permissions=selected_cache,
                shard_policy_explicit=shard_policy_explicit,
            )
        return _pack_fragments_to(
            root,
            source_path,
            paths,
            group_size=group_size,
            max_shard_samples=max_shard_samples,
            max_shard_bytes=max_shard_bytes,
            cache_permissions=selected_cache,
            payload_mode=payload_mode,
        )

    with use_permissions(selected):
        packed = replace_dir(output_path, write)
        if cleanup_source:
            _cleanup_source(source_path)
        return packed


def pack_materialization_segments(
    source: str | Path,
    output: str | Path,
    *,
    base: str | Path | None = None,
    group_size: int = 8,
    target_segment_samples: int | None = None,
    max_shard_samples: int | None = None,
    max_shard_bytes: int | None = None,
    payload_mode: PayloadPackMode = "repack",
    permissions: WritePermissions | None = None,
    cache_permissions: WritePermissions | None = None,
    cleanup_source: bool = False,
) -> Path:
    """Merge groups of materialization segments into a new root.

    The producer lock provides a short catalog snapshot boundary. The source
    catalog may still be growing while immutable payloads are packed; its
    ``sealed`` state is preserved in the new root so a producer can resume from
    the packed prefix later. Stable prefix groups from a compatible previous
    pack are reused, and only its open tail plus new entries are merged.

    ``base`` optionally names an earlier packed root. This is useful when the
    original ``segments`` root still contains a very large raw prefix while a
    small packed snapshot has already been published: the base entries are
    copied or linked as-is and only source entries after the base watermark are
    packed. The base itself is never modified.
    Legacy packed roots without a sidecar are recognized by their historical
    bare payload-shard names when a prefixed producer suffix has been appended
    in place.

    Interrupted runs retain deterministic staging and per-group checkpoints.
    Repeating the same source/base catalog snapshot, output and policy reuses
    verified groups. A changed snapshot or policy selects separate staging;
    old random temporary roots without checkpoints are never adopted.

    ``payload_mode="repack"`` re-shards raw bytes without decoding samples;
    ``"reuse"`` hardlinks immutable payload shards and only rewrites manifests.
    The source is retained unless ``cleanup_source=True``; enabled cleanup runs
    after atomic publish while the source producer lock is still held. A cleanup
    failure is raised while leaving both roots available for retry.
    """

    group_size = positive_int("group_size", group_size)
    target_segment_samples = optional_positive_int(
        "target_segment_samples", target_segment_samples
    )
    payload_mode = _validate_payload_mode(payload_mode)
    _validate_cleanup_source(cleanup_source)
    max_shard_samples = (
        positive_int("max_shard_samples", max_shard_samples)
        if max_shard_samples is not None
        else None
    )
    max_shard_bytes = optional_positive_int("max_shard_bytes", max_shard_bytes)
    if payload_mode == "reuse" and (
        max_shard_samples is not None or max_shard_bytes is not None
    ):
        raise ValueError(
            "max_shard_samples/max_shard_bytes require payload_mode='repack'."
        )
    source_path = Path(source).expanduser().resolve()
    output_path = Path(output).expanduser().resolve()
    _validate_pack_paths(source_path, output_path)
    base_path = None if base is None else Path(base).expanduser().resolve()
    if base_path is not None:
        _validate_pack_paths(base_path, output_path)
        if base_path == source_path:
            raise ValueError(
                "base must be a distinct pre-append packed root; use the source "
                "pack-state sidecar when continuing the same root."
            )
        try:
            base_path.relative_to(source_path)
            nested_base = True
        except ValueError:
            nested_base = False
        try:
            source_path.relative_to(base_path)
            nested_source = True
        except ValueError:
            nested_source = False
        if nested_base or nested_source:
            raise ValueError("base and source roots must not contain one another.")
    catalog_path = source_path / "catalog.json"
    if not catalog_path.is_file():
        raise FileNotFoundError(catalog_path)
    selected = validate_permissions(permissions)
    selected_cache = validate_permissions(cache_permissions)
    policy = _SegmentPackPolicy(
        group_size=group_size,
        target_segment_samples=target_segment_samples,
        payload_mode=payload_mode,
        max_shard_samples=(
            max_shard_samples
            if payload_mode == "reuse"
            else max_shard_samples or DEFAULT_MAX_SHARD_SAMPLES
        ),
        max_shard_bytes=max_shard_bytes,
    )

    def pack_snapshot(
        catalog: SegmentCatalog,
        base_catalog: SegmentCatalog | None = None,
    ) -> Path:
        with use_permissions(selected):
            root = _prepare_segment_staging(
                output_path, source_path, catalog, policy, base_path, base_catalog
            )
            _pack_segments_to(
                root,
                source_path,
                catalog,
                policy=policy,
                cache_permissions=selected_cache,
                base_root=base_path,
                base_catalog=base_catalog,
            )
            # Recheck after the expensive work. Checkpoints remain in the
            # published root so a crash before rename never loses progress.
            validate_empty_target(output_path)
            fsync_directory(root)
            os.replace(root, output_path)
            fsync_directory(output_path.parent)
            return output_path

    # A normal pack only needs the producer lock long enough to capture the
    # append-only catalog. Immutable segment directories remain valid while a
    # producer appends later entries, so the expensive payload work no longer
    # stalls materialization. Cleanup retains the historical exclusive lock
    # through publication and deletion.
    # Serialize pack/cleanup jobs without holding the producer lock during a
    # normal pack. In particular, a cleanup pack cannot remove the immutable
    # snapshot while another pack is still reading it.
    lock_roots = tuple(
        sorted(
            {source_path} if base_path is None else {source_path, base_path},
            key=str,
        )
    )
    with ExitStack() as pack_locks:
        with use_permissions(selected):
            make_directory(output_path.parent, parents=True, exist_ok=True)
            pack_locks.enter_context(
                FileLock(output_path.parent / f".{output_path.name}.pack.lock")
            )
        for lock_root in lock_roots:
            pack_locks.enter_context(FileLock(lock_root / _PACK_LOCK_FILENAME))
        if cleanup_source:
            with ExitStack() as producer_locks:
                for lock_root in lock_roots:
                    producer_locks.enter_context(
                        FileLock(producer_lock_path(lock_root))
                    )
                catalog = _load_pack_catalog(source_path)
                base_catalog = (
                    None if base_path is None else _load_pack_catalog(base_path)
                )
                packed = pack_snapshot(catalog, base_catalog)
                _cleanup_source(source_path)
                return packed
        with ExitStack() as producer_locks:
            for lock_root in lock_roots:
                producer_locks.enter_context(FileLock(producer_lock_path(lock_root)))
            catalog = _load_pack_catalog(source_path)
            base_catalog = None if base_path is None else _load_pack_catalog(base_path)
        return pack_snapshot(catalog, base_catalog)


def _pack_fragments_to(
    output_root: Path,
    source_root: Path,
    paths: Sequence[Path],
    *,
    group_size: int,
    max_shard_samples: int | None,
    max_shard_bytes: int | None,
    cache_permissions: WritePermissions | None,
    payload_mode: PayloadPackMode = "repack",
) -> Path:
    del cache_permissions  # Raw store merging does not decode payloads.
    _pack_path_limit(len(paths), context="variable pack source paths")
    if group_size > _MAX_PACK_GROUP_SIZE:
        _pack_index_limit(
            group_size,
            context="materialization pack group_size",
            limit=_MAX_PACK_GROUP_SIZE,
        )
    if not paths:
        raise ValueError(f"No materialization fragments found: {source_root}")
    first_identity: tuple[str, str | None, Mapping[str, str]] | None = None
    temporary_root = output_root.parent
    with tempfile.TemporaryDirectory(
        prefix=f".{output_root.name}-index-",
        dir=str(temporary_root),
    ) as temporary:
        index_db = Path(temporary) / "indexes.sqlite3"
        connection = sqlite3.connect(index_db)
        retained_indexes = 0
        try:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute("PRAGMA temp_store=FILE")
            connection.execute(f"PRAGMA cache_size={-_PACK_INDEX_SPOOL_CACHE_KIB}")
            connection.execute("PRAGMA mmap_size=0")
            connection.execute(
                "CREATE TABLE fragment_indexes ("
                "fragment_ordinal INTEGER NOT NULL, "
                "position INTEGER NOT NULL, "
                "sample_index INTEGER PRIMARY KEY"
                ")"
            )
            connection.execute(
                "CREATE INDEX fragment_indexes_ordinal_position "
                "ON fragment_indexes(fragment_ordinal, position)"
            )
            _pack_diagnostic(
                write_info,
                "materialization pack index spool started",
                event="materialization_pack_index_spool_started",
                fields={
                    "retention_backend": "sqlite_tempfile",
                    "retention_bounded": True,
                    "memory_retention_bounded": True,
                    "disk_retention_bounded": False,
                    "fragment_count": len(paths),
                    "group_size": group_size,
                    "process_max_rss_bytes": _pack_rss(),
                },
            )
            pending_rows: list[tuple[int, int, int]] = []
            next_report = 4096
            summaries: list[tuple[int, str, int, Path]] = []
            for ordinal, path in enumerate(paths):
                dataset_id, split, provenance = _fragment_identity(path)
                identity = (dataset_id, split, provenance)
                if first_identity is None:
                    first_identity = identity
                elif identity != first_identity:
                    raise ValueError(
                        f"Fragment {path} identity does not match the first fragment."
                    )
                indexes = read_fragment_indexes(
                    path,
                    dataset_id=dataset_id,
                    split=split,
                )
                if not indexes:
                    raise ValueError(f"Fragment {path} indexes must not be empty.")
                summaries.append((indexes[0], path.name, ordinal, path))
                previous_index: int | None = None
                for position, index in enumerate(indexes):
                    _pack_group_index_value(index)
                    if previous_index is not None and index <= previous_index:
                        raise ValueError(
                            f"Fragment {path} indexes must be strictly increasing."
                        )
                    previous_index = index
                    pending_rows.append((ordinal, position, index))
                    if len(pending_rows) >= _PACK_INDEX_SPOOL_COMMIT_INTERVAL:
                        try:
                            connection.executemany(
                                "INSERT INTO fragment_indexes "
                                "(fragment_ordinal, position, sample_index) "
                                "VALUES (?, ?, ?)",
                                pending_rows,
                            )
                        except sqlite3.IntegrityError as error:
                            raise ValueError(
                                "Duplicate materialization fragment index."
                            ) from error
                        pending_rows.clear()
                    retained_indexes += 1
                    if retained_indexes >= next_report:
                        try:
                            spool_bytes = index_db.stat().st_size
                        except OSError:
                            spool_bytes = None
                        _pack_diagnostic(
                            write_info,
                            "materialization pack index spool growth",
                            event="materialization_pack_index_spool_growth",
                            fields={
                                "retained_index_count": retained_indexes,
                                "fragment_count": len(paths),
                                "retention_backend": "sqlite_tempfile",
                                "retention_bounded": True,
                                "memory_retention_bounded": True,
                                "disk_retention_bounded": False,
                                "spool_bytes": spool_bytes,
                                "process_max_rss_bytes": _pack_rss(),
                            },
                        )
                        next_report = max(next_report * 4, retained_indexes + 1)
            if pending_rows:
                try:
                    connection.executemany(
                        "INSERT INTO fragment_indexes "
                        "(fragment_ordinal, position, sample_index) "
                        "VALUES (?, ?, ?)",
                        pending_rows,
                    )
                except sqlite3.IntegrityError as error:
                    raise ValueError(
                        "Duplicate materialization fragment index."
                    ) from error
            connection.commit()
            if first_identity is None:
                raise ValueError(f"No materialization fragments found: {source_root}")
            first_dataset_id, first_split, first_provenance = first_identity
            ordered = sorted(summaries)

            for start in range(0, len(ordered), group_size):
                group_inventory = ordered[start : start + group_size]
                group = tuple(item[3] for item in group_inventory)
                indexes = _pack_group_indexes(
                    connection,
                    tuple(item[2] for item in group_inventory),
                )
                fragment_id = index_batch_id(indexes)
                target = output_root / fragment_id

                def write(root: Path) -> Path:
                    commit_store_slices(
                        root,
                        tuple(
                            StoreSlice(
                                path,
                                shard_prefix=f"source-{ordinal:08d}-",
                            )
                            for ordinal, path in enumerate(group)
                        ),
                        dataset_id=first_dataset_id,
                        split=first_split,
                        provenance=first_provenance,
                        dense=False,
                        max_shard_samples=(
                            max_shard_samples or DEFAULT_MAX_SHARD_SAMPLES
                            if payload_mode == "repack"
                            else None
                        ),
                        max_shard_bytes=(
                            max_shard_bytes if payload_mode == "repack" else None
                        ),
                        copy_payloads=payload_mode == "repack",
                    )
                    write_json(
                        root / "fragment.json",
                        {
                            "dataset_id": first_dataset_id,
                            "split": first_split,
                            "fragment_id": fragment_id,
                            "sample_count": len(indexes),
                            "sample_indexes": indexes,
                        },
                    )
                    return root

                replace_dir(target, write)
            _pack_diagnostic(
                write_info,
                "materialization pack index spool finished",
                event="materialization_pack_index_spool_finished",
                fields={
                    "retained_index_count": retained_indexes,
                    "fragment_count": len(paths),
                    "retention_backend": "sqlite_tempfile",
                    "retention_bounded": True,
                    "memory_retention_bounded": True,
                    "disk_retention_bounded": False,
                    "process_max_rss_bytes": _pack_rss(),
                },
            )
        except BaseException as error:
            _pack_diagnostic(
                write_warning,
                "materialization pack index spool failed",
                event="materialization_pack_index_spool_error",
                fields={
                    "retained_index_count": retained_indexes,
                    "fragment_count": len(paths),
                    "retention_backend": "sqlite_tempfile",
                    "retention_bounded": True,
                    "memory_retention_bounded": True,
                    "disk_retention_bounded": False,
                    "error_type": type(error).__name__[:128],
                    "process_max_rss_bytes": _pack_rss(),
                },
            )
            raise
        finally:
            try:
                connection.close()
            except BaseException as close_error:
                _pack_diagnostic(
                    write_warning,
                    "materialization pack index spool cleanup failed",
                    event="materialization_pack_index_spool_cleanup_error",
                    fields={
                        "retention_backend": "sqlite_tempfile",
                        "retention_bounded": True,
                        "memory_retention_bounded": True,
                        "disk_retention_bounded": False,
                        "error_type": type(close_error).__name__[:128],
                        "process_max_rss_bytes": _pack_rss(),
                    },
                )

    resume = source_root / "resume.json"
    if resume.is_file():
        target = output_root / "resume.json"
        create_file(target)
        shutil.copyfile(resume, target)
    return output_root


def _pack_fixed_fragments_to(
    output_root: Path,
    source_root: Path,
    *,
    fragment_samples: int,
    max_shard_samples: int | None,
    max_shard_bytes: int | None,
    cache_permissions: WritePermissions | None,
    shard_policy_explicit: bool,
) -> Path:
    """Create or incrementally repack a fixed-prefix fragment root."""

    layout = read_fragment_layout(source_root)
    requested_pack_policy = _fixed_pack_policy(max_shard_samples, max_shard_bytes)
    if layout is None:
        pack_policy = requested_pack_policy
        paths = fragment_paths(source_root)
        _pack_path_limit(len(paths), context="fixed pack source paths")
        if not paths:
            raise ValueError(f"No materialization fragments found: {source_root}")
        (
            dataset_id,
            split,
            provenance,
            inventory,
        ) = _validate_fragment_sources(paths, temporary_root=output_root.parent)
        try:
            _validate_dense_indexes(inventory)
            total = inventory.total_count()
            names = _write_fixed_partition(
                output_root,
                inventory,
                dataset_id=dataset_id,
                split=split,
                provenance=provenance,
                start=0,
                stop=total,
                fragment_samples=fragment_samples,
                max_shard_samples=max_shard_samples,
                max_shard_bytes=max_shard_bytes,
                cache_permissions=cache_permissions,
            )
            _write_fixed_layout(
                output_root,
                fragment_samples=fragment_samples,
                sample_count=total,
                fixed_fragments=names,
                pack_policy=pack_policy,
            )
        finally:
            inventory.close()
        _copy_resume(source_root, output_root)
        return output_root

    _validate_fixed_layout_sources(source_root, layout)
    old_size = _layout_fragment_samples(layout)
    old_pack_policy = _layout_pack_policy(layout)
    # An omitted shard override means "keep the physical policy already used
    # by this fixed root".  This matters for incremental tail packing: using
    # the default merely because the caller did not repeat a custom policy
    # would needlessly rewrite the entire fixed prefix.  Legacy roots without
    # the sidecar used the historical default, so the requested default is
    # still the right effective policy in that case.
    pack_policy = (
        old_pack_policy
        if old_pack_policy is not None and not shard_policy_explicit
        else requested_pack_policy
    )
    policy_changed = (
        old_pack_policy != pack_policy
        if old_pack_policy is not None
        else shard_policy_explicit
    )
    if old_size != fragment_samples or policy_changed:
        reason = (
            f"fragment_samples={old_size} to {fragment_samples}"
            if old_size != fragment_samples
            else "a different payload shard policy"
        )
        warnings.warn(
            "Repartitioning packed materialization fragments from "
            f"{reason}; the existing "
            "fixed prefix will be rewritten.",
            RuntimeWarning,
            stacklevel=3,
        )
        paths = fragment_paths(source_root)
        _pack_path_limit(len(paths), context="fixed pack repartition source paths")
        (
            dataset_id,
            split,
            provenance,
            inventory,
        ) = _validate_fragment_sources(paths, temporary_root=output_root.parent)
        try:
            _validate_dense_indexes(inventory)
            total = inventory.total_count()
            names = _write_fixed_partition(
                output_root,
                inventory,
                dataset_id=dataset_id,
                split=split,
                provenance=provenance,
                start=0,
                stop=total,
                fragment_samples=fragment_samples,
                max_shard_samples=max_shard_samples,
                max_shard_bytes=max_shard_bytes,
                cache_permissions=cache_permissions,
            )
            _write_fixed_layout(
                output_root,
                fragment_samples=fragment_samples,
                sample_count=total,
                fixed_fragments=names,
                pack_policy=pack_policy,
            )
        finally:
            inventory.close()
        _copy_resume(source_root, output_root)
        return output_root

    fixed_names = _layout_fixed_fragments(layout)
    _pack_path_limit(len(fixed_names), context="fixed layout fragment paths")
    for name in fixed_names:
        path = source_root / name
        if not path.is_dir():
            raise ValueError(f"Fixed fragment listed by layout is missing: {path}")
    old_count = _layout_sample_count(layout)
    old_tail_count = _layout_tail_count(layout)
    tail_name = _layout_tail_fragment(layout)
    end = old_count
    inventory: _FixedSourceInventory | None = None
    complete_names = fixed_names if old_tail_count == 0 else fixed_names[:-1]
    for name in complete_names:
        _copy_tree(source_root / name, output_root / name)

    delta_paths = fragment_paths(source_root, include_fixed=False)
    if old_tail_count:
        if tail_name is None:
            raise ValueError("Fixed layout tail_count requires tail_fragment.")
        tail_path = source_root / tail_name
        _pack_path_limit(
            len(delta_paths) + 1,
            context="fixed incremental source paths",
        )
        delta_paths = (tail_path, *delta_paths)
        start = old_count - old_tail_count
    else:
        start = old_count

    if delta_paths:
        (
            dataset_id,
            split,
            provenance,
            inventory,
        ) = _validate_fragment_sources(
            delta_paths,
            temporary_root=output_root.parent,
        )
        try:
            _validate_dense_indexes(inventory, start=start)
            end = inventory.max_index() + 1
            names = _write_fixed_partition(
                output_root,
                inventory,
                dataset_id=dataset_id,
                split=split,
                provenance=provenance,
                start=start,
                stop=end,
                fragment_samples=fragment_samples,
                max_shard_samples=max_shard_samples,
                max_shard_bytes=max_shard_bytes,
                cache_permissions=cache_permissions,
            )
        finally:
            inventory.close()
    else:
        if old_tail_count:
            # No new samples: retain the existing short tail verbatim.  It is
            # still a valid fixed layout and must not disappear from the new
            # atomically published root.
            if tail_name is None:
                raise ValueError("Fixed layout tail_count requires tail_fragment.")
            _copy_tree(source_root / tail_name, output_root / tail_name)
            complete_names = fixed_names
        names = ()

    fixed_output = tuple((*complete_names, *names))
    total = old_count if not names else max(old_count, end)
    _write_fixed_layout(
        output_root,
        fragment_samples=fragment_samples,
        sample_count=total,
        fixed_fragments=fixed_output,
        pack_policy=pack_policy,
    )
    _copy_resume(source_root, output_root)
    return output_root


def _validate_fragment_layout(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("layout must be a string.")
    if value not in {"auto", "variable", "fixed"}:
        raise ValueError("layout must be 'auto', 'variable', or 'fixed'.")
    return value


def _layout_integer(layout: Mapping[str, object], name: str) -> int:
    value = layout.get(name)
    if type(value) is not int or value < 0:
        raise ValueError(f"Fixed fragment layout {name} must be non-negative.")
    return value


def _layout_fragment_samples(layout: Mapping[str, object] | None) -> int:
    if layout is None:
        raise ValueError("Fixed fragment layout metadata is missing.")
    value = _layout_integer(layout, "fragment_samples")
    if value == 0:
        raise ValueError("Fixed fragment layout fragment_samples must be positive.")
    return value


def _layout_sample_count(layout: Mapping[str, object]) -> int:
    return _layout_integer(layout, "sample_count")


def _layout_tail_count(layout: Mapping[str, object]) -> int:
    return _layout_integer(layout, "tail_count")


def _layout_fixed_fragments(layout: Mapping[str, object]) -> tuple[str, ...]:
    raw = layout.get("fixed_fragments")
    if not isinstance(raw, list) or any(not isinstance(name, str) for name in raw):
        raise ValueError("Fixed fragment layout fixed_fragments must be a list.")
    return tuple(raw)


def _layout_tail_fragment(layout: Mapping[str, object]) -> str | None:
    raw = layout.get("tail_fragment")
    if raw is not None and not isinstance(raw, str):
        raise ValueError(
            "Fixed fragment layout tail_fragment must be a string or null."
        )
    return raw


def _fixed_pack_policy(
    max_shard_samples: int | None,
    max_shard_bytes: int | None,
) -> dict[str, int | None]:
    return {
        "max_shard_samples": max_shard_samples or DEFAULT_MAX_SHARD_SAMPLES,
        "max_shard_bytes": max_shard_bytes,
    }


def _layout_pack_policy(
    layout: Mapping[str, object],
) -> dict[str, int | None] | None:
    raw = layout.get("pack_policy")
    if raw is None:
        # Legacy packed roots did not record physical shard policy. Their
        # historical no-override path used DEFAULT_MAX_SHARD_SAMPLES.
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("Fixed fragment layout pack_policy must be a mapping.")
    samples = raw.get("max_shard_samples")
    size = raw.get("max_shard_bytes")
    if type(samples) is not int or samples <= 0:
        raise ValueError("Fixed fragment layout max_shard_samples must be positive.")
    if size is not None and (type(size) is not int or size <= 0):
        raise ValueError(
            "Fixed fragment layout max_shard_bytes must be positive or null."
        )
    return {
        "max_shard_samples": samples,
        "max_shard_bytes": cast(int | None, size),
    }


def _validate_fixed_layout_sources(
    root: Path,
    layout: Mapping[str, object],
) -> None:
    """Validate fixed fragment directories at the explicit pack boundary."""

    names = _layout_fixed_fragments(layout)
    size = _layout_fragment_samples(layout)
    total = _layout_sample_count(layout)
    listed = set(names)
    identity: tuple[str, str | None, Mapping[str, str]] | None = None
    for ordinal, name in enumerate(names):
        path = root / name
        if not path.is_dir():
            raise ValueError(f"Fixed fragment listed by layout is missing: {path}")
        metadata = fragment_metadata(path)
        if "sample_indexes" in metadata:
            raise ValueError(
                "Fixed fragment metadata must use sample_start/sample_count "
                f"instead of sample_indexes: {path}"
            )
        expected_start = ordinal * size
        expected_count = min(size, total - expected_start)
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
        current_identity = _fragment_identity(path)
        if identity is None:
            identity = current_identity
        elif current_identity != identity:
            raise ValueError(
                f"Fixed fragment {path} identity does not match the first fragment."
            )
        if metadata.get("dataset_id") != current_identity[0]:
            raise ValueError(
                f"Fixed fragment metadata dataset_id does not match its store: {path}"
            )
        if metadata.get("split") != current_identity[1]:
            raise ValueError(
                f"Fixed fragment metadata split does not match its store: {path}"
            )
    for path in root.iterdir():
        if path.is_dir() and path.name.startswith("fixed-") and path.name not in listed:
            raise ValueError(f"Fixed fragment is not listed by layout metadata: {path}")


def _validate_fragment_sources(
    paths: Sequence[Path],
    *,
    temporary_root: Path | None = None,
) -> tuple[
    str,
    str | None,
    Mapping[str, str],
    _FixedSourceInventory,
]:
    _pack_path_limit(len(paths), context="fixed pack source paths")
    if not paths:
        raise ValueError("At least one materialization fragment is required.")
    if temporary_root is None:
        temporary_root = paths[0].parent
    first_dataset_id, first_split, first_provenance = _fragment_identity(paths[0])
    inventory = _FixedSourceInventory(temporary_root)
    _pack_diagnostic(
        write_info,
        "fixed materialization pack index spool started",
        event="materialization_pack_fixed_index_spool_started",
        fields={
            "retention_backend": "sqlite_tempfile",
            "retention_bounded": True,
            "memory_retention_bounded": True,
            "disk_retention_bounded": False,
            "fragment_count": len(paths),
            "process_max_rss_bytes": _pack_rss(),
        },
    )
    try:
        retained_indexes = 0
        next_report = _PACK_INDEX_SPOOL_COMMIT_INTERVAL
        for ordinal, path in enumerate(paths):
            dataset_id, split, provenance = _fragment_identity(path)
            if (dataset_id, split, provenance) != (
                first_dataset_id,
                first_split,
                first_provenance,
            ):
                raise ValueError(
                    f"Fragment {path} identity does not match the first fragment."
                )
            indexes = read_fragment_indexes(
                path,
                dataset_id=dataset_id,
                split=split,
            )
            previous: int | None = None
            for index in indexes:
                if index < 0:
                    raise ValueError(
                        "Materialization fragment indexes must be non-negative."
                    )
                if previous is not None and index <= previous:
                    raise ValueError(
                        f"Fragment {path} indexes must be strictly increasing."
                    )
                previous = index
            inventory.add(ordinal, path, indexes)
            retained_indexes += len(indexes)
            if retained_indexes >= next_report:
                _pack_diagnostic(
                    write_info,
                    "fixed materialization pack index spool growth",
                    event="materialization_pack_fixed_index_spool_growth",
                    fields={
                        "retained_index_count": retained_indexes,
                        "fragment_count": len(paths),
                        "retention_backend": "sqlite_tempfile",
                        "retention_bounded": True,
                        "memory_retention_bounded": True,
                        "disk_retention_bounded": False,
                        "process_max_rss_bytes": _pack_rss(),
                    },
                )
                next_report = max(next_report * 4, retained_indexes + 1)
        inventory.finish()
        _pack_diagnostic(
            write_info,
            "fixed materialization pack index spool finished",
            event="materialization_pack_fixed_index_spool_finished",
            fields={
                "retained_index_count": inventory.total_count(),
                "fragment_count": len(paths),
                "retention_backend": "sqlite_tempfile",
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": False,
                "process_max_rss_bytes": _pack_rss(),
            },
        )
    except BaseException as error:
        _pack_diagnostic(
            write_warning,
            "fixed materialization pack index spool failed",
            event="materialization_pack_fixed_index_spool_error",
            fields={
                "fragment_count": len(paths),
                "retention_backend": "sqlite_tempfile",
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": False,
                "error_type": type(error).__name__[:128],
                "process_max_rss_bytes": _pack_rss(),
            },
        )
        inventory.close()
        raise
    return first_dataset_id, first_split, first_provenance, inventory


def _validate_dense_indexes(
    indexes: Iterable[Sequence[int]] | _FixedSourceInventory | object,
    *,
    start: int = 0,
) -> int:
    expected = start
    if isinstance(indexes, _FixedSourceInventory):
        merged: Iterable[int] = indexes.iter_indexes_sorted()
    else:
        values = (iter(value) for value in indexes)  # type: ignore[union-attr]
        heap: list[tuple[int, int, Iterator[int]]] = []
        for ordinal, stream in enumerate(values):
            try:
                heappush(heap, (next(stream), ordinal, stream))
            except StopIteration:
                continue

        def merged_values() -> Iterator[int]:
            while heap:
                index, ordinal, stream = heappop(heap)
                yield index
                try:
                    heappush(heap, (next(stream), ordinal, stream))
                except StopIteration:
                    pass

        merged = merged_values()
    for index in merged:
        if index != expected:
            if index < expected:
                raise ValueError(f"Duplicate materialization fragment index {index}.")
            raise ValueError(
                f"Fixed fragment coverage has a gap before sample index {expected}."
            )
        expected += 1
    return expected


def _fixed_fragment_name(start: int, stop: int) -> str:
    return f"fixed-{start:012d}-{stop:012d}"


def _write_fixed_partition(
    output_root: Path,
    indexes_by_path: _FixedSourceInventory,
    *,
    dataset_id: str,
    split: str | None,
    provenance: Mapping[str, str],
    start: int,
    stop: int,
    fragment_samples: int,
    max_shard_samples: int | None,
    max_shard_bytes: int | None,
    cache_permissions: WritePermissions | None,
) -> tuple[str, ...]:
    if stop < start:
        raise ValueError("Fixed fragment stop must not precede start.")
    names: list[str] = []
    for chunk_start in range(start, stop, fragment_samples):
        chunk_stop = min(stop, chunk_start + fragment_samples)
        name = _fixed_fragment_name(chunk_start, chunk_stop)
        target = output_root / name
        chunk_paths = indexes_by_path.paths_for_range(chunk_start, chunk_stop)
        if not chunk_paths:
            raise ValueError(
                f"No source fragment covers fixed range [{chunk_start}, {chunk_stop})."
            )
        has_fixed_source = any(
            "sample_start" in fragment_metadata(path) for path in chunk_paths
        )

        def write(root: Path) -> Path:
            if has_fixed_source:
                _write_fixed_chunk_from_samples(
                    root,
                    chunk_paths,
                    indexes_by_path,
                    dataset_id=dataset_id,
                    split=split,
                    provenance=provenance,
                    start=chunk_start,
                    stop=chunk_stop,
                    max_shard_samples=max_shard_samples,
                    max_shard_bytes=max_shard_bytes,
                    cache_permissions=cache_permissions,
                )
            else:
                commit_store_roots(
                    root,
                    chunk_paths,
                    dataset_id=dataset_id,
                    split=split,
                    provenance=provenance,
                    dense=True,
                    expected_sample_count=chunk_stop - chunk_start,
                    sample_start=chunk_start,
                    max_shard_samples=max_shard_samples or DEFAULT_MAX_SHARD_SAMPLES,
                    max_shard_bytes=max_shard_bytes,
                    copy_payloads=True,
                )
            write_json(
                root / "fragment.json",
                {
                    "dataset_id": dataset_id,
                    "split": split,
                    "fragment_id": name,
                    "sample_start": chunk_start,
                    "sample_count": chunk_stop - chunk_start,
                },
            )
            return root

        replace_dir(target, write)
        names.append(name)
    return tuple(names)


def _write_fixed_chunk_from_samples(
    root: Path,
    paths: Sequence[Path],
    indexes_by_path: _FixedSourceInventory,
    *,
    dataset_id: str,
    split: str | None,
    provenance: Mapping[str, str],
    start: int,
    stop: int,
    max_shard_samples: int | None,
    max_shard_bytes: int | None,
    cache_permissions: WritePermissions | None,
) -> None:
    """Raw-merge a range containing local fixed stores and global deltas."""

    del indexes_by_path, cache_permissions
    slices: list[StoreSlice] = []
    for path in paths:
        metadata = fragment_metadata(path)
        offset_value = metadata.get("sample_start", 0)
        if type(offset_value) is not int or offset_value < 0:
            raise ValueError(
                f"Fixed fragment {path} sample_start must be non-negative."
            )
        slices.append(StoreSlice(path, sample_index_offset=offset_value))
    commit_store_slices(
        root,
        slices,
        dataset_id=dataset_id,
        split=split,
        provenance=provenance,
        dense=True,
        expected_sample_count=stop - start,
        sample_start=start,
        max_shard_samples=max_shard_samples or DEFAULT_MAX_SHARD_SAMPLES,
        max_shard_bytes=max_shard_bytes,
        copy_payloads=True,
    )


def _write_fixed_layout(
    root: Path,
    *,
    fragment_samples: int,
    sample_count: int,
    fixed_fragments: Sequence[str],
    pack_policy: Mapping[str, int | None],
) -> None:
    tail_count = sample_count % fragment_samples
    expected_count = (sample_count + fragment_samples - 1) // fragment_samples
    if len(fixed_fragments) != expected_count:
        raise ValueError("Fixed fragment count does not match sample_count.")
    write_json(
        fragment_layout_path(root),
        {
            "schema_version": FRAGMENT_LAYOUT_SCHEMA_VERSION,
            "mode": "fixed",
            "fragment_samples": fragment_samples,
            "sample_count": sample_count,
            "tail_count": tail_count,
            "fixed_fragments": list(fixed_fragments),
            "tail_fragment": (
                fixed_fragments[-1] if tail_count and fixed_fragments else None
            ),
            "pack_policy": dict(pack_policy),
        },
    )


def _copy_resume(source_root: Path, output_root: Path) -> None:
    resume = source_root / "resume.json"
    if resume.is_file():
        target = output_root / "resume.json"
        create_file(target)
        shutil.copyfile(resume, target)


def _copy_tree(source: Path, target: Path) -> None:
    if not source.is_dir():
        raise ValueError(f"Packed source is not a directory: {source}")
    if target.exists():
        raise ValueError(f"Duplicate fixed fragment output: {target}")
    make_directory(target, parents=True)
    for child in source.iterdir():
        destination = target / child.name
        if child.is_dir():
            _copy_tree(child, destination)
            continue
        if active_permissions() is not None:
            create_file(destination)
            shutil.copyfile(child, destination)
            continue
        try:
            os.link(child, destination)
        except OSError:
            shutil.copy2(child, destination)

    if (source / "metadata" / "store.json").is_file():
        manifest = read_store_manifest(source)
        reader = open_store(source, manifest.dataset_id, manifest.sample_count)
        reader.close()
        bind_store(target, manifest.dataset_id, manifest.sample_count)


def _prepare_segment_staging(
    output: Path,
    source: Path,
    catalog: SegmentCatalog,
    policy: _SegmentPackPolicy,
    base: Path | None,
    base_catalog: SegmentCatalog | None,
) -> Path:
    """Bind staging to one immutable catalog snapshot and packing policy."""

    validate_empty_target(output)

    def snapshot(root: Path, value: SegmentCatalog) -> dict[str, object]:
        stat = root.stat()
        state = root / _PACK_STATE_FILENAME
        return {
            "root": str(root),
            "inode": stat.st_ino,
            "catalog": asdict(value),
            "pack_state": read_json(state) if state.is_file() else None,
        }

    permissions = active_permissions()
    request = {
        "schema_version": _PACK_STAGING_SCHEMA_VERSION,
        "source": snapshot(source, catalog),
        "base": (
            None
            if base is None or base_catalog is None
            else snapshot(base, base_catalog)
        ),
        "output": str(output),
        "policy": _segment_pack_policy_dict(policy),
        "permissions": None if permissions is None else permissions.to_dict(),
    }
    encoded = json.dumps(request, sort_keys=True, separators=(",", ":"))
    request = json.loads(encoded)
    digest = hashlib.sha256(encoded.encode()).hexdigest()
    root = output.parent / f".{output.name}.pack-{digest}.tmp"
    header = root / "pack-staging.json"
    if header.is_file():
        if read_json(header) != request:
            raise ValueError(f"Segment pack staging identity mismatch: {root}")
    else:
        if root.exists():
            # Atomic header replacement may itself have been interrupted.
            # No groups are written before this header is durable.
            for orphan in root.glob(".pack-staging.json.*.tmp"):
                orphan.unlink()
            if any(root.iterdir()):
                raise ValueError(
                    f"Segment pack staging has no valid checkpoint header: {root}"
                )
        make_directory(root, parents=True, exist_ok=True)
        write_json(header, request)
        fsync_directory(root.parent)
    write_info(
        "store.pack",
        "segment pack staging selected",
        event="segment_pack_staging",
        fields={"staging": str(root), "output": str(output)},
    )
    return root


def _scan_segment_files(root: Path, *, sync: bool = False) -> str:
    """Fingerprint closed group files without rereading large payloads.

    Segment stores are immutable. File identity, size and mtime detect missing,
    replaced or modified staged files; this is not a payload checksum audit.
    """

    digest = hashlib.sha256()

    def read_error(error: OSError) -> None:
        raise error

    for directory, directories, files in os.walk(root, onerror=read_error):
        directories.sort()
        for name in sorted(files):
            path = Path(directory) / name
            if sync:
                with path.open("rb") as handle:
                    os.fsync(handle.fileno())
            stat = path.stat()
            value = (
                str(path.relative_to(root)),
                stat.st_ino,
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_mode,
            )
            digest.update(json.dumps(value, separators=(",", ":")).encode() + b"\n")
        if sync:
            fsync_directory(Path(directory))
    return digest.hexdigest()


def _checkpoint_segment(
    output: Path, entry: SegmentEntry, write: Callable[[Path], object]
) -> None:
    """Acknowledge one complete group; never adopt an unacknowledged directory."""

    target = output / entry.store_path
    checkpoint = output / _PACK_PROGRESS_DIRNAME / f"{entry.revision:08d}.json"
    expected = {"schema_version": _PACK_STAGING_SCHEMA_VERSION, "entry": asdict(entry)}
    if checkpoint.is_file():
        saved = read_json(checkpoint)
        if (
            not isinstance(saved, dict)
            or saved != {**expected, "files_digest": saved.get("files_digest")}
            or not isinstance(saved.get("files_digest"), str)
        ):
            raise ValueError(f"Invalid segment pack checkpoint: {checkpoint}")
        if not target.is_dir() or _scan_segment_files(target) != saved["files_digest"]:
            raise ValueError(f"Checkpointed segment files changed: {target}")
        write_info(
            "store.pack",
            "reusing checkpointed segment",
            event="segment_pack_group_reused",
            fields={"revision": entry.revision, "sample_count": entry.sample_count},
        )
        return
    # A crash can leave either a published group awaiting its checkpoint or
    # the commit helper's random temporary directory. Only this group is redone.
    if target.exists():
        cleanup_dir(target)
    for orphan in target.parent.glob(f".{target.name}.*.tmp"):
        cleanup_dir(orphan)
    write(target)
    files_digest = _scan_segment_files(target, sync=True)
    fsync_directory(target.parent)
    write_json(checkpoint, {**expected, "files_digest": files_digest})
    fsync_directory(output)
    write_info(
        "store.pack",
        "checkpointed segment",
        event="segment_pack_group_completed",
        fields={"revision": entry.revision, "sample_count": entry.sample_count},
    )


def _pack_segments_to(
    output_root: Path,
    source_root: Path,
    catalog: SegmentCatalog,
    *,
    policy: _SegmentPackPolicy,
    cache_permissions: WritePermissions | None,
    base_root: Path | None = None,
    base_catalog: SegmentCatalog | None = None,
) -> Path:
    del cache_permissions  # Raw store merging never materializes decoded cache files.
    if base_root is not None:
        if base_catalog is None:
            raise ValueError("A base catalog is required when base_root is provided.")
        return _pack_segments_from_base(
            output_root,
            source_root,
            catalog,
            base_root=base_root,
            base_catalog=base_catalog,
            policy=policy,
        )
    previous_state = _read_segment_pack_state(source_root, catalog)
    reusable_state = (
        previous_state
        if previous_state is not None and previous_state.policy == policy
        else None
    )
    segments_root = output_root / "segments"
    make_directory(segments_root, parents=True, exist_ok=True)
    output_entries: list[SegmentEntry] = []
    state_entries: list[_PackedSegmentEntry] = []

    reusable_count = 0
    if reusable_state is not None:
        reusable_count = len(reusable_state.entries)
        if reusable_state.open_tail and len(catalog.entries) > reusable_count:
            reusable_count -= 1
    elif previous_state is None:
        # The first pack implementation did not persist a sidecar. Its output
        # shards used the bare ``000000.tar`` namespace, while producer-created
        # segment stores use a source/part prefix.  That durable distinction
        # lets us retain a legacy packed prefix when new materialization
        # segments have since been appended to the same catalog.
        reusable_count = _legacy_packed_prefix_count(source_root, catalog)
    # Existing packed entries are immutable and already have their own catalog
    # validation boundary. Validate only the suffix that will actually be
    # merged; a legacy packed prefix may contain millions of rows and must not
    # be walked merely to append a few new producer segments.
    validation_start = reusable_count
    if reusable_count == 0 and reusable_state is None:
        _validate_segment_catalog_stores(source_root, catalog)
    elif validation_start < len(catalog.entries):
        _validate_segment_entries(
            source_root,
            catalog,
            catalog.entries[validation_start:],
        )
    for ordinal in range(reusable_count):
        entry = catalog.entries[ordinal]
        _checkpoint_segment(
            output_root,
            entry,
            lambda target: _copy_tree(source_root / entry.store_path, target),
        )
        output_entries.append(entry)
        state_entries.append(
            reusable_state.entries[ordinal]
            if reusable_state is not None
            else _PackedSegmentEntry(
                entry.start,
                entry.sample_count,
                policy.group_size,
            )
        )

    units: list[_SegmentPackUnit] = []
    for ordinal in range(reusable_count, len(catalog.entries)):
        source_entries = 1
        if previous_state is not None and ordinal < len(previous_state.entries):
            source_entries = previous_state.entries[ordinal].source_entries
        units.append(
            _SegmentPackUnit(source_root, catalog.entries[ordinal], source_entries)
        )

    return _pack_segment_units_to(
        output_root,
        catalog,
        metadata_source=source_root,
        policy=policy,
        units=units,
        output_entries=output_entries,
        state_entries=state_entries,
    )


def _pack_segment_units_to(
    output_root: Path,
    catalog: SegmentCatalog,
    *,
    metadata_source: Path,
    policy: _SegmentPackPolicy,
    units: Sequence[_SegmentPackUnit],
    output_entries: list[SegmentEntry] | None = None,
    state_entries: list[_PackedSegmentEntry] | None = None,
) -> Path:
    """Write packed segment groups from roots that share one identity."""

    output_entries = [] if output_entries is None else output_entries
    state_entries = [] if state_entries is None else state_entries
    segments_root = output_root / "segments"
    make_directory(segments_root, parents=True, exist_ok=True)

    for group in _segment_pack_groups(units, policy):
        revision = len(output_entries)
        group_start = group[0].entry.start
        group_stop = group[-1].entry.stop
        relative = f"segments/{revision:08d}-{group_start:012d}-{group_stop:012d}"
        slices: list[StoreSlice] = []
        local_offset = 0
        for source_ordinal, unit in enumerate(group):
            slices.append(
                StoreSlice(
                    unit.root / unit.entry.store_path,
                    sample_index_offset=local_offset,
                    shard_prefix=f"source-{source_ordinal:08d}-",
                )
            )
            local_offset += unit.entry.sample_count
        entry = SegmentEntry(revision, group_start, group_stop - group_start, relative)
        _checkpoint_segment(
            output_root,
            entry,
            lambda target: commit_store_slices(
                target,
                slices,
                dataset_id=catalog.dataset_id,
                split=catalog.split,
                provenance=catalog.provenance,
                dense=True,
                expected_sample_count=group_stop - group_start,
                max_shard_samples=(
                    policy.max_shard_samples
                    if policy.payload_mode == "repack"
                    else None
                ),
                max_shard_bytes=(
                    policy.max_shard_bytes if policy.payload_mode == "repack" else None
                ),
                copy_payloads=policy.payload_mode == "repack",
            ),
        )
        output_entries.append(entry)
        state_entries.append(
            _PackedSegmentEntry(
                start=group_start,
                sample_count=group_stop - group_start,
                source_entries=sum(item.source_entries for item in group),
            )
        )
    metadata_path = None
    if catalog.metadata_path is not None:
        snapshot = metadata_source / catalog.metadata_path
        reader = MetadataCatalog(snapshot.parent, snapshot=snapshot.name)
        try:
            writer = MetadataCatalogWriter.fork(
                output_root / "metadata" / uuid4().hex, reader
            )
            try:
                if catalog.sealed:
                    writer.seal()
                metadata_path = str(writer.snapshot().relative_to(output_root))
            finally:
                writer.close()
        finally:
            reader.close()
    write_catalog(
        output_root,
        SegmentCatalog(
            dataset_id=catalog.dataset_id,
            split=catalog.split,
            provenance=normalize_provenance(catalog.provenance),
            entries=tuple(output_entries),
            sealed=catalog.sealed,
            metadata_path=metadata_path,
        ),
    )
    open_tail = False
    if state_entries and not catalog.sealed:
        tail = state_entries[-1]
        open_tail = tail.source_entries < policy.group_size and (
            policy.target_segment_samples is None
            or tail.sample_count < policy.target_segment_samples
        )
    _write_segment_pack_state(
        output_root,
        catalog,
        _SegmentPackState(policy, tuple(state_entries), open_tail),
    )
    # Keep a free coordination file in the new root so a later producer can
    # resume without creating it during its first lock acquisition.  The flag
    # asks that first resume to verify the packed prefix's physical lengths.
    touch(producer_lock_path(output_root))
    mark_packed_prefix_for_validation(output_root)
    return output_root


def _pack_segments_from_base(
    output_root: Path,
    source_root: Path,
    catalog: SegmentCatalog,
    *,
    base_root: Path,
    base_catalog: SegmentCatalog,
    policy: _SegmentPackPolicy,
) -> Path:
    """Extend an earlier packed root with the source catalog suffix.

    ``source_root`` may still contain the complete pre-pack segment history.
    The base watermark therefore selects the suffix before any source-store
    validation or payload work.  Existing base stores are copied or linked as
    immutable entries; only an open base tail and the selected suffix enter the
    new grouping pass.
    """

    _validate_catalog_identity(catalog, base_catalog)
    base_count = base_catalog.sample_count
    delta_entries = _catalog_suffix_entries(catalog, base_count)
    if delta_entries:
        _validate_segment_entries(source_root, catalog, delta_entries)

    previous_state = _read_segment_pack_state(base_root, base_catalog)
    reusable_state = (
        previous_state
        if (
            previous_state is not None
            and len(previous_state.entries) == len(base_catalog.entries)
            and previous_state.policy == policy
        )
        else None
    )
    output_entries: list[SegmentEntry] = []
    state_entries: list[_PackedSegmentEntry] = []
    units: list[_SegmentPackUnit] = []

    if reusable_state is not None:
        reusable_count = len(reusable_state.entries)
        if reusable_state.open_tail and delta_entries:
            reusable_count -= 1
        for ordinal in range(reusable_count):
            entry = base_catalog.entries[ordinal]
            _checkpoint_segment(
                output_root,
                entry,
                lambda target: _copy_tree(base_root / entry.store_path, target),
            )
            output_entries.append(entry)
            state_entries.append(reusable_state.entries[ordinal])
        if reusable_state.open_tail and delta_entries:
            tail_ordinal = reusable_count
            tail_entry = base_catalog.entries[tail_ordinal]
            units.append(
                _SegmentPackUnit(
                    base_root,
                    tail_entry,
                    reusable_state.entries[tail_ordinal].source_entries,
                )
            )
    else:
        # An explicit base is a preservation boundary.  Even if its sidecar
        # records a different policy (or is absent in a legacy root), retain
        # every base segment as-is and start the requested grouping policy at
        # the source suffix.  Mark retained entries closed in the new state so
        # a later incremental pack never regroups them accidentally.
        for entry in base_catalog.entries:
            _checkpoint_segment(
                output_root,
                entry,
                lambda target: _copy_tree(base_root / entry.store_path, target),
            )
            output_entries.append(entry)
            state_entries.append(
                _PackedSegmentEntry(entry.start, entry.sample_count, policy.group_size)
            )

    units.extend(_SegmentPackUnit(source_root, entry, 1) for entry in delta_entries)
    return _pack_segment_units_to(
        output_root,
        catalog,
        metadata_source=source_root,
        policy=policy,
        units=units,
        output_entries=output_entries,
        state_entries=state_entries,
    )


def _catalog_suffix_entries(
    catalog: SegmentCatalog,
    start: int,
) -> tuple[SegmentEntry, ...]:
    """Return entries at or after ``start`` and require dense coverage."""

    suffix = tuple(entry for entry in catalog.entries if entry.start >= start)
    for entry in catalog.entries:
        if entry.start < start and entry.stop > start:
            raise ValueError(
                "Base watermark intersects a source segment; pack the source "
                "with a matching segment boundary first."
            )
    if suffix:
        if suffix[0].start != start:
            raise ValueError(
                f"Source catalog has a gap after the base watermark {start}."
            )
        expected = start
        for entry in suffix:
            if entry.start != expected:
                raise ValueError(
                    f"Source catalog has a gap before sample index {expected}."
                )
            expected = entry.stop
    elif catalog.sample_count > start:
        raise ValueError(f"Source catalog has no suffix after base watermark {start}.")
    return suffix


def _validate_catalog_identity(
    source: SegmentCatalog,
    base: SegmentCatalog,
) -> None:
    if (
        source.dataset_id != base.dataset_id
        or source.split != base.split
        or normalize_provenance(source.provenance)
        != normalize_provenance(base.provenance)
    ):
        raise ValueError("Base and source segment catalogs have different identities.")
    if base.sample_count > source.sample_count:
        raise ValueError(
            "Base catalog extends beyond the source catalog; cannot append a suffix."
        )


def _load_pack_catalog(source_root: Path) -> SegmentCatalog:
    raw = read_json(source_root / "catalog.json")
    if not isinstance(raw, Mapping):
        raise ValueError("Materialization catalog must be a mapping.")
    dataset_id = raw.get("dataset_id")
    split = raw.get("split")
    provenance = raw.get("provenance")
    if not isinstance(dataset_id, str) or not dataset_id:
        raise ValueError("Materialization catalog dataset_id must be non-empty.")
    if split is not None and not isinstance(split, str):
        raise ValueError("Materialization catalog split must be a string or None.")
    if not isinstance(provenance, Mapping):
        raise ValueError("Materialization catalog provenance must be a mapping.")
    catalog = load_catalog(
        source_root,
        dataset_id=dataset_id,
        split=split,
        provenance=cast(Mapping[str, str], provenance),
    )
    if catalog is None:
        raise FileNotFoundError(source_root / "catalog.json")
    return catalog


def _validate_segment_catalog_stores(
    source_root: Path,
    catalog: SegmentCatalog,
) -> None:
    _validate_segment_entries(source_root, catalog, catalog.entries)


def _legacy_packed_prefix_count(
    source_root: Path,
    catalog: SegmentCatalog,
) -> int:
    """Find the contiguous prefix written by the pre-sidecar segment packer."""

    count = 0
    for entry in catalog.entries:
        store = source_root / entry.store_path
        try:
            views = read_store_views(store)
        except (FileNotFoundError, ValueError):
            break
        if not views or not _store_uses_bare_pack_shards(store, views):
            break
        count += 1
    # A root made entirely of bare-shard stores is ambiguous: it can be an
    # ordinary pre-pack source, and the old packer left no sidecar to prove
    # otherwise. Only infer a legacy packed prefix when a producer-style
    # suffix (with namespaced shards) is present. An all-bare root can still be
    # packed explicitly with ``base=...`` when that distinction is known.
    return count if count < len(catalog.entries) else 0


def _store_uses_bare_pack_shards(
    store: Path,
    views: Sequence[tuple[Role, Modality, View]],
) -> bool:
    """Recognize old pack output without opening tar payloads."""

    saw_shard = False
    for view in views:
        shards = view_shards_dir(store, view)
        if not shards.is_dir():
            return False
        tar_files = tuple(
            path
            for path in shards.iterdir()
            if path.is_file() and path.name.endswith(".tar")
        )
        if not tar_files:
            return False
        saw_shard = True
        if any(
            len(path.name) != 10
            or not path.name[:6].isdigit()
            or path.name[6:] != ".tar"
            for path in tar_files
        ):
            return False
    return saw_shard


def _validate_segment_entries(
    source_root: Path,
    catalog: SegmentCatalog,
    entries: Sequence[SegmentEntry],
) -> None:
    expected_provenance = normalize_provenance(catalog.provenance)
    for entry in entries:
        source_store = source_root / entry.store_path
        manifest = read_store_manifest(source_store, legacy_policy="reject")
        if (
            manifest.dataset_id != catalog.dataset_id
            or manifest.split != catalog.split
            or dict(manifest.provenance) != expected_provenance
        ):
            raise ValueError(
                f"Segment {source_store} identity does not match the materialization "
                "catalog."
            )
        if manifest.sample_count != entry.sample_count:
            raise ValueError(f"Segment {source_store} length does not match catalog.")
        actual = sample_manifest_row_count(source_store)
        if actual != entry.sample_count:
            raise ValueError(
                f"Segment {source_store} sample manifest row count {actual} does not "
                f"match catalog count {entry.sample_count}."
            )


def _segment_pack_groups(
    units: Sequence[_SegmentPackUnit],
    policy: _SegmentPackPolicy,
) -> Iterator[tuple[_SegmentPackUnit, ...]]:
    group: list[_SegmentPackUnit] = []
    source_entries = 0
    samples = 0
    for unit in units:
        would_exceed_entries = bool(group) and (
            source_entries + unit.source_entries > policy.group_size
        )
        would_exceed_samples = (
            bool(group)
            and policy.target_segment_samples is not None
            and samples + unit.entry.sample_count > policy.target_segment_samples
        )
        if would_exceed_entries or would_exceed_samples:
            yield tuple(group)
            group = []
            source_entries = 0
            samples = 0
        group.append(unit)
        source_entries += unit.source_entries
        samples += unit.entry.sample_count
        if source_entries >= policy.group_size or (
            policy.target_segment_samples is not None
            and samples >= policy.target_segment_samples
        ):
            yield tuple(group)
            group = []
            source_entries = 0
            samples = 0
    if group:
        yield tuple(group)


def _segment_pack_policy_dict(policy: _SegmentPackPolicy) -> dict[str, object]:
    return {
        "group_size": policy.group_size,
        "target_segment_samples": policy.target_segment_samples,
        "payload_mode": policy.payload_mode,
        "max_shard_samples": policy.max_shard_samples,
        "max_shard_bytes": policy.max_shard_bytes,
    }


def _write_segment_pack_state(
    root: Path,
    catalog: SegmentCatalog,
    state: _SegmentPackState,
) -> None:
    write_json(
        root / _PACK_STATE_FILENAME,
        {
            "schema_version": _PACK_STATE_SCHEMA_VERSION,
            "kind": "segments",
            "dataset_id": catalog.dataset_id,
            "split": catalog.split,
            "provenance": normalize_provenance(catalog.provenance),
            "policy": _segment_pack_policy_dict(state.policy),
            "entries": [
                {
                    "start": entry.start,
                    "sample_count": entry.sample_count,
                    "source_entries": entry.source_entries,
                }
                for entry in state.entries
            ],
            "open_tail": state.open_tail,
        },
    )


def _read_segment_pack_state(
    root: Path,
    catalog: SegmentCatalog,
) -> _SegmentPackState | None:
    path = root / _PACK_STATE_FILENAME
    if not path.is_file():
        # Catalogs produced by earlier versions are deliberately accepted. They
        # take the full raw-merge path once and gain a state sidecar afterward.
        return None
    raw = read_json(path)
    if not isinstance(raw, Mapping):
        raise ValueError("Segment pack state must be a mapping.")
    if raw.get("schema_version") != _PACK_STATE_SCHEMA_VERSION:
        raise ValueError("Unsupported segment pack state schema version.")
    if raw.get("kind") != "segments":
        raise ValueError("Segment pack state kind must be 'segments'.")
    if (
        raw.get("dataset_id") != catalog.dataset_id
        or raw.get("split") != catalog.split
        or raw.get("provenance") != normalize_provenance(catalog.provenance)
    ):
        raise ValueError("Segment pack state identity does not match its catalog.")
    policy_raw = raw.get("policy")
    if not isinstance(policy_raw, Mapping):
        raise ValueError("Segment pack state policy must be a mapping.")
    group_size = policy_raw.get("group_size")
    target_samples = policy_raw.get("target_segment_samples")
    payload_mode = policy_raw.get("payload_mode")
    max_samples = policy_raw.get("max_shard_samples")
    max_bytes = policy_raw.get("max_shard_bytes")
    if type(group_size) is not int or group_size <= 0:
        raise ValueError("Segment pack state group_size must be positive.")
    for name, value in (
        ("target_segment_samples", target_samples),
        ("max_shard_samples", max_samples),
        ("max_shard_bytes", max_bytes),
    ):
        if value is not None and (type(value) is not int or value <= 0):
            raise ValueError(f"Segment pack state {name} must be positive or null.")
    policy = _SegmentPackPolicy(
        group_size,
        cast(int | None, target_samples),
        _validate_payload_mode(payload_mode),
        cast(int | None, max_samples),
        cast(int | None, max_bytes),
    )
    entries_raw = raw.get("entries")
    if not isinstance(entries_raw, list):
        raise ValueError("Segment pack state entries must be a list.")
    if len(entries_raw) > len(catalog.entries):
        raise ValueError("Segment pack state exceeds its catalog prefix.")
    entries: list[_PackedSegmentEntry] = []
    for ordinal, item in enumerate(entries_raw):
        if not isinstance(item, Mapping):
            raise ValueError("Segment pack state entry must be a mapping.")
        start = item.get("start")
        count = item.get("sample_count")
        source_entries = item.get("source_entries")
        if (
            type(start) is not int
            or start < 0
            or type(count) is not int
            or count <= 0
            or type(source_entries) is not int
            or source_entries <= 0
        ):
            raise ValueError("Segment pack state entry fields are invalid.")
        catalog_entry = catalog.entries[ordinal]
        if start != catalog_entry.start or count != catalog_entry.sample_count:
            raise ValueError("Segment pack state entries do not match its catalog.")
        entries.append(_PackedSegmentEntry(start, count, source_entries))
    open_tail = raw.get("open_tail")
    if type(open_tail) is not bool:
        raise ValueError("Segment pack state open_tail must be a boolean.")
    if open_tail and not entries:
        raise ValueError("Empty segment pack state cannot have an open tail.")
    return _SegmentPackState(policy, tuple(entries), open_tail)


def _validate_payload_mode(value: object) -> PayloadPackMode:
    if not isinstance(value, str):
        raise TypeError("payload_mode must be a string.")
    if value not in {"reuse", "repack"}:
        raise ValueError("payload_mode must be 'reuse' or 'repack'.")
    return cast(PayloadPackMode, value)


def _fragment_identity(path: Path) -> tuple[str, str | None, Mapping[str, str]]:
    manifest = read_store_manifest(path, legacy_policy="reject")
    return manifest.dataset_id, manifest.split, manifest.provenance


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


__all__ = ["pack_store", "pack_materialization_segments", "pack_materializer_fragments"]
