"""Explicit packing helpers for materialization staging and segment catalogs.

Packing always writes a new root.  It never mutates an existing fragment or
catalog, which keeps active readers pinned to immutable data.
"""

from __future__ import annotations

import os
import sqlite3
import shutil
import tempfile
import warnings
from collections.abc import Iterable, Iterator, Mapping, Sequence
from heapq import heappop, heappush, merge
from pathlib import Path
from typing import cast

from ..._io.atomic import cleanup_dir, replace_dir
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
from ..jsonio import read_json, write_json
from ..paths import dataset_ready_path
from ..reader import read_store_dataset
from ..config import DEFAULT_MAX_SHARD_SAMPLES
from ...types.item import Sample
from ..part._fragments import (
    FRAGMENT_LAYOUT_SCHEMA_VERSION,
    fragment_metadata,
    fragment_layout_path,
    fragment_paths,
    read_fragment_indexes,
    read_fragment_layout,
)
from .._discovery import read_store_manifest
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


class _FixedInventoryIndexes:
    """Lazy sequence view over one fixed-pack source's SQLite index rows."""

    def __init__(self, inventory: _FixedSourceInventory, ordinal: int, count: int):
        self._inventory = inventory
        self._ordinal = ordinal
        self._count = count

    def __len__(self) -> int:
        return self._count

    def __iter__(self) -> Iterator[int]:
        cursor = self._inventory.connection.execute(
            "SELECT sample_index FROM fragment_indexes "
            "WHERE fragment_ordinal = ? ORDER BY position",
            (self._ordinal,),
        )
        try:
            for row in cursor:
                yield int(row[0])
        finally:
            try:
                cursor.close()
            except BaseException:
                pass

class _FixedSourceInventory:
    """Disk-backed source/index inventory for fixed-layout packing.

    Source paths and indexes are intentionally not retained in a Python
    mapping.  The inventory only materializes the paths intersecting the
    output range currently being written and exposes lazy per-source index
    sequences to the sample rewriter.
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
            self._connection.execute("PRAGMA temp_store=FILE")
            self._connection.execute(f"PRAGMA cache_size={-_PACK_INDEX_SPOOL_CACHE_KIB}")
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
        pending = 0
        for position, index in enumerate(indexes):
            _pack_group_index_value(index)
            self.connection.execute(
                "INSERT INTO fragment_indexes "
                "(fragment_ordinal, position, sample_index) VALUES (?, ?, ?)",
                (ordinal, position, index),
            )
            pending += 1
            if pending >= _PACK_INDEX_SPOOL_COMMIT_INTERVAL:
                self.connection.commit()
                pending = 0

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

    def indexes_for_path(self, path: Path) -> _FixedInventoryIndexes:
        row = self.connection.execute(
            "SELECT ordinal, sample_count FROM fragment_sources WHERE path = ?",
            (str(path),),
        ).fetchone()
        if row is None:
            raise KeyError(path)
        return _FixedInventoryIndexes(self, int(row[0]), int(row[1]))

    def __getitem__(self, path: Path) -> _FixedInventoryIndexes:
        return self.indexes_for_path(path)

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
    raise ValueError(
        f"{context} exceeds the supported limit of {limit} items."
    )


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
    raise ValueError(
        f"{context} exceeds the supported limit of {limit} items."
    )


def _pack_group_indexes(
    connection: sqlite3.Connection,
    start: int,
    stop: int,
) -> list[int]:
    """Read one output group's sorted indexes with a bounded heap window."""

    cursors = [
        connection.execute(
            "SELECT sample_index FROM fragment_indexes "
            "WHERE fragment_ordinal = ? ORDER BY position",
            (ordinal,),
        )
        for ordinal in range(start, stop)
    ]
    indexes: list[int] = []
    try:
        streams = (
            (int(row[0]) for row in cursor)
            for cursor in cursors
        )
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


def pack_materializer_fragments(
    source: str | Path,
    output: str | Path,
    *,
    group_size: int = 8,
    layout: str = "auto",
    fragment_samples: int | None = None,
    max_shard_samples: int | None = None,
    max_shard_bytes: int | None = None,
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

    The source is never modified unless ``cleanup_source=True``; ``output``
    must be a new or empty directory.  When source cleanup is enabled it runs
    only after the packed root has been atomically published.
    """

    group_size = positive_int("group_size", group_size)
    layout = _validate_fragment_layout(layout)
    if layout == "fixed":
        if fragment_samples is None:
            raise ValueError(
                "fragment_samples is required when layout='fixed'."
            )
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
    # A fixed layout may have its listed physical directories damaged or
    # missing; let the fixed validator report the precise range instead of
    # collapsing the error into a generic empty-source failure.  Variable
    # roots still require at least one discoverable fragment.
    if not paths and source_layout is None:
        raise ValueError(f"No materialization fragments found: {source_path}")
    selected = validate_permissions(permissions)
    selected_cache = validate_permissions(cache_permissions)

    def write(root: Path) -> Path:
        if layout == "fixed":
            return _pack_fixed_fragments_to(
                root,
                source_path,
                fragment_samples=cast(int, fragment_samples),
                max_shard_samples=max_shard_samples,
                max_shard_bytes=max_shard_bytes,
                cache_permissions=selected_cache,
            )
        return _pack_fragments_to(
            root,
            source_path,
            paths,
            group_size=group_size,
            max_shard_samples=max_shard_samples,
            max_shard_bytes=max_shard_bytes,
            cache_permissions=selected_cache,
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
    _pack_path_limit(len(paths), context="variable pack source paths")
    if group_size > _MAX_PACK_GROUP_SIZE:
        _pack_index_limit(
            group_size,
            context="materialization pack group_size",
            limit=_MAX_PACK_GROUP_SIZE,
        )
    ordered = sorted(paths, key=_fragment_sort_key)
    if not ordered:
        raise ValueError(f"No materialization fragments found: {source_root}")
    first_dataset_id, first_split, first_provenance = _fragment_identity(ordered[0])
    temporary_root = output_root.parent
    with tempfile.TemporaryDirectory(
        prefix=f".{output_root.name}-index-",
        dir=str(temporary_root),
    ) as temporary:
        index_db = Path(temporary) / "indexes.sqlite3"
        connection = sqlite3.connect(index_db)
        retained_indexes = 0
        try:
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
                    "fragment_count": len(ordered),
                    "group_size": group_size,
                    "process_max_rss_bytes": _pack_rss(),
                },
            )
            pending = 0
            next_report = 4096
            for ordinal, path in enumerate(ordered):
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
                previous_index: int | None = None
                for position, index in enumerate(indexes):
                    _pack_group_index_value(index)
                    if previous_index is not None and index <= previous_index:
                        raise ValueError(
                            f"Fragment {path} indexes must be strictly increasing."
                        )
                    previous_index = index
                    try:
                        connection.execute(
                            "INSERT INTO fragment_indexes "
                            "(fragment_ordinal, position, sample_index) VALUES (?, ?, ?)",
                            (ordinal, position, index),
                        )
                    except sqlite3.IntegrityError as error:
                        raise ValueError(
                            f"Duplicate materialization fragment index {index}."
                        ) from error
                    retained_indexes += 1
                    pending += 1
                    if pending >= _PACK_INDEX_SPOOL_COMMIT_INTERVAL:
                        connection.commit()
                        pending = 0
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
                                "fragment_count": len(ordered),
                                "retention_backend": "sqlite_tempfile",
                                "retention_bounded": True,
                                "memory_retention_bounded": True,
                                "disk_retention_bounded": False,
                                "spool_bytes": spool_bytes,
                                "process_max_rss_bytes": _pack_rss(),
                            },
                        )
                        next_report = max(next_report * 4, retained_indexes + 1)
            connection.commit()

            for start in range(0, len(ordered), group_size):
                group = ordered[start : start + group_size]
                indexes = _pack_group_indexes(connection, start, start + len(group))
                fragment_id = index_batch_id(indexes)
                target = output_root / fragment_id

                def write(root: Path) -> Path:
                    commit_store_roots(
                        root,
                        tuple(group),
                        dataset_id=first_dataset_id,
                        split=first_split,
                        provenance=first_provenance,
                        dense=False,
                        max_shard_samples=max_shard_samples
                        or DEFAULT_MAX_SHARD_SAMPLES,
                        max_shard_bytes=max_shard_bytes,
                        copy_payloads=True,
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
                    "fragment_count": len(ordered),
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
                    "fragment_count": len(ordered),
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
) -> Path:
    """Create or incrementally repack a fixed-prefix fragment root."""

    layout = read_fragment_layout(source_root)
    if layout is None:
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
            )
        finally:
            inventory.close()
        _copy_resume(source_root, output_root)
        return output_root

    _validate_fixed_layout_sources(source_root, layout)
    old_size = _layout_fragment_samples(layout)
    if old_size != fragment_samples:
        warnings.warn(
            "Repartitioning packed materialization fragments from "
            f"fragment_samples={old_size} to {fragment_samples}; the existing "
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
        _copy_fragment_tree(source_root / name, output_root / name)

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
            _copy_fragment_tree(source_root / tail_name, output_root / tail_name)
            complete_names = fixed_names
        names = ()

    fixed_output = tuple((*complete_names, *names))
    total = old_count if not names else max(old_count, end)
    _write_fixed_layout(
        output_root,
        fragment_samples=fragment_samples,
        sample_count=total,
        fixed_fragments=fixed_output,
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
            raise ValueError(f"Fixed fragment metadata id does not match its name: {path}")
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
            raise ValueError(
                "Fixed fragment is not listed by layout metadata: " f"{path}"
            )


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
                "Fixed fragment coverage has a gap before "
                f"sample index {expected}."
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
            "sample_start" in fragment_metadata(path)
            for path in chunk_paths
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
    """Rewrite a range containing fixed stores and/or global-index deltas.

    Fixed stores use local dense manifest indexes, while variable staging
    stores retain global indexes.  Normalize only the fixed inputs to temporary
    global-index stores, then let the existing root merger validate the union
    and produce a fresh local dense chunk.  This keeps variable sparse ranges
    supported without making the normal reader understand staging indexes.
    """

    fixed_paths = tuple(
        path for path in paths if "sample_start" in fragment_metadata(path)
    )
    if not fixed_paths:
        commit_store_roots(
            root,
            tuple(paths),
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
        return

    with tempfile.TemporaryDirectory(
        prefix=f".{root.name}-normalize-",
        dir=str(root.parent),
    ) as temporary:
        normalized: list[Path] = []
        for order, path in enumerate(paths):
            # Variable staging fragments already expose global sample indexes
            # in their manifests and are valid inputs to the root merger.  Do
            # not open them through ``read_store_dataset``: that public reader
            # deliberately requires dense local indexes.
            if path not in fixed_paths:
                normalized.append(path)
                continue
            metadata = fragment_metadata(path)
            offset_value = metadata.get("sample_start")
            if type(offset_value) is not int or offset_value < 0:
                raise ValueError(
                    f"Fixed fragment {path} sample_start must be non-negative."
                )
            offset = offset_value
            target = Path(temporary) / f"fixed-{order:08d}"
            with read_store_dataset(
                path,
                legacy_policy="reject",
                cache_permissions=cache_permissions,
            ) as dataset:
                indexes = indexes_by_path[path]
                if len(dataset) != len(indexes):
                    raise ValueError(
                        f"Fragment {path} sample count does not match metadata."
                    )
                if (
                    dataset.manifest.dataset_id != dataset_id
                    or dataset.manifest.split != split
                    or dict(dataset.manifest.provenance) != dict(provenance)
                ):
                    raise ValueError(
                        f"Fragment {path} identity does not match the pack input."
                    )

                def records() -> Iterator[tuple[int, str, Sample]]:
                    for local, global_index in enumerate(indexes):
                        actual_index = dataset.cost_row(local).sample_index
                        expected_local = global_index - offset
                        if actual_index != expected_local:
                            raise ValueError(
                                f"Fragment {path} manifest index does not match "
                                f"metadata at row {local}: expected "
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
                    max_shard_samples=(
                        max_shard_samples or DEFAULT_MAX_SHARD_SAMPLES
                    ),
                    max_shard_bytes=max_shard_bytes,
                    provenance=provenance,
                )
                # ``target`` intentionally retains global sample indexes so it
                # can be consumed by ``commit_store_roots`` below.  Payload
                # groups are a dense-store sidecar and would reject this
                # temporary non-dense coordinate system; the final commit
                # rebuilds the sidecar after translating indexes.
                touch(dataset_ready_path(target))
            normalized.append(target)

        commit_store_roots(
            root,
            tuple(normalized),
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
        },
    )


def _copy_resume(source_root: Path, output_root: Path) -> None:
    resume = source_root / "resume.json"
    if resume.is_file():
        target = output_root / "resume.json"
        create_file(target)
        shutil.copyfile(resume, target)


def _copy_fragment_tree(source: Path, target: Path) -> None:
    if not source.is_dir():
        raise ValueError(f"Fixed fragment is not a directory: {source}")
    if target.exists():
        raise ValueError(f"Duplicate fixed fragment output: {target}")
    make_directory(target, parents=True)
    for child in source.iterdir():
        destination = target / child.name
        if child.is_dir():
            _copy_fragment_tree(child, destination)
            continue
        if active_permissions() is not None:
            create_file(destination)
            shutil.copyfile(child, destination)
            continue
        try:
            os.link(child, destination)
        except OSError:
            shutil.copy2(child, destination)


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
