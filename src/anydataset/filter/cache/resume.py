"""Filter cache resume fragments.

This module stores completed filter chunks while a cache is being rebuilt. Each
fragment records scan-space indexes for skipping predicate calls on rerun, plus
the global partition and metrics rows that will be replayed into the final
filter cache.
"""

from __future__ import annotations

import os
from array import array
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from ..._runtime.resume import (
    CompactIndexes,
    cleanup_resume_dir,
    compact_completed_index_entries,
    index_batch_id,
    resume_dir,
)
from ..._io.atomic import replace_dir
from ..._io.permissions import make_directory, permissions_value, use_permissions
from ...permissions import WritePermissions
from ...store.jsonio import read_json, write_json
from .storage import (
    read_index_rows,
    read_metric_rows,
    write_index_rows,
    write_metric_rows,
)
from ..types import JsonValue, _FilterChunk, _FilterMetricsRow

_INDEXES_FILE = "indexes.parquet"
_METRICS_FILE = "metrics.parquet"
_RESUME_DIR = "filter"
_FRAGMENT_SCHEMA_VERSION = 1
_RESUME_SCHEMA_VERSION = 2


def prepare_filter_resume_dir(
    cache_path: Path,
    metadata: Mapping[str, object],
    *,
    metrics: bool,
    permissions: WritePermissions | None = None,
) -> Path:
    path = resume_dir(cache_path, _RESUME_DIR)
    expected = _resume_metadata(
        metadata,
        metrics=metrics,
        permissions=permissions,
    )
    stored = _stored_resume_metadata(path) if path.exists() else None
    if stored is not None and stored.get("permissions") != expected["permissions"]:
        raise ValueError(
            "Filter resume permissions do not match the requested write permissions."
        )
    if path.exists() and stored != expected:
        cleanup_resume_dir(cache_path)
    with use_permissions(permissions):
        make_directory(path, parents=True, exist_ok=True)
        write_json(path / "resume.json", expected)
    return path


def cleanup_filter_resume_dir(cache_path: Path) -> None:
    cleanup_resume_dir(cache_path)


def completed_filter_indexes(path: Path, *, expected: int) -> CompactIndexes:
    fragments = _filter_fragment_dirs(path)
    cache_entries: list[tuple[str, array[int]]] = []
    for fragment in tuple(sorted(fragments, key=_fragment_sort_key)):
        fragment_indexes = _fragment_scan_indexes(fragment)
        cache_entries.append((fragment.name, fragment_indexes))
    return compact_completed_index_entries(cache_entries, expected=expected)


def write_filter_fragment(
    path: Path,
    scan_indexes: Sequence[int],
    chunk: _FilterChunk,
) -> None:
    if not scan_indexes:
        raise ValueError("filter resume fragment indexes must not be empty.")
    ordered = tuple(sorted(int(index) for index in scan_indexes))
    if len(set(ordered)) != len(ordered):
        raise ValueError("filter resume fragment indexes must be unique.")
    fragment_id = index_batch_id(ordered)
    replace_dir(
        path / fragment_id,
        lambda tmp: _write_fragment(tmp, fragment_id, ordered, chunk),
    )


def filter_fragments(path: Path) -> tuple[Path, ...]:
    return tuple(sorted(_filter_fragment_dirs(path), key=_fragment_sort_key))


def _filter_fragment_dirs(path: Path) -> tuple[Path, ...]:
    if not path.is_dir():
        return ()
    return tuple(
        child
        for child in path.iterdir()
        if child.is_dir()
        if not child.name.startswith(".")
        if (child / "fragment.json").is_file()
    )


def iter_filter_fragment_chunks(
    path: Path,
    *,
    metrics: bool,
) -> Iterable[_FilterChunk]:
    for fragment in filter_fragments(path):
        yield _read_fragment_chunk(fragment, metrics=metrics)


def _write_fragment(
    path: Path,
    fragment_id: str,
    scan_indexes: Sequence[int],
    chunk: _FilterChunk,
) -> None:
    partitions = []
    for label, indexes in chunk.partitions.items():
        relpath = Path("partitions") / f"{len(partitions):06d}.parquet"
        write_index_rows(path / relpath, indexes)
        partitions.append(
            {
                "label": label,
                "file": relpath.as_posix(),
                "count": len(indexes),
            }
        )
    metrics_file = None
    if chunk.metrics:
        write_metric_rows(path / _METRICS_FILE, chunk.metrics)
        metrics_file = _METRICS_FILE
    write_index_rows(path / _INDEXES_FILE, scan_indexes)
    write_json(
        path / "fragment.json",
        {
            "schema_version": _FRAGMENT_SCHEMA_VERSION,
            "pid": os.getpid(),
            "fragment_id": fragment_id,
            "scan_count": len(scan_indexes),
            "scan_indexes": list(scan_indexes),
            "indexes_file": _INDEXES_FILE,
            "partitions": partitions,
            "metrics": {
                "file": metrics_file,
                "count": len(chunk.metrics),
            },
        },
    )


def _resume_metadata(
    metadata: Mapping[str, object],
    *,
    metrics: bool,
    permissions: WritePermissions | None,
) -> dict[str, object]:
    return {
        "schema_version": _RESUME_SCHEMA_VERSION,
        "metrics": metrics,
        "permissions": permissions_value(permissions),
        "cache_metadata": dict(metadata),
    }


def _stored_resume_metadata(path: Path) -> Mapping[str, object] | None:
    metadata_path = path / "resume.json"
    if not metadata_path.is_file():
        return None
    data = read_json(metadata_path)
    if not isinstance(data, Mapping):
        return None
    version = data.get("schema_version")
    if type(version) is not int or version != _RESUME_SCHEMA_VERSION:
        return None
    return data


def _read_fragment_chunk(path: Path, *, metrics: bool) -> _FilterChunk:
    data = _read_fragment_manifest(path)
    scan_count = _fragment_scan_count(data)
    partitions: dict[str, array[int]] = {}
    labels_by_index: dict[int, str] = {}
    for item in _fragment_partitions(data):
        label = str(item["label"])
        if label in partitions:
            raise ValueError(
                f"Duplicate filter resume fragment partition label: {label!r}."
            )
        indexes = read_index_rows(path / str(item["file"]))
        if _count(item["count"], "partition count") != len(indexes):
            raise ValueError(f"Filter resume fragment {path} partition count mismatch.")
        partitions[label] = indexes
        for index in indexes:
            if index in labels_by_index:
                raise ValueError(
                    f"Filter resume fragment {path} has duplicate partition "
                    f"index {index}."
                )
            labels_by_index[index] = label
    if len(labels_by_index) != scan_count:
        raise ValueError(
            f"Filter resume fragment {path} partition rows do not match scan_count."
        )
    metric_rows = tuple(_fragment_metric_rows(path, data))
    expected_metrics = scan_count if metrics else 0
    if len(metric_rows) != expected_metrics:
        raise ValueError(
            f"Filter resume fragment {path} metrics rows do not match scan_count."
        )
    if metrics:
        metrics_by_index: dict[int, str] = {}
        for row in metric_rows:
            if row.index in metrics_by_index:
                raise ValueError(
                    f"Filter resume fragment {path} has duplicate metrics "
                    f"index {row.index}."
                )
            metrics_by_index[row.index] = row.label
        if metrics_by_index != labels_by_index:
            raise ValueError(
                f"Filter resume fragment {path} metrics do not match partitions."
            )
    return _FilterChunk(partitions=partitions, metrics=metric_rows)


def _fragment_metric_rows(
    path: Path,
    data: Mapping[str, object],
) -> Iterable[_FilterMetricsRow]:
    metrics = data.get("metrics")
    if not isinstance(metrics, Mapping):
        raise ValueError("Filter resume fragment metrics must be a mapping.")
    raw_file = metrics.get("file")
    count = _count(metrics.get("count", 0), "metrics count")
    if raw_file is None:
        if count != 0:
            raise ValueError("Filter resume fragment metrics count mismatch.")
        return ()
    rows = tuple(_metric_row(row) for row in read_metric_rows(path / str(raw_file)))
    if len(rows) != count:
        raise ValueError("Filter resume fragment metrics count mismatch.")
    return rows


def _metric_row(row: Mapping[str, object]) -> _FilterMetricsRow:
    return _FilterMetricsRow(
        index=_scan_index(row["index"]),
        label=str(row["label"]),
        metrics=_json_mapping(row["metrics"]),
    )


def _json_mapping(value: object) -> Mapping[str, JsonValue]:
    if not isinstance(value, Mapping):
        raise TypeError("filter resume metrics must be mappings.")
    return value


def _fragment_sort_key(path: Path) -> tuple[int, str]:
    data = _read_fragment_manifest(path)
    raw = data.get("scan_indexes")
    if not isinstance(raw, list) or not raw:
        raise ValueError(
            "Filter resume fragment scan_indexes must be a non-empty list."
        )
    if _fragment_scan_count(data) != len(raw):
        raise ValueError("Filter resume fragment scan_count mismatch.")
    return min(_scan_index(value) for value in raw), path.name


def _fragment_scan_indexes(path: Path) -> array[int]:
    data = _read_fragment_manifest(path)
    raw = data.get("scan_indexes")
    if not isinstance(raw, list):
        raise ValueError("Filter resume fragment scan_indexes must be a list.")
    if _fragment_scan_count(data) != len(raw):
        raise ValueError("Filter resume fragment scan_count mismatch.")
    stored = read_index_rows(path / _INDEXES_FILE)
    if len(raw) != len(stored) or any(
        _scan_index(value) != stored[position] for position, value in enumerate(raw)
    ):
        raise ValueError("Filter resume fragment index file mismatch.")
    if any(left >= right for left, right in zip(stored, stored[1:])):
        raise ValueError("Filter resume fragment indexes must be strictly increasing.")
    return stored


def _fragment_scan_count(data: Mapping[str, object]) -> int:
    value = data.get("scan_count")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("Filter resume fragment scan_count must be non-negative.")
    return value


def _read_fragment_manifest(path: Path) -> Mapping[str, object]:
    data = read_json(path / "fragment.json")
    version = data.get("schema_version")
    if type(version) is not int or version != _FRAGMENT_SCHEMA_VERSION:
        raise ValueError("Filter resume fragment schema_version mismatch.")
    if data.get("fragment_id") != path.name:
        raise ValueError(f"Filter resume fragment {path} id mismatch.")
    return data


def _fragment_partitions(data: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
    raw = data.get("partitions")
    if not isinstance(raw, list):
        raise ValueError("Filter resume fragment partitions must be a list.")
    return tuple(_partition_entry(item) for item in raw)


def _partition_entry(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError("Filter resume fragment partition must be a mapping.")
    return value


def _scan_index(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("Filter resume fragment scan index must be an integer.")
    return value


def _count(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Filter resume fragment {name} must be non-negative.")
    return value
