"""Shared delimited-text → Parquet prepare and map-style row-group reads."""

from __future__ import annotations

import csv
import hashlib
import multiprocessing
import os
import sys
import uuid
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from pyarrow.csv import ConvertOptions  # pyright: ignore[reportPrivateImportUsage]
from pyarrow.csv import ParseOptions  # pyright: ignore[reportPrivateImportUsage]
from pyarrow.csv import ReadOptions  # pyright: ignore[reportPrivateImportUsage]
from pyarrow.csv import open_csv as read_csv  # pyright: ignore[reportPrivateImportUsage]

from ..._runtime.logging import write_info
from ..._runtime.parallel import multiprocessing_context
from ..._runtime.sharding import validate_shard
from ..._validation import validate_path_segment
from ..._io.permissions import (
    active_permissions,
    create_file_descriptor,
    make_directory,
    use_permissions,
)
from ..._io.locking import FileLock
from ...permissions import WritePermissions
from ...store.jsonio import read_json, write_json

JsonMapping = Mapping[str, Any]
TabularRow = Mapping[str, str]

CACHE_SCHEMA_VERSION = 1
PARQUET_ROW_GROUP_SIZE = 4096
CSV_BLOCK_SIZE = 8 * 1024 * 1024
MAX_CACHED_ROW_GROUPS = 2
MAX_OPEN_PARQUET_FILES = 8
PREPARE_LOCK_TIMEOUT = 3600.0
PREPARE_LOCK_POLL = 0.2


@dataclass(frozen=True)
class ParquetPart:
    path: Path
    start: int
    stop: int
    row_groups: tuple[int, ...]
    row_group_stops: tuple[int, ...]


def validate_prepare_workers(value: object) -> None:
    if type(value) is not int:
        raise TypeError("prepare_workers must be an integer or None.")
    if value < 0:
        raise ValueError("prepare_workers must be non-negative.")


def stops(counts: Sequence[int]) -> tuple[int, ...]:
    total = 0
    result = []
    for count in counts:
        total += count
        result.append(total)
    return tuple(result)


def ensure_parts(
    sources: Sequence[Path],
    *,
    cache_path: Path,
    manifest_name: str,
    cache_dir_name: str,
    delimiter: str = ",",
    encoding: str = "utf-8",
    prepare_workers: int | None = None,
    progress_label: str = "prepare tabular",
    source_label: str = "tabular",
) -> tuple[ParquetPart, ...]:
    if prepare_workers is not None:
        validate_prepare_workers(prepare_workers)
    records = ensure_records(
        sources,
        cache_path=cache_path,
        manifest_name=manifest_name,
        cache_dir_name=cache_dir_name,
        delimiter=delimiter,
        encoding=encoding,
        prepare_workers=prepare_workers,
        progress_label=progress_label,
        source_label=source_label,
    )
    cache_dir = cache_path / cache_dir_name
    start = 0
    parts = []
    for record in records:
        count = int(record["row_count"])
        stop = start + count
        row_groups = tuple(int(value) for value in record["row_groups"])
        parts.append(
            ParquetPart(
                path=cache_dir / str(record["part"]),
                start=start,
                stop=stop,
                row_groups=row_groups,
                row_group_stops=stops(row_groups),
            )
        )
        start = stop
    return tuple(parts)


def ensure_records(
    sources: Sequence[Path],
    *,
    cache_path: Path,
    manifest_name: str,
    cache_dir_name: str,
    delimiter: str = ",",
    encoding: str = "utf-8",
    prepare_workers: int | None = None,
    progress_label: str = "prepare tabular",
    source_label: str = "tabular",
) -> tuple[JsonMapping, ...]:
    lock_path = cache_path / ".prepare.lock"
    manifest_path = cache_path / manifest_name
    cache_dir = cache_path / cache_dir_name
    cached = read_cache(
        sources,
        manifest_path=manifest_path,
        cache_dir=cache_dir,
        source_label=source_label,
    )
    if cached is not None:
        _log_prepare_summary(
            source_label,
            cache_hit=True,
            source_count=len(sources),
            records=cached,
            manifest_path=manifest_path,
            cache_dir=cache_dir,
            prepare_workers=prepare_workers,
            converted=0,
            reused=len(cached),
        )
        return cached
    with FileLock(
        lock_path,
        wait_timeout=PREPARE_LOCK_TIMEOUT,
        poll_interval=PREPARE_LOCK_POLL,
    ):
        cached = read_cache(
            sources,
            manifest_path=manifest_path,
            cache_dir=cache_dir,
            source_label=source_label,
        )
        if cached is not None:
            _log_prepare_summary(
                source_label,
                cache_hit=True,
                source_count=len(sources),
                records=cached,
                manifest_path=manifest_path,
                cache_dir=cache_dir,
                prepare_workers=prepare_workers,
                converted=0,
                reused=len(cached),
            )
            return cached
        return build_cache(
            sources,
            manifest_path=manifest_path,
            cache_dir=cache_dir,
            delimiter=delimiter,
            encoding=encoding,
            prepare_workers=prepare_workers,
            progress_label=progress_label,
            source_label=source_label,
        )


def read_cache(
    sources: Sequence[Path],
    *,
    manifest_path: Path,
    cache_dir: Path,
    source_label: str,
) -> tuple[JsonMapping, ...] | None:
    if not manifest_path.is_file():
        return None
    data = read_json(manifest_path)
    if not isinstance(data, Mapping):
        raise ValueError(f"Invalid {source_label} parquet manifest: {manifest_path}")
    if not valid_cache_schema(data):
        return None
    records = data.get("files")
    if not isinstance(records, list) or len(records) != len(sources):
        return None
    validated = []
    for source, record in zip(sources, records, strict=True):
        if not isinstance(record, Mapping) or not valid_record(
            source,
            record,
            cache_dir,
        ):
            return None
        validated.append(record)
    return tuple(validated)


def build_cache(
    sources: Sequence[Path],
    *,
    manifest_path: Path,
    cache_dir: Path,
    delimiter: str,
    encoding: str,
    prepare_workers: int | None,
    progress_label: str,
    source_label: str,
) -> tuple[JsonMapping, ...]:
    make_directory(cache_dir, parents=True, exist_ok=True)
    permissions = active_permissions()
    previous = previous_records(manifest_path)
    records: list[JsonMapping | None] = []
    jobs = []
    reused = 0
    for source in sources:
        part = part_name(source)
        existing = previous.get(str(source))
        if existing is not None and valid_record(source, existing, cache_dir):
            records.append(existing)
            reused += 1
            continue
        records.append(None)
        jobs.append(
            (
                len(records) - 1,
                source,
                cache_dir / part,
                delimiter,
                encoding,
                source_label,
                permissions,
            )
        )

    converted = convert_files(
        jobs,
        workers=prepare_workers,
        progress_label=progress_label,
    )
    for index, record in converted:
        records[index] = record
    complete = tuple(record for record in records if record is not None)
    if len(complete) != len(sources):
        raise RuntimeError(f"{source_label} parquet cache is incomplete.")
    write_json(
        manifest_path,
        {"schema_version": CACHE_SCHEMA_VERSION, "files": complete},
    )
    _log_prepare_summary(
        source_label,
        cache_hit=False,
        source_count=len(sources),
        records=complete,
        manifest_path=manifest_path,
        cache_dir=cache_dir,
        prepare_workers=prepare_workers,
        converted=len(converted),
        reused=reused,
    )
    return complete


def _log_prepare_summary(
    source_label: str,
    *,
    cache_hit: bool,
    source_count: int,
    records: Sequence[JsonMapping],
    manifest_path: Path,
    cache_dir: Path,
    prepare_workers: int | None,
    converted: int,
    reused: int,
) -> None:
    row_count = sum(int(record["row_count"]) for record in records)
    source = _log_source_name(source_label)
    state = "hit" if cache_hit else "built"
    write_info(
        source,
        f"{source_label} parquet cache {state}: "
        f"sources={source_count} rows={row_count} "
        f"converted={converted} reused={reused}",
        event="source_prepare",
        fields={
            "source_label": source_label,
            "cache_hit": cache_hit,
            "source_count": source_count,
            "row_count": row_count,
            "converted": converted,
            "reused": reused,
            "manifest_path": manifest_path,
            "cache_dir": cache_dir,
            "prepare_workers": prepare_workers,
        },
    )


def _log_source_name(source_label: str) -> str:
    return source_label.lower().replace(" ", "_").replace("-", "_")


def previous_records(manifest_path: Path) -> dict[str, JsonMapping]:
    if not manifest_path.is_file():
        return {}
    data = read_json(manifest_path)
    if not isinstance(data, Mapping) or not valid_cache_schema(data):
        return {}
    records = data.get("files")
    if not isinstance(records, list):
        return {}
    return {
        str(record["path"]): record
        for record in records
        if isinstance(record, Mapping) and isinstance(record.get("path"), str)
    }


def valid_cache_schema(data: Mapping[str, object]) -> bool:
    version = data.get("schema_version")
    return type(version) is int and version == CACHE_SCHEMA_VERSION


def source_record(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "ctime_ns": stat.st_ctime_ns,
    }


def same_file_record(path: Path, record: JsonMapping) -> bool:
    stat = path.stat()
    return (
        record.get("path") == str(path)
        and record.get("size") == stat.st_size
        and record.get("mtime_ns") == stat.st_mtime_ns
        and record.get("ctime_ns") == stat.st_ctime_ns
    )


def valid_record(path: Path, record: JsonMapping, cache_dir: Path) -> bool:
    if not same_file_record(path, record):
        return False
    part = record.get("part")
    row_count = record.get("row_count")
    row_groups = record.get("row_groups")
    if (
        not isinstance(part, str)
        or type(row_count) is not int
        or row_count < 0
        or not isinstance(row_groups, list)
        or any(type(value) is not int or value < 0 for value in row_groups)
        or sum(row_groups) != row_count
    ):
        return False
    try:
        validate_path_segment("cached parquet part", part)
    except (TypeError, ValueError):
        return False
    parquet_path = cache_dir / part
    if not parquet_path.is_file():
        return False
    try:
        parquet = pq.ParquetFile(parquet_path)
    except (OSError, pa.ArrowException):
        return False
    try:
        actual_groups = [
            int(parquet.metadata.row_group(group).num_rows)
            for group in range(parquet.metadata.num_row_groups)
        ]
        return parquet.metadata.num_rows == row_count and actual_groups == row_groups
    finally:
        parquet.close()


def part_name(path: Path) -> str:
    digest = hashlib.sha256(str(path).encode("utf-8")).hexdigest()
    return f"{digest}.parquet"


def convert_files(
    jobs: Sequence[_ConvertFileJob],
    *,
    workers: int | None = None,
    progress_label: str,
) -> tuple[tuple[int, JsonMapping], ...]:
    if not jobs:
        return ()
    if workers is None:
        workers = min(len(jobs), os.cpu_count() or 1, 8)
    else:
        workers = min(workers, len(jobs))
    if workers <= 1 or multiprocessing.current_process().daemon:
        return _convert_files_inline(jobs, progress_label=progress_label)
    try:
        executor = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing_context("spawn"),
        )
    except (NotImplementedError, PermissionError):
        return _convert_files_inline(jobs, progress_label=progress_label)
    with executor as pool:
        return tuple(
            conversion_progress(
                pool.map(convert_file_job, jobs),
                total=len(jobs),
                label=progress_label,
            )
        )


def _convert_files_inline(
    jobs: Sequence[_ConvertFileJob],
    *,
    progress_label: str,
) -> tuple[tuple[int, JsonMapping], ...]:
    converted = (convert_file_job(job) for job in jobs)
    return tuple(conversion_progress(converted, total=len(jobs), label=progress_label))


def conversion_progress(
    converted: Iterator[tuple[int, JsonMapping]],
    *,
    total: int,
    label: str,
) -> Iterator[tuple[int, JsonMapping]]:
    try:
        from tqdm.auto import tqdm
    except ImportError:
        yield from converted
        return
    with tqdm(
        converted,
        total=total,
        unit="file",
        desc=label,
        disable=not sys.stderr.isatty(),
    ) as progress:
        yield from progress


def convert_file_job(
    job: _ConvertFileJob,
) -> tuple[int, JsonMapping]:
    if len(job) == 6:
        index, source, target, delimiter, encoding, source_label = job
        permissions = active_permissions()
    else:
        index, source, target, delimiter, encoding, source_label, permissions = job
    with use_permissions(permissions):
        return _convert_file(
            index,
            source,
            target,
            delimiter,
            encoding,
            source_label,
        )


def _convert_file(
    index: int,
    source: Path,
    target: Path,
    delimiter: str,
    encoding: str,
    source_label: str,
) -> tuple[int, JsonMapping]:
    fingerprint = source_record(source)
    names = column_names(source, delimiter=delimiter, encoding=encoding)
    batches = read_csv(
        source,
        read_options=ReadOptions(
            use_threads=False,
            encoding=encoding,
            block_size=CSV_BLOCK_SIZE,
        ),
        parse_options=ParseOptions(delimiter=delimiter, newlines_in_values=True),
        convert_options=ConvertOptions(
            column_types={name: pa.string() for name in names},
            strings_can_be_null=False,
        ),
    )
    validate_unchanged_source(source, fingerprint, source_label=source_label)
    tmp = None
    created = False
    try:
        tmp = target.parent / f".{target.name}.{uuid.uuid4().hex}.tmp"
        os.close(create_file_descriptor(tmp, default_mode=0o600))
        created = True
        with pq.ParquetWriter(tmp, batches.schema) as writer:
            write_record_batches(writer, batches, schema=batches.schema)
        validate_unchanged_source(source, fingerprint, source_label=source_label)
        os.replace(tmp, target)
    except Exception:
        if created and tmp is not None and tmp.exists():
            tmp.unlink()
        raise
    parquet = pq.ParquetFile(target)
    try:
        record = {
            **fingerprint,
            "part": target.name,
            "row_count": int(parquet.metadata.num_rows),
            "row_groups": [
                int(parquet.metadata.row_group(group).num_rows)
                for group in range(parquet.metadata.num_row_groups)
            ],
        }
    finally:
        parquet.close()
    validate_unchanged_source(source, fingerprint, source_label=source_label)
    return index, record


_ConvertFileJob = (
    tuple[int, Path, Path, str, str, str]
    | tuple[int, Path, Path, str, str, str, WritePermissions | None]
)


def write_record_batches(writer, batches: Iterable[Any], *, schema: Any) -> None:
    pending: list[Any] = []
    pending_rows = 0
    for batch in batches:
        offset = 0
        while offset < batch.num_rows:
            count = min(
                PARQUET_ROW_GROUP_SIZE - pending_rows,
                batch.num_rows - offset,
            )
            pending.append(batch.slice(offset, count))
            pending_rows += count
            offset += count
            if pending_rows == PARQUET_ROW_GROUP_SIZE:
                writer.write_table(
                    pa.Table.from_batches(pending, schema=schema),
                    row_group_size=PARQUET_ROW_GROUP_SIZE,
                )
                pending.clear()
                pending_rows = 0
    if pending:
        writer.write_table(
            pa.Table.from_batches(pending, schema=schema),
            row_group_size=PARQUET_ROW_GROUP_SIZE,
        )


def validate_unchanged_source(
    path: Path,
    record: JsonMapping,
    *,
    source_label: str,
) -> None:
    if not same_file_record(path, record):
        raise ValueError(
            f"{source_label} source changed while preparing parquet cache: {path}"
        )


def column_names(
    path: Path,
    *,
    delimiter: str,
    encoding: str,
) -> tuple[str, ...]:
    with path.open("r", encoding=encoding, newline="") as file:
        names = next(csv.reader(file, delimiter=delimiter), None)
    if names is None or not names or any(not name for name in names):
        raise ValueError(f"Delimited file must have a non-empty header: {path}")
    if len(set(names)) != len(names):
        raise ValueError(f"Delimited file must have unique column names: {path}")
    return tuple(names)


def iter_part_shard(
    parts: Sequence[ParquetPart],
    *,
    num_shards: int,
    shard_id: int,
    read_group: Callable[[Path, int, range], Sequence[Any]],
) -> Iterator[tuple[int, Any]]:
    validate_shard(num_shards, shard_id)
    for part in parts:
        for row_group, row_count in enumerate(part.row_groups):
            if row_count == 0:
                continue
            group_start = part.start + (
                0 if row_group == 0 else part.row_group_stops[row_group - 1]
            )
            first_offset = (shard_id - group_start) % num_shards
            if first_offset >= row_count:
                continue
            offsets = range(first_offset, row_count, num_shards)
            rows = read_group(part.path, row_group, offsets)
            if len(rows) != len(offsets):
                raise RuntimeError("Parquet shard row selection returned wrong count.")
            for offset, row in zip(offsets, rows, strict=True):
                yield group_start + offset, row


class ParquetPartsReader:
    def __init__(self, parts: Sequence[ParquetPart]) -> None:
        self._parts = tuple(parts)
        self._part_stops = tuple(part.stop for part in self._parts)
        self._row_group_cache: OrderedDict[
            tuple[Path, int, range | None], tuple[dict[str, str], ...]
        ] = OrderedDict()
        self._parquet_cache: OrderedDict[Path, Any] = OrderedDict()
        self._pid = os.getpid()

    @property
    def parts(self) -> tuple[ParquetPart, ...]:
        return self._parts

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_row_group_cache"] = OrderedDict()
        state["_parquet_cache"] = OrderedDict()
        state["_pid"] = os.getpid()
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def close(self) -> None:
        parquets = tuple(self._parquet_cache.values())
        self._parquet_cache.clear()
        self._row_group_cache.clear()
        for parquet in parquets:
            parquet.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __len__(self) -> int:
        return self._parts[-1].stop if self._parts else 0

    def part_index(self, index: int) -> int:
        length = len(self)
        if index < 0:
            index += length
        if index < 0 or index >= length:
            raise IndexError("ParquetPartsReader index out of range.")
        return bisect_right(self._part_stops, index)

    def __getitem__(self, index: int) -> dict[str, str]:
        if index < 0:
            index += len(self)
        part = self._parts[self.part_index(index)]
        return self.read_row(part, index - part.start)

    def __iter__(self) -> Iterator[dict[str, str]]:
        for _index, row in self.iter_shard(1, 0):
            yield row

    def iter_index_groups(self) -> Iterator[range]:
        for part in self._parts:
            start = part.start
            for count in part.row_groups:
                stop = start + count
                if stop > start:
                    yield range(start, stop)
                start = stop
            if start != part.stop:
                raise RuntimeError("Parquet row group index is inconsistent.")

    def iter_shard(
        self,
        num_shards: int,
        shard_id: int,
    ) -> Iterator[tuple[int, dict[str, str]]]:
        for index, row in iter_part_shard(
            self._parts,
            num_shards=num_shards,
            shard_id=shard_id,
            read_group=self.read_group_offsets,
        ):
            yield index, row

    def read_row(self, part: ParquetPart, index: int) -> dict[str, str]:
        row_stops = part.row_group_stops
        row_group = bisect_right(row_stops, index)
        start = 0 if row_group == 0 else row_stops[row_group - 1]
        rows = self.read_group(part.path, row_group)
        return rows[index - start]

    def read_group(
        self,
        path: Path,
        row_group: int,
    ) -> tuple[dict[str, str], ...]:
        return self._read_group(path, row_group, None)

    def read_group_offsets(
        self,
        path: Path,
        row_group: int,
        offsets: range,
    ) -> tuple[dict[str, str], ...]:
        return self._read_group(path, row_group, offsets)

    def _read_group(
        self,
        path: Path,
        row_group: int,
        offsets: range | None,
    ) -> tuple[dict[str, str], ...]:
        self.reset_after_fork()
        key = (path, row_group, offsets)
        rows = self._row_group_cache.get(key)
        if rows is None and offsets is not None:
            full_key = (path, row_group, None)
            full_rows = self._row_group_cache.get(full_key)
            if full_rows is not None:
                if offsets == range(len(full_rows)):
                    key = full_key
                    rows = full_rows
                else:
                    rows = tuple(full_rows[offset] for offset in offsets)
                    self._row_group_cache[key] = rows
                    while len(self._row_group_cache) > MAX_CACHED_ROW_GROUPS:
                        self._row_group_cache.popitem(last=False)
        if rows is None:
            table = self.parquet(path).read_row_group(row_group, use_threads=False)
            if offsets is not None and offsets != range(table.num_rows):
                table = table.take(pa.array(offsets, type=pa.int64()))
            elif offsets is not None:
                key = (path, row_group, None)
            rows = tuple(table.to_pylist())
            self._row_group_cache[key] = rows
            while len(self._row_group_cache) > MAX_CACHED_ROW_GROUPS:
                self._row_group_cache.popitem(last=False)
        else:
            self._row_group_cache.move_to_end(key)
        return rows

    def parquet(self, path: Path):
        handle = self._parquet_cache.get(path)
        if handle is not None:
            self._parquet_cache.move_to_end(path)
            return handle
        handle = pq.ParquetFile(path)
        self._parquet_cache[path] = handle
        while len(self._parquet_cache) > MAX_OPEN_PARQUET_FILES:
            _path, evicted = self._parquet_cache.popitem(last=False)
            evicted.close()
        return handle

    def reset_after_fork(self) -> None:
        pid = os.getpid()
        if pid == self._pid:
            return
        parquets = tuple(self._parquet_cache.values())
        self._parquet_cache = OrderedDict()
        self._row_group_cache = OrderedDict()
        self._pid = pid
        for parquet in parquets:
            parquet.close()
