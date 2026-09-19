from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, TypeVar, cast

from ..._io.parquet import (
    ParquetRowWriter,
    parquet_schema,
    pyarrow,
)
from ..._io.files import StatFingerprint as _StatFingerprint
from ..._io.files import stat_fingerprint as _stat_fingerprint
from ..._runtime.cancellation import hold_lock
from ...types.item import Modality, Role, View
from .schema import (
    SampleItem,
    SampleManifestEntry,
    STORE_SCHEMA_VERSION,
    ViewManifestEntry,
    view_from_dict,
)
from ..paths import samples_parquet_path, view_manifest_parquet_path


_DEFAULT_MAX_OPEN_MANIFESTS = 16
_DEFAULT_MAX_CACHED_ROW_GROUPS = 16
_ROW_GROUP_READ_ATTEMPTS = 3
# A range read without row-group statistics has no safe way to seek to the
# requested indexes. Keep the compatibility fallback bounded so a foreground
# suffix read cannot silently decode an entire historical manifest.
_MAX_MANIFEST_RANGE_FALLBACK_ROWS = 4096
_ACTIVE_CACHE: ContextVar[ManifestParquetCache | None] = ContextVar(
    "anydataset_manifest_cache",
    default=None,
)
_EntryT = TypeVar("_EntryT")


class ManifestParquetCache:
    """Reuse validated manifest ParquetFile handles within one process.

    Handles are keyed by the resolved path and its stat fingerprint.  A store
    can therefore be rebuilt atomically at the same path without reusing an
    old handle.  The cache is intentionally pickleable: only its capacity is
    serialized, while file descriptors are reopened in the new process.
    """

    def __init__(self, max_open_files: int = _DEFAULT_MAX_OPEN_MANIFESTS) -> None:
        if not isinstance(max_open_files, int) or isinstance(max_open_files, bool):
            raise TypeError("max_open_files must be an integer.")
        if max_open_files <= 0:
            raise ValueError("max_open_files must be positive.")
        self.max_open_files = max_open_files
        self._pid = os.getpid()
        self._files: OrderedDict[tuple[int, Path, _StatFingerprint], Any] = (
            OrderedDict()
        )
        self._lock = threading.RLock()

    def get(
        self,
        path: str | Path,
        *,
        fingerprint: _StatFingerprint | None = None,
    ) -> Any:
        self._reset_after_fork()
        resolved = Path(path).expanduser().resolve()
        pid = os.getpid()
        with self._lock:
            if fingerprint is None:
                fingerprint = _stat_fingerprint(resolved.stat())
            key = (pid, resolved, fingerprint)
            cached = self._files.get(key)
            if cached is not None:
                try:
                    current = _stat_fingerprint(resolved.stat())
                except FileNotFoundError:
                    current = None
                if (
                    current is not None
                    and current[:2] == fingerprint[:2]
                    and current != fingerprint
                ):
                    raise ValueError(f"Manifest changed in place: {resolved}")
                self._files.move_to_end(key)
                return cached

            current = _stat_fingerprint(resolved.stat())
            if current != fingerprint:
                raise ValueError(
                    f"Manifest snapshot is no longer available; reopen the store: {resolved}"
                )
            self._drop_path(resolved)
            _, pq = pyarrow()
            parquet = pq.ParquetFile(resolved)
            try:
                if _stat_fingerprint(resolved.stat()) != fingerprint:
                    raise ValueError(f"Manifest changed while opening: {resolved}")
            except Exception:
                _close_parquet(parquet)
                raise
            self._files[key] = parquet
            self._evict()
            return parquet

    @contextmanager
    def activate(self) -> Iterator[None]:
        token = _ACTIVE_CACHE.set(self)
        try:
            yield
        finally:
            _ACTIVE_CACHE.reset(token)

    @contextmanager
    def hold(self) -> Iterator[None]:
        """Keep cached Parquet handles alive during an actual read."""

        self._reset_after_fork()
        with hold_lock(self._lock):
            yield

    def close(self) -> None:
        self._reset_after_fork()
        with self._lock:
            files = tuple(self._files.values())
            self._files.clear()
        for parquet in files:
            _close_parquet(parquet)

    def discard(self, path: str | Path) -> None:
        """Close cached handles for one manifest path."""

        self._reset_after_fork()
        resolved = Path(path).expanduser().resolve()
        with self._lock:
            self._drop_path(resolved)

    def __getstate__(self) -> dict[str, int]:
        return {"max_open_files": self.max_open_files}

    def __setstate__(self, state: dict[str, int]) -> None:
        self.__init__(state["max_open_files"])

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _drop_path(self, path: Path) -> None:
        stale = [key for key in self._files if key[1] == path]
        for key in stale:
            parquet = self._files.pop(key)
            _close_parquet(parquet)

    def _evict(self) -> None:
        while len(self._files) > self.max_open_files:
            _key, parquet = self._files.popitem(last=False)
            _close_parquet(parquet)

    def _reset_after_fork(self) -> None:
        pid = os.getpid()
        if pid == self._pid:
            return
        inherited = tuple(self._files.values())
        self._files = OrderedDict()
        self._lock = threading.RLock()
        self._pid = pid
        for parquet in inherited:
            _close_parquet(parquet)


class ManifestRowGroupCache:
    """Bound decoded manifest row groups across all indexes in one store."""

    def __init__(self, max_groups: int = _DEFAULT_MAX_CACHED_ROW_GROUPS) -> None:
        if not isinstance(max_groups, int) or isinstance(max_groups, bool):
            raise TypeError("max_groups must be an integer.")
        if max_groups <= 0:
            raise ValueError("max_groups must be positive.")
        self.max_groups = max_groups
        self._pid = os.getpid()
        self._groups: OrderedDict[
            tuple[Path, int, _StatFingerprint], tuple[Any, ...]
        ] = OrderedDict()
        self._lock = threading.RLock()

    def get(
        self,
        path: str | Path,
        row_group: int,
        *,
        fingerprint: _StatFingerprint,
    ) -> tuple[Any, ...] | None:
        self._reset_after_fork()
        resolved = Path(path).expanduser().resolve()
        key = (resolved, row_group, fingerprint)
        with self._lock:
            cached = self._groups.get(key)
            if cached is None:
                return None
            self._groups.move_to_end(key)
            return cached

    def put(
        self,
        path: str | Path,
        row_group: int,
        rows: Iterable[Any],
        *,
        fingerprint: _StatFingerprint,
    ) -> tuple[Any, ...]:
        self._reset_after_fork()
        resolved = Path(path).expanduser().resolve()
        cached = tuple(rows)
        key = (resolved, row_group, fingerprint)
        with self._lock:
            stale = [
                candidate
                for candidate in self._groups
                if candidate[0] == resolved
                and candidate[1] == row_group
                and candidate != key
            ]
            for candidate in stale:
                self._groups.pop(candidate, None)
            self._groups[key] = cached
            self._groups.move_to_end(key)
            while len(self._groups) > self.max_groups:
                self._groups.popitem(last=False)
        return cached

    def clear(self) -> None:
        self._reset_after_fork()
        with self._lock:
            self._groups.clear()

    def __getstate__(self) -> dict[str, int]:
        return {"max_groups": self.max_groups}

    def __setstate__(self, state: dict[str, int]) -> None:
        self.__init__(state["max_groups"])

    def _reset_after_fork(self) -> None:
        pid = os.getpid()
        if pid == self._pid:
            return
        # Decoded tuples are safe to inherit, but a lock is not. Preserve the
        # bounded warm cache and replace only the process-local synchronization.
        self._lock = threading.RLock()
        self._pid = pid


_DEFAULT_CACHE = ManifestParquetCache()
_DEFAULT_ROW_GROUP_CACHE = ManifestRowGroupCache()


def manifest_parquet_cache() -> ManifestParquetCache:
    """Return the process-global cache used by standalone manifest helpers."""

    return _DEFAULT_CACHE


def manifest_row_group_cache() -> ManifestRowGroupCache:
    """Return the process-global decoded manifest row-group cache."""

    return _DEFAULT_ROW_GROUP_CACHE


def _active_cache(cache: ManifestParquetCache | None) -> ManifestParquetCache:
    return cache or _ACTIVE_CACHE.get() or _DEFAULT_CACHE


def samples_manifest_exists(root: str | Path) -> bool:
    return samples_parquet_path(root).is_file()


def read_samples_manifest(
    root: str | Path,
    *,
    cache: ManifestParquetCache | None = None,
) -> Iterator[SampleManifestEntry]:
    for row in _read_manifest_rows(
        samples_parquet_path(root),
        _SAMPLE_SCHEMA,
        kind="sample",
        cache=cache,
    ):
        yield _sample_entry(row)


def read_samples_manifest_range(
    root: str | Path,
    start: int,
    stop: int | None = None,
    *,
    cache: ManifestParquetCache | None = None,
    allow_scan: bool = False,
) -> Iterator[SampleManifestEntry]:
    """Read sample-manifest rows intersecting ``[start, stop)``.

    Fragment manifests are ordered by their global ``sample_index`` and are
    written as Parquet row groups with min/max statistics.  Use those
    statistics to seek directly to the row groups that can contribute to an
    incremental commit instead of decoding the already-published prefix.
    A row group without usable statistics is read and filtered as a bounded
    compatibility fallback. By default no more than
    ``_MAX_MANIFEST_RANGE_FALLBACK_ROWS`` such rows are decoded; pass
    ``allow_scan=True`` to authorize an unbounded fallback scan.
    """

    yield from _read_manifest_range(
        samples_parquet_path(root),
        _SAMPLE_SCHEMA,
        kind="sample",
        start=start,
        stop=stop,
        decode=_sample_entry,
        cache=cache,
        allow_scan=allow_scan,
    )


def sample_manifest_row_count(
    root: str | Path,
    *,
    cache: ManifestParquetCache | None = None,
) -> int:
    return sample_manifest_layout(root, cache=cache)[0]


def sample_manifest_row_groups(
    root: str | Path,
    *,
    cache: ManifestParquetCache | None = None,
) -> tuple[int, ...]:
    return sample_manifest_layout(root, cache=cache)[1]


def sample_manifest_layout(
    root: str | Path,
    *,
    cache: ManifestParquetCache | None = None,
) -> tuple[int, tuple[int, ...]]:
    return _manifest_layout(
        samples_parquet_path(root),
        _SAMPLE_SCHEMA,
        kind="sample",
        cache=cache,
    )


def read_samples_manifest_row_group(
    root: str | Path,
    row_group: int,
    *,
    cache: ManifestParquetCache | None = None,
    row_group_cache: ManifestRowGroupCache | None = None,
    fingerprint: _StatFingerprint | None = None,
) -> tuple[SampleManifestEntry, ...]:
    path = samples_parquet_path(root)
    return _read_manifest_row_group(
        path,
        _SAMPLE_SCHEMA,
        kind="sample",
        row_group=row_group,
        decode=_sample_entry,
        cache=cache,
        row_group_cache=row_group_cache,
        fingerprint=fingerprint,
    )


def read_sample_manifest_index(
    root: str | Path,
    *,
    cache: ManifestParquetCache | None = None,
) -> Iterator[tuple[int, str]]:
    active_cache = _active_cache(cache)
    with active_cache.hold():
        parquet = _validated_parquet(
            samples_parquet_path(root),
            _SAMPLE_SCHEMA,
            kind="sample",
            cache=active_cache,
        )
        row_group_count = parquet.metadata.num_row_groups
    for row_group in range(row_group_count):
        with active_cache.hold():
            parquet = _validated_parquet(
                samples_parquet_path(root),
                _SAMPLE_SCHEMA,
                kind="sample",
                cache=active_cache,
            )
            batches = tuple(
                parquet.iter_batches(
                    batch_size=4096,
                    row_groups=[row_group],
                    columns=["sample_index", "sample_id"],
                )
            )
        for batch in batches:
            indexes = batch.column(0)
            sample_ids = batch.column(1)
            for position in range(len(indexes)):
                sample_index = indexes[position].as_py()
                sample_id = sample_ids[position].as_py()
                if sample_index is None or sample_id is None:
                    raise ValueError(
                        "Sample manifest index columns cannot contain nulls."
                    )
                yield int(sample_index), str(sample_id)


def write_samples_manifest(
    root: str | Path,
    entries: Iterable[SampleManifestEntry],
) -> None:
    writer = sample_manifest_writer(root)
    try:
        for entry in entries:
            writer.write(entry)
        writer.close()
    except Exception:
        writer.abort()
        raise


def read_view_manifest(
    root: str | Path,
    view: tuple[Role, Modality, View],
    *,
    cache: ManifestParquetCache | None = None,
) -> Iterator[ViewManifestEntry]:
    for row in _read_view_manifest_rows(root, view, cache=cache):
        yield _view_entry(row)


def read_view_manifest_range(
    root: str | Path,
    view: tuple[Role, Modality, View],
    start: int,
    stop: int | None = None,
    *,
    cache: ManifestParquetCache | None = None,
    allow_scan: bool = False,
) -> Iterator[ViewManifestEntry]:
    """Read view-manifest rows intersecting ``[start, stop)``.

    The range is applied using row-group statistics before decoding rows.  It
    is primarily used by append-only segment publication, where older fragment
    rows must not delay a suffix commit. If a row group has no usable
    ``sample_index`` statistics, the default compatibility fallback decodes at
    most ``_MAX_MANIFEST_RANGE_FALLBACK_ROWS`` rows; pass ``allow_scan=True``
    for an unbounded fallback scan.
    """

    yield from _read_manifest_range(
        view_manifest_parquet_path(root, view),
        _VIEW_SCHEMA,
        kind="view",
        start=start,
        stop=stop,
        decode=_view_entry,
        cache=cache,
        allow_scan=allow_scan,
    )


def view_manifest_row_count(
    root: str | Path,
    view: tuple[Role, Modality, View],
    *,
    cache: ManifestParquetCache | None = None,
) -> int:
    return view_manifest_layout(root, view, cache=cache)[0]


def view_manifest_row_groups(
    root: str | Path,
    view: tuple[Role, Modality, View],
    *,
    cache: ManifestParquetCache | None = None,
) -> tuple[int, ...]:
    return view_manifest_layout(root, view, cache=cache)[1]


def view_manifest_layout(
    root: str | Path,
    view: tuple[Role, Modality, View],
    *,
    cache: ManifestParquetCache | None = None,
) -> tuple[int, tuple[int, ...]]:
    return _manifest_layout(
        view_manifest_parquet_path(root, view),
        _VIEW_SCHEMA,
        kind="view",
        cache=cache,
    )


def read_view_manifest_row_group(
    root: str | Path,
    view: tuple[Role, Modality, View],
    row_group: int,
    *,
    cache: ManifestParquetCache | None = None,
    row_group_cache: ManifestRowGroupCache | None = None,
) -> tuple[ViewManifestEntry, ...]:
    path = view_manifest_parquet_path(root, view)
    return _read_manifest_row_group(
        path,
        _VIEW_SCHEMA,
        kind="view",
        row_group=row_group,
        decode=_view_entry,
        cache=cache,
        row_group_cache=row_group_cache,
    )


def read_view_manifest_indexes(
    root: str | Path,
    view: tuple[Role, Modality, View],
    *,
    cache: ManifestParquetCache | None = None,
) -> Iterator[int]:
    yield from _read_view_manifest_indexes(root, view, cache=cache)


def write_view_manifest(
    root: str | Path,
    view: tuple[Role, Modality, View],
    entries: Iterable[ViewManifestEntry],
) -> None:
    writer = view_manifest_writer(root, view)
    try:
        for entry in entries:
            writer.write(entry)
        writer.close()
    except Exception:
        writer.abort()
        raise


def sample_manifest_writer(root: str | Path) -> ParquetRowWriter:
    return ParquetRowWriter(samples_parquet_path(root), _SAMPLE_SCHEMA, _sample_row)


def view_manifest_writer(
    root: str | Path,
    view: tuple[Role, Modality, View],
) -> ParquetRowWriter:
    return ParquetRowWriter(
        view_manifest_parquet_path(root, view),
        _VIEW_SCHEMA,
        _view_row,
    )


def _sample_row(entry: SampleManifestEntry) -> dict[str, Any]:
    return {
        "sample_id": entry.sample_id,
        "sample_index": entry.sample_index,
        "items": _json_text(
            tuple(
                (
                    (role.value, modality.value),
                    dict(meta),
                )
                for (role, modality), meta in entry.items
            )
        ),
    }


def _view_row(entry: ViewManifestEntry) -> dict[str, Any]:
    return {
        "role": entry.role.value,
        "modality": entry.modality.value,
        "view": entry.view.value,
        "sample_index": entry.sample_index,
        "shard": entry.shard,
        "key": entry.key,
    }


def _sample_entry(row: dict[str, Any]) -> SampleManifestEntry:
    return SampleManifestEntry(
        **{
            **row,
            "items": _sample_items(row.get("items")),
        }
    )


def _sample_items(value: object) -> tuple[SampleItem, ...]:
    if not isinstance(value, str):
        raise ValueError("Sample manifest items must be a JSON string.")
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError("Sample manifest items must contain valid JSON.") from exc
    if not isinstance(decoded, list):
        raise ValueError("Sample manifest items must be a JSON array.")

    items: list[SampleItem] = []
    for item in decoded:
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError(
                "Sample manifest item entries must be [ref, metadata] pairs."
            )
        ref, metadata = item
        if not isinstance(ref, list) or len(ref) != 2:
            raise ValueError(
                "Sample manifest item refs must be [role, modality] pairs."
            )
        try:
            role, modality = Role(ref[0]), Modality(ref[1])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Sample manifest item ref has an invalid role or modality."
            ) from exc
        if not isinstance(metadata, Mapping) or any(
            not isinstance(key, str) for key in metadata
        ):
            raise ValueError("Sample manifest item metadata must be a JSON object.")
        items.append(((role, modality), dict(metadata)))
    return tuple(items)


def _view_entry(row: dict[str, Any]) -> ViewManifestEntry:
    role, modality, view = view_from_dict(row)
    return ViewManifestEntry(
        **{
            **row,
            "role": role,
            "modality": modality,
            "view": view,
        }
    )


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True)


def _read_view_manifest_rows(
    root: str | Path,
    view: tuple[Role, Modality, View],
    *,
    row_group: int | None = None,
    cache: ManifestParquetCache | None = None,
) -> Iterator[dict[str, Any]]:
    path = view_manifest_parquet_path(root, view)
    yield from _read_manifest_rows(
        path,
        _VIEW_SCHEMA,
        kind="view",
        row_group=row_group,
        cache=cache,
    )


def _read_view_manifest_indexes(
    root: str | Path,
    view: tuple[Role, Modality, View],
    *,
    cache: ManifestParquetCache | None = None,
) -> Iterator[int]:
    path = view_manifest_parquet_path(root, view)
    active_cache = _active_cache(cache)
    with active_cache.hold():
        parquet = _validated_parquet(
            path,
            _VIEW_SCHEMA,
            kind="view",
            cache=active_cache,
        )
        row_group_count = parquet.metadata.num_row_groups
    for row_group in range(row_group_count):
        with active_cache.hold():
            parquet = _validated_parquet(
                path,
                _VIEW_SCHEMA,
                kind="view",
                cache=active_cache,
            )
            batches = tuple(
                parquet.iter_batches(
                    batch_size=4096,
                    row_groups=[row_group],
                    columns=["sample_index"],
                )
            )
        for batch in batches:
            indexes = batch.column(0)
            for position in range(len(indexes)):
                sample_index = indexes[position].as_py()
                if sample_index is None:
                    raise ValueError("View manifest sample_index cannot contain nulls.")
                yield int(sample_index)


def _manifest_layout(
    path: str | Path,
    fields: tuple[tuple[str, str], ...],
    *,
    kind: str,
    cache: ManifestParquetCache | None = None,
) -> tuple[int, tuple[int, ...]]:
    active_cache = _active_cache(cache)
    with active_cache.hold():
        parquet = _validated_parquet(path, fields, kind=kind, cache=active_cache)
        metadata = parquet.metadata
        return int(metadata.num_rows), tuple(
            int(metadata.row_group(index).num_rows)
            for index in range(metadata.num_row_groups)
        )


def _validated_parquet(
    path: str | Path,
    fields: tuple[tuple[str, str], ...],
    *,
    kind: str,
    cache: ManifestParquetCache | None = None,
    fingerprint: _StatFingerprint | None = None,
):
    pa, _ = pyarrow()
    parquet = _active_cache(cache).get(path, fingerprint=fingerprint)
    actual = parquet.schema_arrow
    expected = parquet_schema(pa, fields)
    if not actual.equals(expected, check_metadata=False):
        raise ValueError(
            f"Store schema {STORE_SCHEMA_VERSION} {kind} manifest schema "
            "does not match expected fields."
        )
    return parquet


def _read_manifest_rows(
    path: str | Path,
    fields: tuple[tuple[str, str], ...],
    *,
    kind: str,
    row_group: int | None = None,
    cache: ManifestParquetCache | None = None,
    fingerprint: _StatFingerprint | None = None,
) -> Iterator[dict[str, Any]]:
    active_cache = _active_cache(cache)
    resolved = Path(path).expanduser().resolve()
    if fingerprint is None:
        fingerprint = _stat_fingerprint(resolved.stat())
    with active_cache.hold():
        parquet = _validated_parquet(
            resolved,
            fields,
            kind=kind,
            cache=active_cache,
            fingerprint=fingerprint,
        )
        row_groups = (
            range(parquet.metadata.num_row_groups)
            if row_group is None
            else (row_group,)
        )
    for current_row_group in row_groups:
        with active_cache.hold():
            parquet = _validated_parquet(
                resolved,
                fields,
                kind=kind,
                cache=active_cache,
                fingerprint=fingerprint,
            )
            rows = tuple(parquet.read_row_group(current_row_group).to_pylist())
        yield from rows


def _read_manifest_row_group(
    path: str | Path,
    fields: tuple[tuple[str, str], ...],
    *,
    kind: str,
    row_group: int,
    decode: Callable[[dict[str, Any]], _EntryT],
    cache: ManifestParquetCache | None = None,
    row_group_cache: ManifestRowGroupCache | None = None,
    fingerprint: _StatFingerprint | None = None,
) -> tuple[_EntryT, ...]:
    resolved = Path(path).expanduser().resolve()
    if fingerprint is None:
        fingerprint = _stat_fingerprint(resolved.stat())
    decoded_cache = row_group_cache or _DEFAULT_ROW_GROUP_CACHE
    cached = decoded_cache.get(
        resolved,
        row_group,
        fingerprint=fingerprint,
    )
    if cached is not None:
        return cast(tuple[_EntryT, ...], cached)
    active_cache = _active_cache(cache)
    for attempt in range(_ROW_GROUP_READ_ATTEMPTS):
        try:
            rows = tuple(
                _read_manifest_rows(
                    resolved,
                    fields,
                    kind=kind,
                    row_group=row_group,
                    cache=active_cache,
                    fingerprint=fingerprint,
                )
            )
        except SystemError:
            active_cache.discard(resolved)
            if attempt + 1 >= _ROW_GROUP_READ_ATTEMPTS:
                raise
        else:
            return cast(
                tuple[_EntryT, ...],
                decoded_cache.put(
                    resolved,
                    row_group,
                    (decode(row) for row in rows),
                    fingerprint=fingerprint,
                ),
            )
    raise AssertionError("unreachable row-group retry state")


def _read_manifest_range(
    path: str | Path,
    fields: tuple[tuple[str, str], ...],
    *,
    kind: str,
    start: int,
    stop: int | None,
    decode: Callable[[dict[str, Any]], Any],
    cache: ManifestParquetCache | None,
    allow_scan: bool = False,
) -> Iterator[Any]:
    """Stream an index range while bounding statistics-free fallback reads."""

    if type(allow_scan) is not bool:
        raise TypeError("allow_scan must be a boolean.")
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        raise ValueError("manifest range start must be a non-negative integer.")
    if stop is not None and (
        isinstance(stop, bool) or not isinstance(stop, int) or stop < start
    ):
        raise ValueError("manifest range stop must be an integer >= start or None.")
    if stop is not None and stop == start:
        return

    active_cache = _active_cache(cache)
    with active_cache.hold():
        parquet = _validated_parquet(path, fields, kind=kind, cache=active_cache)
        column_index = parquet.schema_arrow.get_field_index("sample_index")
        metadata = parquet.metadata
        row_group_metadata = tuple(
            metadata.row_group(row_group)
            for row_group in range(metadata.num_row_groups)
        )
    fallback_rows = 0
    for row_group, group_metadata in enumerate(row_group_metadata):
        statistics = (
            group_metadata.column(column_index).statistics
            if column_index >= 0
            else None
        )
        usable_statistics = False
        lower = upper = 0
        if statistics is not None and statistics.has_min_max:
            try:
                lower = int(statistics.min)
                upper = int(statistics.max)
            except (TypeError, ValueError, OverflowError):
                pass
            else:
                usable_statistics = lower <= upper
            if usable_statistics and (
                upper < start or (stop is not None and lower >= stop)
            ):
                continue

        if not usable_statistics and not allow_scan:
            fallback_rows += int(group_metadata.num_rows)
            if fallback_rows > _MAX_MANIFEST_RANGE_FALLBACK_ROWS:
                raise RuntimeError(
                    f"{kind.capitalize()} manifest range read would "
                    "synchronously scan more than "
                    f"{_MAX_MANIFEST_RANGE_FALLBACK_ROWS} rows without "
                    "usable sample_index statistics; pass allow_scan=True "
                    "for an explicit full scan."
                )

        for row in _read_manifest_rows(
            path,
            fields,
            kind=kind,
            row_group=row_group,
            cache=active_cache,
        ):
            index = row.get("sample_index")
            if type(index) is int and index >= start and (stop is None or index < stop):
                yield decode(row)


_SAMPLE_SCHEMA = (
    ("sample_id", "string"),
    ("sample_index", "int64"),
    ("items", "string"),
)
_VIEW_SCHEMA = (
    ("modality", "string"),
    ("role", "string"),
    ("view", "string"),
    ("sample_index", "int64"),
    ("shard", "string"),
    ("key", "string"),
)


def _close_parquet(parquet: Any) -> None:
    close = getattr(parquet, "close", None)
    if callable(close):
        close()
