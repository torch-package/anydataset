"""Persist and load payload-local sample index plans for store readers."""

from __future__ import annotations

import hashlib
import heapq
import json
import logging
import mmap
import os
import threading
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Any

from ..._io.files import (
    PortableStatFingerprint,
    StatFingerprint,
    portable_stat_fingerprint,
    stat_fingerprint,
)
from ...types.item import Modality, Role, View
from .._refs import validate_entry_ref, view_path
from ..manifest.index import SampleManifestSequence, StoreViews
from ..jsonio import read_json, write_json
from ..manifest.schema import ViewManifestEntry
from ..manifest.io import (
    ManifestParquetCache,
    read_samples_manifest,
    read_view_manifest,
)
from ..paths import (
    payload_groups_path,
    samples_parquet_path,
    view_manifest_parquet_path,
)

PAYLOAD_GROUPS_VERSION = 2
# Arithmetic-progression intersection is exact but can require pairwise checks
# when progression intervals overlap.  Keep that ambiguous validation bounded;
# interval-disjoint plans take the O(G log G) sweep below without using budget.
_MAX_PROGRESSION_OVERLAP_CHECKS = 4096
# A persisted sidecar is a single JSON document.  Small plans retain the
# historical eager path (and its in-memory cache), while large documents are
# streamed from an mmap-backed reader so the first shuffled window does not
# wait for Python to allocate every group.  The threshold is deliberately a
# byte budget rather than a sample-count heuristic: a pathological sidecar
# can contain many short runs even for a modest sample count.
_LAZY_SIDECAR_BYTES = 256 * 1024
# Keep exact global progression validation bounded in the lazy path.  The
# checksum and per-group bounds are still checked for arbitrarily large plans;
# small/medium plans additionally use the existing exact overlap validator.
_LAZY_VALIDATION_GROUPS = 4096
_JSON_WHITESPACE = frozenset((9, 10, 13, 32))
ViewRef = tuple[Role, Modality, View]
PayloadKey = tuple[tuple[ViewRef, str], ...]
PayloadLayoutFingerprint = tuple[StatFingerprint, ...]


@dataclass(frozen=True)
class PayloadGroup:
    start: int
    step: int
    count: int

    def indexes(self) -> range:
        return range(self.start, self.start + self.step * self.count, self.step)


PayloadGroups = tuple[tuple[PayloadGroup, ...], ...]

# Sequential readers need payload-local groups for batching, but must not wait
# for the persisted sidecar (which is a whole-dataset JSON document).  Bound
# each emitted group so a single oversized shard cannot delay the first batch.
_SEQUENTIAL_GROUP_SAMPLE_CHUNK = 4096


class PayloadGroupCache:
    def __init__(self) -> None:
        self.fingerprint: PayloadLayoutFingerprint | None = None
        self.groups: PayloadGroups | None = None
        self._lock = threading.RLock()

    def get(
        self,
        fingerprint: PayloadLayoutFingerprint,
        load: Callable[[], PayloadGroups],
    ) -> PayloadGroups:
        with self._lock:
            if self.fingerprint != fingerprint or self.groups is None:
                self.groups = load()
                self.fingerprint = fingerprint
            return self.groups

    def __getstate__(self) -> dict[str, object]:
        return {}

    def __setstate__(self, state: dict[str, object]) -> None:
        self.__init__()


def write_payload_groups(
    root: str | Path,
    views: tuple[ViewRef, ...],
    sample_count: int,
) -> Path:
    root = Path(root)
    fingerprints = {
        _relative_path(root, samples_parquet_path(root)): list(
            stat_fingerprint(samples_parquet_path(root).stat())
        )
    }
    portable_fingerprints = {
        _relative_path(root, samples_parquet_path(root)): list(
            portable_stat_fingerprint(samples_parquet_path(root).stat())
        )
    }
    for view in views:
        path = view_manifest_parquet_path(root, view)
        fingerprints[_relative_path(root, path)] = list(stat_fingerprint(path.stat()))
        portable_fingerprints[_relative_path(root, path)] = list(
            portable_stat_fingerprint(path.stat())
        )

    cache = ManifestParquetCache(max_open_files=max(16, len(views) + 1))
    try:
        groups = _manifest_groups(root, views, sample_count, cache=cache, report=True)
    finally:
        cache.close()
    encoded = [
        [[group.start, group.step, group.count] for group in bucket]
        for bucket in groups
    ]
    path = payload_groups_path(root)
    write_json(
        path,
        {
            "version": PAYLOAD_GROUPS_VERSION,
            "sample_count": sample_count,
            "fingerprints": fingerprints,
            "portable_fingerprints": portable_fingerprints,
            "groups": encoded,
            "groups_sha256": _groups_checksum(encoded),
        },
    )
    return path


def read_payload_groups(root: str | Path) -> dict[str, Any] | None:
    try:
        data = read_json(payload_groups_path(root))
    except (FileNotFoundError, OSError, TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    version = data.get("version")
    if type(version) is not int or version != PAYLOAD_GROUPS_VERSION:
        return None
    if type(data.get("sample_count")) is not int:
        return None
    if not isinstance(data.get("fingerprints"), dict):
        return None
    if not isinstance(data.get("groups"), list):
        return None
    if not isinstance(data.get("groups_sha256"), str):
        return None
    return data


def payload_groups_sidecar_is_large(root: str | Path) -> bool:
    """Return whether the persisted sidecar should use the streaming path.

    This check intentionally performs only one metadata lookup.  Missing or
    inaccessible sidecars stay on the strict loader path so its existing
    error/fallback semantics remain unchanged.
    """

    try:
        return payload_groups_path(root).stat().st_size >= _LAZY_SIDECAR_BYTES
    except OSError:
        return False


def payload_groups(
    root: Path,
    samples: SampleManifestSequence,
    views: StoreViews,
    cache: PayloadGroupCache,
    *,
    allow_scan: bool = False,
) -> PayloadGroups:
    fingerprint = layout_fingerprint(root, views)
    return cache.get(
        fingerprint,
        lambda: load_payload_groups(
            root,
            samples,
            views,
            allow_scan=allow_scan,
        ),
    )


def load_payload_groups(
    root: Path,
    samples: SampleManifestSequence,
    views: StoreViews,
    *,
    allow_scan: bool = False,
) -> PayloadGroups:
    if len(samples) == 0:
        return ()
    sidecar = read_payload_groups(root)
    if sidecar is not None:
        groups = groups_from_sidecar(root, len(samples), views, sidecar)
        if groups is not None:
            return groups
    if allow_scan:
        return scan_payload_groups(samples, views)
    raise ValueError(
        "Store payload groups sidecar is missing or invalid; "
        "rebuild the store payload groups before shuffling."
    )


def groups_from_sidecar(
    root: Path,
    sample_count: int,
    views: StoreViews,
    sidecar: Mapping[str, Any],
) -> PayloadGroups | None:
    if sample_count == 0:
        return ()
    if not views:
        return None
    if sidecar.get("sample_count") != sample_count:
        return None
    fingerprints = sidecar.get("fingerprints")
    portable_fingerprints = sidecar.get("portable_fingerprints")
    raw_groups = sidecar.get("groups")
    checksum = sidecar.get("groups_sha256")
    if (
        not isinstance(fingerprints, Mapping)
        or not isinstance(raw_groups, list)
        or not isinstance(checksum, str)
        or _groups_checksum(raw_groups) != checksum
    ):
        return None

    paths = [samples_parquet_path(root)]
    paths.extend(view_manifest_parquet_path(root, view) for view in views)
    for path in paths:
        key = _relative_path(root, path)
        expected = fingerprints.get(key)
        portable = (
            portable_fingerprints.get(key)
            if isinstance(portable_fingerprints, Mapping)
            else None
        )
        stat = path.stat()
        if not _fingerprint_matches(expected, stat_fingerprint(stat)) and not (
            _fingerprint_matches(portable, portable_stat_fingerprint(stat))
        ):
            return None

    groups: list[tuple[PayloadGroup, ...]] = []
    covered = 0
    for raw_bucket in raw_groups:
        if not isinstance(raw_bucket, list) or not raw_bucket:
            return None
        bucket: list[PayloadGroup] = []
        previous = -1
        for raw in raw_bucket:
            if (
                not isinstance(raw, list)
                or len(raw) != 3
                or any(type(value) is not int for value in raw)
            ):
                return None
            start, step, count = raw
            if start < 0 or step <= 0 or count <= 0 or start <= previous:
                return None
            last = start + step * (count - 1)
            if last >= sample_count:
                return None
            bucket.append(PayloadGroup(start, step, count))
            previous = last
            covered += count
        groups.append(tuple(bucket))
    if covered != sample_count:
        return None
    decoded = tuple(groups)
    if not _covers_dense_indexes(decoded, sample_count):
        return None
    return decoded


class _MappedJSON:
    """Small, forward-only JSON cursor used for the large sidecar path.

    ``json.load`` necessarily constructs the complete ``groups`` list.  This
    cursor only materializes scalar metadata and one arithmetic progression at
    a time.  It is intentionally private and specialized to the sidecar
    schema; callers that need a regular mapping continue to use
    :func:`read_payload_groups`.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._file = path.open("rb")
        self._map: mmap.mmap | None = None
        try:
            stat = os.fstat(self._file.fileno())
            if stat.st_size <= 0:
                raise ValueError("empty sidecar")
            self.fingerprint = stat_fingerprint(stat)
            self._map = mmap.mmap(
                self._file.fileno(),
                0,
                access=mmap.ACCESS_READ,
            )
            # The writer publishes sidecars atomically.  If a replacement
            # raced the open, discard this snapshot rather than mixing bytes
            # from two revisions.
            if stat_fingerprint(path.stat()) != self.fingerprint:
                raise ValueError("sidecar changed while opening")
        except BaseException:
            self.close()
            raise
        self.position = 0

    @property
    def size(self) -> int:
        mapped = self._map
        if mapped is None:
            raise ValueError("sidecar cursor is closed")
        return len(mapped)

    def close(self) -> None:
        mapped = self._map
        self._map = None
        try:
            if mapped is not None:
                mapped.close()
        finally:
            self._file.close()

    def _data(self) -> mmap.mmap:
        mapped = self._map
        if mapped is None:
            raise ValueError("sidecar cursor is closed")
        return mapped

    def peek(self) -> int | None:
        if self.position >= self.size:
            return None
        return self._data()[self.position]

    def skip_whitespace(self) -> None:
        data = self._data()
        size = len(data)
        position = self.position
        while position < size and data[position] in _JSON_WHITESPACE:
            position += 1
        self.position = position

    def expect(self, character: int) -> None:
        self.skip_whitespace()
        if self.peek() != character:
            raise ValueError(
                f"unexpected sidecar byte at offset {self.position}; "
                f"expected {chr(character)!r}"
            )
        self.position += 1

    def value_end(self, start: int | None = None) -> int:
        data = self._data()
        size = len(data)
        if start is None:
            self.skip_whitespace()
            start = self.position
        if start >= size:
            raise ValueError("unexpected end of sidecar")
        first = data[start]
        if first == ord('"'):
            position = start + 1
            escaped = False
            while position < size:
                byte = data[position]
                if escaped:
                    escaped = False
                elif byte == ord("\\"):
                    escaped = True
                elif byte == ord('"'):
                    return position + 1
                position += 1
            raise ValueError("unterminated sidecar string")
        if first in (ord("{"), ord("[")):
            closing = {ord("{"): ord("}"), ord("["): ord("]")}
            stack = [closing[first]]
            position = start + 1
            in_string = False
            escaped = False
            while position < size:
                byte = data[position]
                if in_string:
                    if escaped:
                        escaped = False
                    elif byte == ord("\\"):
                        escaped = True
                    elif byte == ord('"'):
                        in_string = False
                elif byte == ord('"'):
                    in_string = True
                elif byte in closing:
                    stack.append(closing[byte])
                elif byte in (ord("}"), ord("]")):
                    if not stack or byte != stack[-1]:
                        raise ValueError("mismatched sidecar delimiters")
                    stack.pop()
                    if not stack:
                        return position + 1
                position += 1
            raise ValueError("unterminated sidecar container")

        position = start
        delimiters = _JSON_WHITESPACE | {ord(","), ord("}"), ord("]")}
        while position < size and data[position] not in delimiters:
            position += 1
        return position

    def read_value(self) -> Any:
        self.skip_whitespace()
        start = self.position
        end = self.value_end(start)
        try:
            value = json.loads(bytes(self._data()[start:end]))
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError("invalid sidecar JSON value") from error
        self.position = end
        return value

    def read_string(self) -> str:
        value = self.read_value()
        if not isinstance(value, str):
            raise ValueError("sidecar object keys must be strings")
        return value

    def read_int(self) -> int:
        value = self.read_value()
        if type(value) is not int:
            raise ValueError("sidecar group values must be integers")
        return value


@dataclass
class _LazyGroupState:
    digest: Any
    covered: int = 0
    index_sum: int = 0
    index_square_sum: int = 0
    group_count: int = 0
    bucket_count: int = 0
    first_index: int | None = None
    last_index: int | None = None
    validation_buckets: list[tuple[PayloadGroup, ...]] | None = None


def iter_payload_groups_from_sidecar(
    root: str | Path,
    sample_count: int,
    views: StoreViews,
    *,
    prefix: int | None = None,
) -> Iterator[PayloadGroup]:
    """Stream validated payload groups from a large v2 sidecar.

    The persisted format remains unchanged.  The sidecar's canonical group
    checksum and layout fingerprints are checked when the iterator reaches
    the end of the document; per-group bounds are checked before each yield.
    This lets the shuffle planner produce a bounded first window without
    constructing the complete Python group tree.  Small plans continue to use
    :func:`load_payload_groups`, which performs the historical eager global
    coverage validation.
    """

    if isinstance(sample_count, bool) or not isinstance(sample_count, int):
        raise TypeError("sample_count must be an integer.")
    if sample_count < 0:
        raise ValueError("sample_count must be non-negative.")
    if prefix is not None:
        if isinstance(prefix, bool) or not isinstance(prefix, int):
            raise TypeError("prefix must be an integer or None.")
        if prefix < 0 or prefix > sample_count:
            raise ValueError("prefix must be within sample_count.")
    if sample_count == 0:
        return
    if not views:
        raise ValueError("Store payload groups require at least one store view.")

    path = payload_groups_path(root)
    try:
        cursor = _MappedJSON(path)
    except (FileNotFoundError, OSError, TypeError, ValueError) as error:
        raise ValueError(
            "Store payload groups sidecar is missing or invalid; "
            "rebuild the store payload groups before shuffling."
        ) from error

    state = _LazyGroupState(
        digest=hashlib.sha256(),
        validation_buckets=[],
    )
    try:
        yield from _stream_sidecar_groups(
            cursor,
            root,
            sample_count,
            views,
            prefix,
            state,
        )
    except GeneratorExit:
        raise
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(
            "Store payload groups sidecar is missing or invalid; "
            "rebuild the store payload groups before shuffling."
        ) from error
    finally:
        try:
            cursor.close()
        except OSError:
            pass


def _stream_sidecar_groups(
    cursor: _MappedJSON,
    root: str | Path,
    sample_count: int,
    views: StoreViews,
    prefix: int | None,
    state: _LazyGroupState,
) -> Iterator[PayloadGroup]:
    cursor.expect(ord("{"))
    fields: dict[str, Any] = {}
    seen: set[str] = set()
    cursor.skip_whitespace()
    if cursor.peek() == ord("}"):
        raise ValueError("sidecar object is empty")

    while True:
        key = cursor.read_string()
        if key in seen:
            raise ValueError(f"duplicate sidecar field {key!r}")
        seen.add(key)
        cursor.expect(ord(":"))
        if key == "groups":
            yield from _stream_group_array(cursor, sample_count, prefix, state)
        elif key in {
            "version",
            "sample_count",
            "fingerprints",
            "portable_fingerprints",
            "groups_sha256",
        }:
            fields[key] = cursor.read_value()
        else:
            # Preserve the eager loader's forward-compatible treatment of
            # unknown fields without materializing a potentially huge value.
            cursor.skip_whitespace()
            start = cursor.position
            end = cursor.value_end(start)
            if end <= start:
                raise ValueError("missing sidecar field value")
            cursor.position = end

        cursor.skip_whitespace()
        separator = cursor.peek()
        if separator == ord(","):
            cursor.position += 1
            cursor.skip_whitespace()
            continue
        if separator == ord("}"):
            cursor.position += 1
            break
        raise ValueError("invalid sidecar object separator")

    cursor.skip_whitespace()
    if cursor.position != cursor.size:
        raise ValueError("trailing data after sidecar object")
    _finish_stream_validation(
        cursor,
        root,
        sample_count,
        views,
        fields,
        seen,
        state,
    )


def _stream_group_array(
    cursor: _MappedJSON,
    sample_count: int,
    prefix: int | None,
    state: _LazyGroupState,
) -> Iterator[PayloadGroup]:
    if state.bucket_count != 0 or state.group_count != 0:
        raise ValueError("duplicate groups value")
    cursor.expect(ord("["))
    state.digest.update(b"[")
    first_bucket = True
    while True:
        cursor.skip_whitespace()
        if cursor.peek() == ord("]"):
            cursor.position += 1
            state.digest.update(b"]")
            return
        if not first_bucket:
            cursor.expect(ord(","))
            state.digest.update(b",")
        cursor.expect(ord("["))
        state.digest.update(b"[")
        first_group = True
        previous = -1
        bucket: list[PayloadGroup] = []
        while True:
            cursor.skip_whitespace()
            if cursor.peek() == ord("]"):
                cursor.position += 1
                if first_group:
                    raise ValueError("payload group bucket must not be empty")
                state.digest.update(b"]")
                state.bucket_count += 1
                if state.validation_buckets is not None:
                    state.validation_buckets.append(tuple(bucket))
                break
            if not first_group:
                cursor.expect(ord(","))
                state.digest.update(b",")
            cursor.expect(ord("["))
            start = cursor.read_int()
            cursor.expect(ord(","))
            step = cursor.read_int()
            cursor.expect(ord(","))
            count = cursor.read_int()
            cursor.expect(ord("]"))
            state.digest.update(f"[{start},{step},{count}]".encode("ascii"))

            if start < 0 or step <= 0 or count <= 0 or start <= previous:
                raise ValueError("invalid payload group progression")
            last = start + step * (count - 1)
            if last >= sample_count:
                raise ValueError("payload group exceeds sample_count")
            group = PayloadGroup(start, step, count)
            previous = last
            state.covered += count
            if state.covered > sample_count:
                raise ValueError("payload groups cover more than sample_count")
            state.index_sum += count * (2 * start + step * (count - 1)) // 2
            state.index_square_sum += (
                count * start * start
                + start * step * count * (count - 1)
                + step * step * count * (count - 1) * (2 * count - 1) // 6
            )
            state.group_count += 1
            if state.first_index is None or start < state.first_index:
                state.first_index = start
            if state.last_index is None or last > state.last_index:
                state.last_index = last
            if state.validation_buckets is not None:
                bucket.append(group)
                if state.group_count > _LAZY_VALIDATION_GROUPS:
                    state.validation_buckets = None
                    bucket.clear()

            if prefix is None or start < prefix:
                clipped_count = count
                if prefix is not None:
                    clipped_count = min(
                        count,
                        (prefix - start - 1) // step + 1,
                    )
                if clipped_count > 0:
                    yield PayloadGroup(start, step, clipped_count)
            first_group = False
        first_bucket = False


def _finish_stream_validation(
    cursor: _MappedJSON,
    root: str | Path,
    sample_count: int,
    views: StoreViews,
    fields: Mapping[str, Any],
    seen: set[str],
    state: _LazyGroupState,
) -> None:
    required = {"version", "sample_count", "fingerprints", "groups", "groups_sha256"}
    if not required.issubset(seen):
        raise ValueError("sidecar is missing required fields")
    version = fields.get("version")
    if type(version) is not int or version != PAYLOAD_GROUPS_VERSION:
        raise ValueError("unsupported payload groups sidecar version")
    if (
        type(fields.get("sample_count")) is not int
        or fields.get("sample_count") != sample_count
    ):
        raise ValueError("payload groups sample_count does not match store")
    fingerprints = fields.get("fingerprints")
    if not isinstance(fingerprints, Mapping):
        raise ValueError("payload groups fingerprints are invalid")
    checksum = fields.get("groups_sha256")
    if not isinstance(checksum, str) or state.digest.hexdigest() != checksum:
        raise ValueError("payload groups checksum is invalid")
    if state.covered != sample_count or state.group_count == 0:
        raise ValueError("payload groups do not cover the store")
    if state.first_index != 0 or state.last_index != sample_count - 1:
        raise ValueError("payload groups do not cover the store bounds")
    if state.index_sum != sample_count * (sample_count - 1) // 2:
        raise ValueError("payload groups do not cover the store indexes")
    expected_square_sum = (
        sample_count * (sample_count - 1) * (2 * sample_count - 1) // 6
    )
    if state.index_square_sum != expected_square_sum:
        raise ValueError("payload groups do not cover the store indexes")
    if state.validation_buckets is not None and not _covers_dense_indexes(
        tuple(state.validation_buckets),
        sample_count,
    ):
        raise ValueError("payload groups overlap or leave gaps")

    portable_fingerprints = fields.get("portable_fingerprints")
    paths = [samples_parquet_path(Path(root))]
    paths.extend(view_manifest_parquet_path(Path(root), view) for view in views)
    for path in paths:
        key = _relative_path(Path(root), path)
        expected = fingerprints.get(key)
        portable = (
            portable_fingerprints.get(key)
            if isinstance(portable_fingerprints, Mapping)
            else None
        )
        stat = path.stat()
        if not _fingerprint_matches(expected, stat_fingerprint(stat)) and not (
            _fingerprint_matches(portable, portable_stat_fingerprint(stat))
        ):
            raise ValueError("payload group manifest fingerprint mismatch")

    if stat_fingerprint(payload_groups_path(root).stat()) != cursor.fingerprint:
        raise ValueError("payload groups sidecar changed while reading")


def layout_fingerprint(
    root: Path,
    views: StoreViews,
) -> PayloadLayoutFingerprint:
    paths = [samples_parquet_path(root)]
    paths.extend(view_manifest_parquet_path(root, view) for view in views)
    return tuple(stat_fingerprint(path.stat()) for path in paths)


def scan_payload_groups(
    samples: SampleManifestSequence,
    views: StoreViews,
) -> PayloadGroups:
    if len(samples) == 0:
        return ()
    selected = tuple(views)
    if not selected:
        raise ValueError("StoreDataset shuffle requires at least one store view.")

    runs: dict[PayloadKey, list[list[int]]] = {}
    for index in range(len(samples)):
        key = payload_key(samples, views, selected, index)
        _append_index(runs.setdefault(key, []), index)
    return _group_runs(runs)


def prefix_payload_groups(
    groups: PayloadGroups,
    sample_count: int,
) -> PayloadGroups:
    """Restrict complete payload groups to the dense sample prefix."""

    if isinstance(sample_count, bool) or not isinstance(sample_count, int):
        raise TypeError("sample_count must be an integer.")
    if sample_count < 0:
        raise ValueError("sample_count must be non-negative.")
    if sample_count == 0:
        return ()

    clipped_buckets: list[tuple[PayloadGroup, ...]] = []
    for bucket in groups:
        clipped: list[PayloadGroup] = []
        for group in bucket:
            if group.start >= sample_count:
                continue
            count = min(
                group.count,
                (sample_count - group.start - 1) // group.step + 1,
            )
            if count > 0:
                clipped.append(PayloadGroup(group.start, group.step, count))
        if clipped:
            clipped_buckets.append(tuple(clipped))

    result = tuple(clipped_buckets)
    if not _covers_dense_indexes(result, sample_count):
        raise ValueError("payload groups do not cover the requested sample prefix.")
    return result


def iter_sequential_payload_groups(
    root: Path,
    samples: SampleManifestSequence,
    views: StoreViews,
    sample_count: int,
    *,
    max_group_samples: int = _SEQUENTIAL_GROUP_SAMPLE_CHUNK,
) -> Iterator[range]:
    """Yield payload-local groups without loading the payload sidecar.

    The manifests are consumed in lockstep and only the requested dense
    prefix is inspected.  This keeps the first group bounded even when a
    producer used one very large payload shard.  Groups are split only within
    one payload key, so batching retains the usual shard-locality guarantee.
    """

    if isinstance(sample_count, bool) or not isinstance(sample_count, int):
        raise TypeError("sample_count must be an integer.")
    if sample_count < 0:
        raise ValueError("sample_count must be non-negative.")
    if (
        isinstance(max_group_samples, bool)
        or not isinstance(max_group_samples, int)
        or max_group_samples <= 0
    ):
        raise ValueError("max_group_samples must be a positive integer.")
    if sample_count == 0:
        return

    selected = tuple(views)
    if not selected:
        raise ValueError("StoreDataset shuffle requires at least one store view.")

    # Keep view iterators lazy.  Initializing each iterator reads at most one
    # bounded Parquet batch; no sidecar or complete manifest is materialized.
    cache = getattr(views, "_manifest_cache", None)
    iterators: dict[ViewRef, Iterator[ViewManifestEntry]] = {
        view: iter(read_view_manifest(root, view, cache=cache)) for view in selected
    }
    current: dict[ViewRef, ViewManifestEntry | None] = {
        view: next(iterator, None) for view, iterator in iterators.items()
    }
    pending_advance: set[ViewRef] = set()

    previous_key: PayloadKey | None = None
    group_start = 0
    group_count = 0
    sample_iterator = iter(samples)
    for expected_index in range(sample_count):
        # Defer one-item lookahead until the next requested sample.  This
        # keeps ``next(groups)`` from reading past a bounded first group.
        for view in pending_advance:
            current[view] = next(iterators[view], None)
        pending_advance.clear()
        sample = next(sample_iterator, None)
        if sample is None:
            raise ValueError(
                "Sample manifest ended before the requested sample prefix."
            )
        if sample.sample_index != expected_index:
            raise ValueError("Sample manifest indexes must be dense and increasing.")
        refs = frozenset(ref for ref, _meta in sample.items)
        key: list[tuple[ViewRef, str]] = []
        for view in selected:
            entry = current[view]
            if view[:2] not in refs:
                if entry is not None and entry.sample_index <= expected_index:
                    raise ValueError(
                        f"Store view {view_path(view)} has unexpected sample_index "
                        f"{entry.sample_index}."
                    )
                continue
            if entry is None or entry.sample_index != expected_index:
                raise ValueError(
                    f"Store view {view_path(view)} is missing sample_index "
                    f"{expected_index}."
                )
            validate_entry_ref((entry.role, entry.modality, entry.view), view)
            key.append((view, entry.shard))
            pending_advance.add(view)
        if not key:
            raise ValueError(
                f"Store sample_index {expected_index} has no payload shard."
            )
        payload_key = tuple(key)

        if (
            previous_key is not None
            and payload_key != previous_key
            or group_count >= max_group_samples
        ):
            yield range(group_start, expected_index)
            group_start = expected_index
            group_count = 0
        if previous_key is None or payload_key != previous_key:
            group_start = expected_index
            group_count = 0
        previous_key = payload_key
        group_count += 1

    if group_count:
        yield range(group_start, group_start + group_count)


def ordered_payload_groups(groups: PayloadGroups) -> Iterator[range]:
    heap: list[tuple[int, int, Iterator[int]]] = []
    for bucket_index, bucket in enumerate(groups):
        iterator = _bucket_indexes(bucket)
        first = next(iterator, None)
        if first is not None:
            heapq.heappush(heap, (first, bucket_index, iterator))

    active_bucket: int | None = None
    start = 0
    previous = -1
    while heap:
        index, bucket_index, iterator = heapq.heappop(heap)
        if active_bucket != bucket_index or index != previous + 1:
            if active_bucket is not None:
                yield range(start, previous + 1)
            active_bucket = bucket_index
            start = index
        previous = index
        following = next(iterator, None)
        if following is not None:
            heapq.heappush(heap, (following, bucket_index, iterator))
    if active_bucket is not None:
        yield range(start, previous + 1)


def payload_key(
    samples: SampleManifestSequence,
    store_views: StoreViews,
    views: tuple[ViewRef, ...],
    index: int,
) -> PayloadKey:
    sample = samples[index]
    sample_refs = frozenset(ref for ref, _meta in sample.items)
    key: list[tuple[ViewRef, str]] = []
    for view in views:
        if view[:2] not in sample_refs:
            continue
        entry = store_views[view].entries_by_index[index]
        if entry is None:
            raise ValueError(
                f"Store view {view_path(view)} is missing sample_index {index}."
            )
        key.append((view, entry.shard))
    if not key:
        raise ValueError(
            f"Store sample_index {index} has no payload shard for selected views."
        )
    return tuple(key)


def _manifest_groups(
    root: Path,
    views: tuple[ViewRef, ...],
    sample_count: int,
    *,
    cache: ManifestParquetCache,
    report: bool = False,
) -> PayloadGroups:
    if sample_count == 0:
        return ()
    if not views:
        raise ValueError("Store samples require at least one payload view.")

    iterators: dict[ViewRef, Iterator[ViewManifestEntry]] = {
        view: iter(read_view_manifest(root, view, cache=cache)) for view in views
    }
    current = {view: next(iterator, None) for view, iterator in iterators.items()}
    runs: dict[PayloadKey, list[list[int]]] = {}
    actual_count = 0
    previous_key: PayloadKey | None = None
    run_length = run_count = singletons = 0
    for sample in read_samples_manifest(root, cache=cache):
        if sample.sample_index != actual_count:
            raise ValueError("Sample manifest indexes must be dense and increasing.")
        refs = frozenset(ref for ref, _meta in sample.items)
        key: list[tuple[ViewRef, str]] = []
        for view in views:
            entry = current[view]
            if view[:2] not in refs:
                if entry is not None and entry.sample_index <= sample.sample_index:
                    raise ValueError(
                        f"Store view {view_path(view)} has unexpected sample_index "
                        f"{entry.sample_index}."
                    )
                continue
            if entry is None or entry.sample_index != sample.sample_index:
                raise ValueError(
                    f"Store view {view_path(view)} is missing sample_index "
                    f"{sample.sample_index}."
                )
            validate_entry_ref((entry.role, entry.modality, entry.view), view)
            key.append((view, entry.shard))
            current[view] = next(iterators[view], None)
        if not key:
            raise ValueError(
                f"Store sample_index {sample.sample_index} has no payload shard."
            )
        current_key = tuple(key)
        if current_key != previous_key:
            singletons += int(run_length == 1)
            run_count += 1
            run_length = 0
        run_length += 1
        previous_key = current_key
        _append_index(runs.setdefault(current_key, []), sample.sample_index)
        actual_count += 1

    if actual_count != sample_count:
        raise ValueError("Sample manifest row count does not match sample_count.")
    if any(entry is not None for entry in current.values()):
        raise ValueError("View manifest contains sample indexes outside the dataset.")
    if report:
        singletons += int(run_length == 1)
        logger = logging.getLogger(__name__)
        logger.info(
            "payload layout: samples=%d contiguous_runs=%d mean_run_samples=%.2f "
            "singleton_runs=%d payload_keys=%d",
            sample_count,
            run_count,
            sample_count / run_count,
            singletons,
            len(runs),
        )
        if (
            run_count >= 128
            and singletons >= run_count * 0.9
            and len(runs) * 2 < run_count
        ):
            logger.warning(
                "Interleaved payload layout: %d/%d contiguous runs are singletons; "
                "shuffle=False planning cannot batch across these runs. "
                "Repack the store in canonical sample order.",
                singletons,
                run_count,
            )
    return _group_runs(runs)


def _append_index(runs: list[list[int]], index: int) -> None:
    if not runs:
        runs.append([index, 1, 1])
        return
    start, step, count = runs[-1]
    if count == 1:
        runs[-1][1] = index - start
        runs[-1][2] = 2
        return
    if index == start + step * count:
        runs[-1][2] += 1
        return
    runs.append([index, 1, 1])


def _group_runs(runs: Mapping[PayloadKey, list[list[int]]]) -> PayloadGroups:
    return tuple(
        tuple(PayloadGroup(start, step, count) for start, step, count in key_runs)
        for key_runs in runs.values()
    )


def _bucket_indexes(bucket: tuple[PayloadGroup, ...]) -> Iterator[int]:
    for group in bucket:
        yield from group.indexes()


def _covers_dense_indexes(groups: PayloadGroups, sample_count: int) -> bool:
    if sample_count == 0:
        return not groups

    progressions: list[PayloadGroup] = []
    covered = 0
    for bucket in groups:
        for group in bucket:
            if group.start < 0 or group.step <= 0 or group.count <= 0:
                return False
            last = group.start + group.step * (group.count - 1)
            if last >= sample_count:
                return False
            covered += group.count
            progressions.append(group)
    if covered != sample_count or not progressions:
        return False

    # Every progression is bounded to [0, sample_count).  If the progressions
    # are pairwise disjoint and contain sample_count values, their union is the
    # dense sample-index universe.  Sweep interval-overlapping progressions in
    # start order so the common case is O(G log G); a hostile sidecar with many
    # overlapping intervals is rejected after a fixed CRT-check budget.
    ordered = sorted(
        progressions,
        key=lambda group: (
            group.start,
            group.start + group.step * (group.count - 1),
        ),
    )
    active: list[tuple[int, int, PayloadGroup]] = []
    overlap_checks = 0
    for sequence, group in enumerate(ordered):
        while active and active[0][0] < group.start:
            heapq.heappop(active)
        overlap_checks += len(active)
        if overlap_checks > _MAX_PROGRESSION_OVERLAP_CHECKS:
            return False
        for _last, _sequence, other in active:
            if _progressions_overlap(group, other):
                return False
        last = group.start + group.step * (group.count - 1)
        heapq.heappush(active, (last, sequence, group))
    return True


def _progressions_overlap(left: PayloadGroup, right: PayloadGroup) -> bool:
    """Return whether two finite arithmetic progressions share an index."""

    left_last = left.start + left.step * (left.count - 1)
    right_last = right.start + right.step * (right.count - 1)
    lower = max(left.start, right.start)
    upper = min(left_last, right_last)
    if lower > upper:
        return False

    common = gcd(left.step, right.step)
    delta = right.start - left.start
    if delta % common:
        return False

    right_period = right.step // common
    if right_period == 1:
        multiplier = 0
    else:
        multiplier = (
            (delta // common) * pow(left.step // common, -1, right_period)
        ) % right_period
    first = left.start + left.step * multiplier
    period = left.step * right_period
    if first < lower:
        first += (lower - first + period - 1) // period * period
    return first <= upper


def _groups_checksum(groups: list[Any]) -> str:
    payload = json.dumps(
        groups,
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _fingerprint_matches(
    value: object,
    fingerprint: StatFingerprint | PortableStatFingerprint,
) -> bool:
    return (
        isinstance(value, list)
        and len(value) == len(fingerprint)
        and all(type(part) is int for part in value)
        and tuple(value) == fingerprint
    )


def _relative_path(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()
