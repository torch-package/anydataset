"""Persist and load payload-local sample index plans for store readers."""

from __future__ import annotations

import hashlib
import heapq
import json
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
        groups = _manifest_groups(root, views, sample_count, cache=cache)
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
        _append_index(runs.setdefault(tuple(key), []), sample.sample_index)
        actual_count += 1

    if actual_count != sample_count:
        raise ValueError("Sample manifest row count does not match sample_count.")
    if any(entry is not None for entry in current.values()):
        raise ValueError("View manifest contains sample indexes outside the dataset.")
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
