"""Shared helpers for indexed resume workflows.

This module owns hidden resume directories, dataset length checks, index
coverage checks, and deterministic batch ids. It does not read or write filter
partitions, metrics, store parts, or store fragments; callers keep those
domain-specific formats at their own layer.
"""

from __future__ import annotations

import errno
import hashlib
import heapq
import os
import shutil
import time
from array import array
from bisect import bisect_right
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any, Iterator, TypeVar, overload

from .._io.permissions import make_directory
from .logging import write_info, write_warning
from .._validation import validate_path_segment

T = TypeVar("T")

_CLEANUP_RESUME_ATTEMPTS = 5
_CLEANUP_RESUME_RETRY_DELAY_SECONDS = 0.2
_CLEANUP_RESUME_RETRY_ERRNOS = {
    errno.ENOTEMPTY,
    errno.EBUSY,
}

# Resume helpers are frequently fed by user supplied iterables.  Keep
# materialization and derived identifiers bounded so an accidental infinite
# iterable cannot pin a worker forever or exhaust process memory.  Large,
# production-scale coverage is represented by ``CompactIndexes``/``range``
# and therefore does not hit these guards.
_MAX_RESUME_MATERIALIZED_ITEMS = 1_000_000
_MAX_RESUME_SLICE_ITEMS = 1_000_000
_MAX_RESUME_BATCH_ITEMS = 1_000_000
_MAX_INDEX_BATCH_ID_ITEMS = 1_000_000
# A compaction heap retains one iterator head per fragment.  Bound the number
# of fragment rows accepted so an unbounded metadata source cannot grow this
# heap indefinitely (ordinary large coverage should use fewer, larger rows).
_MAX_RESUME_FRAGMENT_ENTRIES = 1_000_000
# A corrupt fragment can claim an arbitrarily long monotonically increasing
# index stream.  Keep one fragment's validation/merge path bounded as well;
# callers with larger dense coverage should use the fixed-layout prefix form.
_MAX_RESUME_FRAGMENT_INDEXES = 1_000_000
# Batch identifiers include the first/last index and a decimal digest.  Bound
# the integer width before ``str``/formatting can allocate proportional to a
# caller-controlled arbitrary-precision value.
_MAX_RESUME_INDEX_BITS = 4096
if hasattr(errno, "ESTALE"):
    _CLEANUP_RESUME_RETRY_ERRNOS.add(errno.ESTALE)


def resume_root(output_dir: str | Path) -> Path:
    output_dir = Path(output_dir).expanduser()
    return output_dir.parent / f".{output_dir.name}.resume"


def resume_dir(output_dir: str | Path, name: str) -> Path:
    validate_path_segment("resume dir name", name)
    return resume_root(output_dir) / name


def prepare_resume_dir(output_dir: str | Path, name: str) -> Path:
    output_dir = Path(output_dir).expanduser()
    if output_dir.exists():
        if not output_dir.is_dir():
            raise ValueError(f"Target path exists and is not a directory: {output_dir}")
        if any(output_dir.iterdir()):
            raise ValueError(f"Target directory must be empty: {output_dir}")
    make_directory(output_dir.parent, parents=True, exist_ok=True)
    path = resume_dir(output_dir, name)
    make_directory(path, parents=True, exist_ok=True)
    return path


def cleanup_resume_dir(output_dir: str | Path) -> None:
    cleanup_resume_path(resume_root(output_dir))


def cleanup_resume_path(path: str | Path) -> None:
    """Remove one resume directory, tolerating transient shared-filesystem races."""

    root = Path(path).expanduser()
    if not root.exists():
        return

    last_error: OSError | None = None
    for attempt in range(_CLEANUP_RESUME_ATTEMPTS):
        try:
            shutil.rmtree(root)
            return
        except FileNotFoundError:
            return
        except OSError as exc:
            if exc.errno not in _CLEANUP_RESUME_RETRY_ERRNOS:
                raise
            last_error = exc
            if attempt + 1 < _CLEANUP_RESUME_ATTEMPTS:
                time.sleep(_CLEANUP_RESUME_RETRY_DELAY_SECONDS)

    try:
        stale = quarantine_resume_path(root)
    except OSError as exc:
        if last_error is not None:
            raise last_error from exc
        raise
    if stale is not None:
        write_warning(
            "resume",
            "quarantined resume dir after cleanup failure: "
            f"root={root!s} stale={stale!s} error={last_error!r}",
            event="resume_cleanup_quarantined",
            fields={
                "root": root,
                "stale": stale,
                "error": repr(last_error),
            },
        )


def quarantine_resume_dir(output_dir: str | Path) -> Path | None:
    return quarantine_resume_path(resume_root(output_dir))


def quarantine_resume_path(path: str | Path) -> Path | None:
    """Rename one resume directory aside without depending on its target."""

    root = Path(path).expanduser()
    if not root.exists():
        return None

    suffix = f"{time.time_ns()}-{os.getpid()}"
    stale = root.with_name(f"{root.name}.stale-{suffix}")
    root.replace(stale)
    return stale


def dataset_sample_count(dataset: Any, *, context: str) -> int:
    try:
        count = len(dataset)
    except TypeError as exc:
        raise TypeError(f"{context} requires a dataset with __len__().") from exc
    if not isinstance(count, int):
        raise TypeError("dataset __len__() must return an integer.")
    if count < 0:
        raise ValueError("dataset length must be non-negative.")
    return count


def validate_completed_indexes(indexes: Iterable[int], expected: int) -> frozenset[int]:
    _validate_expected(expected)
    if isinstance(indexes, frozenset):
        # The frozenset fast path used to bypass the materialization guard.
        # Reject an oversized caller-owned set before any downstream helper can
        # retain another reference or iterate its entire contents.
        try:
            completed_count = frozenset.__len__(indexes)
        except BaseException as error:
            _guard_resume_count(
                _MAX_RESUME_MATERIALIZED_ITEMS + 1,
                _MAX_RESUME_MATERIALIZED_ITEMS,
                "completed indexes",
            )
            raise AssertionError("unreachable") from error
        if completed_count > _MAX_RESUME_MATERIALIZED_ITEMS:
            _guard_resume_count(
                completed_count,
                _MAX_RESUME_MATERIALIZED_ITEMS,
                "completed indexes",
            )
        completed = indexes
    else:
        values = _validated_completed_indexes(indexes)
        # Collections already own their memory; for one-shot iterators avoid
        # unbounded ``frozenset`` growth by probing one item beyond the cap.
        if isinstance(indexes, Collection):
            # Converting a caller-owned collection to a frozenset duplicates
            # its storage. Reject an oversized collection before that second
            # allocation; callers with large virtual coverage should use
            # ``CompactIndexes`` instead.
            try:
                collection_count = len(indexes)
            except (TypeError, OverflowError) as error:
                _guard_resume_count(
                    _MAX_RESUME_MATERIALIZED_ITEMS + 1,
                    _MAX_RESUME_MATERIALIZED_ITEMS,
                    "completed indexes",
                )
                raise AssertionError("unreachable") from error
            if collection_count > _MAX_RESUME_MATERIALIZED_ITEMS:
                _guard_resume_count(
                    collection_count,
                    _MAX_RESUME_MATERIALIZED_ITEMS,
                    "completed indexes",
                )
        else:
            values = _bounded_resume_items(
                values,
                limit=_MAX_RESUME_MATERIALIZED_ITEMS,
                context="completed indexes",
            )
        completed = frozenset(values)
    extra: int | None = None
    for index in completed:
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError("Completed fragment indexes must be integers.")
        if index < 0 or index >= expected:
            extra = index if extra is None else min(extra, index)
    if extra is not None:
        raise ValueError(f"Completed fragment index is outside dataset: {extra}.")
    return completed


class CompactIndexes(Sequence[int]):
    """Sorted immutable indexes with an optional virtual dense prefix.

    The normal representation stores every index in a packed signed 64-bit
    array.  Fixed materialization layouts can additionally describe a dense
    ``[0, prefix_stop)`` prefix without expanding that prefix in memory; the
    array then contains only the suffix that still needs explicit coverage.
    """

    def __init__(self, expected: int, indexes: array) -> None:
        _validate_expected(expected)
        if indexes.typecode != "q":
            raise TypeError("compact indexes must use signed 64-bit storage.")
        self.expected = expected
        self._prefix_stop = 0
        # The public object is immutable even when the caller retains and later
        # mutates the array used to construct it.
        self._indexes = array("q", indexes)
        self._digest = hashlib.sha256(memoryview(self._indexes)).hexdigest()

    @classmethod
    def with_prefix(
        cls,
        expected: int,
        prefix_stop: int,
        suffix: Iterable[int] = (),
    ) -> "CompactIndexes":
        """Build coverage with a virtual dense prefix and explicit suffix."""

        _validate_expected(expected)
        if isinstance(prefix_stop, bool) or not isinstance(prefix_stop, int):
            raise TypeError("prefix_stop must be an integer.")
        if prefix_stop < 0 or prefix_stop > expected:
            raise ValueError("prefix_stop must be within the expected universe.")
        packed = array("q")
        previous = prefix_stop - 1
        values: Iterable[int] = suffix
        if isinstance(suffix, Collection):
            _validate_collection_size(
                suffix,
                limit=_MAX_RESUME_MATERIALIZED_ITEMS,
                context="compact suffix indexes",
            )
        else:
            values = _bounded_resume_items(
                suffix,
                limit=_MAX_RESUME_MATERIALIZED_ITEMS,
                context="compact suffix indexes",
            )
        for value in values:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError("Completed fragment indexes must be integers.")
            if value < prefix_stop or value >= expected:
                raise ValueError(
                    "Compact suffix indexes must follow the dense prefix and "
                    "remain within the expected universe."
                )
            if value <= previous:
                raise ValueError("Compact indexes must be strictly increasing.")
            packed.append(value)
            previous = value
        return cls._from_prefix_array(expected, prefix_stop, packed)

    @classmethod
    def _from_prefix_array(
        cls, expected: int, prefix_stop: int, packed: array
    ) -> "CompactIndexes":
        """Adopt an internally-owned suffix array without another copy."""

        result = cls.__new__(cls)
        result.expected = expected
        result._prefix_stop = prefix_stop
        result._indexes = packed
        digest = hashlib.sha256()
        digest.update(f"prefix:{expected}:{prefix_stop}".encode("ascii"))
        for value in packed:
            digest.update(str(value).encode("ascii"))
            digest.update(b"\0")
        result._digest = digest.hexdigest()
        return result

    @property
    def prefix_stop(self) -> int:
        """Return the virtual dense prefix length, if any."""

        return self._prefix_stop

    @property
    def digest(self) -> str:
        """Return the cached content digest used by planner identities."""

        return self._digest

    def __len__(self) -> int:
        return self._prefix_stop + len(self._indexes)

    def __iter__(self) -> Iterator[int]:
        return chain(range(self._prefix_stop), iter(self._indexes))

    @overload
    def __getitem__(self, index: int) -> int: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[int, ...]: ...

    def __getitem__(self, index: int | slice) -> int | tuple[int, ...]:
        if isinstance(index, slice):
            positions = range(len(self))[index]
            _guard_resume_count(len(positions), _MAX_RESUME_SLICE_ITEMS, "compact index slice")
            return tuple(self[position] for position in positions)
        position = index
        if position < 0:
            position += len(self)
        if position < 0 or position >= len(self):
            raise IndexError("compact index out of range.")
        if position < self._prefix_stop:
            return position
        return int(self._indexes[position - self._prefix_stop])

    def __contains__(self, index: object) -> bool:
        if isinstance(index, bool) or not isinstance(index, int):
            return False
        if 0 <= index < self._prefix_stop:
            return True
        if index < self._prefix_stop:
            return False
        position = bisect_right(self._indexes, index)
        return position > 0 and self._indexes[position - 1] == index


def indexes_complete(indexes: Collection[int], expected: int) -> bool:
    return len(indexes) == expected


def missing_indexes(completed: Collection[int], expected: int) -> Sequence[int]:
    if isinstance(completed, CompactIndexes):
        _validate_expected(expected)
        if completed.expected != expected:
            raise ValueError("Completed indexes expected sample count does not match.")
        validated: Collection[int] = completed
    else:
        validated = validate_completed_indexes(completed, expected)
    missing_count = expected - len(validated)
    if not validated:
        return range(expected)
    if isinstance(validated, CompactIndexes):
        missing = ComplementIndexes(expected, validated)
        return tuple(missing) if missing_count <= len(validated) else missing
    if missing_count <= len(validated):
        return tuple(index for index in range(expected) if index not in validated)
    return ComplementIndexes(expected, array("q", sorted(validated)))


@dataclass(frozen=True)
class ComplementIndexes(Sequence[int]):
    expected: int
    completed: Sequence[int]

    def __post_init__(self) -> None:
        _validate_expected(self.expected)
        if isinstance(self.completed, CompactIndexes):
            if self.completed.expected != self.expected:
                raise ValueError(
                    "Completed indexes expected sample count does not match."
                )
            prefix_stop = self.completed.prefix_stop
            if (
                isinstance(prefix_stop, bool)
                or not isinstance(prefix_stop, int)
                or prefix_stop < 0
                or prefix_stop > self.expected
            ):
                raise ValueError("completed index prefix is outside expected range.")
            previous = prefix_stop - 1
            for index in self.completed._indexes:
                if index < prefix_stop or index >= self.expected:
                    raise ValueError("completed index is outside expected range.")
                if index <= previous:
                    raise ValueError("completed indexes must be strictly increasing.")
                previous = index
            return
        previous: int | None = None
        for index in self.completed:
            if isinstance(index, bool) or not isinstance(index, int):
                raise ValueError("completed indexes must be integers.")
            if index < 0 or index >= self.expected:
                raise ValueError("completed index is outside expected range.")
            if previous is not None and index <= previous:
                raise ValueError("completed indexes must be strictly increasing.")
            previous = index

    def __len__(self) -> int:
        return self.expected - len(self.completed)

    def __iter__(self) -> Iterator[int]:
        if isinstance(self.completed, CompactIndexes):
            prefix_stop = self.completed.prefix_stop
            completed = iter(self.completed._indexes)
            current = next(completed, None)
            for index in range(prefix_stop, self.expected):
                if index == current:
                    current = next(completed, None)
                    continue
                yield index
            return
        completed = iter(self.completed)
        current = next(completed, None)
        for index in range(self.expected):
            if index == current:
                current = next(completed, None)
                continue
            yield index

    @overload
    def __getitem__(self, index: int) -> int: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[int, ...]: ...

    def __getitem__(self, index: int | slice) -> int | tuple[int, ...]:
        if isinstance(index, slice):
            positions = range(len(self))[index]
            _guard_resume_count(len(positions), _MAX_RESUME_SLICE_ITEMS, "missing index slice")
            return tuple(self[position] for position in positions)
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError("missing index out of range.")

        if isinstance(self.completed, CompactIndexes):
            prefix_stop = self.completed.prefix_stop
            explicit = self.completed._indexes
            local = index
            low = prefix_stop
            high = self.expected
            while low < high:
                candidate = (low + high) // 2
                missing_through_candidate = (
                    candidate
                    - prefix_stop
                    + 1
                    - bisect_right(explicit, candidate)
                )
                if missing_through_candidate > local:
                    high = candidate
                else:
                    low = candidate + 1
            return low

        low = index
        high = index + len(self.completed)
        while low < high:
            candidate = (low + high) // 2
            missing_through_candidate = (
                candidate
                + 1
                - bisect_right(
                    self.completed,
                    candidate,
                )
            )
            if missing_through_candidate > index:
                high = candidate
            else:
                low = candidate + 1
        return low


def pending_batch(
    batch: Iterable[tuple[int, T]],
    completed: Collection[int],
) -> tuple[tuple[int, T], ...]:
    pending: list[tuple[int, T]] = []
    for item_number, item in enumerate(batch, 1):
        if item_number > _MAX_RESUME_BATCH_ITEMS:
            _guard_resume_count(item_number, _MAX_RESUME_BATCH_ITEMS, "pending batch")
        index, value = item
        if index not in completed:
            pending.append((index, value))
    return tuple(pending)


def index_batch_id(indexes: Sequence[int], *, prefix: str = "batch") -> str:
    validate_path_segment("batch id prefix", prefix)
    digest_builder = hashlib.sha256()
    first: int | None = None
    last: int | None = None
    count = 0
    for index in indexes:
        count += 1
        if count > _MAX_INDEX_BATCH_ID_ITEMS:
            _guard_resume_count(count, _MAX_INDEX_BATCH_ID_ITEMS, "batch id indexes")
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError("batch indexes must be integers.")
        index_text = _bounded_resume_index_text(index, context="batch index")
        if first is None:
            first = index
        else:
            digest_builder.update(b",")
        # ``index_text`` was width-checked before decimal conversion.
        digest_builder.update(index_text.encode("ascii"))
        last = index
    if first is None or last is None:
        raise ValueError("batch indexes must not be empty.")
    digest = digest_builder.hexdigest()[:16]
    first_text = _bounded_resume_index_text(first, context="batch index")
    last_text = _bounded_resume_index_text(last, context="batch index")
    return f"{prefix}-{first_text.zfill(12)}-{last_text.zfill(12)}-{digest}"


def _bounded_resume_index_text(index: int, *, context: str) -> str:
    """Render an index only after bounding its arbitrary-precision width."""

    bit_length = int.bit_length(index)
    if bit_length > _MAX_RESUME_INDEX_BITS:
        _guard_resume_count(bit_length, _MAX_RESUME_INDEX_BITS, context)
    # ``index`` is a builtin/int subclass already validated by the caller;
    # converting through the builtin avoids an overridden ``__str__``.
    return str(int(index))


def format_index_ranges(indexes: Sequence[int], *, limit: int = 8) -> str:
    def format_range(start: int, end: int | None) -> str:
        if end is None or end == start:
            return _resume_index_preview(start)
        return f"{_resume_index_preview(start)}-{_resume_index_preview(end)}"

    ranges: list[str] = []
    position = 0
    while position < len(indexes) and len(ranges) < limit:
        start = indexes[position]
        delta = start - position
        low = position + 1
        high = len(indexes)
        while low < high:
            middle = (low + high) // 2
            if indexes[middle] - middle == delta:
                low = middle + 1
            else:
                high = middle
        end_position = low - 1
        ranges.append(format_range(start, indexes[end_position]))
        position = low
    if position < len(indexes):
        ranges.append("...")
    return ",".join(ranges)


def _resume_index_preview(index: int) -> str:
    """Render a bounded diagnostic preview without failing the log path."""

    try:
        bits = int.bit_length(index)
        if bits > _MAX_RESUME_INDEX_BITS:
            return f"<int bits={bits}>"
        return str(int(index))
    except BaseException:
        return "<int>"


def log_resume_summary(
    source: str,
    *,
    expected: int,
    completed_count: int,
    missing: Sequence[int],
    use_map_style_loader: bool,
) -> None:
    ranges = format_index_ranges(missing)
    missing_count = len(missing)
    loader = "map-style" if use_map_style_loader else "iterable"
    if completed_count:
        percent = 100.0 if expected == 0 else 100.0 * completed_count / expected
        message = (
            f"resuming {source}: {completed_count}/{expected} complete "
            f"({percent:.1f}%); processing {missing_count} missing samples; "
            f"loader={loader} ranges={ranges}"
        )
    else:
        message = (
            f"starting {source}: processing {missing_count}/{expected} samples; "
            f"loader={loader} ranges={ranges}"
        )
    write_info(
        source,
        message,
        event=f"{source}_resume",
        fields={
            "expected": expected,
            "completed": completed_count,
            "missing": missing_count,
            "map_style": use_map_style_loader,
            "ranges": ranges,
        },
    )


def compact_completed_index_entries(
    entries: Iterable[tuple[str, Iterable[int]]],
    *,
    expected: int,
) -> CompactIndexes:
    """Compact authoritative fragment index rows into one validated sequence.

    Fragment rows are merged incrementally.  The previous implementation
    copied every row into a per-fragment ``array`` and then allocated a second
    ``ordered`` array, doubling the peak retention and delaying duplicate
    detection until all input had been consumed.  The streaming merge keeps
    one look-ahead index per active fragment and emits the compact result as it
    goes.
    """

    _validate_expected(expected)
    # Keep only one iterator head per fragment.  This is equivalent to
    # ``heapq.merge`` but avoids materializing all fragment rows before the
    # first duplicate/range error can be reported.
    heap: list[tuple[int, int, Iterator[int]]] = []
    active: dict[int, Iterator[int]] = {}
    next_sequence = 0
    entry_iterator: Iterator[tuple[str, Iterable[int]]] | None = None
    try:
        entry_iterator = iter(entries)
        for fragment_number, (_fragment_id, indexes) in enumerate(
            entry_iterator, 1
        ):
            if fragment_number > _MAX_RESUME_FRAGMENT_ENTRIES:
                _guard_resume_count(
                    fragment_number,
                    _MAX_RESUME_FRAGMENT_ENTRIES,
                    "resume fragment entries",
                )
            iterator = _validated_fragment_indexes(indexes, expected)
            active[id(iterator)] = iterator
            first = next(iterator, None)
            if first is not None:
                heapq.heappush(heap, (first, next_sequence, iterator))
                next_sequence += 1
            else:
                _close_resume_iterator(iterator)
                active.pop(id(iterator), None)

        suffix = array("q")
        prefix_stop = 0
        last_index: int | None = None
        while heap:
            index, _sequence, iterator = heapq.heappop(heap)
            if index == last_index:
                raise ValueError(f"Duplicate resume index {index}.")
            # Preserve a dense prefix virtually so a fully covered dataset does
            # not require an explicit 8-byte entry for every sample.
            if index == prefix_stop:
                prefix_stop += 1
            else:
                suffix.append(index)
            last_index = index
            following = next(iterator, None)
            if following is not None:
                heapq.heappush(heap, (following, next_sequence, iterator))
                next_sequence += 1
            else:
                _close_resume_iterator(iterator)
                active.pop(id(iterator), None)

        if prefix_stop:
            # ``suffix`` is locally owned and will not be mutated after return;
            # adopting it avoids copying the explicit tail a second time.
            return CompactIndexes._from_prefix_array(expected, prefix_stop, suffix)
        return CompactIndexes(expected, suffix)
    finally:
        # A duplicate, malformed row, or consumer cancellation can leave both
        # the entry stream and one or more fragment generators live.  Close all
        # of them without masking the authoritative validation error.
        for iterator in tuple(active.values()):
            _close_resume_iterator(iterator)
        _close_resume_iterator(entry_iterator)


def _validated_fragment_indexes(
    indexes: Iterable[int], expected: int
) -> Iterator[int]:
    """Yield one fragment's indexes while validating order and bounds."""

    last_fragment_index: int | None = None
    source: Iterator[int] | None = None
    try:
        source = iter(indexes)
        for item_number, value in enumerate(source, 1):
            if item_number > _MAX_RESUME_FRAGMENT_INDEXES:
                _guard_resume_count(
                    item_number,
                    _MAX_RESUME_FRAGMENT_INDEXES,
                    "resume fragment indexes",
                )
            index = _completed_index(value)
            if index < 0 or index >= expected:
                raise ValueError(
                    f"Completed fragment index is outside dataset: {index}."
                )
            if last_fragment_index is not None and index <= last_fragment_index:
                raise ValueError(
                    "Completed fragment indexes must be strictly increasing."
                )
            last_fragment_index = index
            yield index
    finally:
        _close_resume_iterator(source)


def _completed_index(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("Completed fragment indexes must be integers.")
    return value


def _validate_expected(expected: int) -> None:
    if isinstance(expected, bool) or not isinstance(expected, int):
        raise TypeError("expected sample count must be an integer.")
    if expected < 0:
        raise ValueError("expected sample count must be non-negative.")


def _validated_completed_indexes(indexes: Iterable[int]) -> Iterator[int]:
    source: Iterator[int] | None = None
    try:
        source = iter(indexes)
        for index in source:
            if isinstance(index, bool) or not isinstance(index, int):
                raise ValueError("Completed fragment indexes must be integers.")
            yield index
    finally:
        _close_resume_iterator(source)


def _bounded_resume_items(
    values: Iterable[T],
    *,
    limit: int,
    context: str,
) -> Iterator[T]:
    """Yield at most ``limit`` items, rejecting an oversized iterable.

    One item beyond the limit is requested intentionally: this catches an
    infinite source without retaining the unbounded prefix in a container.
    """

    source: Iterator[T] | None = None
    try:
        source = iter(values)
        for item_number, value in enumerate(source, 1):
            if item_number > limit:
                _guard_resume_count(item_number, limit, context)
            yield value
    finally:
        _close_resume_iterator(source)


def _validate_collection_size(
    values: Collection[object], *, limit: int, context: str
) -> None:
    """Reject a caller-owned collection before a second materialization."""

    try:
        count = len(values)
    except (TypeError, OverflowError) as error:
        _guard_resume_count(limit + 1, limit, context)
        raise AssertionError("unreachable") from error
    if count > limit:
        _guard_resume_count(count, limit, context)


def _close_resume_iterator(value: object | None) -> None:
    """Close a caller iterator best-effort without changing the main error."""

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
        # Iterator cleanup is defensive; a close failure must not hide a
        # validation, duplicate, or retention-limit error.
        pass


def _guard_resume_count(count: int, limit: int, context: str) -> None:
    if count <= limit:
        return
    try:
        write_warning(
            "resume",
            f"{context} exceeds bounded retention limit: count={count} limit={limit}",
            event="resume_retention_limit",
            fields={"context": context, "count": count, "limit": limit},
        )
    except BaseException:
        # Diagnostics are strictly best-effort; preserve the bounded failure.
        pass
    raise ValueError(f"{context} exceeds the supported limit of {limit} items.")
