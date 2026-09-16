"""Bounded cost control-plane limits and diagnostics."""

from __future__ import annotations

import json
import operator
import sys
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import islice
from math import isfinite
from pathlib import Path
from types import MemberDescriptorType
from typing import Any, Iterator, NoReturn, SupportsIndex, cast

from ..._runtime.logging import process_max_rss_bytes, write_warning

_NONBLOCKING_LOCK_TIMEOUT = 1e-6
_NONBLOCKING_LOCAL_TIMEOUT = 0.01
_NONBLOCKING_SQLITE_TIMEOUT_MS = 1
_INDEX_BATCH_ROWS = 256
# All manifest batch entry points are internal implementation helpers, but
# they can still receive caller-owned iterables. Keep one shared hard ceiling
# so an accidental/infinite iterable fails after a bounded probe rather than
# being materialized into several parallel lists.
_MAX_COST_BATCH_ENTRIES = 4096
# Configuration knobs that control planner/producer materialization use the
# same entry ceiling.  Keep this alias next to the batch helper so sibling
# modules cannot silently drift to a larger value.
_MAX_COST_CONFIG_ENTRIES = _MAX_COST_BATCH_ENTRIES
# Thread pools are process-local resources rather than data buffers. Keep an
# explicit ceiling so a caller cannot turn a producer configuration typo into
# thousands of native threads (and the associated stack memory) while the
# publication buffer remains bounded independently.
_MAX_COST_COMPUTE_WORKERS = 64
# Coverage helpers accept streams rather than an already-sized batch. Their
# default must still be finite when called by a maintenance/test adapter that
# cannot provide a trusted expected count. Producer/readiness paths pass an
# explicit scope-derived limit and therefore retain support for large ranges.
_MAX_COST_COVERAGE_SCAN_ENTRIES = _MAX_COST_BATCH_ENTRIES
# A bucket can retain its active pool, the completed result, and one queued
# future per prefetch slot.  Bound the product as well as each individual knob;
# otherwise two individually "small" values could still retain millions of
# index/record references.
_MAX_COST_BUCKET_RESIDENT_ENTRIES = 65_536
# Cost values and identity strings are caller-controlled inputs.  Keep their
# encoded representation bounded before JSON/SQLite conversion can allocate a
# proportional decimal/UTF-8 buffer.  The value cap deliberately leaves room
# for the existing large-integer spool test while making pathological values
# fail before ``int.to_bytes``/``json.dumps`` can copy them.
_MAX_COST_VALUE_BYTES = 4 * 1024
_MAX_COST_VALUE_BITS = _MAX_COST_VALUE_BYTES * 8
# Exact consumer coverage uses one bit per declared scope entry. Keep that
# mutable bitmap finite before a producer is constructed; a caller-controlled
# ``range`` otherwise makes ``bytearray((len(scope) + 7) // 8)`` an OOM gate.
# The limit is independent from the small control-plane batch limit so
# million-row rank-local scopes remain supported while pathological inputs
# fail explicitly with diagnostics.
_MAX_COST_SCOPE_TRACKING_BYTES = 16 * 1024 * 1024
_MAX_COST_SCOPE_TRACKING_ENTRIES = _MAX_COST_SCOPE_TRACKING_BYTES * 8
# Unordered arbitrary sequences need a membership index for exact reports.
# A Python frozenset has a much larger per-entry overhead than the bitmap, so
# cap this path separately. Compact ``range`` declarations bypass the set.
_MAX_COST_SCOPE_LOOKUP_ENTRIES = 262_144
# Keep SQLite's process-local page cache finite when temporary tracking tables
# are used for large readiness/uniqueness scans.
_MAX_COST_SQLITE_CACHE_KIB = 1024
# Process-group topology is used as a Python sequence/set size in a few
# migration and rendezvous paths.  A hostile launcher value must fail before
# ``range(world_size)`` (or an equivalent tuple) can allocate proportionally.
_MAX_COST_WORLD_SIZE = _MAX_COST_CONFIG_ENTRIES
_MAX_COST_STRING_BYTES = 64 * 1024
_MAX_COST_SAMPLE_ID_BYTES = 16 * 1024
_MAX_COST_JSONL_LINE_BYTES = 1 * 1024 * 1024
_MAX_COST_CONTROL_FILE_BYTES = 1 * 1024 * 1024
_MAX_METADATA_ENTRIES = 256
_MAX_METADATA_STRING_BYTES = 16 * 1024
_MAX_METADATA_TOTAL_BYTES = 256 * 1024
# JSON control-plane payloads are copied into plain builtins before they are
# serialized.  Bound the complete graph as well as each individual container;
# otherwise a shallow fan-out of shared nested objects can still cause
# exponential traversal/copying even when every node is locally small.
_MAX_COST_JSON_DEPTH = 16
_MAX_COST_JSON_NODES = 65_536
# A healthy manifest has at most one artifact per rank.  Keep maintenance
# directory scans bounded when a corrupt/hostile directory contains an
# unbounded number of stale rank files; callers can remove/migrate them in an
# explicit maintenance job after the diagnostic is emitted.
_MAX_COST_ARTIFACT_FILES = 65_536
_MAX_TAIL_REPAIR_BYTES = 64 * 1024
_DEFAULT_LOCK_POLL_INTERVAL = 0.01
# A cold producer legitimately needs time to cover the first shuffled bucket
# pool, but a misconfigured deployment (no producer started, wrong manifest)
# should surface as a timeout in minutes rather than five. 60s bounds the
# complete consumer wait; pass ``wait_timeout=`` explicitly for shards whose
# first pool is known to take longer.
_DEFAULT_WAIT_TIMEOUT = 60.0
_READER_WAIT_EVENT_CAPACITY = 256
_GROUP_IDENTITY_SCHEMA_VERSION = 1
_PRODUCER_SESSION_SCHEMA_VERSION = 1
_PRODUCER_QUEUE_POLL_SECONDS = 0.1
_PRODUCER_BATCH_SIZE = 32
_DEFAULT_PUBLISH_BATCH_SIZE = 256
# Flush a partially filled batch within this wall-clock budget.  Count remains
# the hard memory/transaction ceiling; the interval bounds first-result
# visibility when callbacks are slower than a full batch.
_DEFAULT_PUBLISH_INTERVAL_SECONDS = 0.25
_CONSUMER_REPORT_BATCH_SIZE = 4096
# A reader can be constructed before a producer starts.  If no scope was
# declared yet, exact reports cannot be validated or mapped to the fixed
# bitset; retain only a small hand-off buffer and fail explicitly beyond it
# instead of allowing an accidental infinite report stream to grow a set.
_MAX_PRESTART_CONSUMED_INDEXES = 4096
# Exact-consumption reporting is a telemetry boundary, but it still accepts
# caller-owned iterators. A stream that keeps repeating an already-covered
# index must not leave the caller blocked forever in ``report_consumed_indexes``.
# Producers with a declared scope stop as soon as the fixed coverage bitmap is
# complete; all other paths use these bounded scan/progress guards.
_MAX_CONSUMER_REPORT_NO_PROGRESS_CHUNKS = 8
_MAX_CONSUMER_REPORT_SCAN_ENTRIES = 65_536
_CONSUMER_REPORT_RECENT_ENTRIES = 8_192
# Failure objects can retain traceback/context-heavy exception payloads.  Keep
# only a small in-memory preview; the complete failure record is durable in
# SQLite and can be looked up by sample ID when needed.
_DEFAULT_FAILURE_DETAIL_LIMIT = 128
# Exception text is copied into the SQLite failure ledger and producer
# snapshots.  Keep that diagnostic payload bounded even when a user callback
# formats a very large object in ``__str__``.
_MAX_FAILURE_MESSAGE_LENGTH = 16_384
# Type names are diagnostic data too: Python permits assigning an arbitrarily
# long ``__name__`` to a dynamically-created class.  Keep opaque previews
# bounded independently from the exception message limit.
_MAX_ERROR_TYPE_NAME_LENGTH = 128
# Bucket pools are explicit read-side materializations, but a malformed or
# failed pool must not copy an arbitrarily large index sequence into its
# exception or diagnostic message.  Small pools retain the historical tuple
# surface; larger pools expose only this preview plus ``index_count``.
_MAX_BUCKET_INDEX_PREVIEW = 64
# A bucket cause can retain traceback frames and their user objects.  The
# original exception identity remains available for compatibility, while its
# traceback/context links are detached before the bucket error is retained.
_MAX_BUCKET_CAUSE_MESSAGE_LENGTH = 4_096
# Do not inspect an untrusted exception's complete ``args`` tuple while
# building diagnostics.  A callback can technically construct an exception
# with millions of arguments (or a single argument whose ``__str__`` allocates
# gigabytes); retain only a tiny, primitive-only preview.
_MAX_ERROR_ARGS = 8
_SCOPE_DIGEST_INDEX_CHUNK = 4096
# A caller-owned cancellation Event cannot notify the producer condition
# directly.  Bound condition waits while a cancel hook is present so bucket
# shutdown is not delayed by a large producer/read poll interval.
_READER_CANCEL_POLL_SECONDS = 0.05
_UNSET = object()


def _write_cost_diagnostic(
    writer: Callable[..., None],
    message: str,
    *,
    event: str,
    fields: Mapping[str, object],
) -> None:
    """Write cost diagnostics without changing the operation's outcome.

    Cost planning remains correct when the persistent run-log sink is
    unavailable (for example, a read-only ``ANYDATASET_HOME``). Diagnostics
    are useful but must not replace a successful cost or a deliberate timeout
    with a filesystem error.
    """

    try:
        writer("cost", message, event=event, fields=fields)
    except BaseException:
        return


def _active_cost_diagnostic_writer() -> Callable[..., None]:
    """Return the public cost diagnostic hook, honoring test monkeypatches."""

    module = sys.modules.get("anydataset.dataset.cost")
    if module is not None:
        candidate = getattr(module, "_write_cost_diagnostic", None)
        if callable(candidate):
            return cast(Callable[..., None], candidate)
    return _write_cost_diagnostic


def _close_consumed_index_iterator(iterator: object | None) -> None:
    """Best-effort close for a caller-owned exact-consumption iterator."""

    if iterator is None:
        return
    try:
        close = getattr(iterator, "close", None)
    except BaseException:
        return
    if not callable(close):
        return
    try:
        close()
    except BaseException:
        # Reporting a telemetry stream must not mask its validation/limit
        # result with an unrelated cleanup failure. The limit diagnostic
        # carries the authoritative failure context.
        return


def _bounded_cost_integer(
    value: object,
    *,
    name: str = "cost",
    require_positive: bool = False,
    require_non_negative: bool = False,
) -> int:
    """Normalize an ``__index__`` value before any wide-int allocation.

    Python integers are arbitrary precision.  That is useful for cost
    arithmetic, but serialising a caller-controlled integer (``to_bytes``,
    ``str`` or SQLite conversion) can otherwise allocate in proportion to an
    attacker-sized bit length.  Keep one shared guard for the spool, planner,
    and manifest entry points.
    """

    if require_positive and require_non_negative:
        raise ValueError("integer sign constraints are mutually exclusive.")
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    try:
        resolved = operator.index(cast(SupportsIndex, value))
    except (TypeError, ValueError, OverflowError) as error:
        raise TypeError(f"{name} must be an integer.") from error
    # ``operator.index`` returns a plain ``int`` on supported Python versions,
    # but use the descriptor explicitly in case a custom implementation
    # returns an int subclass.
    bits = int.bit_length(resolved)
    if bits > _MAX_COST_VALUE_BITS:
        event = (
            "cost_value_limit_rejected"
            if name == "cost"
            else "cost_integer_limit_rejected"
        )
        _cost_limit_diagnostic(
            f"{name} exceeds the bounded integer representation limit",
            event=event,
            fields={
                "field": name,
                "cost_value_bit_limit": _MAX_COST_VALUE_BITS,
                "observed_bit_length": bits,
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": True,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            },
        )
        raise ValueError(
            f"{name} exceeds the bounded integer representation limit of "
            f"{_MAX_COST_VALUE_BITS} bits."
        )
    if require_positive and resolved <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    if require_non_negative and resolved < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return resolved


def _bounded_world_size(value: object, *, name: str = "world_size") -> int:
    """Validate topology size before rank-sized containers are constructed."""

    resolved = _bounded_cost_integer(value, name=name, require_positive=True)
    if resolved > _MAX_COST_WORLD_SIZE:
        _cost_limit_diagnostic(
            f"{name} exceeds the bounded topology-size limit",
            event="cost_world_size_limit_rejected",
            fields={
                "field": name,
                "world_size_limit": _MAX_COST_WORLD_SIZE,
                "observed_world_size": resolved,
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": True,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            },
        )
        raise ValueError(
            f"{name} must not exceed {_MAX_COST_WORLD_SIZE} to keep rank "
            "metadata bounded."
        )
    return resolved


def _scope_tracking_bytes(indexes: Sequence[int], *, label: str) -> int:
    """Return the bounded byte size needed for exact scope coverage."""

    try:
        count = len(indexes)
    except (TypeError, OverflowError) as error:
        _cost_limit_diagnostic(
            f"{label} cannot be represented safely",
            event="cost_scope_tracking_limit_rejected",
            fields={
                "scope_tracking_entry_limit": _MAX_COST_SCOPE_TRACKING_ENTRIES,
                "scope_tracking_byte_limit": _MAX_COST_SCOPE_TRACKING_BYTES,
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": True,
                "error_type": _bounded_error_type_name(error),
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            },
        )
        raise ValueError(f"{label} cannot be represented safely.") from error
    count = _bounded_cost_integer(
        count,
        name=f"{label} count",
        require_non_negative=True,
    )
    if count > _MAX_COST_SCOPE_TRACKING_ENTRIES:
        _cost_limit_diagnostic(
            f"{label} exceeds the bounded coverage bitmap limit",
            event="cost_scope_tracking_limit_rejected",
            fields={
                "scope_tracking_entry_limit": _MAX_COST_SCOPE_TRACKING_ENTRIES,
                "scope_tracking_byte_limit": _MAX_COST_SCOPE_TRACKING_BYTES,
                "observed_scope_entry_count": count,
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": True,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            },
        )
        raise ValueError(
            f"{label} exceeds the bounded coverage bitmap limit of "
            f"{_MAX_COST_SCOPE_TRACKING_ENTRIES} entries."
        )
    return (count + 7) // 8


def _coverage_scan_limit(value: int | None, *, label: str) -> int:
    """Normalize a finite coverage-stream scan limit.

    Readiness/completion normally know the size of the declared scope and pass
    that value here. Private maintenance callers may omit it, so use a small
    finite default rather than allowing a malformed generator to grow a
    temporary SQLite table forever. The upper bound follows the exact
    consumer-coverage bitmap limit, keeping the ``remaining + 1`` probe safe
    for every accepted declaration.
    """

    if value is None:
        return _MAX_COST_COVERAGE_SCAN_ENTRIES
    limit = _non_negative_int(value, label)
    if limit > _MAX_COST_SCOPE_TRACKING_ENTRIES:
        _cost_limit_diagnostic(
            f"{label} exceeds the bounded coverage scan limit",
            event="cost_coverage_scan_limit_rejected",
            fields={
                "field": label,
                "scan_entry_limit": _MAX_COST_SCOPE_TRACKING_ENTRIES,
                "observed_entry_limit": limit,
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": True,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            },
        )
        raise ValueError(
            f"{label} must not exceed {_MAX_COST_SCOPE_TRACKING_ENTRIES} entries."
        )
    return limit


def _coverage_scan_limit_diagnostic(
    *,
    label: str,
    limit: int,
    observed: int,
    manifest_path: Path,
    rank: int,
) -> None:
    """Emit one bounded diagnostic before rejecting an overlong stream."""

    _cost_limit_diagnostic(
        f"{label} exceeded its bounded scan limit",
        event="cost_coverage_scan_limit_rejected",
        fields={
            "field": label,
            "scan_entry_limit": limit,
            "observed_entry_count": observed,
            "manifest_path": manifest_path,
            "rank": rank,
            "rank_id": rank,
            "retention_bounded": True,
            "memory_retention_bounded": True,
            "disk_retention_bounded": True,
            "process_max_rss_bytes": _safe_process_max_rss_bytes(),
        },
    )


def _bounded_error_message(
    error: BaseException,
    *,
    limit: int = _MAX_FAILURE_MESSAGE_LENGTH,
) -> str:
    """Render callback failures without trusting a user-defined ``__str__``.

    ``str(exception)`` is normally convenient, but it invokes user code for
    custom exception classes and can therefore retain or construct an
    arbitrarily large object.  Format only a bounded prefix of primitive
    ``args`` values; opaque values are represented by their type name.
    """

    if not isinstance(error, BaseException):
        return "<non-exception>"
    try:
        if limit <= 0:
            return ""
    except BaseException:
        limit = _MAX_FAILURE_MESSAGE_LENGTH

    def type_name(value: object) -> str:
        try:
            name = type(value).__name__
            if isinstance(name, str) and name:
                return name[:_MAX_ERROR_TYPE_NAME_LENGTH]
            return "object"
        except BaseException:
            return "object"

    def format_arg(value: object, remaining: int) -> str:
        # Exact built-in types avoid invoking overrides on subclasses.
        if type(value) is str:
            return cast(str, value)[:remaining]
        if type(value) is bytes:
            # Decode a bounded prefix; never call bytes.__repr__ on the whole
            # payload, which would allocate in proportion to its size.
            return cast(bytes, value)[:remaining].decode("utf-8", "replace")
        if value is None or type(value) is bool:
            return "None" if value is None else ("True" if value else "False")
        if type(value) is int:
            integer = cast(int, value)
            # Decimal conversion of a very large integer allocates before a
            # caller can slice the result.  Summarize values whose estimated
            # decimal width exceeds the requested bound.
            bits = integer.bit_length()
            estimated_digits = max(1, (bits * 30103) // 100000 + 1)
            if estimated_digits > remaining:
                sign = "-" if integer < 0 else ""
                return f"<{sign}int bits={bits}>"
            try:
                return str(integer)[:remaining]
            except BaseException:
                return f"<{type_name(value)}>"
        if type(value) is float:
            try:
                return repr(cast(float, value))[:remaining]
            except BaseException:
                return "<float>"
        if type(value) is complex:
            try:
                return repr(cast(complex, value))[:remaining]
            except BaseException:
                return "<complex>"
        return f"<{type_name(value)}>"

    try:
        # Bypass a custom exception subclass' ``args`` property.  Accessing
        # ``error.args`` directly can execute arbitrary user code before the
        # bounded formatter gets a chance to limit the payload.
        args_descriptor = cast(Any, BaseException.args)
        args = args_descriptor.__get__(error, type(error))
    except BaseException:
        return f"<{type_name(error)}>"
    if not isinstance(args, tuple):
        return f"<{type_name(error)}>"
    pieces: list[str] = []
    used = 0
    try:
        for position, value in enumerate(args):
            if position >= _MAX_ERROR_ARGS or used >= limit:
                break
            # Leave room for separators and the explicit truncation marker.
            remaining = max(1, limit - used)
            piece = format_arg(value, remaining)
            if position:
                piece = ", " + piece
            piece = piece[:remaining]
            pieces.append(piece)
            used += len(piece)
    except BaseException:
        # A hostile tuple-like ``args`` implementation should not turn
        # logging into a second failure path.
        return f"<{type_name(error)}>"
    return "".join(pieces)[:limit]


def _bounded_error_type_name(value: object) -> str:
    """Return a bounded diagnostic type name without invoking formatting code."""

    try:
        name = type(value).__name__
    except BaseException:
        return "object"
    if not isinstance(name, str) or not name:
        return "object"
    return name[:_MAX_ERROR_TYPE_NAME_LENGTH]


def _safe_process_max_rss_bytes() -> int | None:
    """Read peak RSS for diagnostics without masking the real operation error."""

    try:
        return process_max_rss_bytes()
    except BaseException:
        return None


def _detach_exception(error: BaseException) -> None:
    """Drop traceback/context-heavy references from a retained exception.

    The exception object itself is kept for compatibility by a few public
    error wrappers.  Clearing inactive traceback frames and replacing
    ``args`` with the bounded primitive preview prevents those wrappers from
    becoming roots for callback-local object graphs.
    """

    try:
        traceback.clear_frames(error.__traceback__)
    except BaseException:
        pass

    # ``__slots__`` bypasses ``__dict__`` and is a common way for custom
    # exception classes to retain the callback input directly. Only touch
    # builtin member descriptors, so arbitrary descriptor code is never run;
    # primitive fields remain readable while opaque payloads become a small
    # type marker.
    try:
        for owner in type(error).__mro__:
            slots = owner.__dict__.get("__slots__")
            if isinstance(slots, str):
                slot_names = (slots,)
            elif isinstance(slots, tuple):
                slot_names = slots
            else:
                continue
            for slot_name in slot_names:
                if not isinstance(slot_name, str) or slot_name in {
                    "__dict__",
                    "__weakref__",
                }:
                    continue
                descriptor = owner.__dict__.get(slot_name)
                if not isinstance(descriptor, MemberDescriptorType):
                    continue
                try:
                    value = descriptor.__get__(error, type(error))
                except AttributeError:
                    continue
                try:
                    descriptor.__set__(
                        error,
                        _bounded_exception_arg(
                            value,
                            _MAX_BUCKET_CAUSE_MESSAGE_LENGTH,
                        ),
                    )
                except BaseException:
                    continue
    except BaseException:
        pass
    try:
        error.__traceback__ = None
    except BaseException:
        pass
    try:
        error.__context__ = None
    except BaseException:
        pass
    try:
        error.__cause__ = None
    except BaseException:
        pass
    try:
        # Use the base descriptor for both reads and writes so a subclass
        # cannot retain an oversized payload behind an overridden property.
        args_descriptor = cast(Any, BaseException.args)
        args = args_descriptor.__get__(error, type(error))
        if isinstance(args, tuple):
            # Keep the public message stable for ordinary single-string
            # exceptions while still dropping opaque/oversized arguments.
            bounded = tuple(
                _bounded_exception_arg(value, _MAX_BUCKET_CAUSE_MESSAGE_LENGTH)
                for value in args[:_MAX_ERROR_ARGS]
            )
            args_descriptor.__set__(error, bounded)
    except BaseException:
        pass

    # Custom exception classes frequently stash the original callback input
    # in instance attributes.  Bound the dictionary itself as well: retaining
    # an otherwise traceback-free exception must not keep an arbitrarily large
    # payload graph alive.  Preserve a small primitive preview for ordinary
    # errno/filename-style fields, then release every other attribute.
    try:
        attributes = object.__getattribute__(error, "__dict__")
        if isinstance(attributes, dict):
            bounded_attributes: dict[object, object] = {}
            for key, value in islice(attributes.items(), _MAX_ERROR_ARGS * 8):
                if type(key) is str:
                    bounded_key = cast(str, key)[:128]
                else:
                    try:
                        bounded_key = f"<{_bounded_error_type_name(key)}>"
                    except BaseException:
                        bounded_key = "<object>"
                bounded_attributes[bounded_key] = _bounded_exception_arg(
                    value,
                    _MAX_BUCKET_CAUSE_MESSAGE_LENGTH,
                )
            attributes.clear()
            attributes.update(bounded_attributes)
    except BaseException:
        pass


def _bounded_exception_arg(value: object, limit: int) -> object:
    """Return a safe, bounded value suitable for ``BaseException.args``."""

    if type(value) is str:
        return cast(str, value)[:limit]
    if type(value) is bytes:
        return cast(bytes, value)[:limit]
    if value is None or type(value) is bool:
        return value
    if type(value) is int:
        integer = cast(int, value)
        estimated_digits = max(1, (integer.bit_length() * 30103) // 100000 + 1)
        if estimated_digits <= limit:
            return integer
        return f"<{'-' if integer < 0 else ''}int bits={integer.bit_length()}>"
    if type(value) is float or type(value) is complex:
        return value
    try:
        try:
            type_name = _bounded_error_type_name(value)
        except BaseException:
            type_name = "object"
        return f"<{type_name}>"
    except BaseException:
        return "<object>"


def _materialize_cost_batch(
    values: Iterable[Any],
    *,
    label: str,
    limit: int = _MAX_COST_BATCH_ENTRIES,
) -> list[Any]:
    """Materialize at most one bounded manifest batch.

    The extra ``next`` probe detects an oversized/infinite source while
    retaining no more than ``limit`` entries. This helper deliberately
    returns a list because callers validate and partition the same batch a
    few times under one short transaction; the hard ceiling makes those
    copies bounded and observable instead of proportional to an untrusted
    iterable.
    """

    # The helper is private but is reachable from compatibility adapters and
    # tests.  Do not let a caller bypass the default ceiling by supplying a
    # larger ``limit`` explicitly; that would restore the original
    # ``tuple(iterable)`` failure mode under a different spelling.
    limit = _bounded_positive_int(limit, "batch limit")
    iterator: Iterator[Any] | None = None
    materialized: list[Any] = []
    try:
        iterator = iter(values)
        for _ in range(limit):
            try:
                materialized.append(next(iterator))
            except StopIteration:
                return materialized
        try:
            next(iterator)
        except StopIteration:
            return materialized
        _cost_limit_diagnostic(
            f"{label} exceeds the maximum batch size of {limit}",
            event="cost_batch_materialization_limit_rejected",
            fields={
                "field": label,
                "batch_entry_limit": limit,
                "observed_entry_count": limit + 1,
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": True,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            },
        )
        raise ValueError(f"{label} exceeds the maximum batch size of {limit}.")
    except BaseException:
        # A rejected/infinite generator may otherwise retain a large caller
        # graph through its suspended frame.  Close it before propagating and
        # overwrite traceback locals that would retain the iterator or the
        # original caller-owned iterable.  Cleanup is deliberately best
        # effort so the original validation error remains authoritative.
        active = iterator
        iterator = None
        values = ()
        if active is not None:
            try:
                close = getattr(active, "close", None)
            except BaseException:
                close = None
            if callable(close):
                try:
                    close()
                except BaseException:
                    pass
            close = None
        active = None
        raise


def _cost_limit_diagnostic(
    message: str,
    *,
    event: str,
    fields: Mapping[str, object],
) -> None:
    """Emit a bounded diagnostic for rejected caller-controlled payloads."""

    # ``_write_cost_diagnostic`` is defined later in this module.  Calls only
    # happen after module import, and the guard keeps diagnostics out of the
    # operation's failure path when a log sink is unavailable.
    try:
        _active_cost_diagnostic_writer()(
            write_warning, message, event=event, fields=fields
        )
    except BaseException:
        pass


def _bounded_cost_string(
    value: object,
    name: str,
    *,
    maximum: int = _MAX_COST_STRING_BYTES,
) -> str:
    """Validate a non-empty UTF-8 string without copying an oversized value."""

    if not isinstance(value, str) or not value:
        raise TypeError(f"{name} must be a non-empty string.")
    # Use the built-in descriptors so a str subclass cannot override the size
    # or encoding operation with an unbounded implementation.
    try:
        character_count = str.__len__(value)
    except BaseException as error:
        raise TypeError(f"{name} must be a non-empty string.") from error
    if character_count > maximum:
        _cost_limit_diagnostic(
            f"{name} exceeds the bounded string limit of {maximum} bytes",
            event="cost_string_limit_rejected",
            fields={
                "field": name,
                "string_byte_limit": maximum,
                "observed_character_count": character_count,
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": True,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            },
        )
        raise ValueError(f"{name} exceeds the bounded string limit of {maximum} bytes.")
    try:
        encoded = str.encode(value, "utf-8")
    except UnicodeEncodeError as error:
        raise ValueError(f"{name} must be valid UTF-8.") from error
    if len(encoded) > maximum:
        _cost_limit_diagnostic(
            f"{name} exceeds the bounded string limit of {maximum} bytes",
            event="cost_string_limit_rejected",
            fields={
                "field": name,
                "string_byte_limit": maximum,
                "observed_byte_count": len(encoded),
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": True,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            },
        )
        raise ValueError(f"{name} exceeds the bounded string limit of {maximum} bytes.")
    # Return an exact builtin string so downstream JSON/SQLite code cannot
    # invoke an overridden method on a caller-owned ``str`` subclass.
    try:
        return str.__str__(value)
    except BaseException as error:
        raise ValueError(f"{name} must be a valid string.") from error


def _bounded_stored_text(
    value: object,
    name: str,
    *,
    maximum: int,
) -> str:
    """Read text from the sidecar without copying an oversized value.

    Failure messages from old manifests may legitimately be empty, whereas
    identity/sample fields must remain non-empty.  Keep that small distinction
    while routing every stored string through the same byte ceiling.
    """

    if isinstance(value, str) and str.__len__(value) == 0:
        return ""
    return _bounded_cost_string(value, name, maximum=maximum)


def _bounded_json_text(
    path: Path,
    *,
    label: str,
    maximum: int = _MAX_COST_CONTROL_FILE_BYTES,
) -> str:
    """Read one control-plane JSON file with a pre-parse byte ceiling."""

    try:
        size = path.stat().st_size
    except FileNotFoundError:
        raise
    if size > maximum:
        _cost_limit_diagnostic(
            f"{label} exceeds the bounded file limit of {maximum} bytes",
            event="cost_control_file_limit_rejected",
            fields={
                "path": path,
                "file_byte_limit": maximum,
                "observed_byte_count": size,
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": False,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            },
        )
        raise ValueError(f"{label} exceeds the bounded file limit of {maximum} bytes.")
    with path.open("rb") as handle:
        payload = handle.read(maximum + 1)
    if len(payload) > maximum:
        _cost_limit_diagnostic(
            f"{label} exceeds the bounded file limit of {maximum} bytes",
            event="cost_control_file_limit_rejected",
            fields={
                "path": path,
                "file_byte_limit": maximum,
                "observed_byte_count": maximum + 1,
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": False,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            },
        )
        raise ValueError(f"{label} exceeds the bounded file limit of {maximum} bytes.")
    return payload.decode("utf-8")


def _encode_bounded_control_json(
    value: object,
    *,
    path: Path,
    label: str,
    maximum: int = _MAX_COST_CONTROL_FILE_BYTES,
) -> str:
    """Serialize one control-plane artifact under the same file budget."""

    sanitized = _bounded_json_copy(value, label=label)
    text = json.dumps(sanitized, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    encoded_size = len(text.encode("utf-8"))
    if encoded_size > maximum:
        _cost_limit_diagnostic(
            f"{label} exceeds the bounded file limit",
            event="cost_control_file_write_limit_rejected",
            fields={
                "path": path,
                "file_byte_limit": maximum,
                "observed_byte_count": encoded_size,
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": True,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            },
        )
        raise ValueError(f"{label} exceeds the bounded file limit of {maximum} bytes.")
    return text


def _bounded_json_failure(
    message: str,
    *,
    event: str,
    label: str,
    **fields: object,
) -> NoReturn:
    """Emit a bounded JSON rejection event and raise its validation error."""

    _cost_limit_diagnostic(
        message,
        event=event,
        fields={
            "label": label[:_MAX_COST_STRING_BYTES],
            "retention_bounded": True,
            "memory_retention_bounded": True,
            "disk_retention_bounded": True,
            "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            **fields,
        },
    )
    raise ValueError(message)


def _bounded_json_copy(
    value: object,
    *,
    label: str,
    node_limit: int = _MAX_COST_JSON_NODES,
    initial_depth: int = 0,
) -> object:
    """Copy a JSON payload into a bounded graph of plain Python values.

    ``json.dumps`` accepts mapping/sequence subclasses and invokes their
    iteration hooks directly.  Validating one graph and then serializing the
    original graph therefore leaves a second, potentially unbounded traversal
    in the write path.  This helper performs one bounded traversal, rejects
    cycles/aliases, and returns only builtin containers for serialization.
    """

    if not isinstance(node_limit, int) or isinstance(node_limit, bool):
        raise TypeError("JSON node limit must be an integer.")
    if node_limit <= 0:
        raise ValueError("JSON node limit must be positive.")
    if not isinstance(initial_depth, int) or isinstance(initial_depth, bool):
        raise TypeError("JSON depth must be an integer.")
    if initial_depth < 0:
        raise ValueError("JSON depth must be non-negative.")

    nodes = 0
    # Track only containers.  Repeated scalar values (for example interned
    # ``None`` or short strings) are harmless and should not look like cycles.
    visited_containers: set[int] = set()
    active_containers: set[int] = set()

    def reject(
        message: str,
        *,
        event: str,
        **fields: object,
    ) -> NoReturn:
        _bounded_json_failure(message, event=event, label=label, **fields)

    def count_node(current: object, depth: int) -> None:
        nonlocal nodes
        if depth > _MAX_COST_JSON_DEPTH:
            reject(
                f"{label} exceeds the bounded JSON nesting depth.",
                event="cost_json_depth_limit_rejected",
                json_depth_limit=_MAX_COST_JSON_DEPTH,
                observed_depth=depth,
            )
        nodes += 1
        if nodes > node_limit:
            reject(
                f"{label} exceeds the bounded JSON node limit of {node_limit}.",
                event="cost_json_node_limit_rejected",
                json_node_limit=node_limit,
                observed_node_count=nodes,
            )

    def scalar_key(key: object, key_label: str) -> object:
        key_type = type(key)
        if key_type is str:
            return _bounded_cost_string(
                key,
                key_label,
                maximum=_MAX_METADATA_STRING_BYTES,
            )
        if key_type is int:
            try:
                return _bounded_cost_integer(key, name=key_label)
            except ValueError as error:
                reject(
                    f"{key_label} contains an oversized integer.",
                    event="cost_json_integer_limit_rejected",
                    error_type=type(error).__name__[:128],
                )
        if key_type is float:
            if not isfinite(cast(float, key)):
                raise ValueError(f"{key_label} must be finite.")
            return key
        if key is None or key_type is bool:
            return key
        raise TypeError(
            f"{key_label} must be a JSON-compatible scalar key (string, integer, "
            "finite float, boolean, or null)."
        )

    def visit(current: object, depth: int, current_label: str) -> object:
        count_node(current, depth)
        value_type = type(current)
        if value_type is str:
            return _bounded_cost_string(current, current_label)
        if current is None or value_type is bool:
            return current
        if value_type is int:
            return _bounded_cost_integer(current, name=current_label)
        if value_type is float:
            if not isfinite(cast(float, current)):
                # Keep the historical JSON ``allow_nan`` behavior out of
                # identity files; non-finite values are not portable JSON.
                raise ValueError(f"{current_label} must be finite.")
            return current

        is_mapping = isinstance(current, Mapping)
        is_sequence = isinstance(current, Sequence) and value_type not in (
            str,
            bytes,
            bytearray,
            memoryview,
        )
        if not is_mapping and not is_sequence:
            raise TypeError(f"{current_label} is not JSON serializable.")

        marker = id(current)
        if marker in active_containers:
            reject(
                f"{label} contains a cyclic JSON container.",
                event="cost_json_cycle_rejected",
                json_node_count=nodes,
            )
        if marker in visited_containers:
            # Shared containers are expanded by ``json.dumps`` on each edge;
            # rejecting aliases prevents a shallow DAG from multiplying into
            # an exponential copy while keeping the serialized contract clear.
            reject(
                f"{label} contains a repeated JSON container.",
                event="cost_json_alias_rejected",
                json_node_count=nodes,
            )
        visited_containers.add(marker)
        active_containers.add(marker)
        try:
            if is_mapping:
                result: dict[object, object] = {}
                if type(current) is dict:
                    try:
                        entry_count = len(cast(dict[object, object], current))
                    except (TypeError, ValueError, OverflowError) as error:
                        raise TypeError(
                            f"{current_label} must be a mapping."
                        ) from error
                    if entry_count > _MAX_METADATA_ENTRIES:
                        reject(
                            f"{current_label} exceeds the bounded entry limit of "
                            f"{_MAX_METADATA_ENTRIES}.",
                            event="cost_json_entry_limit_rejected",
                            json_entry_limit=_MAX_METADATA_ENTRIES,
                            observed_entry_count=entry_count,
                        )
                    entries: Iterable[tuple[object, object]] = dict.items(
                        cast(dict[object, object], current)
                    )
                else:
                    keys = _materialize_cost_batch(
                        cast(Mapping[object, object], current),
                        label=current_label,
                        limit=_MAX_METADATA_ENTRIES,
                    )
                    entries = (
                        (key, cast(Mapping[object, object], current)[key])
                        for key in keys
                    )
                entry_count = 0
                for raw_key, raw_child in entries:
                    entry_count += 1
                    if entry_count > _MAX_METADATA_ENTRIES:
                        reject(
                            f"{current_label} exceeds the bounded entry limit of "
                            f"{_MAX_METADATA_ENTRIES}.",
                            event="cost_json_entry_limit_rejected",
                            json_entry_limit=_MAX_METADATA_ENTRIES,
                            observed_entry_count=entry_count,
                        )
                    key = scalar_key(raw_key, f"{current_label} key")
                    try:
                        duplicate = key in result
                    except BaseException as error:
                        raise TypeError(
                            f"{current_label} has an invalid key."
                        ) from error
                    if duplicate:
                        raise ValueError(f"{current_label} contains duplicate keys.")
                    result[key] = visit(
                        raw_child,
                        depth + 1,
                        f"{current_label} field",
                    )
                return result

            children = _materialize_cost_batch(
                cast(Iterable[object], current),
                label=current_label,
                limit=_MAX_METADATA_ENTRIES,
            )
            return [
                visit(child, depth + 1, f"{current_label} item") for child in children
            ]
        finally:
            active_containers.discard(marker)

    return visit(value, initial_depth, label)


def _validate_bounded_json_payload(
    value: object,
    *,
    label: str,
    depth: int = 0,
) -> None:
    """Preflight JSON values while enforcing graph and scalar limits."""

    # ``depth`` was part of the private helper's historical signature.  Keep
    # accepting it for compatibility, but perform the traversal from the
    # supplied depth so callers cannot bypass the nesting guard accidentally.
    if depth < 0:
        raise ValueError("JSON depth must be non-negative.")
    if depth > _MAX_COST_JSON_DEPTH:
        _bounded_json_failure(
            f"{label} exceeds the bounded JSON nesting depth.",
            event="cost_json_depth_limit_rejected",
            label=label,
            json_depth_limit=_MAX_COST_JSON_DEPTH,
            observed_depth=depth,
        )
    _bounded_json_copy(value, label=label, initial_depth=depth)


def _load_bounded_json(path: Path, *, label: str) -> object:
    """Read, parse, and structurally bound one control-plane JSON artifact."""

    # Apply the integer hook during parsing so a hostile decimal token cannot
    # first become an arbitrarily wide Python bigint and only then be rejected
    # by the structural copy below.
    value = json.loads(
        _bounded_json_text(path, label=label),
        parse_int=_bounded_json_int,
    )
    return _bounded_json_copy(value, label=label)


def _bounded_jsonl_line(
    handle: Any,
    path: Path,
    *,
    line_number: int,
    maximum: int = _MAX_COST_JSONL_LINE_BYTES,
) -> bytes:
    """Read one JSONL row with a hard byte ceiling before decoding/parsing."""

    raw_line = handle.readline(maximum + 1)
    if len(raw_line) > maximum:
        _cost_limit_diagnostic(
            "cost JSONL row exceeds the bounded line limit",
            event="cost_jsonl_line_limit_rejected",
            fields={
                "path": path,
                "line_number": line_number,
                "line_byte_limit": maximum,
                "observed_byte_count": maximum + 1,
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": False,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            },
        )
        raise ValueError(
            f"cost JSONL row exceeds the bounded line limit of {maximum} bytes: "
            f"{path}:{line_number}"
        )
    return raw_line


def _encode_bounded_jsonl_row(
    value: object,
    *,
    path: Path,
    label: str,
    maximum: int = _MAX_COST_JSONL_LINE_BYTES,
) -> bytes:
    """Serialize one JSONL row and reject oversized output before writing."""

    sanitized = _bounded_json_copy(value, label=label)
    encoded = json.dumps(
        sanitized,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(encoded) + 1 > maximum:
        _cost_limit_diagnostic(
            f"{label} exceeds the bounded line limit",
            event="cost_jsonl_write_limit_rejected",
            fields={
                "path": path,
                "line_byte_limit": maximum,
                "observed_byte_count": len(encoded) + 1,
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": True,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            },
        )
        raise ValueError(f"{label} exceeds the bounded line limit of {maximum} bytes.")
    return encoded + b"\n"


def _bounded_json_int(token: str) -> int:
    """Parse a JSON integer without creating an oversized Python bigint."""

    if not isinstance(token, str):  # pragma: no cover - json supplies str
        raise ValueError("JSON integer token must be text")
    digits = token.lstrip("-")
    # ``int(token)`` can allocate in proportion to the decimal width.  Reject
    # clearly oversized tokens first; the exact bit check below handles the
    # boundary without relying on a decimal conversion of a giant value.
    maximum_decimal_digits = int(_MAX_COST_VALUE_BYTES * 8 * 0.302) + 2
    if len(digits) > maximum_decimal_digits:
        _cost_limit_diagnostic(
            "JSON integer exceeds the bounded cost value limit",
            event="cost_json_integer_limit_rejected",
            fields={
                "json_integer_digit_limit": maximum_decimal_digits,
                "observed_digit_count": len(digits),
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": True,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            },
        )
        raise ValueError("JSON integer exceeds the bounded cost value limit")
    value = int(token)
    return _bounded_cost_integer(value, name="JSON integer")


def _nonempty_string(value: object, name: str) -> str:
    # Sample IDs are copied into SQLite keys, transient lookup dictionaries,
    # and JSONL rows.  Keep them below the tighter dedicated cap so one
    # planner-sized batch cannot retain hundreds of megabytes merely through
    # caller-controlled identifier text.  Other identity/control strings use
    # the broader generic bound.
    maximum = (
        _MAX_COST_SAMPLE_ID_BYTES if name == "sample_id" else _MAX_COST_STRING_BYTES
    )
    return _bounded_cost_string(value, name, maximum=maximum)


def _normalize_string_metadata(
    metadata: Mapping[str, str] | None,
) -> dict[str, str]:
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping.")
    normalized: dict[str, str] = {}
    total_bytes = 0
    # Avoid ``dict(metadata)`` and ``metadata.items()`` on arbitrary Mapping
    # implementations: either operation may eagerly materialize an unbounded
    # key/value stream.  Built-in dicts can use their lazy descriptor; other
    # mappings are consumed one key at a time through the Mapping protocol.
    try:
        if type(metadata) is dict:
            iterator: Iterator[object] = iter(dict.items(metadata))
            pair_mode = True
        else:
            iterator = iter(metadata)
            pair_mode = False
    except BaseException as error:
        raise TypeError("metadata must be a mapping.") from error

    for _ in range(_MAX_METADATA_ENTRIES):
        try:
            raw = next(iterator)
        except StopIteration:
            break
        except BaseException as error:
            raise TypeError("metadata must be a mapping.") from error
        try:
            if pair_mode:
                key, value = cast(tuple[object, object], raw)
            else:
                key = raw
                value = metadata[key]  # type: ignore[index]
        except BaseException as error:
            raise TypeError(
                "metadata must map non-empty strings to strings."
            ) from error
        key = _bounded_cost_string(
            key,
            "metadata key",
            maximum=_MAX_METADATA_STRING_BYTES,
        )
        value = _bounded_cost_string(
            value,
            f"metadata value for {key!r}",
            maximum=_MAX_METADATA_STRING_BYTES,
        )
        key_bytes = len(str.encode(key, "utf-8"))
        value_bytes = len(str.encode(value, "utf-8"))
        total_bytes += key_bytes + value_bytes
        if total_bytes > _MAX_METADATA_TOTAL_BYTES:
            _cost_limit_diagnostic(
                "metadata exceeds the bounded aggregate byte limit",
                event="cost_metadata_limit_rejected",
                fields={
                    "metadata_entry_limit": _MAX_METADATA_ENTRIES,
                    "metadata_total_byte_limit": _MAX_METADATA_TOTAL_BYTES,
                    "observed_entry_count": len(normalized) + 1,
                    "observed_byte_count": total_bytes,
                    "retention_bounded": True,
                    "memory_retention_bounded": True,
                    "disk_retention_bounded": True,
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                },
            )
            raise ValueError(
                "metadata exceeds the bounded aggregate byte limit of "
                f"{_MAX_METADATA_TOTAL_BYTES} bytes."
            )
        if key in normalized:
            raise ValueError(f"metadata contains duplicate key {key!r}.")
        normalized[key] = value
    else:
        try:
            next(iterator)
        except StopIteration:
            pass
        except BaseException as error:
            raise TypeError("metadata must be a mapping.") from error
        else:
            _cost_limit_diagnostic(
                "metadata exceeds the bounded entry limit",
                event="cost_metadata_limit_rejected",
                fields={
                    "metadata_entry_limit": _MAX_METADATA_ENTRIES,
                    "metadata_total_byte_limit": _MAX_METADATA_TOTAL_BYTES,
                    "observed_entry_count": _MAX_METADATA_ENTRIES + 1,
                    "retention_bounded": True,
                    "memory_retention_bounded": True,
                    "disk_retention_bounded": True,
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                },
            )
            raise ValueError(
                "metadata exceeds the bounded entry limit of "
                f"{_MAX_METADATA_ENTRIES} entries."
            )
    return normalized


def _bounded_mapping_copy(
    value: Mapping[object, object],
    *,
    label: str,
    limit: int = _MAX_METADATA_ENTRIES,
) -> dict[object, object]:
    """Copy a mapping through a bounded key iterator."""

    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping.")
    try:
        if type(value) is dict:
            if len(value) > limit:
                raise ValueError(f"{label} exceeds the bounded entry limit of {limit}.")
            return {key: item for key, item in dict.items(value)}
        keys = _materialize_cost_batch(value, label=label, limit=limit)
        result: dict[object, object] = {}
        for key in keys:
            if key in result:
                raise ValueError(f"{label} contains duplicate keys.")
            result[key] = value[key]
        return result
    except ValueError:
        _cost_limit_diagnostic(
            f"{label} exceeded the bounded entry limit",
            event="cost_mapping_limit_rejected",
            fields={
                "mapping_entry_limit": limit,
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": True,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            },
        )
        raise


def _timeout(value: object) -> float:
    """Validate a finite, non-negative wait timeout."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("timeout must be a finite non-negative number.")
    result = float(value)
    if not isfinite(result) or result < 0.0:
        raise ValueError("timeout must be a finite non-negative number.")
    return result


def _finite_non_negative_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number.")
    result = float(value)
    if not isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return result


def _non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a non-negative integer.")
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return _bounded_cost_integer(
        value,
        name=name,
        require_non_negative=True,
    )


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a positive integer.")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return _bounded_cost_integer(
        value,
        name=name,
        require_positive=True,
    )


def _bounded_positive_int(
    value: object,
    name: str,
    *,
    maximum: int = _MAX_COST_CONFIG_ENTRIES,
) -> int:
    """Validate a positive count and reject unbounded allocation settings."""

    resolved = _positive_int(value, name)
    if resolved > maximum:
        _cost_limit_diagnostic(
            f"{name} exceeds the bounded configuration limit",
            event="cost_config_limit_rejected",
            fields={
                "field": name,
                "config_limit": maximum,
                "observed_value": resolved,
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": True,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            },
        )
        raise ValueError(
            f"{name} must not exceed {maximum} to keep cost buffers bounded."
        )
    return resolved


def _bounded_non_negative_int(
    value: object,
    name: str,
    *,
    maximum: int = _MAX_COST_CONFIG_ENTRIES,
) -> int:
    """Validate a non-negative count against the shared cost hard cap."""

    resolved = _non_negative_int(value, name)
    if resolved > maximum:
        _cost_limit_diagnostic(
            f"{name} exceeds the bounded configuration limit",
            event="cost_config_limit_rejected",
            fields={
                "field": name,
                "config_limit": maximum,
                "observed_value": resolved,
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": True,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            },
        )
        raise ValueError(
            f"{name} must not exceed {maximum} to keep cost buffers bounded."
        )
    return resolved


def _finite_positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number.")
    result = float(value)
    if not isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return result
