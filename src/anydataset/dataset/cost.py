"""Persistent, signature-scoped cost metadata for lazy batch planning.

The manifest is deliberately independent from the planner. An explicit
whole-shard :class:`CostProducer` advances independently, while readers only
wait for and consume durable publications. Reader misses never run ``cost_fn``
as a contention fallback; waits and producer stages remain observable through
structured diagnostics.
"""

from __future__ import annotations

import json
import hashlib
import operator
import os
import sqlite3
import threading
import time
import traceback
import uuid
import weakref
from bisect import bisect_left
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import FrozenInstanceError, dataclass, field
from enum import Enum
from itertools import islice
from math import isfinite
from pathlib import Path
from queue import Empty, Full, Queue
from types import MappingProxyType, MemberDescriptorType
from typing import (
    Any,
    Iterator,
    Literal,
    NoReturn,
    Protocol,
    SupportsIndex,
    cast,
    runtime_checkable,
)

import torch.distributed as dist

from .._io.files import StatFingerprint, atomic_write_text, stat_fingerprint
from .._io.locking import FileLease, FileLock, FileLockError
from .._io.permissions import make_directory
from .._immutable import Immutable
from .._runtime.logging import process_max_rss_bytes, write_info, write_warning
from .._validation import positive_float


_NONBLOCKING_LOCK_TIMEOUT = 1e-6
_NONBLOCKING_LOCAL_TIMEOUT = 0.01
_NONBLOCKING_SQLITE_TIMEOUT_MS = 1
_INDEX_BATCH_ROWS = 256
# Active claims are an in-process point-query cache, not the source of truth.
# A long-lived manifest can observe millions of distinct claim IDs over its
# lifetime (especially when leases expire before a retry), so keep only a
# bounded recent window.  Misses fall back to the indexed SQLite row.
_MAX_ACTIVE_CLAIM_CACHE_ENTRIES = 4096
# All manifest batch entry points are internal implementation helpers, but
# they can still receive caller-owned iterables through legacy adapters. Keep
# one shared hard ceiling so an accidental/infinite iterable fails after a
# bounded probe rather than being materialized into several parallel lists.
_MAX_COST_BATCH_ENTRIES = 4096
# Configuration knobs that control planner/producer materialization use the
# same entry ceiling.  Keep this alias next to the batch helper so sibling
# modules cannot silently drift to a larger value.
_MAX_COST_CONFIG_ENTRIES = _MAX_COST_BATCH_ENTRIES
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
_DEFAULT_PREFETCH_WINDOW = 256
_DEFAULT_WAIT_TIMEOUT = 300.0
_DEFAULT_CLAIM_TIMEOUT = 300.0
_READER_WAIT_EVENT_CAPACITY = 256
_GROUP_IDENTITY_SCHEMA_VERSION = 1
_PRODUCER_SESSION_SCHEMA_VERSION = 1
_PRODUCER_QUEUE_POLL_SECONDS = 0.1
_PRODUCER_BATCH_SIZE = 32
_DEFAULT_PUBLISH_BATCH_SIZE = 256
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
        _write_cost_diagnostic(write_warning, message, event=event, fields=fields)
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
        is_sequence = (
            isinstance(current, Sequence)
            and value_type not in (str, bytes, bytearray, memoryview)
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
                        raise TypeError(f"{current_label} must be a mapping.") from error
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
                        raise TypeError(f"{current_label} has an invalid key.") from error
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
                visit(child, depth + 1, f"{current_label} item")
                for child in children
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
        raise ValueError(
            f"{label} exceeds the bounded line limit of {maximum} bytes."
        )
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


# These fields describe the local shard/session and must not be written into
# the manifest-wide ``metadata.json`` context.  The manifest root is shared by
# all DDP ranks; rank-specific identity is persisted in one file per shard
# instead (see ``CostManifest._ensure_identity``).
_RANK_LOCAL_IDENTITY_FIELDS = frozenset(
    {
        "rank_id",
        "world_size",
        "scope_digest",
    }
)
_ROOT_OPTIONAL_IDENTITY_FIELDS = frozenset(
    {
        "dataset_revision",
        "sharding_version",
        "cost_row_version",
        "cost_fn_version",
    }
)


def _local_shard_scope_digest(
    indexes: Sequence[int],
    *,
    dataset_revision: str,
    rank_id: int,
    world_size: int,
    sharding_version: str,
    metadata: Mapping[str, str],
) -> str:
    """Hash the canonical JSON identity without materializing its index list."""

    metadata = _normalize_string_metadata(metadata)
    digest = hashlib.sha256()
    digest.update(b'{"dataset_revision":')
    digest.update(json.dumps(dataset_revision).encode("utf-8"))
    digest.update(b',"indexes":[')
    for start in range(0, len(indexes), _SCOPE_DIGEST_INDEX_CHUNK):
        if start:
            digest.update(b",")
        digest.update(
            ",".join(
                str(index)
                for index in indexes[start : start + _SCOPE_DIGEST_INDEX_CHUNK]
            ).encode("ascii")
        )
    digest.update(b'],"metadata":')
    digest.update(
        json.dumps(
            dict(metadata),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    digest.update(b',"rank_id":')
    digest.update(str(rank_id).encode("ascii"))
    digest.update(b',"sharding_version":')
    digest.update(json.dumps(sharding_version).encode("utf-8"))
    digest.update(b',"world_size":')
    digest.update(str(world_size).encode("ascii"))
    digest.update(b"}")
    return digest.hexdigest()


class CostProducerPhase(str, Enum):
    """Lifecycle phase of an explicit whole-shard cost producer.

    The values intentionally remain plain strings so status snapshots can be
    serialized by training orchestration code without a custom encoder.
    """

    IDLE = "IDLE"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"


_PRODUCER_SESSION_PHASES = frozenset(
    {
        CostProducerPhase.STARTING.value,
        CostProducerPhase.RUNNING.value,
        CostProducerPhase.COMPLETED.value,
        CostProducerPhase.CANCELLED.value,
        CostProducerPhase.FAILED.value,
    }
)


class CostProducerError(RuntimeError):
    """Base error raised by the explicit cost producer/reader protocol."""


class CostProducerCancelled(CostProducerError):
    """Raised when a reader is interrupted by producer cancellation."""


class CostProductionError(CostProducerError):
    """A sticky per-index producer failure surfaced by a reader."""

    def __init__(self, failure: CostFailure) -> None:
        if not isinstance(failure, CostFailure):
            raise TypeError("failure must be a CostFailure.")
        self.failure = failure
        super().__init__(
            "cost production failed for "
            f"index={failure.index!r}, sample_id={failure.sample_id!r}, "
            f"stage={failure.stage!r}: {failure.error_type}: {failure.message}"
        )

    @classmethod
    def from_failure(cls, failure: CostFailure) -> CostProductionError:
        return cls(failure)


class CostScopeError(CostProducerError, ValueError):
    """Raised when an index is outside the declared rank-local scope."""


@dataclass(init=False)
class LocalShardScope:
    """A replayable, immutable sequence of indexes owned by one rank.

    ``indexes`` is deliberately the complete local shard.  It must not be an
    epoch sampler subset: shuffling and bucket membership are read-side
    concerns.  The constructor accepts any iterable and snapshots it once so
    a producer can be restarted from the same declaration.
    """

    indexes: Sequence[int]
    dataset_revision: str = "default"
    rank_id: int = 0
    world_size: int = 1
    sharding_version: str = "v1"
    metadata: Mapping[str, str] = field(default_factory=dict)
    _digest: str = field(init=False, repr=False, compare=False)
    _strictly_increasing: bool = field(init=False, repr=False, compare=False)
    _index_lookup: frozenset[int] | None = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __init__(
        self,
        indexes: Iterable[int] | None = None,
        dataset_revision: str = "default",
        rank_id: int = 0,
        world_size: int = 1,
        sharding_version: str = "v1",
        metadata: Mapping[str, str] | None = None,
        *,
        indices: Iterable[int] | None = None,
    ) -> None:
        """Create a scope, accepting ``indexes`` or the common ``indices`` alias."""

        if indexes is not None and indices is not None:
            raise TypeError("pass only one of indexes and indices.")
        selected = indexes if indexes is not None else indices
        if selected is None:
            raise TypeError("LocalShardScope requires indexes (or indices).")
        # ``range`` and ``tuple`` are already replayable and immutable, and
        # keep canonical whole-shard declarations available without an extra
        # copy.  A normal Sequence is snapshotted for mutation isolation.  An
        # arbitrary one-pass iterable is probed through the shared hard cap so
        # an accidental/infinite scope declaration cannot build an unbounded
        # tuple before validation gets a chance to run.
        if isinstance(selected, (range, tuple)):
            self.indexes = selected
        elif isinstance(selected, Sequence):
            try:
                self.indexes = tuple(
                    _materialize_cost_batch(
                        selected,
                        label="local shard scope indexes",
                        limit=_MAX_COST_CONFIG_ENTRIES,
                    )
                )
            except ValueError as error:
                _cost_limit_diagnostic(
                    "local shard scope sequence exceeded its bounded materialization limit",
                    event="cost_scope_materialization_truncated",
                    fields={
                        "scope_index_limit": _MAX_COST_CONFIG_ENTRIES,
                        "retention_bounded": True,
                        "disk_retention_bounded": False,
                        "memory_retention_bounded": True,
                        "error_type": _bounded_error_type_name(error),
                        "error": _bounded_error_message(error, limit=500),
                        "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                    },
                )
                raise
        else:
            try:
                self.indexes = tuple(
                    _materialize_cost_batch(
                        selected,
                        label="local shard scope indexes",
                        limit=_MAX_COST_CONFIG_ENTRIES,
                    )
                )
            except ValueError as error:
                _write_cost_diagnostic(
                    write_warning,
                    "local shard scope iterable exceeded its bounded materialization limit",
                    event="cost_scope_materialization_truncated",
                    fields={
                        "scope_index_limit": _MAX_COST_CONFIG_ENTRIES,
                        "retention_bounded": True,
                        "disk_retention_bounded": False,
                        "memory_retention_bounded": True,
                        "error_type": _bounded_error_type_name(error),
                        "error": _bounded_error_message(error, limit=500),
                        "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                    },
                )
                raise
        self.dataset_revision = dataset_revision
        self.rank_id = rank_id
        self.world_size = world_size
        self.sharding_version = sharding_version
        self.metadata = {} if metadata is None else metadata
        self.__post_init__()
        # Keep the public scope immutable after normalisation without using
        # ``object.__setattr__`` to bypass a frozen dataclass.  The sentinel is
        # deliberately not a dataclass field, so it does not leak into
        # equality, repr, or serialisation helpers.
        self._sealed = True

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_sealed", False):
            raise FrozenInstanceError(
                f"cannot assign to field '{name}' on LocalShardScope"
            )
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if getattr(self, "_sealed", False):
            raise FrozenInstanceError(
                f"cannot delete field '{name}' on LocalShardScope"
            )
        super().__delattr__(name)

    def __post_init__(self) -> None:
        indexes = self.indexes
        # ``range`` can represent an astronomically large shard without
        # allocating it, but ``len(range(...))`` raises ``OverflowError`` and
        # later digest/serialization code would otherwise attempt unbounded
        # integer formatting.  Reject that declaration before any such path.
        try:
            index_count = len(indexes)
        except (TypeError, OverflowError) as error:
            raise ValueError(
                "local shard scope index count exceeds the bounded integer "
                "range supported by the cost manifest."
            ) from error
        # Validate the eventual fixed-size consumer bitmap before walking the
        # declaration or computing its digest.  In particular, a compact
        # ``range`` can otherwise represent billions of entries while the
        # digest loop keeps advancing until the process is effectively stuck.
        _scope_tracking_bytes(indexes, label="local shard scope")
        strictly_increasing = True
        previous = -1
        if isinstance(indexes, range):
            # ``range`` is a compact, replayable declaration. Validate only
            # its extrema instead of walking a potentially billion-row scope;
            # every value lies between them because range steps are monotonic.
            if index_count:
                first = _bounded_cost_integer(
                    indexes.start,
                    name="local shard index",
                    require_non_negative=True,
                )
                last = _bounded_cost_integer(
                    indexes[-1],
                    name="local shard index",
                    require_non_negative=True,
                )
                if first < 0 or last < 0:  # pragma: no cover - guarded above
                    raise ValueError("local shard indexes must be non-negative.")
                strictly_increasing = indexes.step > 0
        else:
            for index in indexes:
                _non_negative_int(index, "local shard index")
                _bounded_cost_integer(
                    index,
                    name="local shard index",
                    require_non_negative=True,
                )
                if index <= previous:
                    strictly_increasing = False
                previous = index
        # Canonical whole-shard scopes are increasing, so avoid an additional
        # O(N) set in the common multi-million-row path. Arbitrary caller-owned
        # order remains supported and receives the same strict uniqueness check.
        index_lookup: frozenset[int] | None = None
        if not strictly_increasing and not isinstance(indexes, range):
            if index_count > _MAX_COST_SCOPE_LOOKUP_ENTRIES:
                _cost_limit_diagnostic(
                    "unordered local shard scope exceeds its membership limit",
                    event="cost_scope_membership_limit_rejected",
                    fields={
                        "scope_membership_entry_limit": (
                            _MAX_COST_SCOPE_LOOKUP_ENTRIES
                        ),
                        "observed_scope_entry_count": index_count,
                        "retention_bounded": True,
                        "memory_retention_bounded": True,
                        "disk_retention_bounded": True,
                        "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                    },
                )
                raise ValueError(
                    "unordered local shard scope exceeds the bounded membership "
                    f"limit of {_MAX_COST_SCOPE_LOOKUP_ENTRIES} entries."
                )
            index_lookup = frozenset(indexes)
            if len(index_lookup) != len(indexes):
                raise ValueError("local shard scope indexes must be unique.")
        _nonempty_string(self.dataset_revision, "dataset_revision")
        _nonempty_string(self.sharding_version, "sharding_version")
        rank_id = _non_negative_int(self.rank_id, "rank_id")
        world_size = _bounded_world_size(self.world_size, name="world_size")
        if rank_id >= world_size:
            raise ValueError("rank_id must be smaller than world_size.")
        metadata = _normalize_string_metadata(self.metadata)
        self.indexes = indexes
        self.rank_id = rank_id
        self.world_size = world_size
        self.metadata = MappingProxyType(metadata)
        self._strictly_increasing = strictly_increasing
        self._index_lookup = index_lookup
        self._digest = _local_shard_scope_digest(
            indexes,
            dataset_revision=self.dataset_revision,
            rank_id=rank_id,
            world_size=world_size,
            sharding_version=self.sharding_version,
            metadata=metadata,
        )

    @classmethod
    def contiguous(
        cls,
        sample_count: int,
        *,
        rank_id: int = 0,
        world_size: int = 1,
        dataset_revision: str = "default",
        sharding_version: str = "v1",
        metadata: Mapping[str, str] | None = None,
    ) -> LocalShardScope:
        """Build the canonical contiguous scope for one DDP rank.

        DataLoader ownership and cost production must use the same canonical
        prefix partition.  Keeping the partitioning helper here gives callers
        one public construction path instead of manually reproducing the
        ``ceil(N / world_size)`` boundary rules.
        """

        sample_count = _non_negative_int(sample_count, "sample_count")
        from ._shuffle import contiguous_rank_range

        return cls(
            contiguous_rank_range(sample_count, world_size, rank_id),
            dataset_revision=dataset_revision,
            rank_id=rank_id,
            world_size=world_size,
            sharding_version=sharding_version,
            metadata=metadata,
        )

    @property
    def indices(self) -> Sequence[int]:
        """Alias used by callers that spell the sequence ``indices``."""

        return self.indexes

    @property
    def digest(self) -> str:
        """Return a stable digest of the complete scope declaration."""

        return self._digest

    @property
    def scope_digest(self) -> str:
        return self.digest

    def to_dict(self, *, include_digest: bool = True) -> dict[str, object]:
        try:
            index_count = len(self.indexes)
        except (TypeError, OverflowError) as error:
            _cost_limit_diagnostic(
                "local shard scope index count cannot be serialized safely",
                event="cost_scope_serialization_rejected",
                fields={
                    "scope_index_limit": _MAX_COST_CONFIG_ENTRIES,
                    "retention_bounded": True,
                    "memory_retention_bounded": True,
                    "disk_retention_bounded": True,
                    "error_type": _bounded_error_type_name(error),
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                },
            )
            raise ValueError(
                "local shard scope index count cannot be serialized safely."
            ) from error
        if index_count <= _MAX_COST_CONFIG_ENTRIES:
            serialized_indexes: list[int] = list(self.indexes)
            indexes_truncated = False
        else:
            # Keep the historical complete-list shape for ordinary scopes, but
            # never duplicate a large range/tuple merely to construct a
            # diagnostic or identity dictionary.  The digest remains the
            # authoritative complete-scope identity.
            serialized_indexes = list(
                islice(iter(self.indexes), _MAX_BUCKET_INDEX_PREVIEW)
            )
            indexes_truncated = True
            _cost_limit_diagnostic(
                "local shard scope serialization returned a bounded preview",
                event="cost_scope_serialization_truncated",
                fields={
                    "scope_index_limit": _MAX_COST_CONFIG_ENTRIES,
                    "scope_index_count": index_count,
                    "scope_index_preview_limit": _MAX_BUCKET_INDEX_PREVIEW,
                    "indexes_truncated": True,
                    "retention_bounded": True,
                    "memory_retention_bounded": True,
                    "disk_retention_bounded": True,
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                },
            )
        result: dict[str, object] = {
            "indexes": serialized_indexes,
            "dataset_revision": self.dataset_revision,
            "rank_id": self.rank_id,
            "world_size": self.world_size,
            "sharding_version": self.sharding_version,
            "metadata": dict(sorted(self.metadata.items())),
        }
        if indexes_truncated:
            result["index_count"] = index_count
            result["indexes_truncated"] = True
        if include_digest:
            result["scope_digest"] = self.digest
        return result

    def __len__(self) -> int:
        return len(self.indexes)

    def __iter__(self) -> Iterator[int]:
        return iter(self.indexes)

    def __contains__(self, index: object) -> bool:
        if isinstance(index, bool) or not isinstance(index, int):
            return False
        if self._strictly_increasing:
            position = bisect_left(self.indexes, index)
            return position < len(self.indexes) and self.indexes[position] == index
        if isinstance(self.indexes, range):
            # Descending ranges are compact and provide constant-time native
            # membership; do not expand them into a Python set.
            return index in self.indexes
        lookup = self._index_lookup
        return lookup is not None and index in lookup

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        """Rebuild through validation because ``mappingproxy`` is not picklable."""

        return (
            type(self),
            (
                self.indexes,
                self.dataset_revision,
                self.rank_id,
                self.world_size,
                self.sharding_version,
                dict(self.metadata),
            ),
        )


@dataclass
class CostIdentity:
    """Full identity of a rank-local cost universe.

    ``signature`` and ``universe_id`` retain the original :class:`CostContext`
    semantics.  Rank/sharding fields are mandatory in the target protocol so
    a row from another local shard cannot be reused accidentally.
    """

    signature: str
    universe_id: str | None = None
    rank_id: int = 0
    world_size: int = 1
    dataset_revision: str | None = None
    sharding_version: str = "v1"
    scope_digest: str | None = None
    cost_row_version: str | None = None
    cost_fn_version: str | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_sealed", False):
            raise FrozenInstanceError(
                f"cannot assign to field '{name}' on CostIdentity"
            )
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if getattr(self, "_sealed", False):
            raise FrozenInstanceError(f"cannot delete field '{name}' on CostIdentity")
        super().__delattr__(name)

    def __post_init__(self) -> None:
        _nonempty_string(self.signature, "cost identity signature")
        if self.universe_id is not None:
            _nonempty_string(self.universe_id, "cost identity universe_id")
        rank_id = _non_negative_int(self.rank_id, "rank_id")
        world_size = _bounded_world_size(self.world_size, name="world_size")
        if rank_id >= world_size:
            raise ValueError("rank_id must be smaller than world_size.")
        _nonempty_string(self.sharding_version, "sharding_version")
        for value, name in (
            (self.dataset_revision, "dataset_revision"),
            (self.scope_digest, "scope_digest"),
            (self.cost_row_version, "cost_row_version"),
            (self.cost_fn_version, "cost_fn_version"),
        ):
            if value is not None:
                _nonempty_string(value, name)
        metadata = _normalize_string_metadata(self.metadata)
        self.rank_id = rank_id
        self.world_size = world_size
        self.metadata = MappingProxyType(metadata)
        self._sealed = True

    @classmethod
    def from_context(
        cls,
        context: CostContext,
        *,
        rank_id: int = 0,
        world_size: int = 1,
        dataset_revision: str | None = None,
        sharding_version: str = "v1",
        scope_digest: str | None = None,
    ) -> CostIdentity:
        if not isinstance(context, CostContext):
            raise TypeError("context must be a CostContext.")
        return cls(
            signature=context.signature,
            universe_id=context.universe_id,
            rank_id=rank_id,
            world_size=world_size,
            dataset_revision=dataset_revision,
            sharding_version=sharding_version,
            scope_digest=scope_digest,
            metadata=context.metadata,
        )

    def to_context(self) -> CostContext:
        """Return the rank-invariant context for a shared manifest root.

        ``CostManifest`` stores one ``metadata.json`` per root while each
        rank owns a separate JSONL shard.  Putting ``rank_id`` or
        ``scope_digest`` in that root-wide context makes rank 1 reject a
        perfectly valid manifest initialized by rank 0.  Those fields are
        carried by ``CostIdentity`` and checked in the per-rank identity file;
        only values that must agree across ranks are projected here.
        """

        metadata = {
            key: value
            for key, value in self.metadata.items()
            if key not in _RANK_LOCAL_IDENTITY_FIELDS
        }
        # These values are identity inputs too, but are invariant for every
        # rank in one shared root and therefore belong in the root context.
        if self.dataset_revision is not None:
            metadata["dataset_revision"] = self.dataset_revision
        metadata["sharding_version"] = self.sharding_version
        if self.cost_row_version is not None:
            metadata["cost_row_version"] = self.cost_row_version
        if self.cost_fn_version is not None:
            metadata["cost_fn_version"] = self.cost_fn_version
        return CostContext(
            signature=self.signature,
            universe_id=self.universe_id,
            metadata=metadata,
        )

    def to_rank_context(self) -> CostContext:
        """Return a diagnostic context including local rank fields.

        This is intentionally not used for ``CostManifest`` root metadata;
        it is useful when a caller needs a self-contained serialized context
        for a rank-local worker or log record.
        """

        metadata = dict(self.to_context().metadata)
        metadata.update(
            {
                "rank_id": str(self.rank_id),
                "world_size": str(self.world_size),
            }
        )
        if self.scope_digest is not None:
            metadata["scope_digest"] = self.scope_digest
        return CostContext(
            signature=self.signature,
            universe_id=self.universe_id,
            metadata=metadata,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "signature": self.signature,
            "universe_id": self.universe_id,
            "rank_id": self.rank_id,
            "world_size": self.world_size,
            "dataset_revision": self.dataset_revision,
            "sharding_version": self.sharding_version,
            "scope_digest": self.scope_digest,
            "cost_row_version": self.cost_row_version,
            "cost_fn_version": self.cost_fn_version,
            "metadata": dict(sorted(self.metadata.items())),
        }

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        """Rebuild through validation because ``mappingproxy`` is not picklable."""

        return (
            type(self),
            (
                self.signature,
                self.universe_id,
                self.rank_id,
                self.world_size,
                self.dataset_revision,
                self.sharding_version,
                self.scope_digest,
                self.cost_row_version,
                self.cost_fn_version,
                dict(self.metadata),
            ),
        )


@dataclass(frozen=True)
class CostFailure:
    """Durable terminal failure for one sample identity."""

    sample_id: str
    stage: str
    error_type: str
    message: str
    attempts: int = 1
    index: int | None = None
    created_at: float | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)


def _cost_failure_from_row(
    row: Sequence[object],
    *,
    label: str,
) -> CostFailure:
    """Build a failure snapshot from one bounded SQLite row.

    The sidecar is a recovery artifact and can outlive the process that wrote
    it.  Do not let a corrupt/hand-edited TEXT value bypass the in-memory
    diagnostic limits on the read path.
    """

    sample_id = _nonempty_string(row[0], f"{label} sample_id")
    stage = _nonempty_string(row[1], f"{label} stage")
    error_type = _nonempty_string(row[2], f"{label} error_type")
    message = _bounded_stored_text(
        row[3],
        f"{label} message",
        maximum=_MAX_FAILURE_MESSAGE_LENGTH,
    )
    attempts = _positive_int(row[4], f"{label} attempts")
    index = None if row[5] is None else _non_negative_int(row[5], f"{label} index")
    try:
        created_at = float(cast(float | int | str, row[6]))
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{label} created_at must be numeric.") from error
    return CostFailure(
        sample_id=sample_id,
        stage=stage,
        error_type=error_type,
        message=message,
        attempts=attempts,
        index=index,
        created_at=created_at,
        metadata=_decode_failure_metadata(row[7]),
    )


def _legacy_failure_from_row(
    row: Sequence[object],
    *,
    label: str,
) -> _LegacyFailureDetail:
    """Build a bounded retryable failure snapshot from SQLite."""

    return _LegacyFailureDetail(
        sample_id=_nonempty_string(row[0], f"{label} sample_id"),
        index=None if row[1] is None else _non_negative_int(row[1], f"{label} index"),
        error_type=_nonempty_string(row[2], f"{label} error_type"),
        message=_bounded_stored_text(
            row[3],
            f"{label} message",
            maximum=_MAX_FAILURE_MESSAGE_LENGTH,
        ),
        created_at=float(cast(float | int | str, row[4])),
    )


class CostBucketError(RuntimeError):
    """A sticky failure while joining or sorting one length-bucket pool.

    Bucket work is a read-side derivation of published costs.  Keeping its
    context separate from per-index :class:`CostFailure` records prevents a
    pool timeout or sort error from being mistaken for a missing producer row.
    The original exception is exposed as ``cause`` and is also chained when
    the error is raised from the bucket worker.
    """

    def __init__(
        self,
        *,
        pool_id: str,
        epoch: int,
        indexes: Iterable[int],
        stage: str,
        cause: BaseException,
        seed: int | None = None,
        rank_id: int | None = None,
        world_size: int | None = None,
        scope_digest: str | None = None,
    ) -> None:
        pool_id = _nonempty_string(pool_id, "pool_id")
        epoch = _non_negative_int(epoch, "epoch")
        stage = _nonempty_string(stage, "bucket stage")
        if not isinstance(cause, BaseException):
            raise TypeError("cause must be an exception.")
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise TypeError("seed must be an integer or None.")
            seed = _bounded_cost_integer(seed, name="bucket seed")
        if rank_id is not None:
            rank_id = _non_negative_int(rank_id, "rank_id")
        if world_size is not None:
            world_size = _bounded_world_size(world_size, name="world_size")
            if rank_id is not None and rank_id >= world_size:
                raise ValueError("rank_id must be smaller than world_size.")
        if scope_digest is not None:
            scope_digest = _nonempty_string(scope_digest, "scope_digest")
        try:
            bounded_indexes = _materialize_cost_batch(
                indexes,
                label="cost bucket error indexes",
                limit=_MAX_COST_CONFIG_ENTRIES,
            )
        except ValueError as error:
            _write_cost_diagnostic(
                write_warning,
                "cost bucket error indexes exceeded the bounded materialization limit",
                event="cost_bucket_error_index_retention_truncated",
                fields={
                    "index_limit": _MAX_COST_CONFIG_ENTRIES,
                    "retention_bounded": True,
                    "disk_retention_bounded": False,
                    "memory_retention_bounded": True,
                    "error_type": _bounded_error_type_name(error),
                    "error": _bounded_error_message(error, limit=500),
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                },
            )
            raise
        normalized_preview: list[int] = []
        index_count = 0
        for index in bounded_indexes:
            normalized = _non_negative_int(index, "bucket index")
            index_count += 1
            if len(normalized_preview) < _MAX_BUCKET_INDEX_PREVIEW:
                normalized_preview.append(normalized)
        normalized_indexes = tuple(normalized_preview)
        indexes_truncated = index_count > len(normalized_indexes)
        cause_text = _bounded_error_message(
            cause,
            limit=_MAX_BUCKET_CAUSE_MESSAGE_LENGTH,
        )
        if indexes_truncated:
            index_text = (
                f"indexes_preview={normalized_indexes!r}, index_count={index_count}"
            )
        else:
            index_text = f"indexes={normalized_indexes!r}"
        message = (
            "cost bucket failed: "
            f"pool_id={pool_id!r}, epoch={epoch}, stage={stage!r}, "
            f"{index_text}: {cause_text}"
        )
        failure = CostFailure(
            sample_id=f"<bucket:{pool_id}>",
            stage=f"bucket.{stage}",
            error_type=_bounded_error_type_name(cause),
            message=message,
            attempts=1,
            metadata={
                "pool_id": pool_id,
                "epoch": str(epoch),
                "stage": stage,
                "index_count": str(index_count),
                "indexes_truncated": str(indexes_truncated).lower(),
                **({} if seed is None else {"seed": str(seed)}),
                **({} if rank_id is None else {"rank_id": str(rank_id)}),
                **({} if world_size is None else {"world_size": str(world_size)}),
                **({} if scope_digest is None else {"scope_digest": scope_digest}),
            },
        )
        # Keep the synthetic failure for structured inspection, but expose a
        # bucket-specific exception type so callers do not confuse a pool
        # derivation error with a per-index producer failure.
        self.failure = failure
        self.pool_id = pool_id
        self.epoch = epoch
        self.indexes = normalized_indexes
        self.index_count = index_count
        self.indexes_truncated = indexes_truncated
        self.stage = stage
        self.cause = cause
        self.seed = seed
        self.rank_id = rank_id
        self.world_size = world_size
        self.scope_digest = scope_digest
        RuntimeError.__init__(self, message)
        # Retaining a traceback here can retain the callback's full local
        # object graph.  Keep the original exception object for API/chaining
        # compatibility but detach links that make it a long-lived root.
        _detach_exception(cause)


@dataclass(frozen=True)
class CostStageStats:
    """Aggregate timing counters for one producer stage."""

    count: int = 0
    total_seconds: float = 0.0
    last_seconds: float = 0.0

    @property
    def average_seconds(self) -> float:
        return 0.0 if self.count == 0 else self.total_seconds / self.count


@dataclass(frozen=True)
class CostProducerStatus:
    """Non-blocking snapshot of a whole-shard producer."""

    phase: CostProducerPhase
    scope: LocalShardScope | None = None
    identity: CostIdentity | None = None
    total_count: int = 0
    processed_count: int = 0
    published_count: int = 0
    failed_count: int = 0
    next_position: int = 0
    current_index: int | None = None
    current_stage: str | None = None
    queue_depth: int = 0
    consumer_watermark: int = -1
    first_published_at: float | None = None
    started_at: float | None = None
    completed_at: float | None = None
    last_error: CostFailure | None = None
    errors: tuple[CostFailure, ...] = ()
    stage_metrics: Mapping[str, CostStageStats] = field(default_factory=dict)
    degraded: bool = False
    # ``cancel()`` can be requested while an arbitrary user callback is
    # running and therefore cannot always interrupt the worker immediately.
    # Keep that request observable independently from the terminal phase.
    cancel_requested: bool = False
    # Distinct rank-local indexes reported as consumed. Exact reporting is
    # used for shuffled/bucketed plans; legacy watermark callers retain the
    # conservative positional-prefix translation.
    consumer_coverage: int | None = None
    # ``errors`` is an in-memory diagnostic preview.  Durable per-index
    # failures remain queryable from the manifest even after this preview is
    # truncated.
    retained_error_count: int = 0
    error_detail_limit: int = _DEFAULT_FAILURE_DETAIL_LIMIT
    errors_truncated: bool = False

    @property
    def state(self) -> CostProducerPhase:
        return self.phase

    @property
    def done(self) -> bool:
        return self.phase in {
            CostProducerPhase.COMPLETED,
            CostProducerPhase.CANCELLED,
            CostProducerPhase.FAILED,
        }

    @property
    def coverage(self) -> int:
        return self.published_count

    @property
    def scope_digest(self) -> str | None:
        return None if self.scope is None else self.scope.digest

    @property
    def rank_id(self) -> int | None:
        return None if self.scope is None else self.scope.rank_id

    # Small aliases keep diagnostics readable for callers that use the
    # terminology from the producer design document.
    @property
    def total(self) -> int:
        return self.total_count

    @property
    def processed(self) -> int:
        return self.processed_count

    @property
    def published(self) -> int:
        return self.published_count

    @property
    def failed(self) -> int:
        return self.failed_count

    @property
    def coverage_watermark(self) -> int:
        return self.published_count

    @property
    def published_frontier(self) -> int:
        """Number of local-shard rows durably covered by this producer.

        ``next_position`` is the cursor frontier, while this value is the
        publication frontier.  Keeping both names available in the status
        object makes it harder for a consumer to accidentally compare a raw
        sample index with the producer's cursor position.
        """

        return self.published_count

    @property
    def published_coverage(self) -> int:
        """Alias for :attr:`published_frontier` used by diagnostics."""

        return self.published_count

    @property
    def consumer_frontier(self) -> int:
        """Raw high-water mark last reported by the rank-local consumer."""

        return self.consumer_watermark

    @property
    def frontier_lag(self) -> int:
        """Rows by which reported consumption is ahead of publication."""

        return max(0, self.frontier_delta)

    @property
    def frontier_delta(self) -> int:
        """Signed consumer-minus-published coverage delta."""

        coverage = getattr(self, "consumer_coverage", None)
        if coverage is None:
            coverage = max(0, self.consumer_watermark)
        return coverage - self.published_count

    @property
    def coverage_lag(self) -> int:
        """Alias for :attr:`frontier_lag`."""

        return self.frontier_lag

    @property
    def consumer_lag(self) -> int:
        """Alias for :attr:`frontier_lag`."""

        return self.frontier_lag

    @property
    def last_stage_error(self) -> CostFailure | None:
        return self.last_error

    @property
    def failure_detail_count(self) -> int:
        """Total per-index failures observed by this producer."""

        return self.failed_count

    @property
    def failure_details_truncated(self) -> bool:
        """Whether ``errors`` contains only a bounded preview."""

        return self.errors_truncated


@dataclass(frozen=True)
class CostReaderWaitEvent:
    """Bounded request-time snapshot captured after a waited miss resolves.

    ``position_gap`` is ``scope_position + 1 - producer_position``. A positive
    value is the number of canonical local-shard rows the producer cursor had
    yet to cover through the requested row. Zero or a negative value means the
    cursor had covered that position, so the miss was instead in publication,
    identity visibility, or failure handling. Unlike a request-count delta,
    this definition remains meaningful for shuffled and prefetched reads.
    """

    index: int
    scope_position: int | None
    request_number: int
    elapsed_seconds: float
    published_count_at_miss: int | None
    published_count_at_resolve: int | None
    published_count_delta: int | None
    producer_position_at_miss: int | None
    producer_position_at_resolve: int | None
    position_gap_at_miss: int | None
    position_gap_at_resolve: int | None
    publication_buffer_count_at_miss: int | None
    producer_stage_at_miss: str | None


@dataclass(frozen=True)
class CostReaderStatus:
    """Reader-side wait counters plus the attached producer snapshot."""

    producer: CostProducerStatus | None
    wait_count: int = 0
    wait_total_seconds: float = 0.0
    last_wait_seconds: float = 0.0
    consumer_watermark: int = -1
    request_count: int = 0
    immediate_hit_count: int = 0
    waited_miss_count: int = 0
    max_wait_seconds: float = 0.0
    first_wait_request: int | None = None
    first_immediate_hit_request: int | None = None
    wait_events: tuple[CostReaderWaitEvent, ...] = ()
    wait_events_dropped: int = 0

    @property
    def phase(self) -> CostProducerPhase | None:
        return None if self.producer is None else self.producer.phase

    @property
    def state(self) -> CostProducerPhase | None:
        return self.phase

    @property
    def producer_phase(self) -> CostProducerPhase | None:
        return self.phase

    @property
    def published_frontier(self) -> int | None:
        """Published producer frontier, if a producer is attached."""

        return None if self.producer is None else self.producer.published_frontier

    @property
    def published_coverage(self) -> int | None:
        """Published producer coverage, if a producer is attached."""

        return None if self.producer is None else self.producer.published_coverage

    @property
    def frontier_lag(self) -> int:
        """Rank-local consumer-ahead-of-producer lag."""

        return 0 if self.producer is None else self.producer.frontier_lag

    @property
    def frontier_delta(self) -> int:
        """Signed consumer-minus-published coverage delta."""

        return 0 if self.producer is None else self.producer.frontier_delta

    @property
    def coverage_lag(self) -> int:
        """Alias for :attr:`frontier_lag`."""

        return self.frontier_lag

    @property
    def consumer_coverage(self) -> int | None:
        """Positional local-shard coverage represented by the watermark."""

        return None if self.producer is None else self.producer.consumer_coverage


# Cost calculation is intentionally allowed to run concurrently, but claim
# and publication are short SQLite/file-backed write transactions.  A single
# process-local gate per manifest prevents a ThreadPool warm from stampeding
# those transactions (separate processes still coordinate through the file
# locks below).
class _DurableWriteGate:
    """Weakly-retained process-local write gate for one manifest path.

    Manifest handles are often created for short-lived dataset revisions. A
    strong global ``path -> Lock`` map would retain one lock forever for every
    path ever touched, which is a small but genuinely unbounded leak in long
    worker processes. The wrapper is weak-referenceable so idle gates vanish
    once the last in-flight operation releases its local reference.
    """

    __slots__ = ("lock", "__weakref__")

    def __init__(self) -> None:
        self.lock = threading.Lock()


_DURABLE_WRITE_LOCKS: weakref.WeakValueDictionary[str, _DurableWriteGate] = (
    weakref.WeakValueDictionary()
)
_DURABLE_WRITE_LOCKS_GUARD = threading.Lock()


@dataclass(init=False)
class CostContext:
    """Identity of one cost calculation universe.

    signature must change whenever the cost function or any input that can
    affect its result changes. universe_id separates different dataset
    revisions that happen to use the same cost function version.
    """

    signature: str
    universe_id: str | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __init__(
        self,
        signature: str,
        universe_id: str | None = None,
        metadata: Mapping[str, str] | None = None,
    ) -> None:
        """Create an immutable context without bypassing dataclass freezing.

        ``metadata`` is normalised during construction.  The previous
        implementation used ``object.__setattr__`` from ``__post_init__`` to
        mutate a frozen dataclass; that bypasses the repository's immutability
        rule and makes it too easy for a future constructor path to mutate a
        published identity.  A sealed dataclass gives us the same public
        immutable behaviour while allowing normal assignment during
        initialisation.
        """

        self.signature = signature
        self.universe_id = universe_id
        self.metadata = {} if metadata is None else metadata
        self.__post_init__()
        self._sealed = True

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_sealed", False):
            raise FrozenInstanceError(f"cannot assign to field '{name}' on CostContext")
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if getattr(self, "_sealed", False):
            raise FrozenInstanceError(f"cannot delete field '{name}' on CostContext")
        super().__delattr__(name)

    def __post_init__(self) -> None:
        _nonempty_string(self.signature, "cost context signature")
        if self.universe_id is not None:
            _nonempty_string(self.universe_id, "cost context universe_id")
        normalized = _normalize_string_metadata(self.metadata)
        self.metadata = MappingProxyType(normalized)

    def to_dict(self) -> dict[str, object]:
        return {
            "signature": self.signature,
            "universe_id": self.universe_id,
            "metadata": dict(sorted(self.metadata.items())),
        }

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        """Rebuild through validation because ``mappingproxy`` is not picklable."""

        return (
            type(self),
            (self.signature, self.universe_id, dict(self.metadata)),
        )


@dataclass(frozen=True)
class _CostGroupIdentity:
    """Rank-invariant identity committed once for one shared DDP root."""

    signature: str
    universe_id: str | None
    world_size: int
    dataset_revision: str
    sharding_version: str
    cost_row_version: str | None
    cost_fn_version: str | None
    metadata: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": _GROUP_IDENTITY_SCHEMA_VERSION,
            "signature": self.signature,
            "universe_id": self.universe_id,
            "world_size": self.world_size,
            "dataset_revision": self.dataset_revision,
            "sharding_version": self.sharding_version,
            "cost_row_version": self.cost_row_version,
            "cost_fn_version": self.cost_fn_version,
            "metadata": dict(self.metadata),
        }


@dataclass(init=False)
class CostSpec(Immutable):
    """Explicit declaration of the input domain of a cost callback.

    A row-domain callback consumes the lightweight metadata returned by
    ``cost_row`` and may be used by a planner-compatible source.  A
    sample-domain callback consumes a decoded payload and is producer-only;
    passing it to a DataLoader planner is rejected by ``_costs``.  Keeping the
    domain on the capability prevents a wrapper from silently substituting
    ``__getitem__`` when a row accessor is unavailable.

    ``version`` and ``metadata`` are descriptive identity inputs.  Callers
    should include every implementation/model version that can change the
    returned integer in the enclosing :class:`CostIdentity` as well.
    ``dependencies`` names read-side values that the callback observes;
    epoch/order/pool dependencies are forbidden because a durable manifest is
    reusable across epochs.
    """

    provider: Callable[[Any], int]
    domain: Literal["row", "sample"]
    version: str = "v1"
    metadata: Mapping[str, str] = field(default_factory=dict)
    dependencies: tuple[str, ...] = ()

    def __init__(
        self,
        provider: Callable[[Any], int],
        domain: Literal["row", "sample"],
        version: str = "v1",
        metadata: Mapping[str, str] | None = None,
        dependencies: Iterable[str] = (),
    ) -> None:
        self.provider = provider
        self.domain = domain
        self.version = version
        self.metadata = {} if metadata is None else metadata
        if isinstance(dependencies, (str, bytes)):
            raise TypeError("cost spec dependencies must be an iterable of strings.")
        try:
            normalized_dependencies = _materialize_cost_batch(
                dependencies,
                label="cost spec dependencies",
                limit=_MAX_METADATA_ENTRIES,
            )
        except TypeError as error:
            raise TypeError(
                "cost spec dependencies must be an iterable of strings."
            ) from error
        self.dependencies = cast(tuple[str, ...], tuple(normalized_dependencies))
        self.__post_init__()
        self.seal()

    def __post_init__(self) -> None:
        if not callable(self.provider):
            raise TypeError("cost spec provider must be callable.")
        if self.domain not in {"row", "sample"}:
            raise ValueError("cost spec domain must be 'row' or 'sample'.")
        _nonempty_string(self.version, "cost spec version")
        metadata = _normalize_string_metadata(self.metadata)
        try:
            dependencies = tuple(
                _bounded_cost_string(
                    value,
                    "cost spec dependency",
                    maximum=_MAX_METADATA_STRING_BYTES,
                )
                for value in _materialize_cost_batch(
                    self.dependencies,
                    label="cost spec dependencies",
                    limit=_MAX_METADATA_ENTRIES,
                )
            )
        except (TypeError, ValueError):
            raise
        self.metadata = MappingProxyType(metadata)
        self.dependencies = dependencies
        forbidden = {
            value
            for value in dependencies
            if value in {"epoch", "seed", "shuffle", "order", "pool", "pool_id"}
        }
        if forbidden:
            raise ValueError(
                "cost spec depends on read-side ordering values; create a new "
                f"versioned identity instead: {sorted(forbidden)!r}"
            )

    @classmethod
    def from_row(
        cls,
        row_cost_fn: Callable[[Any], int],
        *,
        version: str = "v1",
        metadata: Mapping[str, str] | None = None,
        dependencies: Iterable[str] = (),
    ) -> CostSpec:
        """Declare a callback that consumes a lightweight cost row."""

        # Pass the caller-owned iterable through the bounded constructor once;
        # never eagerly tuple() an infinite dependency stream before the
        # object can enforce its entry limit.
        return cls(
            provider=row_cost_fn,
            domain="row",
            version=version,
            metadata={} if metadata is None else metadata,
            dependencies=dependencies,
        )

    @classmethod
    def from_sample(
        cls,
        sample_cost_fn: Callable[[Any], int],
        *,
        version: str = "v1",
        metadata: Mapping[str, str] | None = None,
        dependencies: Iterable[str] = (),
    ) -> CostSpec:
        """Declare a producer-only callback that consumes a decoded sample."""

        return cls(
            provider=sample_cost_fn,
            domain="sample",
            version=version,
            metadata={} if metadata is None else metadata,
            dependencies=dependencies,
        )

    @property
    def kind(self) -> Literal["row", "sample"]:
        """Alias for callers that use ``kind`` rather than ``domain``."""

        return self.domain

    @property
    def fn(self) -> Callable[[Any], int]:
        """Alias for the declared provider callback."""

        return self.provider

    @property
    def producer_only(self) -> bool:
        return self.domain == "sample"

    def __call__(self, value: Any) -> int:
        if self.producer_only:
            raise TypeError(
                "sample-domain CostSpec is producer-only; it cannot be evaluated "
                "by a DataLoader cost planner"
            )
        return self.provider(value)

    def to_dict(self) -> dict[str, object]:
        return {
            "domain": self.domain,
            "version": self.version,
            "metadata": dict(sorted(self.metadata.items())),
            "dependencies": list(self.dependencies),
        }

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        """Rebuild through validation because ``mappingproxy`` is not picklable."""

        return (
            type(self),
            (
                self.provider,
                self.domain,
                self.version,
                dict(self.metadata),
                self.dependencies,
            ),
        )


class CostManifestMismatch(ValueError):
    """Raised when a manifest is opened with a different cost context."""


class _CostManifestBusy(TimeoutError, RuntimeError):
    """Internal signal for a bounded manifest lock acquisition failure.

    ``RuntimeError`` is retained as a compatibility base for older private
    callers, while ``TimeoutError`` lets generic bounded-I/O handling classify
    the signal without inspecting its message.
    """


class _CostProducerLeaseBusy(RuntimeError):
    """A rank-local exclusive producer owns the legacy writer boundary."""


@dataclass
class _ShardState:
    """Read cursor for one append-only JSONL shard."""

    fingerprint: StatFingerprint
    offset: int
    line_number: int


@dataclass(frozen=True)
class _CostClaim:
    """An ownership token for one in-flight cost calculation."""

    sample_id: str
    token: str
    expires_at: float
    # ``None`` retains the legacy manifest-wide claim namespace.  Explicit
    # rank-local producers attach their shard name so claims for identical
    # sample IDs on different ranks do not suppress one another.
    shard: str | None = None


@dataclass(frozen=True)
class _LegacyFailureDetail:
    """Durable, retryable failure detail for the legacy demand worker."""

    sample_id: str
    error_type: str
    message: str
    index: int | None
    created_at: float


@dataclass(frozen=True)
class _LegacyFailureCause:
    """Small exception snapshot that cannot retain callback traceback frames."""

    error_type: str
    message: str

    @classmethod
    def from_error(cls, error: BaseException) -> _LegacyFailureCause:
        if not isinstance(error, BaseException):
            raise TypeError("legacy failure cause must be an exception.")
        return cls(
            error_type=_bounded_error_type_name(error),
            message=_bounded_error_message(error),
        )

    def as_exception(self) -> RuntimeError:
        return RuntimeError(f"{self.error_type}: {self.message}")


@dataclass(frozen=True)
class _CoverageGap:
    """Bounded preview and total count for missing local coverage."""

    preview: tuple[str, ...]
    count: int

    def __bool__(self) -> bool:
        return self.count > 0


@dataclass
class _ClaimState:
    """Read cursor for the append-only claim event log."""

    fingerprint: StatFingerprint
    offset: int
    line_number: int


class CostManifest:
    """Read and append cost rows in a rank-sharded JSONL manifest.

    A persistent SQLite sidecar indexes sample IDs to costs and shard state, so
    reopening a stable manifest does not rebuild an in-memory index from every
    historical JSONL row. The JSONL shards remain the recovery source of truth.
    One writer should own each rank shard. Initialization uses a manifest lock;
    claims use one shared claim lock; and each rank shard has its own append
    lock. Stable lookups use the SQLite index without taking any of these locks;
    changed logs are imported while holding only the corresponding shard lock.
    Different ranks append to independent cost shards, while the claim log is
    shared so the same sample can be de-duplicated during an active lease.

    ``allow_scan`` is a migration-only escape hatch. Opening a directory that
    contains legacy JSONL logs but no SQLite sidecar otherwise fails fast,
    rather than replaying complete logs on a foreground request.
    """

    schema_version = 1
    index_schema_version = 1

    def __init__(
        self,
        path: str | Path,
        context: CostContext | CostIdentity,
        *,
        rank: int | None = None,
        allow_scan: bool = False,
        lock_wait_timeout: float = 1.0,
    ) -> None:
        supplied_identity = context if isinstance(context, CostIdentity) else None
        if isinstance(context, CostIdentity):
            context = context.to_context()
        if not isinstance(context, CostContext):
            raise TypeError("context must be a CostContext or CostIdentity.")
        self.path = Path(path)
        self.context = context
        resolved_rank = _rank() if rank is None else _non_negative_int(rank, "rank")
        if supplied_identity is not None and resolved_rank != supplied_identity.rank_id:
            raise CostScopeError(
                "cost manifest identity rank does not match manifest rank: "
                f"identity_rank={supplied_identity.rank_id}, rank={resolved_rank}."
            )
        self.rank = resolved_rank
        self.identity = supplied_identity
        if not isinstance(allow_scan, bool):
            raise TypeError("allow_scan must be a boolean.")
        self.lock_wait_timeout = positive_float("lock_wait_timeout", lock_wait_timeout)
        self._allow_scan = allow_scan
        make_directory(self.path, parents=True, exist_ok=True)
        self._metadata_path = self.path / "metadata.json"
        # ``metadata.json`` predates rank-local producers and may contain only
        # a partial CostContext.  Keep the DDP-wide topology/version commitment
        # in an additive, independently versioned header instead of silently
        # changing that schema in place.
        self._group_identity_path = self.path / "group-identity.json"
        self._identity_path = self.path / f"identity.rank-{self.rank}.json"
        self._identity_lock_path = self.path / f".identity.rank-{self.rank}.lock"
        self._index_path = self.path / "costs.index.sqlite3"
        self._shard_path = self.path / f"costs.rank-{self.rank}.jsonl"
        self._claims_path = self.path / "claims.jsonl"
        self._manifest_lock_path = self.path / ".manifest.lock"
        self._claims_lock_path = self.path / ".claims.lock"
        self._shard_lock_path = self.path / f".costs.rank-{self.rank}.lock"
        # A producer holds this lease for the lifetime of its live worker.
        # The append lock above is intentionally short-lived and cannot stop
        # two same-rank producers from computing the same local shard.
        self._producer_lease_path = self.path / f".producer.rank-{self.rank}.lock"
        # One atomic control-plane snapshot describes the current producer
        # session for this rank.  It is deliberately separate from the
        # append-only cost/failure logs so readers can distinguish a slow live
        # owner from a producer that exited before publishing its terminal
        # state.
        self._producer_session_path = (
            self.path / f"producer-session.rank-{self.rank}.json"
        )
        # Rebuilding the SQLite sidecar from append-only logs is an
        # intentionally explicit maintenance operation.  Without this guard,
        # opening a legacy manifest on a hot foreground path would parse every
        # historical JSONL row before the first lookup can return.
        if not self._index_path.exists() and not allow_scan:
            legacy_logs = _bounded_artifact_paths(
                self.path,
                "costs.rank-*.jsonl",
                label="legacy cost shard listing",
            )
            if legacy_logs or (self.path / "claims.jsonl").exists():
                raise ValueError(
                    "cost manifest index is missing; opening this legacy "
                    "manifest requires an explicit full-log import. "
                    "Pass allow_scan=True for migration or rebuild the "
                    "SQLite sidecar in a maintenance process."
                )
        self._lock = threading.RLock()
        self._index = sqlite3.connect(
            self._index_path,
            timeout=self.lock_wait_timeout,
            check_same_thread=False,
        )
        # Readiness and migration paths use connection-local temporary tables
        # for duplicate tracking. Keep those tables on disk and cap SQLite's
        # process-local page cache before any temp table is created; otherwise
        # a large scope can silently move its retention back onto the heap.
        self._index.execute("PRAGMA temp_store=FILE")
        self._index.execute(f"PRAGMA cache_size={-_MAX_COST_SQLITE_CACHE_KIB}")
        self._index.execute("PRAGMA mmap_size=0")
        sqlite_timeout_ms = min(
            2_147_483_647,
            max(1, int(self.lock_wait_timeout * 1000.0)),
        )
        self._sqlite_timeout_ms = sqlite_timeout_ms
        self._index.execute(f"PRAGMA busy_timeout={sqlite_timeout_ms}")
        self._shard_state: dict[Path, _ShardState] = {}
        self._revision = 0
        # Shards can become visible before their durable SQLite cursor is
        # committed (for example while another DDP rank is appending).  Keep
        # those paths quarantined so a nonblocking planner never publishes a
        # second row against an incompletely indexed manifest.
        self._unindexed_shards: set[Path] = set()
        # These maps are a bounded recent-query cache.  SQLite's
        # ``active_claims``/``local_active_claims`` tables remain authoritative
        # so eviction never changes ownership semantics.
        self._claims: OrderedDict[str, _CostClaim] = OrderedDict()
        self._local_claims: OrderedDict[tuple[str, str], _CostClaim] = OrderedDict()
        self._claim_cache_evicted_count = 0
        self._claim_cache_truncation_logged = False
        self._claims_state: _ClaimState | None = None
        self._covered_prefix_tracking_logged = False
        self._prepare_schema()
        # A context-only opener remains read-only, but once a group header
        # exists it must agree with the caller's root context and selected
        # rank. The first producer creates the header in ``_ensure_identity``.
        self._validate_group_context_if_present()
        with self._lock:
            # Normal rank-local producers/readers only need this handle's
            # cursor.  Loading every rank here makes opening W DDP manifests
            # O(W^2) before any cost work starts.  Manifest-wide maintenance
            # calls load the complete cursor table in ``_refresh_unlocked``.
            local_state = self._load_shard_state(self._shard_path)
            if local_state is not None:
                self._shard_state[self._shard_path] = local_state
            # Loading every active claim is unnecessary for a foreground
            # opener.  Keep only the durable log cursor; claim probes below
            # fetch the requested sample by primary key.  An explicit
            # ``allow_scan`` migration still loads/replays the full claim log.
            self._load_claim_state(load_active=self._allow_scan)
            # A normal foreground construction must not replay append-only
            # logs.  A rank can be opening a newly selected loader while a
            # producer has accumulated a large suffix, and doing that replay
            # here would put the first planner window back behind an
            # unbounded scan.  The SQLite sidecar is the bounded point-lookup
            # source; a nonblocking refresh only reloads the indexed
            # active-claim snapshot when it changed.  Full log import is kept
            # behind the explicit migration-only ``allow_scan`` switch.  A
            # shard/claim log that is visible before its cursor transaction
            # commits is intentionally accepted here; its writer will finish
            # the cursor update, and a foreground miss may safely recompute.
            if self._allow_scan:
                self._refresh_unlocked(blocking=True)
                self._refresh_claims_unlocked(blocking=True)
        if supplied_identity is not None:
            # Root metadata is rank-invariant; validate the complete
            # rank-local declaration in its own file after the shared schema
            # is ready.  This lets all ranks open one root concurrently while
            # still rejecting a changed scope/identity on the same rank.
            if supplied_identity.dataset_revision is None:
                # A legacy/partial CostIdentity is useful as an in-memory
                # declaration, but it is not sufficient to commit a DDP group
                # topology. Delay persistence until CostProducer.start adds a
                # concrete LocalShardScope and dataset revision.
                self._validate_identity_context(
                    supplied_identity,
                    label="requested cost identity",
                )
                self.identity = supplied_identity
            else:
                self._ensure_identity(supplied_identity)
        else:
            # A context-only opener may be followed by a producer start.  Do
            # not manufacture a partial identity here, but expose an already
            # persisted declaration for diagnostics when it exists.
            persisted = self._read_identity_file()
            if persisted is not None:
                self._validate_identity_context(
                    persisted,
                    label="persisted cost identity",
                )
                self.identity = persisted

    @property
    def shard_path(self) -> Path:
        """Return the append-only shard owned by this manifest instance."""

        return self._shard_path

    @property
    def shard_lock_path(self) -> Path:
        """Return the lock protecting this rank's append-only cost shard."""

        return self._shard_lock_path

    @property
    def group_identity_path(self) -> Path:
        """Return the rank-invariant DDP identity header path."""

        return self._group_identity_path

    def _read_group_identity(self) -> _CostGroupIdentity | None:
        """Read and validate the additive root-wide identity header."""

        path = self._group_identity_path
        if not path.exists():
            return None
        try:
            value = _load_bounded_json(path, label="cost group identity")
        except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
            raise CostManifestMismatch(
                f"invalid cost group identity header: {path}"
            ) from error
        try:
            return _parse_group_identity(value)
        except (TypeError, ValueError) as error:
            raise CostManifestMismatch(
                "invalid cost group identity header: "
                f"{path}: {_bounded_error_message(error, limit=1000)}"
            ) from error

    def _validate_group_context_if_present(self) -> _CostGroupIdentity | None:
        """Validate a context-only handle against an existing group header."""

        group = self._read_group_identity()
        if group is None:
            return None
        if self.rank >= group.world_size:
            raise CostScopeError(
                "cost manifest rank is outside the committed DDP world: "
                f"rank={self.rank}, world_size={group.world_size}."
            )
        if not _contexts_compatible(
            self.context.to_dict(),
            _group_context(group).to_dict(),
        ):
            raise CostManifestMismatch(
                "cost manifest context conflicts with the committed group identity: "
                f"requested={self.context.to_dict()!r}, "
                f"committed={_group_context(group).to_dict()!r}."
            )
        return group

    def _ensure_group_identity(self, identity: CostIdentity) -> CostIdentity:
        """Atomically create or validate the DDP-wide identity commitment."""

        requested = _group_identity(identity)
        with self._manifest_lock(blocking=True):
            committed = self._read_group_identity()
            if committed is None:
                legacy = self._legacy_group_identity(requested)
                if legacy is not None:
                    committed = legacy
                else:
                    committed = requested
                atomic_write_text(
                    self._group_identity_path,
                    _encode_bounded_control_json(
                        committed.to_dict(),
                        path=self._group_identity_path,
                        label="cost group identity",
                    ),
                    default_mode=0o666,
                )
            _validate_group_identity(committed, requested)
        return _identity_with_group(identity, committed)

    def _legacy_group_identity(
        self,
        requested: _CostGroupIdentity,
    ) -> _CostGroupIdentity | None:
        """Validate an explicit migration from pre-header rank state.

        This method is called while ``.manifest.lock`` is held. A normal
        producer must never infer a shared topology from one rank's old state;
        ``allow_scan=True`` authorizes the bounded identity/header migration
        only when every rank in the declared world is represented and agrees.
        """

        identity_paths = _bounded_artifact_paths(
            self.path,
            "identity.rank-*.json",
            label="legacy cost identity listing",
        )
        raw_shards = {
            path.name
            for path in _bounded_artifact_paths(
                self.path,
                "costs.rank-*.jsonl",
                label="legacy cost shard listing",
            )
            if (_file_state(path) or (0, 0, 0, 0, 0))[2] > 0
        }
        with self._local_lock(blocking=True):
            indexed_shards = _bounded_sqlite_text_set(
                self._index.execute(
                    """
                    SELECT shard FROM cost_rows
                    UNION SELECT shard FROM failure_rows
                    UNION SELECT shard FROM local_failure_rows
                    UNION SELECT shard FROM legacy_failure_rows
                    """
                ),
                label="indexed cost shard listing",
            )
        state_shards = raw_shards | indexed_shards
        if not identity_paths and not state_shards:
            return None
        if not self._allow_scan:
            raise CostManifestMismatch(
                "cost manifest has legacy per-rank identity/rows but no "
                "group-identity.json; reopen with allow_scan=True for an "
                "explicit all-rank identity migration."
            )

        identities: dict[int, CostIdentity] = {}
        for path in identity_paths:
            rank_id = _rank_from_artifact_name(
                path.name,
                prefix="identity.rank-",
                suffix=".json",
                label="cost identity",
            )
            identity = self._read_identity_path(path)
            if identity is None:  # pragma: no cover - path came from glob
                raise CostManifestMismatch(f"cost identity disappeared: {path}")
            if identity.rank_id != rank_id:
                raise CostManifestMismatch(
                    "legacy cost identity rank does not match its filename: "
                    f"path={path}, identity_rank={identity.rank_id}."
                )
            identities[rank_id] = identity

        expected_world_size = requested.world_size
        missing_ranks = [
            rank_id
            for rank_id in range(expected_world_size)
            if rank_id not in identities
        ]
        unexpected_ranks = [
            rank_id
            for rank_id in identities
            if rank_id < 0 or rank_id >= expected_world_size
        ]
        if missing_ranks or unexpected_ranks or len(identities) != expected_world_size:
            raise CostManifestMismatch(
                "cannot migrate cost group identity without every rank header: "
                f"expected_world_size={expected_world_size}, "
                f"missing_ranks={missing_ranks[:_MAX_BUCKET_INDEX_PREVIEW]!r}, "
                f"unexpected_ranks={unexpected_ranks[:_MAX_BUCKET_INDEX_PREVIEW]!r}, "
                f"found_rank_count={len(identities)}."
            )
        for shard_name in state_shards:
            rank_id = _rank_from_artifact_name(
                shard_name,
                prefix="costs.rank-",
                suffix=".jsonl",
                label="cost shard",
            )
            if rank_id not in identities:
                raise CostManifestMismatch(
                    "cannot migrate an unowned cost shard without its rank "
                    f"identity: shard={shard_name!r}."
                )

        return _merge_legacy_group_identities(
            requested,
            tuple(_group_identity(value) for value in identities.values()),
        )

    @property
    def producer_lease_path(self) -> Path:
        """Return the exclusive lease path for this rank's live producer."""

        return self._producer_lease_path

    @property
    def producer_session_path(self) -> Path:
        """Return the rank-local durable producer-session snapshot path."""

        return self._producer_session_path

    def _write_producer_session(self, snapshot: Mapping[str, Any]) -> None:
        """Atomically publish one trusted producer-session snapshot."""

        if not isinstance(snapshot, Mapping):
            raise TypeError("producer session snapshot must be a mapping.")
        bounded_snapshot = _bounded_mapping_copy(
            cast(Mapping[object, object], snapshot),
            label="producer session snapshot",
        )
        atomic_write_text(
            self._producer_session_path,
            _encode_bounded_control_json(
                bounded_snapshot,
                path=self._producer_session_path,
                label="producer session marker",
            ),
            default_mode=0o666,
        )

    def _read_producer_session(
        self,
    ) -> tuple[dict[str, Any], CostIdentity] | None:
        """Read and validate this rank's durable producer-session snapshot.

        The parser intentionally returns the raw snapshot for diagnostics plus
        a validated :class:`CostIdentity`.  Readers use the latter to check
        that a marker cannot be transplanted between cost universes or local
        shards.  Missing state is a normal pre-start condition; malformed or
        inconsistent state is a manifest error and must never degrade into a
        cache miss.
        """

        path = self._producer_session_path
        if not path.exists():
            return None
        try:
            value = _load_bounded_json(path, label="producer session marker")
        except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
            raise CostManifestMismatch(
                f"invalid producer session marker: {path}"
            ) from error
        if not isinstance(value, Mapping):
            raise CostManifestMismatch(f"invalid producer session marker: {path}")
        actual = cast(
            dict[str, Any],
            _bounded_mapping_copy(
                cast(Mapping[object, object], value),
                label="producer session marker",
            ),
        )
        required_fields = {
            "schema_version",
            "session_id",
            "phase",
            "rank_id",
            "world_size",
            "scope_digest",
            "identity",
            "started_at",
            "updated_at",
            "completed_at",
            "total_count",
            "processed_count",
            "published_count",
            "failed_count",
            "next_position",
            "current_index",
            "current_stage",
            "error",
        }
        missing_fields = sorted(required_fields.difference(actual))
        if missing_fields:
            raise CostManifestMismatch(
                "producer session marker is missing required fields: "
                f"path={path}, fields={missing_fields!r}."
            )

        schema_version = actual.get("schema_version")
        if (
            type(schema_version) is not int
            or schema_version != _PRODUCER_SESSION_SCHEMA_VERSION
        ):
            raise CostManifestMismatch(
                "unsupported producer session marker schema: "
                f"path={path}, schema_version={schema_version!r}."
            )
        session_id = actual.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            raise CostManifestMismatch(
                f"invalid producer session marker session_id: {path}"
            )
        phase_value = actual.get("phase")
        if (
            not isinstance(phase_value, str)
            or phase_value not in _PRODUCER_SESSION_PHASES
        ):
            raise CostManifestMismatch(
                "invalid producer session marker phase: "
                f"path={path}, phase={phase_value!r}."
            )
        rank_id = actual.get("rank_id")
        world_size = actual.get("world_size")
        try:
            rank_id = _non_negative_int(rank_id, "producer session rank_id")
            world_size = _bounded_world_size(
                world_size,
                name="producer session world_size",
            )
        except (TypeError, ValueError) as error:
            raise CostManifestMismatch(
                f"invalid producer session marker rank/world_size: {path}"
            ) from error
        if rank_id != self.rank or rank_id >= world_size:
            raise CostManifestMismatch(
                "producer session marker rank/world_size does not match manifest: "
                f"rank_id={rank_id}, world_size={world_size}, manifest_rank={self.rank}."
            )
        scope_digest = actual.get("scope_digest")
        if not isinstance(scope_digest, str) or not scope_digest:
            raise CostManifestMismatch(
                f"invalid producer session marker scope_digest: {path}"
            )

        raw_identity = actual.get("identity")
        if not isinstance(raw_identity, Mapping):
            raise CostManifestMismatch(
                f"invalid producer session marker identity: {path}"
            )
        try:
            metadata = raw_identity.get("metadata", {})
            if not isinstance(metadata, Mapping):
                raise TypeError("identity metadata must be a mapping")
            identity = CostIdentity(
                signature=raw_identity.get("signature"),  # type: ignore[arg-type]
                universe_id=raw_identity.get("universe_id"),  # type: ignore[arg-type]
                rank_id=raw_identity.get("rank_id"),  # type: ignore[arg-type]
                world_size=raw_identity.get("world_size"),  # type: ignore[arg-type]
                dataset_revision=raw_identity.get("dataset_revision"),  # type: ignore[arg-type]
                sharding_version=raw_identity.get("sharding_version", "v1"),  # type: ignore[arg-type]
                scope_digest=raw_identity.get("scope_digest"),  # type: ignore[arg-type]
                cost_row_version=raw_identity.get("cost_row_version"),  # type: ignore[arg-type]
                cost_fn_version=raw_identity.get("cost_fn_version"),  # type: ignore[arg-type]
                metadata=metadata,  # type: ignore[arg-type]
            )
        except (TypeError, ValueError) as error:
            raise CostManifestMismatch(
                f"invalid producer session marker identity: {path}"
            ) from error
        try:
            self._validate_identity_context(identity, label="producer session identity")
        except (CostManifestMismatch, CostScopeError) as error:
            raise CostManifestMismatch(
                f"producer session identity does not match manifest: {path}"
            ) from error
        if (
            identity.rank_id != rank_id
            or identity.world_size != world_size
            or identity.scope_digest != scope_digest
        ):
            raise CostManifestMismatch(
                "producer session marker identity does not match its local fields: "
                f"path={path}."
            )

        # Counters are part of the terminal coverage contract.  Validate them
        # even while a session is running so a torn/manual marker cannot make
        # a detached reader trust impossible coverage.
        for name in (
            "published_count",
            "failed_count",
            "processed_count",
            "next_position",
            "total_count",
        ):
            try:
                count = _non_negative_int(actual.get(name), f"producer session {name}")
            except (TypeError, ValueError) as error:
                raise CostManifestMismatch(
                    f"invalid producer session marker {name}: {path}"
                ) from error
            actual[name] = count
        if (
            actual["processed_count"] > actual["total_count"]
            or actual["next_position"] > actual["total_count"]
            or actual["published_count"] + actual["failed_count"]
            > actual["processed_count"]
        ):
            raise CostManifestMismatch(
                f"producer session marker counters are inconsistent: {path}"
            )
        for name in ("started_at", "updated_at", "completed_at"):
            timestamp = actual.get(name)
            required = name in {"started_at", "updated_at"}
            if (required and timestamp is None) or (
                timestamp is not None
                and (
                    isinstance(timestamp, bool)
                    or not isinstance(timestamp, (int, float))
                    or not isfinite(float(timestamp))
                )
            ):
                raise CostManifestMismatch(
                    f"invalid producer session marker {name}: {path}"
                )
        phase = CostProducerPhase(phase_value)
        if (
            phase
            in {
                CostProducerPhase.STARTING,
                CostProducerPhase.RUNNING,
            }
            and actual["completed_at"] is not None
        ):
            raise CostManifestMismatch(
                f"non-terminal producer session marker has completed_at: {path}"
            )
        if (
            phase
            in {
                CostProducerPhase.COMPLETED,
                CostProducerPhase.CANCELLED,
                CostProducerPhase.FAILED,
            }
            and actual["completed_at"] is None
        ):
            raise CostManifestMismatch(
                f"terminal producer session marker is missing completed_at: {path}"
            )
        if phase in {
            CostProducerPhase.COMPLETED,
            CostProducerPhase.CANCELLED,
            CostProducerPhase.FAILED,
        } and (
            actual["next_position"] != actual["processed_count"]
            or actual["published_count"] + actual["failed_count"]
            != actual["processed_count"]
        ):
            raise CostManifestMismatch(
                f"terminal producer session marker has incomplete counters: path={path}"
            )
        if phase is CostProducerPhase.COMPLETED and (
            actual["processed_count"] != actual["total_count"]
        ):
            raise CostManifestMismatch(
                "completed producer session marker does not cover its whole scope: "
                f"path={path}"
            )
        current_index = actual.get("current_index")
        if current_index is not None:
            try:
                actual["current_index"] = _non_negative_int(
                    current_index,
                    "producer session current_index",
                )
            except (TypeError, ValueError) as error:
                raise CostManifestMismatch(
                    f"invalid producer session marker current_index: {path}"
                ) from error
        current_stage = actual.get("current_stage")
        if current_stage is not None and (
            not isinstance(current_stage, str) or not current_stage
        ):
            raise CostManifestMismatch(
                f"invalid producer session marker current_stage: {path}"
            )
        raw_error = actual.get("error")
        if raw_error is not None:
            if not isinstance(raw_error, Mapping):
                raise CostManifestMismatch(
                    f"invalid producer session marker error: {path}"
                )
            for name in ("stage", "type", "message"):
                if not isinstance(raw_error.get(name), str) or not raw_error.get(name):
                    raise CostManifestMismatch(
                        f"invalid producer session marker error: {path}"
                    )
            if raw_error.get("index") is not None:
                try:
                    _non_negative_int(
                        raw_error.get("index"),
                        "producer session error index",
                    )
                except (TypeError, ValueError) as error:
                    raise CostManifestMismatch(
                        f"invalid producer session marker error index: {path}"
                    ) from error
        if phase is CostProducerPhase.FAILED and raw_error is None:
            raise CostManifestMismatch(
                f"failed producer session marker is missing error: {path}"
            )
        actual["phase"] = phase_value
        actual["rank_id"] = rank_id
        actual["world_size"] = world_size
        actual["scope_digest"] = scope_digest
        actual["session_id"] = session_id
        actual["identity"] = dict(raw_identity)
        return actual, identity

    def _producer_lease_active(self) -> bool:
        """Probe the rank-local producer lease without taking ownership."""

        if not self._producer_lease_path.exists():
            return False
        lease = FileLease(self._producer_lease_path, mode="exclusive")
        try:
            try:
                lease.acquire()
            except FileLockError:
                return True
            return False
        finally:
            lease.close()

    @property
    def claims_lock_path(self) -> Path:
        """Return the lock protecting the shared claim event log."""

        return self._claims_lock_path

    def close(self) -> None:
        """Close the local persistent index connection."""

        with self._local_lock():
            self._index.close()

    def __getstate__(self) -> NoReturn:
        """Reject process transfer of a live SQLite manifest handle."""

        raise TypeError(
            "CostManifest is process-local and cannot be pickled; construct a "
            "fresh handle from its path, context, and rank in the child process."
        )

    def __enter__(self) -> CostManifest:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self._index.close()
        except Exception:
            pass

    def lookup(self, sample_id: str) -> int | None:
        """Return a persisted cost, refreshing shards if they changed."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        return self._lookup(sample_id, blocking=True)

    def _lookup(self, sample_id: str, *, blocking: bool) -> int | None:
        """Look up one sample with an explicit local-lock policy."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        with self._local_lock(blocking=blocking):
            self._refresh_unlocked(blocking=blocking)
            return self._lookup_index(sample_id)

    def _lookup_local(self, sample_id: str, *, blocking: bool) -> int | None:
        """Look up a cost only in this manifest handle's rank shard.

        ``lookup()`` and the historical ``_lookup()`` method intentionally
        retain manifest-wide semantics for maintenance callers.  Producer and
        reader paths use this narrow helper so an equal sample ID published by
        another rank cannot satisfy a local scope accidentally.
        """

        sample_id = _nonempty_string(sample_id, "sample_id")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        with self._local_lock(blocking=blocking):
            # Producer publication commits the JSONL cursor and this point
            # index together.  A scoped reader must not stat/glob unrelated
            # rank shards on every poll: an unindexed suffix on rank N cannot
            # satisfy (or invalidate) a lookup in this rank's namespace.
            return self._lookup_index(sample_id, shard=self._shard_path)

    def _lookup_many(
        self,
        sample_ids: Sequence[str],
        *,
        blocking: bool,
        local: bool,
    ) -> dict[str, int]:
        """Return the currently published subset in bounded SQLite queries."""

        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        if type(local) is not bool:
            raise TypeError("local must be a boolean.")
        normalized = tuple(
            _nonempty_string(sample_id, "sample_id")
            for sample_id in _materialize_cost_batch(
                sample_ids,
                label="cost lookup batch",
            )
        )
        if not normalized:
            return {}
        shard_name = self._shard_path.name if local else None
        found: dict[str, int] = {}
        with self._local_lock(blocking=blocking):
            if not local:
                self._refresh_unlocked(blocking=blocking)
            for start in range(0, len(normalized), _INDEX_BATCH_ROWS):
                chunk = normalized[start : start + _INDEX_BATCH_ROWS]
                placeholders = ",".join("?" for _ in chunk)
                query = (
                    "SELECT sample_id, cost FROM cost_rows "
                    f"WHERE sample_id IN ({placeholders})"
                )
                parameters: tuple[object, ...] = chunk
                if shard_name is not None:
                    query += " AND shard = ?"
                    parameters = (*chunk, shard_name)
                for row in self._index.execute(query, parameters):
                    sample_id = _nonempty_string(row[0], "stored sample_id")
                    cost = _positive_int(row[1], "stored cost")
                    previous = found.get(sample_id)
                    if previous is not None and previous != cost:
                        raise ValueError(
                            "manifest contains conflicting costs for "
                            f"sample_id={sample_id!r}."
                        )
                    found[sample_id] = cost
        return found

    def _lookup_local_result_many(
        self,
        sample_ids: Sequence[str],
        *,
        blocking: bool,
    ) -> dict[str, tuple[int | None, CostFailure | None]]:
        """Read rank-local terminal cost/failure state in bounded SQL batches."""

        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        normalized = tuple(
            _nonempty_string(sample_id, "sample_id")
            for sample_id in _materialize_cost_batch(
                sample_ids,
                label="local cost lookup batch",
            )
        )
        if not normalized:
            return {}
        shard_name = self._shard_path.name
        costs: dict[str, int] = {}
        failures: dict[str, CostFailure] = {}
        with self._local_lock(blocking=blocking):
            for start in range(0, len(normalized), _INDEX_BATCH_ROWS):
                chunk = normalized[start : start + _INDEX_BATCH_ROWS]
                placeholders = ",".join("?" for _ in chunk)
                parameters: tuple[object, ...] = (*chunk, shard_name)
                for row in self._index.execute(
                    "SELECT sample_id, cost FROM cost_rows "
                    f"WHERE sample_id IN ({placeholders}) AND shard = ?",
                    parameters,
                ):
                    sample_id = _nonempty_string(row[0], "stored sample_id")
                    cost = _positive_int(row[1], "stored cost")
                    previous = costs.get(sample_id)
                    if previous is not None and previous != cost:
                        raise ValueError(
                            "manifest contains conflicting costs for "
                            f"sample_id={sample_id!r}."
                        )
                    costs[sample_id] = cost
                try:
                    rows = self._index.execute(
                        "SELECT sample_id, stage, error_type, message, attempts, "
                        "local_index, created_at, metadata "
                        "FROM local_failure_rows "
                        f"WHERE sample_id IN ({placeholders}) AND shard = ?",
                        parameters,
                    )
                except sqlite3.OperationalError as error:
                    if "no such table" in _bounded_error_message(error).lower():
                        rows = ()
                    else:
                        raise
                for row in rows:
                    failure = _cost_failure_from_row(
                        row,
                        label="stored local failure",
                    )
                    failures[failure.sample_id] = failure
        return {
            sample_id: (costs.get(sample_id), None)
            if sample_id in costs
            else (None, failures.get(sample_id))
            for sample_id in normalized
        }

    def _lookup_local_result(
        self,
        sample_id: str,
        *,
        blocking: bool,
    ) -> tuple[int | None, CostFailure | None]:
        """Look up local cost/failure state under one handle lock.

        The continuous producer probes both terminal namespaces for every
        cursor entry. Keeping that pair in one lock scope avoids paying the
        local SQLite handle/PRAGMA transition twice, while preserving the
        rule that a durable cost wins over a stale local failure.
        """

        sample_id = _nonempty_string(sample_id, "sample_id")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")

        # Keep instance/subclass hooks observable. The normal class path uses
        # the combined lock scope below; custom hooks retain the historical
        # split calls so contention injection and test doubles do not silently
        # stop exercising the producer lookup boundary.
        lookup_method = self._lookup_local
        failure_method = self._lookup_failure_local
        if (
            getattr(lookup_method, "__self__", None) is not self
            or getattr(lookup_method, "__func__", None)
            is not CostManifest._lookup_local
            or getattr(failure_method, "__self__", None) is not self
            or getattr(failure_method, "__func__", None)
            is not CostManifest._lookup_failure_local
        ):
            cached = _call_manifest_method(
                lookup_method,
                sample_id,
                blocking=blocking,
            )
            if cached is not None:
                return cached, None
            failure = _call_manifest_method(
                failure_method,
                sample_id,
                blocking=blocking,
            )
            return None, failure

        with self._local_lock(blocking=blocking):
            published = self._lookup_index(sample_id, shard=self._shard_path)
            if published is not None:
                return published, None
            try:
                row = self._index.execute(
                    """
                    SELECT sample_id, stage, error_type, message, attempts,
                           local_index, created_at, metadata
                    FROM local_failure_rows
                    WHERE shard = ? AND sample_id = ?
                    """,
                    (self._shard_path.name, sample_id),
                ).fetchone()
            except sqlite3.OperationalError as error:
                if "no such table" in _bounded_error_message(error).lower():
                    return None, None
                raise
            if row is None:
                return None, None
            return None, _cost_failure_from_row(
                row,
                label="stored local failure",
            )

    def lookup_failure(self, sample_id: str) -> CostFailure | None:
        """Return a durable terminal failure for ``sample_id``, if any."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        return self._lookup_failure(sample_id, blocking=True)

    def _lookup_failure(
        self,
        sample_id: str,
        *,
        blocking: bool,
    ) -> CostFailure | None:
        """Point-lookup a failure without replaying append-only shards."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        with self._local_lock(blocking=blocking):
            try:
                row = self._index.execute(
                    """
                    SELECT sample_id, stage, error_type, message, attempts,
                           local_index, created_at, metadata
                    FROM failure_rows
                    WHERE sample_id = ?
                    """,
                    (sample_id,),
                ).fetchone()
            except sqlite3.OperationalError as error:
                if "no such table" in _bounded_error_message(error).lower():
                    # A concurrently opened legacy sidecar may not have run
                    # the tiny schema migration yet. Treat it as a bounded
                    # miss; the next opener will create the table.
                    return None
                raise
            if row is None:
                return None
            return _cost_failure_from_row(
                row,
                label="stored failure",
            )

    def _lookup_failure_local(
        self,
        sample_id: str,
        *,
        blocking: bool,
    ) -> CostFailure | None:
        """Point-lookup a producer failure in this rank's shard only."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        with self._local_lock(blocking=blocking):
            try:
                # A successful publication is the authoritative terminal
                # result for this rank-local identity.  A producer that
                # timed out waiting on a competing claim may have left a
                # transient failure row behind; never let that stale row
                # override (or make the answer depend on the order of) a
                # durable cost lookup.
                published = self._index.execute(
                    """
                    SELECT 1 FROM cost_rows
                    WHERE shard = ? AND sample_id = ?
                    LIMIT 1
                    """,
                    (self._shard_path.name, sample_id),
                ).fetchone()
                if published is not None:
                    return None
                row = self._index.execute(
                    """
                    SELECT sample_id, stage, error_type, message, attempts,
                           local_index, created_at, metadata
                    FROM local_failure_rows
                    WHERE shard = ? AND sample_id = ?
                    """,
                    (self._shard_path.name, sample_id),
                ).fetchone()
            except sqlite3.OperationalError as error:
                if "no such table" in _bounded_error_message(error).lower():
                    return None
                raise
            if row is None:
                return None
            return _cost_failure_from_row(
                row,
                label="stored local failure",
            )

    def _record_legacy_failure(
        self,
        sample_id: str,
        *,
        error: BaseException | str,
        index: int | None = None,
        blocking: bool = True,
        local: bool = False,
    ) -> None:
        """Persist one retryable legacy-worker failure without its traceback.

        The legacy demand path historically kept callback exceptions only in a
        process-local dictionary.  This small SQLite ledger stores just the
        bounded text needed to diagnose an evicted preview entry.  It is kept
        separate from ``failure_rows``/``local_failure_rows`` so a background
        prefetch error does not become a sticky terminal failure for explicit
        ``compute_if_missing`` callers.
        """

        sample_id = _nonempty_string(sample_id, "sample_id")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        if type(local) is not bool:
            raise TypeError("local must be a boolean.")
        if index is not None:
            index = _non_negative_int(index, "legacy failure index")
        if isinstance(error, BaseException):
            error_type = _bounded_error_type_name(error)
            message = _bounded_error_message(error)
        else:
            error_type = "CostProducerError"
            message = _nonempty_string(error, "legacy failure message")
        # Keep durable diagnostics bounded too.  Exception ``__str__`` can
        # otherwise retain arbitrarily large user payloads in the sidecar.
        message = message[:_MAX_FAILURE_MESSAGE_LENGTH]
        created_at = time.time()
        with self._local_lock(blocking=blocking):
            # A callback can fail just as a competing legacy writer publishes
            # the same sample. Never leave a retryable marker behind a
            # durable cost; readers treat the cost as the authoritative state.
            published = self._lookup_index(
                sample_id,
                shard=self._shard_path if local else None,
            )
            if published is not None:
                self._index.execute(
                    "DELETE FROM legacy_failure_rows WHERE shard = ? AND sample_id = ?",
                    (self._shard_path.name, sample_id),
                )
                self._index.commit()
                return
            self._index.execute(
                """
                INSERT INTO legacy_failure_rows(
                    shard, sample_id, local_index, error_type, message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(shard, sample_id) DO UPDATE SET
                    local_index = excluded.local_index,
                    error_type = excluded.error_type,
                    message = excluded.message,
                    created_at = excluded.created_at
                """,
                (
                    self._shard_path.name,
                    sample_id,
                    index,
                    error_type,
                    message,
                    created_at,
                ),
            )
            self._index.commit()

    def _lookup_legacy_failure(
        self,
        sample_id: str,
        *,
        blocking: bool = True,
    ) -> _LegacyFailureDetail | None:
        """Look up a retryable legacy-worker failure by sample ID."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        with self._local_lock(blocking=blocking):
            try:
                row = self._index.execute(
                    """
                    SELECT sample_id, local_index, error_type, message, created_at
                    FROM legacy_failure_rows
                    WHERE shard = ? AND sample_id = ?
                    """,
                    (self._shard_path.name, sample_id),
                ).fetchone()
            except sqlite3.OperationalError as error:
                # Handles opened against a sidecar by an older process may
                # briefly predate this additive table. Treat that as a miss;
                # the next schema opener will create it.
                if "no such table" in _bounded_error_message(error).lower():
                    return None
                raise
        if row is None:
            return None
        return _legacy_failure_from_row(
            row,
            label="stored legacy failure",
        )

    def _clear_legacy_failure(
        self,
        sample_id: str,
        *,
        blocking: bool = True,
    ) -> None:
        """Remove a retryable legacy-worker marker after retry/publication."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        with self._local_lock(blocking=blocking):
            try:
                self._index.execute(
                    "DELETE FROM legacy_failure_rows WHERE shard = ? AND sample_id = ?",
                    (self._shard_path.name, sample_id),
                )
            except sqlite3.OperationalError as error:
                if "no such table" in _bounded_error_message(error).lower():
                    return
                raise
            self._index.commit()

    def _record_failure_if_unpublished(
        self,
        sample_id: str,
        *,
        stage: str,
        error: BaseException | str,
        attempts: int = 1,
        index: int | None = None,
        metadata: Mapping[str, str] | None = None,
    ) -> CostFailure | None:
        """Record a local failure unless another owner already published.

        This is the producer-side race boundary for callback failures.  The
        rank shard lock serializes it with publication, so a stale owner that
        finishes after a replacement publisher cannot append a sticky failure
        for an index that is already durably covered.  ``None`` means the
        publication won the race and the caller should treat the index as
        successful.
        """

        sample_id = _nonempty_string(sample_id, "sample_id")
        stage = _nonempty_string(stage, "failure stage")
        attempts = _positive_int(attempts, "attempts")
        if index is not None:
            index = _non_negative_int(index, "failure index")
        if isinstance(error, BaseException):
            error_type = _bounded_error_type_name(error)
            message = _bounded_error_message(error)
        else:
            error_type = "CostProducerError"
            message = _nonempty_string(error, "failure message")
        message = message[:_MAX_FAILURE_MESSAGE_LENGTH]
        normalized_metadata = _normalize_string_metadata(metadata)
        encoded_metadata = json.dumps(
            normalized_metadata,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        shard_name = self._shard_path.name
        # Publication takes local -> shard -> claims.  Keep the same prefix
        # here so a callback failure cannot race a successful append.
        with self._local_lock(blocking=True):
            with self._shard_lock(blocking=True):
                # Reconcile a suffix that may have been appended by another
                # manifest handle before deciding whether this failure is
                # still unpublished.  The shard lock makes the refresh and
                # the terminal-state probe one serialized boundary.
                self._refresh_owned_shard_for_append(blocking=True)
                published = self._index.execute(
                    """
                    SELECT 1 FROM cost_rows
                    WHERE shard = ? AND sample_id = ?
                    LIMIT 1
                    """,
                    (shard_name, sample_id),
                ).fetchone()
                if published is not None:
                    # Remove an older transient row opportunistically.  The
                    # delete is committed below and is also performed by the
                    # publication path for the normal winner-first order.
                    self._index.execute(
                        "DELETE FROM local_failure_rows WHERE shard = ? AND sample_id = ?",
                        (shard_name, sample_id),
                    )
                    self._index.execute(
                        "DELETE FROM legacy_failure_rows WHERE shard = ? AND sample_id = ?",
                        (shard_name, sample_id),
                    )
                    self._index.commit()
                    return None
                created_at = time.time()
                self._index.execute(
                    """
                    INSERT OR IGNORE INTO local_failure_rows(
                        shard, sample_id, local_index, stage, error_type, message,
                        attempts, created_at, metadata
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        shard_name,
                        sample_id,
                        index,
                        stage,
                        error_type,
                        message,
                        attempts,
                        created_at,
                        encoded_metadata,
                    ),
                )
                self._index.commit()
                row = self._index.execute(
                    """
                    SELECT sample_id, stage, error_type, message, attempts,
                           local_index, created_at, metadata
                    FROM local_failure_rows
                    WHERE shard = ? AND sample_id = ?
                    """,
                    (shard_name, sample_id),
                ).fetchone()
        if row is None:
            raise RuntimeError("failed to persist cost producer failure")
        return _cost_failure_from_row(
            row,
            label="stored local failure",
        )

    def record_failure(
        self,
        sample_id: str,
        *,
        stage: str,
        error: BaseException | str,
        attempts: int = 1,
        index: int | None = None,
        metadata: Mapping[str, str] | None = None,
        local: bool = False,
    ) -> CostFailure:
        """Persist a sticky per-sample failure and return its first record.

        Failures are stored in the SQLite sidecar because they are point
        looked up by readers and must survive producer restarts.  ``INSERT
        OR IGNORE`` keeps the original cause authoritative when two producers
        race to report the same sample.
        """

        sample_id = _nonempty_string(sample_id, "sample_id")
        if type(local) is not bool:
            raise TypeError("local must be a boolean.")
        if local:
            failure = self._record_failure_if_unpublished(
                sample_id,
                stage=stage,
                error=error,
                attempts=attempts,
                index=index,
                metadata=metadata,
            )
            if failure is None:
                raise ValueError(
                    "cannot record a rank-local failure after durable cost "
                    f"publication for sample_id={sample_id!r}."
                )
            return failure
        stage = _nonempty_string(stage, "failure stage")
        attempts = _positive_int(attempts, "attempts")
        if index is not None:
            index = _non_negative_int(index, "failure index")
        if isinstance(error, BaseException):
            error_type = _bounded_error_type_name(error)
            message = _bounded_error_message(error)
        else:
            error_type = "CostProducerError"
            message = _nonempty_string(error, "failure message")
        message = message[:_MAX_FAILURE_MESSAGE_LENGTH]
        normalized_metadata = _normalize_string_metadata(metadata)
        created_at = time.time()
        encoded_metadata = json.dumps(
            normalized_metadata,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        with self._local_lock(blocking=True):
            self._index.execute(
                """
                INSERT OR IGNORE INTO failure_rows(
                    sample_id, shard, local_index, stage, error_type, message,
                    attempts, created_at, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sample_id,
                    self._shard_path.name,
                    index,
                    stage,
                    error_type,
                    message,
                    attempts,
                    created_at,
                    encoded_metadata,
                ),
            )
            self._index.commit()
            row = self._index.execute(
                """
                SELECT sample_id, stage, error_type, message, attempts,
                       local_index, created_at, metadata
                FROM failure_rows WHERE sample_id = ?
                """,
                (sample_id,),
            ).fetchone()
        if row is None:
            raise RuntimeError("failed to persist cost producer failure")
        return _cost_failure_from_row(
            row,
            label="stored failure",
        )

    def clear_failure(self, sample_id: str, *, local: bool = False) -> None:
        """Explicit maintenance operation to remove a sticky failure."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        if type(local) is not bool:
            raise TypeError("local must be a boolean.")
        with self._local_lock(blocking=True):
            if local:
                self._index.execute(
                    "DELETE FROM local_failure_rows WHERE shard = ? AND sample_id = ?",
                    (self._shard_path.name, sample_id),
                )
                self._index.execute(
                    "DELETE FROM legacy_failure_rows WHERE shard = ? AND sample_id = ?",
                    (self._shard_path.name, sample_id),
                )
            else:
                self._index.execute(
                    "DELETE FROM failure_rows WHERE sample_id = ?", (sample_id,)
                )
                # The legacy marker is retryable coordination state and may
                # have been written by any rank that observed the same global
                # sample. Clearing a global sticky failure should unblock all
                # such retry previews, not leave one hidden marker behind.
                self._index.execute(
                    "DELETE FROM legacy_failure_rows WHERE sample_id = ?",
                    (sample_id,),
                )
            self._index.commit()

    def put(self, sample_id: str, cost: int) -> None:
        """Append one validated row, preserving an existing value."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        cost = _positive_int(cost, "cost")
        with self._local_lock():
            # Public writes are a maintenance/synchronization boundary. Make
            # every known shard current before checking for an existing value;
            # otherwise an unindexed row on another rank could later replay as
            # a conflicting duplicate. This blocking refresh is never used by
            # the foreground planner path.
            self._refresh_unlocked(blocking=True)
            with self._shard_lock(blocking=True):
                self._refresh_owned_shard_for_append(blocking=True)
                # The shared claim lock makes the check-and-append transition
                # atomic across ranks too; otherwise two ranks can append
                # conflicting rows before SQLite reports the conflict.
                with self._claims_lock(blocking=True):
                    self._refresh_claims_for_append(
                        blocking=True,
                        sample_id=sample_id,
                    )
                    existing = self._lookup_index(sample_id)
                    if existing is not None:
                        if existing != cost:
                            raise ValueError(
                                f"manifest cost conflict for sample_id={sample_id!r}: "
                                f"existing={existing}, new={cost}."
                            )
                    else:
                        self._append_cost_unlocked(sample_id, cost)
                    # The active-claim cache is bounded; query the indexed
                    # primary key so an evicted claim is still released.
                    current = self._load_active_claim(sample_id)
                    if current is not None:
                        self._release_claim_unlocked(current)

    def _publish_local(
        self,
        sample_id: str,
        cost: int,
        *,
        blocking: bool = True,
    ) -> int:
        """CAS-publish one row in this rank's producer-owned shard."""

        published = self._publish_local_many(
            ((sample_id, cost),),
            blocking=blocking,
        )
        return published[_nonempty_string(sample_id, "sample_id")]

    def _publish_local_many(
        self,
        costs: Iterable[tuple[str, int]],
        *,
        blocking: bool = True,
    ) -> dict[str, int]:
        """CAS-publish a rank-local batch in one shard/SQLite transaction.

        The explicit ``CostProducer`` holds ``producer_lease_path`` for its
        complete lifetime, so it does not need a per-sample claim.  The short
        shard lock remains the cross-process CAS boundary with legacy writers:
        equal rows are reused, conflicting rows reject the complete batch, and
        only this rank's unindexed suffix is recovered before the append.

        The JSONL append precedes the SQLite transaction. If SQLite fails, the
        complete appended suffix remains the recovery source of truth and is
        replayed before a retry can append anything else.
        """

        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        normalized: list[tuple[str, int]] = []
        seen: set[str] = set()
        entries = _materialize_cost_batch(costs, label="cost publish batch")
        for entry in entries:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise TypeError("cost publish batch entries must be (sample_id, cost).")
            sample_id = _nonempty_string(entry[0], "sample_id")
            cost = _positive_int(entry[1], "cost")
            if sample_id in seen:
                raise ValueError("cost publish batch requires unique sample IDs.")
            seen.add(sample_id)
            normalized.append((sample_id, cost))
        if not normalized:
            return {}

        with self._local_lock(blocking=blocking):
            with self._shard_lock(blocking=blocking):
                self._refresh_owned_shard_for_append(blocking=blocking)
                published: dict[str, int] = {}
                to_append: list[tuple[str, int]] = []
                cleanup_failures: list[tuple[str, str]] = []
                for sample_id, cost in normalized:
                    existing = self._lookup_index(
                        sample_id,
                        shard=self._shard_path,
                    )
                    if existing is not None and existing != cost:
                        raise ValueError(
                            "manifest cost conflict for rank-local sample_id="
                            f"{sample_id!r}: existing={existing}, new={cost}."
                        )
                    published[sample_id] = cost
                    if existing is None:
                        to_append.append((sample_id, cost))
                    else:
                        # A durable cost is authoritative over an earlier local
                        # failure even when this batch reuses an existing row.
                        cleanup_failures.append((self._shard_path.name, sample_id))

                if to_append:
                    self._append_costs_unlocked(
                        to_append,
                        cleanup_failures=cleanup_failures,
                    )
                elif cleanup_failures:
                    self._index.executemany(
                        "DELETE FROM local_failure_rows "
                        "WHERE shard = ? AND sample_id = ?",
                        cleanup_failures,
                    )
                    self._index.executemany(
                        "DELETE FROM legacy_failure_rows "
                        "WHERE shard = ? AND sample_id = ?",
                        cleanup_failures,
                    )
                    self._index.commit()
                return published

    def _try_claim(
        self,
        sample_id: str,
        *,
        lease_seconds: float,
        blocking: bool = True,
        local: bool = False,
    ) -> _CostClaim | None:
        """Claim a missing sample, or return ``None`` when it is busy.

        The process lock covers only the state transition. The caller must do
        the expensive calculation after this method returns.
        """

        sample_id = _nonempty_string(sample_id, "sample_id")
        lease_seconds = positive_float("lease_seconds", lease_seconds)
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        if type(local) is not bool:
            raise TypeError("local must be a boolean.")
        shard_name = self._claim_shard_name() if local else None
        with self._local_lock(blocking=blocking):
            dirty_shards = self._refresh_unlocked(blocking=blocking)
            with self._claims_lock(blocking=blocking):
                self._refresh_claims_for_append(
                    blocking=blocking,
                    sample_id=sample_id,
                    local=local,
                )
                if self._lookup_index(sample_id, shard=shard_name) is not None:
                    return None
                if not blocking and dirty_shards:
                    # A complete row may be visible in another rank's JSONL
                    # shard before its SQLite cursor transaction commits. Do
                    # not append a new claim while that suffix is unindexed;
                    # the caller computes directly outside the manifest.
                    raise _CostManifestBusy("cost manifest has an unindexed shard")
                now = time.time()
                current = self._load_active_claim(sample_id, local=local)
                if current is not None and current.expires_at > now:
                    return None
                claim = _CostClaim(
                    sample_id=sample_id,
                    token=uuid.uuid4().hex,
                    expires_at=now + lease_seconds,
                    shard=shard_name,
                )
                event: dict[str, object] = {
                    "op": "claim",
                    "sample_id": claim.sample_id,
                    "token": claim.token,
                    "expires_at": claim.expires_at,
                }
                if shard_name is not None:
                    event["shard"] = shard_name
                self._append_claim_event_unlocked(event)
                return claim

    def _renew_claim(
        self,
        claim: _CostClaim,
        *,
        lease_seconds: float,
        blocking: bool = True,
    ) -> _CostClaim | None:
        """Extend an owned claim without changing its ownership token.

        A producer may spend longer than its reader wait deadline inside a
        user callback.  Renewal is accepted only while the original token is
        still active, so a late heartbeat can never revive a claim that was
        already taken over by another producer.
        """

        if not isinstance(claim, _CostClaim):
            raise TypeError("claim must be a CostManifest claim.")
        lease_seconds = positive_float("lease_seconds", lease_seconds)
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        local = claim.shard is not None
        if local and claim.shard != self._shard_path.name:
            raise CostScopeError(
                "cost claim shard does not match manifest shard: "
                f"claim_shard={claim.shard!r}, manifest_shard={self._shard_path.name!r}."
            )
        shard_name = claim.shard if local else None
        with self._local_lock(blocking=blocking):
            with self._claims_lock(blocking=blocking):
                self._refresh_claims_for_append(
                    blocking=blocking,
                    sample_id=claim.sample_id,
                    local=local,
                    shard=shard_name,
                )
                current = self._load_active_claim(
                    claim.sample_id,
                    local=local,
                    shard=shard_name,
                )
                now = time.time()
                if (
                    current is None
                    or current.token != claim.token
                    or current.expires_at <= now
                ):
                    return None
                renewed = _CostClaim(
                    sample_id=claim.sample_id,
                    token=claim.token,
                    expires_at=now + lease_seconds,
                    shard=shard_name,
                )
                event: dict[str, object] = {
                    "op": "renew",
                    "sample_id": renewed.sample_id,
                    "token": renewed.token,
                    "expires_at": renewed.expires_at,
                }
                if shard_name is not None:
                    event["shard"] = shard_name
                self._append_claim_event_unlocked(event)
                return renewed

    def _try_claim_many(
        self,
        sample_ids: Iterable[str],
        *,
        lease_seconds: float,
        blocking: bool = True,
        local: bool = False,
    ) -> dict[str, _CostClaim]:
        """Claim several missing samples with one claims-log transaction."""

        normalized = tuple(
            _nonempty_string(sample_id, "sample_id")
            for sample_id in _materialize_cost_batch(
                sample_ids,
                label="cost claim batch",
            )
        )
        if len(set(normalized)) != len(normalized):
            raise ValueError("cost claim batch requires unique sample IDs.")
        lease_seconds = positive_float("lease_seconds", lease_seconds)
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        if type(local) is not bool:
            raise TypeError("local must be a boolean.")
        if not normalized:
            return {}
        shard_name = self._claim_shard_name() if local else None
        with self._local_lock(blocking=blocking):
            dirty_shards = self._refresh_unlocked(blocking=blocking)
            with self._claims_lock(blocking=blocking):
                self._refresh_claims_for_append(blocking=blocking, local=local)
                if not blocking and dirty_shards:
                    raise _CostManifestBusy("cost manifest has an unindexed shard")
                now = time.time()
                claims: dict[str, _CostClaim] = {}
                events: list[dict[str, object]] = []
                for sample_id in normalized:
                    if self._lookup_index(sample_id, shard=shard_name) is not None:
                        continue
                    current = self._load_active_claim(sample_id, local=local)
                    if current is not None and current.expires_at > now:
                        continue
                    claim = _CostClaim(
                        sample_id=sample_id,
                        token=uuid.uuid4().hex,
                        expires_at=now + lease_seconds,
                        shard=shard_name,
                    )
                    claims[sample_id] = claim
                    event: dict[str, object] = {
                        "op": "claim",
                        "sample_id": claim.sample_id,
                        "token": claim.token,
                        "expires_at": claim.expires_at,
                    }
                    if shard_name is not None:
                        event["shard"] = shard_name
                    events.append(event)
                if events:
                    self._append_claim_events_unlocked(events)
                return claims

    def _has_active_claim(
        self,
        sample_id: str,
        *,
        blocking: bool = True,
        local: bool = False,
    ) -> bool:
        """Return whether another owner currently holds a sample claim."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        if type(local) is not bool:
            raise TypeError("local must be a boolean.")
        with self._local_lock(blocking=blocking):
            with self._claims_lock(blocking=blocking):
                if blocking:
                    self._refresh_claims_unlocked(
                        assume_locked=True,
                        blocking=True,
                    )
                # Always use a primary-key lookup for the requested sample.
                # In particular, a nonblocking planner probe must not load
                # the entire active-claim table when a warm queue is large.
                claim = self._load_active_claim(sample_id, local=local)
                return claim is not None and claim.expires_at > time.time()

    def _publish_claim(
        self,
        claim: _CostClaim,
        cost: int,
        *,
        blocking: bool = True,
    ) -> int | None:
        """Publish a claimed cost if the ownership token is still current.

        ``None`` means the lease was lost before publication; the caller must
        wait for or acquire the current owner rather than returning its stale
        result. An already persisted equal value is safe to return even when a
        late owner has lost its lease.
        """

        if not isinstance(claim, _CostClaim):
            raise TypeError("claim must be a CostManifest claim.")
        cost = _positive_int(cost, "cost")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        local = claim.shard is not None
        if local and claim.shard != self._shard_path.name:
            raise CostScopeError(
                "cost claim shard does not match manifest shard: "
                f"claim_shard={claim.shard!r}, manifest_shard={self._shard_path.name!r}."
            )
        shard_name = claim.shard if local else None
        with self._local_lock(blocking=blocking):
            # A blocking publication is also a consistency boundary: import
            # any other-rank suffix before deciding whether this sample is
            # already present. The nonblocking planner path only checks file
            # cursors and falls back outside the manifest when one is dirty.
            dirty_shards = self._refresh_unlocked(blocking=blocking)
            if not blocking and dirty_shards:
                raise _CostManifestBusy("cost manifest has an unindexed shard")
            # Lock order is shard -> claims everywhere publication needs both.
            # Holding both across the ownership check and append closes the
            # lease-takeover window: a stale owner can never append after a
            # replacement claim has become visible.
            with self._shard_lock(blocking=blocking):
                self._refresh_owned_shard_for_append(blocking=blocking)
                with self._claims_lock(blocking=blocking):
                    self._refresh_claims_for_append(
                        blocking=blocking,
                        sample_id=claim.sample_id,
                        local=local,
                        shard=shard_name,
                    )
                    existing = self._lookup_index(claim.sample_id, shard=shard_name)
                    current = self._load_active_claim(
                        claim.sample_id,
                        local=local,
                        shard=shard_name,
                    )
                    owns_claim = (
                        current is not None
                        and current.token == claim.token
                        and current.expires_at > time.time()
                    )
                    if not owns_claim:
                        if existing is None:
                            return None
                        if existing != cost:
                            raise ValueError(
                                "manifest cost conflict for sample_id="
                                f"{claim.sample_id!r}: existing={existing}, new={cost}."
                            )
                        # A previous waiter may have recorded a transient
                        # failure before this publication became visible. The
                        # durable cost is authoritative in either namespace.
                        self._index.execute(
                            "DELETE FROM local_failure_rows "
                            "WHERE shard = ? AND sample_id = ?",
                            (self._shard_path.name, claim.sample_id),
                        )
                        self._index.execute(
                            "DELETE FROM legacy_failure_rows "
                            "WHERE shard = ? AND sample_id = ?",
                            (self._shard_path.name, claim.sample_id),
                        )
                        self._index.commit()
                        return existing
                    if existing is not None:
                        if existing != cost:
                            raise ValueError(
                                "manifest cost conflict for sample_id="
                                f"{claim.sample_id!r}: existing={existing}, new={cost}."
                            )
                    else:
                        self._append_cost_unlocked(claim.sample_id, cost)
                    self._release_claim_unlocked(claim)
                    if existing is not None:
                        # ``existing`` bypasses ``_index_row`` above, so make
                        # the terminal cost/failure states mutually exclusive
                        # after the claim release transaction commits.
                        self._index.execute(
                            "DELETE FROM local_failure_rows "
                            "WHERE shard = ? AND sample_id = ?",
                            (self._shard_path.name, claim.sample_id),
                        )
                        self._index.execute(
                            "DELETE FROM legacy_failure_rows "
                            "WHERE shard = ? AND sample_id = ?",
                            (self._shard_path.name, claim.sample_id),
                        )
                        self._index.commit()
                    return cost

    def _publish_claims(
        self,
        claim_costs: Iterable[tuple[_CostClaim, int]],
        *,
        blocking: bool = True,
    ) -> dict[str, int | None]:
        """Publish several claimed costs in one shard/claims transaction.

        The append-only cost and claim logs are written before the SQLite
        transaction. If the transaction fails, the logs remain the recovery
        source of truth and the existing refresh path replays them later.
        """

        entries = _materialize_cost_batch(
            claim_costs,
            label="claimed cost publish batch",
        )
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        if not entries:
            return {}
        seen: set[str] = set()
        normalized: list[tuple[_CostClaim, int]] = []
        for claim, cost in entries:
            if not isinstance(claim, _CostClaim):
                raise TypeError("claim batch entries must contain CostManifest claims.")
            if claim.shard is not None and claim.shard != self._shard_path.name:
                raise CostScopeError(
                    "cost claim shard does not match manifest shard: "
                    f"claim_shard={claim.shard!r}, manifest_shard={self._shard_path.name!r}."
                )
            if claim.sample_id in seen:
                raise ValueError("cost publish batch requires unique sample IDs.")
            seen.add(claim.sample_id)
            normalized.append((claim, _positive_int(cost, "cost")))

        with self._local_lock(blocking=blocking):
            dirty_shards = self._refresh_unlocked(blocking=blocking)
            if not blocking and dirty_shards:
                raise _CostManifestBusy("cost manifest has an unindexed shard")
            with self._shard_lock(blocking=blocking):
                self._refresh_owned_shard_for_append(blocking=blocking)
                with self._claims_lock(blocking=blocking):
                    self._refresh_claims_for_append(blocking=blocking)
                    now = time.time()
                    results: dict[str, int | None] = {}
                    to_append: list[tuple[_CostClaim, int]] = []
                    release_events: list[dict[str, object]] = []
                    cleanup_failures: set[tuple[str, str]] = set()
                    for claim, cost in normalized:
                        local = claim.shard is not None
                        shard_name = claim.shard if local else None
                        existing = self._lookup_index(
                            claim.sample_id,
                            shard=shard_name,
                        )
                        current = self._load_active_claim(
                            claim.sample_id,
                            local=local,
                            shard=shard_name,
                        )
                        owns_claim = (
                            current is not None
                            and current.token == claim.token
                            and current.expires_at > now
                        )
                        if not owns_claim:
                            if existing is None:
                                results[claim.sample_id] = None
                                continue
                            if existing != cost:
                                raise ValueError(
                                    "manifest cost conflict for sample_id="
                                    f"{claim.sample_id!r}: existing={existing}, new={cost}."
                                )
                            # Existing rows do not pass through ``_index_row``;
                            # clear both failure ledgers explicitly.  Global
                            # legacy claims belong to this handle's shard.
                            cleanup_failures.add(
                                (self._shard_path.name, claim.sample_id)
                            )
                            results[claim.sample_id] = existing
                            continue
                        if existing is not None and existing != cost:
                            raise ValueError(
                                "manifest cost conflict for sample_id="
                                f"{claim.sample_id!r}: existing={existing}, new={cost}."
                            )
                        if existing is None:
                            to_append.append((claim, cost))
                        event: dict[str, object] = {
                            "op": "release",
                            "sample_id": claim.sample_id,
                            "token": claim.token,
                        }
                        if shard_name is not None:
                            event["shard"] = shard_name
                        release_events.append(event)
                        if existing is not None:
                            cleanup_failures.add(
                                (self._shard_path.name, claim.sample_id)
                            )
                        results[claim.sample_id] = cost

                    if not to_append and not release_events and not cleanup_failures:
                        return results

                    if not to_append and not release_events:
                        # Existing durable rows do not pass through
                        # ``_index_row``.  Persist cleanup even when this batch
                        # has no append/release event to commit.
                        for shard_name, sample_id in cleanup_failures:
                            self._index.execute(
                                "DELETE FROM local_failure_rows "
                                "WHERE shard = ? AND sample_id = ?",
                                (shard_name, sample_id),
                            )
                            self._index.execute(
                                "DELETE FROM legacy_failure_rows "
                                "WHERE shard = ? AND sample_id = ?",
                                (shard_name, sample_id),
                            )
                        self._index.commit()
                        return results

                    _repair_incomplete_tail(self._shard_path)
                    shard_previous = self._shard_state.get(self._shard_path)
                    shard_before = _file_state(self._shard_path)
                    shard_cursor_current = _cursor_matches(shard_previous, shard_before)
                    if to_append:
                        with self._shard_path.open("ab") as handle:
                            for claim, cost in to_append:
                                handle.write(
                                    _encode_bounded_jsonl_row(
                                        {"sample_id": claim.sample_id, "cost": cost},
                                        path=self._shard_path,
                                        label="cost manifest row",
                                    )
                                )
                            handle.flush()
                    shard_fingerprint = _file_state(self._shard_path)

                    _repair_incomplete_tail(self._claims_path)
                    claims_previous = self._claims_state
                    claims_before = _file_state(self._claims_path)
                    claims_cursor_current = _cursor_matches(
                        claims_previous, claims_before
                    )
                    if release_events:
                        with self._claims_path.open("ab") as handle:
                            for event in release_events:
                                handle.write(
                                    _encode_bounded_jsonl_row(
                                        event,
                                        path=self._claims_path,
                                        label="cost claim event",
                                    )
                                )
                            handle.flush()
                    claims_fingerprint = _file_state(self._claims_path)

                    affected = {
                        (claim.shard, claim.sample_id) for claim, _ in normalized
                    }
                    try:
                        self._index.execute("BEGIN")
                        for shard_name, sample_id in cleanup_failures:
                            self._index.execute(
                                "DELETE FROM local_failure_rows "
                                "WHERE shard = ? AND sample_id = ?",
                                (shard_name, sample_id),
                            )
                            self._index.execute(
                                "DELETE FROM legacy_failure_rows "
                                "WHERE shard = ? AND sample_id = ?",
                                (shard_name, sample_id),
                            )
                        if to_append and shard_fingerprint is not None:
                            for claim, cost in to_append:
                                self._index_row(claim.sample_id, self._shard_path, cost)
                            if shard_cursor_current:
                                self._save_shard_state(
                                    self._shard_path,
                                    _ShardState(
                                        fingerprint=shard_fingerprint,
                                        offset=shard_fingerprint[2],
                                        line_number=(
                                            0
                                            if shard_previous is None
                                            else shard_previous.line_number
                                        )
                                        + len(to_append),
                                    ),
                                )
                        if release_events and claims_fingerprint is not None:
                            for offset, event in enumerate(release_events, start=1):
                                self._apply_claim_event(
                                    event,
                                    line_number=(
                                        (
                                            0
                                            if claims_previous is None
                                            else claims_previous.line_number
                                        )
                                        + offset
                                    ),
                                )
                            if claims_cursor_current:
                                self._save_claim_state(
                                    _ClaimState(
                                        fingerprint=claims_fingerprint,
                                        offset=claims_fingerprint[2],
                                        line_number=(
                                            0
                                            if claims_previous is None
                                            else claims_previous.line_number
                                        )
                                        + len(release_events),
                                    )
                                )
                        self._index.commit()
                    except BaseException:
                        try:
                            self._index.rollback()
                        except BaseException:
                            pass
                        for shard_name, sample_id in affected:
                            try:
                                self._load_active_claim(
                                    sample_id,
                                    local=shard_name is not None,
                                    shard=shard_name,
                                )
                            except BaseException:
                                pass
                        raise
                    if (
                        to_append
                        and shard_fingerprint is not None
                        and shard_cursor_current
                    ):
                        self._shard_state[self._shard_path] = _ShardState(
                            fingerprint=shard_fingerprint,
                            offset=shard_fingerprint[2],
                            line_number=(
                                0
                                if shard_previous is None
                                else shard_previous.line_number
                            )
                            + len(to_append),
                        )
                    if (
                        release_events
                        and claims_fingerprint is not None
                        and claims_cursor_current
                    ):
                        self._claims_state = _ClaimState(
                            fingerprint=claims_fingerprint,
                            offset=claims_fingerprint[2],
                            line_number=(
                                0
                                if claims_previous is None
                                else claims_previous.line_number
                            )
                            + len(release_events),
                        )
                    self._revision += 1
                    return results

    def _release_claim(self, claim: _CostClaim, *, blocking: bool = True) -> None:
        """Release an owned claim after a failed calculation."""

        if not isinstance(claim, _CostClaim):
            raise TypeError("claim must be a CostManifest claim.")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        local = claim.shard is not None
        if local and claim.shard != self._shard_path.name:
            # A rank-local claim can only be released by its owning shard.
            return
        with self._local_lock(blocking=blocking):
            with self._claims_lock(blocking=blocking):
                self._refresh_claims_for_append(
                    blocking=blocking,
                    sample_id=claim.sample_id,
                    local=local,
                    shard=claim.shard,
                )
                self._release_claim_unlocked(claim)

    def refresh(self) -> None:
        """Merge rows appended by other ranks or a background producer."""

        with self._local_lock():
            self._refresh_unlocked(blocking=True)

    def __len__(self) -> int:
        return self._count()

    def _count(
        self,
        *,
        local: bool = False,
        shard: Path | str | None = None,
    ) -> int:
        """Return the number of indexed rows in one manifest namespace.

        ``len(manifest)`` is intentionally manifest-wide for historical
        maintenance callers.  Scoped producer/reader code can request the
        rank-local count explicitly so a row from another shard never acts as
        a readiness signal.
        """

        if type(local) is not bool:
            raise TypeError("local must be a boolean.")
        if local and shard is None:
            shard_name = self._shard_path.name
        elif shard is None:
            shard_name = None
        elif isinstance(shard, Path):
            shard_name = shard.name
        elif isinstance(shard, str) and shard:
            shard_name = shard
        else:
            raise TypeError("cost shard must be a non-empty path or string.")
        with self._local_lock():
            if shard_name is None:
                self._refresh_unlocked(blocking=True)
                # Preserve the historical manifest-wide distinct-sample
                # count (a sample may be present in several rank shards).
                row = self._index.execute(
                    "SELECT cost_count FROM manifest_stats WHERE singleton = 1"
                ).fetchone()
            else:
                if shard_name == self._shard_path.name:
                    with self._shard_lock(blocking=True):
                        self._refresh_owned_shard_for_append(blocking=True)
                else:
                    # Explicit foreign-shard probes are maintenance-only and
                    # retain the manifest-wide reconciliation semantics.
                    self._refresh_unlocked(blocking=True)
                row = self._index.execute(
                    "SELECT COUNT(*) FROM cost_rows WHERE shard = ?",
                    (shard_name,),
                ).fetchone()
            return 0 if row is None else int(row[0])

    def _missing_local_coverage(
        self,
        sample_ids: Iterable[str],
        *,
        preview_limit: int = 8,
        max_entries: int | None = None,
    ) -> _CoverageGap:
        """Return local sample IDs with neither a cost nor a sticky failure.

        Explicit producers call this once at the whole-shard terminal boundary
        as an integrity check.  It is intentionally separate from the normal
        reader point-lookup path. Input IDs are already uniqueness-checked by
        the producer; consume them in bounded chunks and retain only a short
        preview so completion does not materialize an additional whole-shard
        list.
        """

        preview_limit = _non_negative_int(preview_limit, "missing preview limit")
        if preview_limit > _MAX_COST_CONFIG_ENTRIES:
            _cost_limit_diagnostic(
                "missing preview limit exceeds the bounded configuration limit",
                event="cost_config_limit_rejected",
                fields={
                    "field": "missing preview limit",
                    "config_limit": _MAX_COST_CONFIG_ENTRIES,
                    "observed_value": preview_limit,
                    "retention_bounded": True,
                    "memory_retention_bounded": True,
                    "disk_retention_bounded": True,
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                },
            )
            raise ValueError(
                "missing preview limit must not exceed "
                f"{_MAX_COST_CONFIG_ENTRIES} to keep cost buffers bounded."
            )
        scan_limit = _coverage_scan_limit(
            max_entries,
            label="missing local coverage scan",
        )
        iterator: Iterator[object] | None = None
        preview: list[str] = []
        missing_count = 0
        try:
            iterator = iter(sample_ids)
            with self._local_lock(blocking=True):
                # Refresh only this rank's shard. Other ranks may be appending
                # concurrently and cannot affect this producer's local coverage.
                with self._shard_lock(self._shard_path, blocking=True):
                    self._refresh_owned_shard_for_append(blocking=True)
                shard_name = self._shard_path.name
                # Stay below SQLite's common 999-parameter limit. Probe one
                # extra value at the finite boundary so an infinite stream is
                # rejected before it can grow the temporary query state.
                chunk_size = 500
                scanned = 0
                while True:
                    remaining = scan_limit - scanned
                    raw_chunk = tuple(islice(iterator, min(chunk_size, remaining + 1)))
                    if not raw_chunk:
                        break
                    if len(raw_chunk) > remaining:
                        _coverage_scan_limit_diagnostic(
                            label="missing local coverage scan",
                            limit=scan_limit,
                            observed=scanned + len(raw_chunk),
                            manifest_path=self.path,
                            rank=self.rank,
                        )
                        raise ValueError(
                            "missing local coverage sample-ID stream exceeds the "
                            f"bounded scan limit of {scan_limit} entries."
                        )
                    scanned += len(raw_chunk)
                    chunk = tuple(
                        _nonempty_string(sample_id, "sample_id")
                        for sample_id in raw_chunk
                    )
                    placeholders = ",".join("?" for _ in chunk)
                    parameters = (shard_name, *chunk)
                    rows = self._index.execute(
                        "SELECT sample_id FROM cost_rows "
                        f"WHERE shard = ? AND sample_id IN ({placeholders})",
                        parameters,
                    )
                    covered = {
                        _nonempty_string(row[0], "stored sample_id") for row in rows
                    }
                    failure_rows = self._index.execute(
                        "SELECT sample_id FROM local_failure_rows "
                        f"WHERE shard = ? AND sample_id IN ({placeholders})",
                        parameters,
                    )
                    covered.update(
                        _nonempty_string(row[0], "stored failure sample_id")
                        for row in failure_rows
                    )
                    for sample_id in chunk:
                        if sample_id in covered:
                            continue
                        missing_count += 1
                        if len(preview) < preview_limit:
                            preview.append(sample_id)
        finally:
            _close_consumed_index_iterator(iterator)
        return _CoverageGap(tuple(preview), missing_count)

    def _begin_producer_scope_tracking(self) -> None:
        """Create the connection-local spill table used by one producer."""

        with self._local_lock(blocking=True):
            self._index.execute(
                "CREATE TEMP TABLE IF NOT EXISTS producer_scope_sample_ids ("
                "sample_id TEXT PRIMARY KEY) WITHOUT ROWID"
            )
            self._index.execute("DELETE FROM producer_scope_sample_ids")
            self._index.commit()

    def _record_producer_scope_sample_ids(
        self,
        sample_ids: Iterable[str],
    ) -> None:
        """Spill one bounded sample-ID batch and reject cross-batch duplicates."""

        normalized = tuple(
            _nonempty_string(sample_id, "sample_id")
            for sample_id in _materialize_cost_batch(
                sample_ids,
                label="producer scope sample-ID batch",
            )
        )
        if not normalized:
            return
        if len(set(normalized)) != len(normalized):
            raise CostScopeError(
                "local shard scope maps more than one index to the same sample_id "
                f"within one batch: sample_ids={normalized!r}."
            )
        placeholders = ",".join("?" for _ in normalized)
        with self._local_lock(blocking=True):
            existing = tuple(
                _nonempty_string(row[0], "stored scope sample_id")
                for row in self._index.execute(
                    "SELECT sample_id FROM producer_scope_sample_ids "
                    f"WHERE sample_id IN ({placeholders})",
                    normalized,
                )
            )
            if existing:
                raise CostScopeError(
                    "local shard scope maps more than one index to the same "
                    f"sample_id across batches: sample_ids={existing!r}."
                )
            self._index.executemany(
                "INSERT INTO producer_scope_sample_ids(sample_id) VALUES (?)",
                ((sample_id,) for sample_id in normalized),
            )
            self._index.commit()

    def _iter_producer_scope_sample_ids(self) -> Iterator[str]:
        """Stream tracked scope IDs without materializing a second full list."""

        with self._local_lock(blocking=True):
            rows = self._index.execute(
                "SELECT sample_id FROM producer_scope_sample_ids"
            )
            for row in rows:
                yield _nonempty_string(row[0], "stored scope sample_id")

    def _clear_producer_scope_tracking(self) -> None:
        """Drop the connection-local scope table after terminal validation."""

        with self._local_lock(blocking=True):
            try:
                self._index.execute("DROP TABLE IF EXISTS producer_scope_sample_ids")
                self._index.commit()
            except sqlite3.OperationalError:
                # A failed manifest initialization or already-closed handle
                # must not hide the producer's original terminal error.
                pass

    def _covered_prefix(
        self,
        sample_ids: Iterable[str],
        *,
        local: bool = False,
        shard: Path | str | None = None,
        max_entries: int | None = None,
    ) -> int:
        """Return the contiguous prefix present in the durable index.

        The historical readiness check searched the manifest-wide namespace.
        A scoped reader must instead verify rows in its own rank shard: an
        identically named sample published by another rank is not evidence
        that this rank's local cost is ready.  ``local=True`` selects this
        handle's shard; ``shard`` is an explicit maintenance/testing escape
        hatch and, when supplied, takes precedence over the implicit shard.
        """

        if type(local) is not bool:
            raise TypeError("local must be a boolean.")
        shard_name: str | None
        if shard is None:
            shard_name = self._shard_path.name if local else None
        elif isinstance(shard, Path):
            shard_name = shard.name
        elif isinstance(shard, str) and shard:
            shard_name = shard
        else:
            raise TypeError("cost shard must be a non-empty path or string.")
        if shard_name is not None and not shard_name:
            raise TypeError("cost shard must be a non-empty path or string.")

        # Readiness can inspect a whole rank-local shard. Record the bounded
        # implementation once per handle so operators can distinguish this
        # path from the historical append-only Python set without producing a
        # log line for every readiness probe.
        if not self._covered_prefix_tracking_logged:
            self._covered_prefix_tracking_logged = True
            _write_cost_diagnostic(
                write_info,
                "cost readiness uses disk-backed duplicate tracking",
                event="cost_readiness_tracking_enabled",
                fields={
                    "manifest_path": self.path,
                    "rank": self.rank,
                    "rank_id": self.rank,
                    "consumer_tracking_backend": "sqlite_temp_table",
                    "retention_scope": "disk",
                    "retention_bounded": True,
                    "disk_retention_bounded": False,
                    "memory_retention_bounded": True,
                    "query_chunk_size": _INDEX_BATCH_ROWS,
                    "python_chunk_id_limit": _INDEX_BATCH_ROWS,
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                },
            )

        scan_limit = _coverage_scan_limit(
            max_entries,
            label="covered prefix scan",
        )
        source: Iterator[object] | None = None
        covered = 0
        tracked_id_count = 0
        next_tracking_log = _INDEX_BATCH_ROWS
        try:
            source = iter(sample_ids)
            with self._local_lock():
                if shard_name == self._shard_path.name:
                    with self._shard_lock(blocking=True):
                        self._refresh_owned_shard_for_append(blocking=True)
                else:
                    self._refresh_unlocked(blocking=True)
                # Duplicate detection used to retain a Python set for the
                # entire readiness stream. Keep the exact check, but spill the
                # seen IDs to a connection-local SQLite temp table so a large
                # dataset does not grow the foreground process heap. Only the
                # current query chunk is materialized in Python.
                self._index.execute("PRAGMA temp_store=FILE")
                self._index.execute(
                    "CREATE TEMP TABLE IF NOT EXISTS _covered_prefix_seen ("
                    "sample_id TEXT PRIMARY KEY) WITHOUT ROWID"
                )
                self._index.execute("DELETE FROM _covered_prefix_seen")
                self._index.commit()
                while True:
                    remaining = scan_limit - tracked_id_count
                    chunk = tuple(islice(source, min(_INDEX_BATCH_ROWS, remaining + 1)))
                    if not chunk:
                        return covered
                    if len(chunk) > remaining:
                        _coverage_scan_limit_diagnostic(
                            label="covered prefix scan",
                            limit=scan_limit,
                            observed=tracked_id_count + len(chunk),
                            manifest_path=self.path,
                            rank=self.rank,
                        )
                        raise ValueError(
                            "cost readiness sample-ID stream exceeds the bounded "
                            f"scan limit of {scan_limit} entries."
                        )
                    normalized = tuple(
                        _nonempty_string(sample_id, "sample_id") for sample_id in chunk
                    )
                    chunk_seen: set[str] = set()
                    duplicate_in_chunk: str | None = None
                    for sample_id in normalized:
                        if sample_id in chunk_seen:
                            duplicate_in_chunk = sample_id
                            break
                        chunk_seen.add(sample_id)
                    try:
                        self._index.executemany(
                            "INSERT INTO _covered_prefix_seen(sample_id) VALUES (?)",
                            ((sample_id,) for sample_id in normalized),
                        )
                    except sqlite3.IntegrityError as error:
                        # Keep the diagnostic itself bounded to the current
                        # chunk; the SQLite constraint also catches repeats
                        # that occur across chunk boundaries.
                        duplicate = duplicate_in_chunk
                        if duplicate is None:
                            duplicate = "<duplicate in a previous chunk>"
                        raise ValueError(
                            "cost readiness requires unique sample IDs; "
                            f"duplicate sample_id={duplicate!r}."
                        ) from error
                    tracked_id_count += len(normalized)
                    if tracked_id_count >= next_tracking_log:
                        while next_tracking_log <= tracked_id_count:
                            next_tracking_log *= 4
                        _write_cost_diagnostic(
                            write_info,
                            "cost readiness duplicate tracker grew on disk",
                            event="cost_readiness_tracking_growth",
                            fields={
                                "manifest_path": self.path,
                                "rank": self.rank,
                                "rank_id": self.rank,
                                "consumer_tracking_backend": "sqlite_temp_table",
                                "retention_scope": "disk",
                                "retention_bounded": True,
                                "disk_retention_bounded": False,
                                "memory_retention_bounded": True,
                                "tracked_id_count": tracked_id_count,
                                "covered_id_count": covered,
                                "query_chunk_size": _INDEX_BATCH_ROWS,
                                "python_chunk_id_limit": _INDEX_BATCH_ROWS,
                                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                            },
                        )
                    placeholders = ",".join("?" for _ in normalized)
                    query = f"""
                        SELECT sample_id, cost
                        FROM cost_rows
                        WHERE sample_id IN ({placeholders})
                    """
                    params: tuple[object, ...] = normalized
                    if shard_name is not None:
                        query += " AND shard = ?"
                        params = (*normalized, shard_name)
                    rows = self._index.execute(query, params)
                    costs_by_id: dict[str, int] = {}
                    for row in rows:
                        sample_id = _nonempty_string(row[0], "stored sample_id")
                        cost = _positive_int(row[1], "stored cost")
                        previous = costs_by_id.get(sample_id)
                        if previous is not None and previous != cost:
                            raise ValueError(
                                "manifest contains conflicting costs for "
                                f"sample_id={sample_id!r}."
                            )
                        costs_by_id[sample_id] = cost
                    for sample_id in normalized:
                        if sample_id not in costs_by_id:
                            return covered
                        covered += 1
        finally:
            _close_consumed_index_iterator(source)
            # The manifest connection is shared by reader/producer threads;
            # keep temporary-table cleanup under the same re-entrant local
            # lock as its queries. Cleanup must not replace a readiness or
            # duplicate error, and the table disappears when the handle
            # closes even if this best-effort drop cannot run.
            with self._local_lock(blocking=True):
                try:
                    self._index.execute("DROP TABLE IF EXISTS _covered_prefix_seen")
                    self._index.commit()
                except sqlite3.Error:
                    try:
                        self._index.rollback()
                    except sqlite3.Error:
                        pass

    def _prepare_schema(self) -> None:
        """Initialize a missing schema without serializing ready openers."""

        deadline = time.monotonic() + self.lock_wait_timeout
        last_contention: TimeoutError | None = None
        while True:
            if self._schema_ready():
                return
            try:
                with self._manifest_lock(blocking=False):
                    if self._schema_ready():
                        return
                    self._ensure_metadata()
                    self._ensure_index()
                    return
            except TimeoutError as error:
                last_contention = error

            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(
                    "timed out waiting for cost manifest schema initialization: "
                    f"{self.path}"
                ) from last_contention
            time.sleep(min(0.01, remaining))

    def _schema_ready(self) -> bool:
        """Return whether metadata and the committed SQLite schema are usable."""

        if not self._metadata_path.exists():
            return False
        try:
            self._ensure_metadata()
        except FileNotFoundError:
            return False

        self._index.execute(f"PRAGMA busy_timeout={_NONBLOCKING_SQLITE_TIMEOUT_MS}")
        try:
            try:
                current = self._index.execute(
                    "SELECT value FROM index_meta WHERE key = 'schema_version'"
                ).fetchone()
                stats = self._index.execute(
                    "SELECT cost_count FROM manifest_stats WHERE singleton = 1"
                ).fetchone()
                failures = self._index.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'table' AND name = 'failure_rows'"
                ).fetchone()
                legacy_failures = self._index.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'table' AND name = 'legacy_failure_rows'"
                ).fetchone()
            except sqlite3.OperationalError as error:
                detail = _bounded_error_message(error).lower()
                if "no such table" in detail or "locked" in detail:
                    return False
                raise
        finally:
            self._index.execute(f"PRAGMA busy_timeout={self._sqlite_timeout_ms}")

        if (
            current is None
            or stats is None
            or failures is None
            or legacy_failures is None
        ):
            return False
        if current[0] != str(self.index_schema_version):
            raise ValueError(
                "unsupported cost index schema version: "
                f"{current[0]!r}; expected {self.index_schema_version}."
            )
        return True

    def _ensure_metadata(self) -> None:
        expected = {
            "schema_version": self.schema_version,
            "context": self.context.to_dict(),
        }
        if self._metadata_path.exists():
            try:
                actual = _load_bounded_json(
                    self._metadata_path,
                    label="cost manifest metadata",
                )
            except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
                raise ValueError(
                    f"invalid cost manifest metadata: {self._metadata_path}"
                ) from error
            if not isinstance(actual, Mapping):
                raise ValueError(
                    f"invalid cost manifest metadata: {self._metadata_path}"
                )
            # Optional identity-version fields may have been introduced by a
            # producer after a context-only manifest was initialized (or may
            # be omitted by an older context-only opener).  Compare the
            # immutable signature/universe and all ordinary metadata exactly;
            # reserved version fields are compatible when either side omits
            # them, but a value present on both sides must agree.  Local rank
            # fields are deliberately *not* optional here, so a legacy root
            # that put rank identity into shared metadata fails explicitly.
            actual_context = actual.get("context")
            expected_context = expected["context"]
            compatible = _contexts_compatible(
                expected_context,
                actual_context,
            )
            if actual.get("schema_version") != expected.get("schema_version"):
                compatible = False
            if not compatible:
                raise CostManifestMismatch(
                    "cost manifest context does not match: "
                    f"expected={expected['context']!r}, "
                    f"found={actual.get('context')!r}."
                )
            return
        atomic_write_text(
            self._metadata_path,
            _encode_bounded_control_json(
                expected,
                path=self._metadata_path,
                label="cost manifest metadata",
            ),
            default_mode=0o666,
        )

    def _read_identity_file(self) -> CostIdentity | None:
        """Read this rank's persisted identity without touching append logs."""

        return self._read_identity_path(self._identity_path)

    def _read_identity_path(self, path: Path) -> CostIdentity | None:
        """Read one validated per-rank identity artifact."""

        if not path.exists():
            return None
        try:
            actual = _load_bounded_json(path, label="cost manifest identity")
        except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
            raise CostManifestMismatch(
                f"invalid cost manifest identity: {path}"
            ) from error
        if not isinstance(actual, Mapping):
            raise CostManifestMismatch(f"invalid cost manifest identity: {path}")
        try:
            metadata = actual.get("metadata", {})
            if not isinstance(metadata, Mapping):
                raise TypeError("identity metadata must be a mapping")
            return CostIdentity(
                signature=actual.get("signature"),  # type: ignore[arg-type]
                universe_id=actual.get("universe_id"),  # type: ignore[arg-type]
                rank_id=actual.get("rank_id"),  # type: ignore[arg-type]
                world_size=actual.get("world_size"),  # type: ignore[arg-type]
                dataset_revision=actual.get("dataset_revision"),  # type: ignore[arg-type]
                sharding_version=actual.get("sharding_version", "v1"),  # type: ignore[arg-type]
                scope_digest=actual.get("scope_digest"),  # type: ignore[arg-type]
                cost_row_version=actual.get("cost_row_version"),  # type: ignore[arg-type]
                cost_fn_version=actual.get("cost_fn_version"),  # type: ignore[arg-type]
                metadata=metadata,  # type: ignore[arg-type]
            )
        except (TypeError, ValueError) as error:
            raise CostManifestMismatch(
                f"invalid cost manifest identity: {path}"
            ) from error

    def _ensure_identity(self, identity: CostIdentity) -> CostIdentity:
        """Create or validate the immutable identity for this local shard."""

        if not isinstance(identity, CostIdentity):
            raise TypeError("identity must be a CostIdentity.")
        if identity.rank_id != self.rank:
            raise CostScopeError(
                "cost identity rank does not match manifest rank: "
                f"identity_rank={identity.rank_id}, rank={self.rank}."
            )
        # Commit/validate the rank-invariant topology before touching this
        # rank's identity file. Concurrent first producers therefore either
        # agree on one atomic group header or fail without leaving a divergent
        # per-rank declaration behind.
        identity = self._ensure_group_identity(identity)
        if not _contexts_compatible(
            identity.to_context().to_dict(),
            self.context.to_dict(),
        ):
            raise CostManifestMismatch(
                "cost identity context does not match manifest context: "
                f"identity={identity.to_context().to_dict()!r}, "
                f"manifest={self.context.to_dict()!r}."
            )
        # A per-rank lock prevents two producer processes for the same rank
        # from racing an atomic identity initialization.  Other ranks use
        # different lock files and remain independent.  Reconcile only this
        # rank first: a context-only opener may have skipped an unindexed
        # suffix, but another rank's suffix cannot affect this identity.
        with FileLock(self._identity_lock_path, wait_timeout=self.lock_wait_timeout):
            self._reconcile_owned_shard(blocking=True)
            existing = self._read_identity_file()
            if existing is not None:
                try:
                    selected = _complete_identity(existing, identity)
                except CostManifestMismatch:
                    raise CostManifestMismatch(
                        "cost manifest rank-local identity does not match: "
                        f"rank={self.rank}, expected={identity.to_dict()!r}, "
                        f"found={existing.to_dict()!r}."
                    ) from None
                if selected.to_dict() != existing.to_dict():
                    # A context-only opener may have persisted an identity
                    # before the producer knew its scope/version. Complete
                    # only fields that were explicitly omitted; never replace
                    # a non-empty identity value in place.
                    atomic_write_text(
                        self._identity_path,
                        _encode_bounded_control_json(
                            selected.to_dict(),
                            path=self._identity_path,
                            label="cost manifest identity",
                        ),
                        default_mode=0o666,
                    )
            else:
                legacy_rows = self._index.execute(
                    "SELECT 1 FROM cost_rows WHERE shard = ? LIMIT 1",
                    (self._shard_path.name,),
                ).fetchone()
                if legacy_rows is None:
                    legacy_rows = self._index.execute(
                        "SELECT 1 FROM failure_rows WHERE shard = ? LIMIT 1",
                        (self._shard_path.name,),
                    ).fetchone()
                if legacy_rows is None:
                    legacy_rows = self._index.execute(
                        "SELECT 1 FROM local_failure_rows WHERE shard = ? LIMIT 1",
                        (self._shard_path.name,),
                    ).fetchone()
                if legacy_rows is None:
                    legacy_rows = self._index.execute(
                        "SELECT 1 FROM legacy_failure_rows WHERE shard = ? LIMIT 1",
                        (self._shard_path.name,),
                    ).fetchone()
                if legacy_rows is not None:
                    raise CostManifestMismatch(
                        "cannot initialize rank-local cost identity while "
                        f"persisted rows already exist for rank={self.rank}; "
                        "migrate or remove the legacy rows explicitly."
                    )
                # The SQLite sidecar may legitimately have no row when a
                # previous writer crashed after appending an incomplete JSONL
                # tail (or only a blank line).  Do not bless that byte stream
                # with a new identity: a later refresh could otherwise parse
                # stale data under the newly declared scope.  A non-empty
                # shard requires an explicit maintenance repair/migration.
                raw_shard = _file_state(self._shard_path)
                if raw_shard is not None and raw_shard[2] > 0:
                    raise CostManifestMismatch(
                        "cannot initialize rank-local cost identity while the "
                        f"rank shard is non-empty for rank={self.rank}; "
                        "repair or migrate the shard explicitly."
                    )
                atomic_write_text(
                    self._identity_path,
                    _encode_bounded_control_json(
                        identity.to_dict(),
                        path=self._identity_path,
                        label="cost manifest identity",
                    ),
                    default_mode=0o666,
                )
                selected = identity
        self.identity = selected
        return selected

    def _validate_identity_context(
        self,
        identity: CostIdentity | CostContext,
        *,
        label: str = "cost identity",
    ) -> CostIdentity | CostContext:
        """Validate an identity against the manifest-wide root context.

        A context-only opener deliberately does not create a rank identity
        file.  It can still receive an explicit identity declaration, though,
        and that declaration must not be allowed to turn a cache hit from a
        different cost universe into a successful read.  Rank is the one
        local field that can be checked without a scope: a persisted identity
        for another shard is never valid for this manifest handle.
        """

        if not isinstance(identity, (CostIdentity, CostContext)):
            raise TypeError("identity must be CostIdentity or CostContext.")
        if isinstance(identity, CostIdentity):
            if identity.rank_id != self.rank:
                raise CostScopeError(
                    f"{label} rank does not match manifest rank: "
                    f"identity_rank={identity.rank_id}, manifest_rank={self.rank}."
                )
            context = identity.to_context()
        else:
            context = identity
        if not _contexts_compatible(
            context.to_dict(),
            self.context.to_dict(),
        ):
            raise CostManifestMismatch(
                f"{label} context does not match manifest context."
            )
        return identity

    def _validate_scope_identity(
        self,
        scope: LocalShardScope,
        identity: CostIdentity | CostContext | None = None,
        *,
        require_persisted: bool = False,
        persisted_identity: CostIdentity | None | object = _UNSET,
    ) -> CostIdentity | None:
        """Validate a reader declaration against this rank's identity file.

        Reader construction must remain read-only: it never creates or
        upgrades an identity file.  When a producer has already started, the
        per-rank file is the authority that prevents an old scope/revision
        from being silently reused.  A reader may be declared before startup,
        so an absent file is allowed until a cached row is observed (or the
        caller explicitly asks for a persisted identity).
        """

        if not isinstance(scope, LocalShardScope):
            raise TypeError("scope must be a LocalShardScope.")
        if scope.rank_id != self.rank:
            raise CostScopeError(
                "cost reader scope rank does not match manifest rank: "
                f"scope_rank={scope.rank_id}, manifest_rank={self.rank}."
            )
        if identity is not None and not isinstance(
            identity, (CostIdentity, CostContext)
        ):
            raise TypeError("identity must be CostIdentity, CostContext, or None.")

        requested: CostIdentity | None
        if isinstance(identity, CostContext):
            requested = CostIdentity.from_context(
                identity,
                rank_id=scope.rank_id,
                world_size=scope.world_size,
                dataset_revision=scope.dataset_revision,
                sharding_version=scope.sharding_version,
                scope_digest=scope.digest,
            )
        else:
            requested = identity

        group = self._read_group_identity()
        if group is not None:
            if scope.world_size != group.world_size:
                raise CostScopeError(
                    "cost reader scope world_size conflicts with the committed "
                    f"group identity: scope={scope.world_size}, "
                    f"committed={group.world_size}."
                )
            if requested is not None:
                requested = _identity_with_group(requested, group)

        def validate_values(value: CostIdentity, *, label: str) -> None:
            self._validate_identity_context(value, label=label)
            if value.rank_id != scope.rank_id or value.world_size != scope.world_size:
                raise CostScopeError(f"{label} rank/world_size does not match scope.")
            if (
                value.dataset_revision is not None
                and value.dataset_revision != scope.dataset_revision
            ):
                raise CostScopeError(f"{label} dataset_revision does not match scope.")
            if value.sharding_version != scope.sharding_version:
                raise CostScopeError(f"{label} sharding_version does not match scope.")
            if value.scope_digest is not None and value.scope_digest != scope.digest:
                raise CostScopeError(f"{label} scope_digest does not match scope.")

        if requested is not None:
            validate_values(requested, label="requested cost identity")
        persisted = (
            self._read_identity_file()
            if persisted_identity is _UNSET
            else persisted_identity
        )
        if persisted is None:
            if require_persisted:
                raise CostManifestMismatch(
                    "rank-local cost identity is missing; refusing to read "
                    f"cached rows for rank={self.rank}. Start a producer or "
                    "pass the matching persisted identity."
                )
            return requested

        if not isinstance(persisted, CostIdentity):
            raise CostManifestMismatch("invalid persisted cost identity")
        if group is None:
            raise CostManifestMismatch(
                "rank-local cost identity exists without group-identity.json; "
                "reopen with allow_scan=True and start a matching producer for "
                "an explicit all-rank identity migration."
            )

        persisted = _identity_with_group(persisted, group)
        validate_values(persisted, label="persisted cost identity")
        if requested is not None:
            return _complete_identity(persisted, requested)
        return persisted

    def _ensure_index(self) -> None:
        """Create the persistent random-access index if it does not exist."""

        self._index.executescript(
            """
            CREATE TABLE IF NOT EXISTS index_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cost_rows (
                sample_id TEXT NOT NULL,
                shard TEXT NOT NULL,
                cost INTEGER NOT NULL,
                PRIMARY KEY (sample_id, shard)
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS cost_rows_by_sample
                ON cost_rows (sample_id);
            CREATE INDEX IF NOT EXISTS cost_rows_by_shard
                ON cost_rows (shard);
            CREATE TABLE IF NOT EXISTS manifest_stats (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                cost_count INTEGER NOT NULL CHECK (cost_count >= 0)
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS shard_state (
                shard TEXT PRIMARY KEY,
                device INTEGER NOT NULL,
                inode INTEGER NOT NULL,
                size INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                ctime_ns INTEGER NOT NULL,
                offset INTEGER NOT NULL,
                line_number INTEGER NOT NULL
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS active_claims (
                sample_id TEXT PRIMARY KEY,
                token TEXT NOT NULL,
                expires_at REAL NOT NULL
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS failure_rows (
                sample_id TEXT PRIMARY KEY,
                shard TEXT NOT NULL,
                local_index INTEGER,
                stage TEXT NOT NULL,
                error_type TEXT NOT NULL,
                message TEXT NOT NULL,
                attempts INTEGER NOT NULL CHECK (attempts > 0),
                created_at REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS failure_rows_by_shard
                ON failure_rows (shard);
            -- Rank-local failure/claim namespaces are additive so existing
            -- manifest-wide maintenance APIs and legacy rows remain readable.
            CREATE TABLE IF NOT EXISTS local_failure_rows (
                shard TEXT NOT NULL,
                sample_id TEXT NOT NULL,
                local_index INTEGER,
                stage TEXT NOT NULL,
                error_type TEXT NOT NULL,
                message TEXT NOT NULL,
                attempts INTEGER NOT NULL CHECK (attempts > 0),
                created_at REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                PRIMARY KEY (shard, sample_id)
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS local_failure_rows_by_sample
                ON local_failure_rows (sample_id);
            -- Process-local legacy demand failures are durable coordination
            -- markers, not sticky user-visible failures.  They let a bounded
            -- in-memory preview recover an evicted exception without causing
            -- duplicate work; explicit ``compute_if_missing`` clears them
            -- before retrying, preserving the legacy retry contract.
            CREATE TABLE IF NOT EXISTS legacy_failure_rows (
                shard TEXT NOT NULL,
                sample_id TEXT NOT NULL,
                local_index INTEGER,
                error_type TEXT NOT NULL,
                message TEXT NOT NULL,
                created_at REAL NOT NULL,
                PRIMARY KEY (shard, sample_id)
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS legacy_failure_rows_by_sample
                ON legacy_failure_rows (sample_id);
            CREATE TABLE IF NOT EXISTS local_active_claims (
                shard TEXT NOT NULL,
                sample_id TEXT NOT NULL,
                token TEXT NOT NULL,
                expires_at REAL NOT NULL,
                PRIMARY KEY (shard, sample_id)
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS local_active_claims_by_sample
                ON local_active_claims (sample_id);
            CREATE TABLE IF NOT EXISTS claim_log_state (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                device INTEGER NOT NULL,
                inode INTEGER NOT NULL,
                size INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                ctime_ns INTEGER NOT NULL,
                offset INTEGER NOT NULL,
                line_number INTEGER NOT NULL
            ) WITHOUT ROWID;
            """
        )
        current = self._index.execute(
            "SELECT value FROM index_meta WHERE key = 'schema_version'"
        ).fetchone()
        if current is None:
            self._index.execute(
                "INSERT INTO index_meta(key, value) VALUES ('schema_version', ?)",
                (str(self.index_schema_version),),
            )
        elif current[0] != str(self.index_schema_version):
            raise ValueError(
                "unsupported cost index schema version: "
                f"{current[0]!r}; expected {self.index_schema_version}."
            )
        stats = self._index.execute(
            "SELECT cost_count FROM manifest_stats WHERE singleton = 1"
        ).fetchone()
        if stats is None:
            row = self._index.execute(
                "SELECT COUNT(DISTINCT sample_id) FROM cost_rows"
            ).fetchone()
            cost_count = 0 if row is None else int(row[0])
            self._index.execute(
                "INSERT INTO manifest_stats(singleton, cost_count) VALUES (1, ?)",
                (cost_count,),
            )
        self._index.commit()

    def _load_shard_states(self) -> None:
        rows = self._index.execute(
            """
            SELECT shard, device, inode, size, mtime_ns, ctime_ns, offset,
                   line_number
            FROM shard_state
            """
        )
        loaded: dict[Path, _ShardState] = {}
        try:
            for _ in range(_MAX_COST_ARTIFACT_FILES):
                row = rows.fetchone()
                if row is None:
                    self._shard_state = loaded
                    return
                (
                    shard,
                    device,
                    inode,
                    size,
                    mtime_ns,
                    ctime_ns,
                    offset,
                    line_number,
                ) = row
                shard_name = _bounded_cost_string(shard, "stored cost shard")
                # Only the basename is a valid manifest shard identity.  In
                # addition to avoiding path escapes, this keeps malformed
                # database rows from creating arbitrarily many distinct Path
                # keys that bypass the artifact scan bound.
                if Path(shard_name).name != shard_name:
                    raise ValueError("stored cost shard must be a basename.")
                loaded[self.path / shard_name] = _ShardState(
                    fingerprint=(
                        int(device),
                        int(inode),
                        int(size),
                        int(mtime_ns),
                        int(ctime_ns),
                    ),
                    offset=int(offset),
                    line_number=int(line_number),
                )
            if rows.fetchone() is not None:
                _cost_limit_diagnostic(
                    "stored cost shard state exceeds the bounded artifact limit",
                    event="cost_artifact_count_limit_rejected",
                    fields={
                        "artifact_count_limit": _MAX_COST_ARTIFACT_FILES,
                        "observed_artifact_count": _MAX_COST_ARTIFACT_FILES + 1,
                        "retention_bounded": True,
                        "memory_retention_bounded": True,
                        "disk_retention_bounded": False,
                        "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                    },
                )
                raise ValueError(
                    "stored cost shard state exceeds the bounded artifact count."
                )
            self._shard_state = loaded
        finally:
            try:
                rows.close()
            except BaseException:
                pass

    def _load_shard_state(self, shard: Path) -> _ShardState | None:
        """Load one durable shard cursor without scanning every rank."""

        row = self._index.execute(
            """
            SELECT device, inode, size, mtime_ns, ctime_ns, offset,
                   line_number
            FROM shard_state
            WHERE shard = ?
            """,
            (shard.name,),
        ).fetchone()
        return (
            None
            if row is None
            else _ShardState(
                fingerprint=(
                    int(row[0]),
                    int(row[1]),
                    int(row[2]),
                    int(row[3]),
                    int(row[4]),
                ),
                offset=int(row[5]),
                line_number=int(row[6]),
            )
        )

    def _load_claim_state(self, *, load_active: bool = True) -> None:
        if type(load_active) is not bool:
            raise TypeError("load_active must be a boolean.")
        row = self._index.execute(
            """
            SELECT device, inode, size, mtime_ns, ctime_ns, offset, line_number
            FROM claim_log_state
            WHERE singleton = 1
            """
        ).fetchone()
        self._claims_state = (
            None
            if row is None
            else _ClaimState(
                fingerprint=(
                    int(row[0]),
                    int(row[1]),
                    int(row[2]),
                    int(row[3]),
                    int(row[4]),
                ),
                offset=int(row[5]),
                line_number=int(row[6]),
            )
        )
        if load_active:
            self._load_active_claims()

    def _load_claim_cursor(self) -> _ClaimState | None:
        """Load only the durable claim-log cursor.

        Append paths may have a stale in-memory cursor after a different
        process appended a claim event.  Reloading the cursor is deliberately
        separate from ``_load_claim_state``: the latter also selects every
        active claim, which is unnecessary while preparing one append.
        """

        row = self._index.execute(
            """
            SELECT device, inode, size, mtime_ns, ctime_ns, offset, line_number
            FROM claim_log_state
            WHERE singleton = 1
            """
        ).fetchone()
        return (
            None
            if row is None
            else _ClaimState(
                fingerprint=(
                    int(row[0]),
                    int(row[1]),
                    int(row[2]),
                    int(row[3]),
                    int(row[4]),
                ),
                offset=int(row[5]),
                line_number=int(row[6]),
            )
        )

    def _load_active_claims(self) -> None:
        """Refresh only the indexed active-claim snapshot."""

        # This method is used only by the explicit full-log/migration opener.
        # Still build the maps through the same bounded cache helper: a stale
        # manifest may contain a very large active-claim table and a migration
        # must not turn that table into a second unbounded Python allocation.
        self._claims = OrderedDict[str, _CostClaim]()
        self._local_claims = OrderedDict[tuple[str, str], _CostClaim]()
        now = time.time()
        rows = self._index.execute(
            "SELECT sample_id, token, expires_at FROM active_claims"
        )
        for sample_id, token, expires_at in rows:
            claim = _CostClaim(
                # SQLite rows are normally plain TEXT. Validate and bound
                # them before retaining a claim object so a corrupt sidecar
                # cannot force an oversized ``str(value)`` allocation during
                # the explicit migration/full-log load path.
                sample_id=_bounded_cost_string(sample_id, "stored claim sample_id"),
                token=_bounded_cost_string(token, "stored claim token"),
                expires_at=float(expires_at),
            )
            if claim.expires_at > now:
                self._cache_active_claim(claim)

        local_rows = self._index.execute(
            "SELECT shard, sample_id, token, expires_at FROM local_active_claims"
        )
        for shard, sample_id, token, expires_at in local_rows:
            claim = _CostClaim(
                sample_id=_bounded_cost_string(
                    sample_id,
                    "stored local claim sample_id",
                ),
                token=_bounded_cost_string(token, "stored local claim token"),
                expires_at=float(expires_at),
                shard=_bounded_cost_string(shard, "stored claim shard"),
            )
            if claim.expires_at > now:
                self._cache_active_claim(claim)

    def _cache_active_claim(self, claim: _CostClaim) -> None:
        """Cache one claim while keeping the process-local map bounded."""

        if not isinstance(claim, _CostClaim):
            raise TypeError("claim must be a CostManifest claim.")
        if claim.shard is None:
            cache: OrderedDict[Any, _CostClaim] = cast(
                OrderedDict[Any, _CostClaim], self._claims
            )
            key: object = claim.sample_id
        else:
            cache = cast(
                OrderedDict[Any, _CostClaim],
                self._local_claims,
            )
            key = (claim.shard, claim.sample_id)
        cache.pop(key, None)
        cache[key] = claim
        while len(cache) > _MAX_ACTIVE_CLAIM_CACHE_ENTRIES:
            cache.popitem(last=False)
            self._claim_cache_evicted_count += 1
            if not self._claim_cache_truncation_logged:
                self._claim_cache_truncation_logged = True
                _write_cost_diagnostic(
                    write_warning,
                    "cost manifest active-claim cache reached its bounded limit",
                    event="cost_claim_cache_retention_truncated",
                    fields={
                        "manifest_path": self.path,
                        "rank": self.rank,
                        "claim_namespace": (
                            "global" if claim.shard is None else "rank_local"
                        ),
                        "active_claim_cache_limit": _MAX_ACTIVE_CLAIM_CACHE_ENTRIES,
                        "active_claim_cache_total_limit": (
                            2 * _MAX_ACTIVE_CLAIM_CACHE_ENTRIES
                        ),
                        "active_claim_cache_evicted_count": (
                            self._claim_cache_evicted_count
                        ),
                        "retention_bounded": True,
                        "retention_upper_bound": (2 * _MAX_ACTIVE_CLAIM_CACHE_ENTRIES),
                        "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                    },
                )

    def _purge_expired_active_claim(
        self,
        *,
        sample_id: str,
        token: str,
        expires_at: float,
        local: bool,
        shard_name: str | None,
    ) -> None:
        """Best-effortly remove one expired indexed claim.

        Expiry is a logical availability boundary, so deleting this derived
        SQLite row cannot change ownership semantics.  The append-only claim
        log remains the recovery source of truth; a later replay simply
        re-evaluates the timestamp and the next point lookup filters it again.
        Do not commit a caller-owned transaction (claim-log replay may be in
        the middle of one), but commit standalone probe cleanup promptly.
        """

        had_transaction = self._index.in_transaction
        try:
            if local:
                if shard_name is None:
                    return
                self._index.execute(
                    """
                    DELETE FROM local_active_claims
                    WHERE shard = ? AND sample_id = ? AND token = ?
                      AND expires_at <= ?
                    """,
                    (shard_name, sample_id, token, expires_at),
                )
            else:
                self._index.execute(
                    """
                    DELETE FROM active_claims
                    WHERE sample_id = ? AND token = ? AND expires_at <= ?
                    """,
                    (sample_id, token, expires_at),
                )
            if not had_transaction:
                self._index.commit()
        except BaseException as error:
            if not had_transaction:
                try:
                    self._index.rollback()
                except BaseException:
                    pass
            _write_cost_diagnostic(
                write_warning,
                "could not purge expired cost claim cache row",
                event="cost_claim_cache_cleanup_error",
                fields={
                    "manifest_path": self.path,
                    "rank": self.rank,
                    "sample_id": sample_id,
                    "local": local,
                    "error_type": _bounded_error_type_name(error),
                    "error": _bounded_error_message(error, limit=500),
                    "retention_bounded": True,
                },
            )

    def _load_active_claim(
        self,
        sample_id: str,
        *,
        local: bool = False,
        shard: str | None = None,
    ) -> _CostClaim | None:
        """Load one active claim by primary key without scanning the table."""

        if type(local) is not bool:
            raise TypeError("local must be a boolean.")
        if local:
            shard_name = self._claim_shard_name(shard)
            row = self._index.execute(
                """
                SELECT token, expires_at
                FROM local_active_claims
                WHERE shard = ? AND sample_id = ?
                """,
                (shard_name, sample_id),
            ).fetchone()
            key = (shard_name, sample_id)
            if row is None:
                self._local_claims.pop(key, None)
                return None
            claim = _CostClaim(
                sample_id=sample_id,
                token=_nonempty_string(row[0], "stored claim token"),
                expires_at=float(row[1]),
                shard=shard_name,
            )
            if claim.expires_at <= time.time():
                self._local_claims.pop(key, None)
                self._purge_expired_active_claim(
                    sample_id=sample_id,
                    token=claim.token,
                    expires_at=claim.expires_at,
                    local=True,
                    shard_name=shard_name,
                )
                return None
            self._cache_active_claim(claim)
            return claim

        row = self._index.execute(
            "SELECT token, expires_at FROM active_claims WHERE sample_id = ?",
            (sample_id,),
        ).fetchone()
        if row is None:
            self._claims.pop(sample_id, None)
            return None
        claim = _CostClaim(
            sample_id=sample_id,
            token=_nonempty_string(row[0], "stored claim token"),
            expires_at=float(row[1]),
        )
        if claim.expires_at <= time.time():
            self._claims.pop(sample_id, None)
            self._purge_expired_active_claim(
                sample_id=sample_id,
                token=claim.token,
                expires_at=claim.expires_at,
                local=False,
                shard_name=None,
            )
            return None
        self._cache_active_claim(claim)
        return claim

    def _claim_shard_name(self, shard: str | None = None) -> str:
        """Return a validated shard key for the local claim namespace."""

        if shard is None:
            return self._shard_path.name
        return _nonempty_string(shard, "claim shard")

    def _lookup_index(
        self,
        sample_id: str,
        *,
        shard: Path | str | None = None,
    ) -> int | None:
        # Iterate the point-lookup cursor instead of calling ``fetchall``.
        # A malformed/legacy manifest can contain the same sample in many
        # shards; materializing every matching row here would turn that
        # duplicate count into a transient memory spike on every lookup.
        if shard is None:
            rows = self._index.execute(
                "SELECT cost FROM cost_rows WHERE sample_id = ?",
                (sample_id,),
            )
        else:
            shard_name = shard.name if isinstance(shard, Path) else shard
            if not isinstance(shard_name, str) or not shard_name:
                raise TypeError("cost shard must be a non-empty string.")
            rows = self._index.execute(
                """
                SELECT cost FROM cost_rows
                WHERE sample_id = ? AND shard = ?
                """,
                (sample_id, shard_name),
            )
        try:
            first = rows.fetchone()
            if first is None:
                return None
            cost = int(first[0])
            for row in rows:
                if int(row[0]) != cost:
                    raise ValueError(
                        "manifest contains conflicting costs for "
                        f"sample_id={sample_id!r}."
                    )
            return cost
        finally:
            # Explicitly release the cursor even when a malformed duplicate
            # row raises; otherwise a retained traceback can keep SQLite's
            # result set and connection-side buffers alive.
            close = getattr(rows, "close", None)
            if callable(close):
                close()

    def _index_row(self, sample_id: str, shard: Path, cost: int) -> None:
        shard_name = shard.name
        existing = self._lookup_index(sample_id, shard=shard_name)
        if existing is not None and existing != cost:
            raise ValueError(
                "manifest contains conflicting costs for "
                f"sample_id={sample_id!r}, shard={shard_name!r}."
            )
        self._index.execute(
            """
            INSERT INTO cost_rows(sample_id, shard, cost)
            VALUES (?, ?, ?)
            ON CONFLICT(sample_id, shard) DO UPDATE SET cost = excluded.cost
            """,
            (sample_id, shard_name, cost),
        )
        # A durable cost is authoritative over a transient/sticky local
        # failure (for example a claim-wait timeout recorded before a peer
        # finished publishing). Keep the two terminal states disjoint so a
        # later reopen/replay cannot resurrect the stale failure.
        self._index.execute(
            "DELETE FROM local_failure_rows WHERE shard = ? AND sample_id = ?",
            (shard_name, sample_id),
        )
        self._index.execute(
            "DELETE FROM legacy_failure_rows WHERE shard = ? AND sample_id = ?",
            (shard_name, sample_id),
        )
        if existing is None:
            # The INSERT above starts (or joins) the SQLite write transaction.
            # Count after it so two ranks inserting the same sample ID cannot
            # both observe a stale pre-transaction miss and over-increment the
            # manifest-wide distinct-sample statistic.
            global_rows = self._index.execute(
                "SELECT COUNT(*) FROM cost_rows WHERE sample_id = ?",
                (sample_id,),
            ).fetchone()
            if global_rows is not None and int(global_rows[0]) == 1:
                self._index.execute(
                    """
                    UPDATE manifest_stats
                    SET cost_count = cost_count + 1
                    WHERE singleton = 1
                    """
                )

    def _save_shard_state(self, shard: Path, state: _ShardState) -> None:
        device, inode, size, mtime_ns, ctime_ns = state.fingerprint
        self._index.execute(
            """
            INSERT INTO shard_state(
                shard, device, inode, size, mtime_ns, ctime_ns, offset,
                line_number
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(shard) DO UPDATE SET
                device = excluded.device,
                inode = excluded.inode,
                size = excluded.size,
                mtime_ns = excluded.mtime_ns,
                ctime_ns = excluded.ctime_ns,
                offset = excluded.offset,
                line_number = excluded.line_number
            """,
            (
                shard.name,
                device,
                inode,
                size,
                mtime_ns,
                ctime_ns,
                state.offset,
                state.line_number,
            ),
        )

    def _delete_shard_index(self, shard: Path) -> None:
        row = self._index.execute(
            """
            SELECT COUNT(*)
            FROM cost_rows AS target
            WHERE target.shard = ?
              AND NOT EXISTS (
                  SELECT 1
                  FROM cost_rows AS other
                  WHERE other.sample_id = target.sample_id
                    AND other.shard != target.shard
              )
            """,
            (shard.name,),
        ).fetchone()
        removed = 0 if row is None else int(row[0])
        self._index.execute("DELETE FROM cost_rows WHERE shard = ?", (shard.name,))
        self._index.execute("DELETE FROM shard_state WHERE shard = ?", (shard.name,))
        self._index.execute(
            "DELETE FROM legacy_failure_rows WHERE shard = ?",
            (shard.name,),
        )
        if removed:
            self._index.execute(
                """
                UPDATE manifest_stats
                SET cost_count = cost_count - ?
                WHERE singleton = 1
                """,
                (removed,),
            )

    def _save_claim_state(self, state: _ClaimState) -> None:
        device, inode, size, mtime_ns, ctime_ns = state.fingerprint
        self._index.execute(
            """
            INSERT INTO claim_log_state(
                singleton, device, inode, size, mtime_ns, ctime_ns, offset,
                line_number
            ) VALUES (1, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(singleton) DO UPDATE SET
                device = excluded.device,
                inode = excluded.inode,
                size = excluded.size,
                mtime_ns = excluded.mtime_ns,
                ctime_ns = excluded.ctime_ns,
                offset = excluded.offset,
                line_number = excluded.line_number
            """,
            (
                device,
                inode,
                size,
                mtime_ns,
                ctime_ns,
                state.offset,
                state.line_number,
            ),
        )

    def _clear_claim_index(self) -> None:
        self._index.execute("DELETE FROM active_claims")
        self._index.execute("DELETE FROM local_active_claims")
        self._index.execute("DELETE FROM claim_log_state")
        self._claims.clear()
        self._local_claims.clear()
        self._claims_state = None

    @contextmanager
    def _local_lock(self, *, blocking: bool = True) -> Iterator[None]:
        """Guard one SQLite handle without allowing an unbounded wait.

        ``CostManifest`` is commonly shared by a planner and a background
        producer in one process.  A plain ``RLock`` acquire would let a slow
        suffix import strand the planner forever, even though the file locks
        below have bounded waits.  Nonblocking source calls can therefore
        fail fast and compute the exact value outside the manifest.
        """

        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        timeout = self.lock_wait_timeout if blocking else _NONBLOCKING_LOCAL_TIMEOUT
        acquired = self._lock.acquire(timeout=timeout)
        if not acquired:
            raise TimeoutError("timed out waiting for local cost manifest handle")
        try:
            if not blocking:
                self._index.execute(
                    f"PRAGMA busy_timeout={_NONBLOCKING_SQLITE_TIMEOUT_MS}"
                )
            yield
        finally:
            try:
                if not blocking:
                    try:
                        self._index.execute(
                            f"PRAGMA busy_timeout={self._sqlite_timeout_ms}"
                        )
                    except sqlite3.Error:
                        # Restoring a connection-local pragma is best effort;
                        # never mask the operation's original busy/error
                        # signal while releasing the local lock.
                        pass
            finally:
                self._lock.release()

    @contextmanager
    def _manifest_lock(
        self,
        *,
        wait_timeout: float | None = None,
        blocking: bool = True,
    ) -> Iterator[None]:
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        timeout = (
            wait_timeout
            if wait_timeout is not None
            else self.lock_wait_timeout
            if blocking
            else _NONBLOCKING_LOCK_TIMEOUT
        )
        with FileLock(self._manifest_lock_path, wait_timeout=timeout):
            yield

    @contextmanager
    def _claims_lock(
        self,
        *,
        wait_timeout: float | None = None,
        blocking: bool = True,
    ) -> Iterator[None]:
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        timeout = (
            wait_timeout
            if wait_timeout is not None
            else self.lock_wait_timeout
            if blocking
            else _NONBLOCKING_LOCK_TIMEOUT
        )
        with FileLock(self._claims_lock_path, wait_timeout=timeout):
            yield

    @contextmanager
    def _shard_lock(
        self,
        shard: Path | None = None,
        *,
        wait_timeout: float | None = None,
        blocking: bool = True,
    ) -> Iterator[None]:
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        timeout = (
            wait_timeout
            if wait_timeout is not None
            else self.lock_wait_timeout
            if blocking
            else _NONBLOCKING_LOCK_TIMEOUT
        )
        path = self._shard_lock_path if shard is None else self._shard_lock_for(shard)
        with FileLock(path, wait_timeout=timeout):
            yield

    def _shard_lock_for(self, shard: Path) -> Path:
        return self.path / f".{shard.stem}.lock"

    def _reconcile_owned_shard(self, *, blocking: bool) -> None:
        """Import only this rank's unindexed JSONL suffix into SQLite."""

        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        with self._local_lock(blocking=blocking):
            with self._shard_lock(blocking=blocking):
                self._refresh_owned_shard_for_append(blocking=blocking)

    def _refresh_owned_shard_for_append(self, *, blocking: bool) -> None:
        """Make the owned shard cursor exact before appending one row.

        The caller holds this rank's shard lock.  Another manifest instance
        with the same rank may have appended since this instance last loaded
        its cursor.  Reuse a cursor already advanced in SQLite, then replay
        only the remaining suffix.  Nonblocking producers decline to replay a
        suffix so planner-adjacent work cannot inherit an unbounded scan.
        """

        durable = self._load_shard_state(self._shard_path)
        if durable is None:
            self._shard_state.pop(self._shard_path, None)
        else:
            self._shard_state[self._shard_path] = durable
        fingerprint = _file_state(self._shard_path)
        previous = self._shard_state.get(self._shard_path)
        if fingerprint is None:
            if previous is not None:
                if not blocking:
                    raise _CostManifestBusy("cost shard changed before append")
                self._delete_shard_index(self._shard_path)
                self._index.commit()
                self._shard_state.pop(self._shard_path, None)
            return
        if (
            previous is not None
            and previous.offset == fingerprint[2]
            and _same_file_version(previous.fingerprint, fingerprint)
        ):
            return
        if not blocking:
            raise _CostManifestBusy("cost shard has an unindexed suffix")
        if previous is not None and _requires_shard_reload(
            previous,
            fingerprint,
            path=self._shard_path,
        ):
            self._delete_shard_index(self._shard_path)
            self._index.commit()
            previous = None
            self._shard_state.pop(self._shard_path, None)
        self._read_shard(
            self._shard_path,
            fingerprint=fingerprint,
            offset=0 if previous is None else previous.offset,
            line_number=0 if previous is None else previous.line_number,
        )

    def _refresh_claims_for_append(
        self,
        *,
        blocking: bool,
        sample_id: str | None = None,
        local: bool = False,
        shard: str | None = None,
    ) -> None:
        """Make the shared claim cursor exact before appending one event.

        The caller holds ``.claims.lock``.  The durable SQLite state is loaded
        first so a stale instance cannot advance the cursor over another
        process's event.  Remaining JSONL work is replayed only by an explicit
        blocking path; best-effort producers report contention instead.
        """

        if sample_id is not None:
            sample_id = _nonempty_string(sample_id, "sample_id")
        if type(local) is not bool:
            raise TypeError("local must be a boolean.")
        if local:
            shard = self._claim_shard_name(shard)
        elif shard is not None:
            raise TypeError("shard is only valid for local claim refreshes.")
        self._claims_state = self._load_claim_cursor()
        fingerprint = _file_state(self._claims_path)
        previous = self._claims_state
        if fingerprint is None:
            if previous is not None:
                if not blocking:
                    raise _CostManifestBusy("cost claim log changed before append")
                self._clear_claim_index()
                self._index.commit()
            if sample_id is not None:
                self._load_active_claim(sample_id, local=local, shard=shard)
            return
        if (
            previous is not None
            and previous.offset == fingerprint[2]
            and _same_file_version(previous.fingerprint, fingerprint)
        ):
            if sample_id is not None:
                self._load_active_claim(sample_id, local=local, shard=shard)
            return
        if not blocking:
            raise _CostManifestBusy("cost claim log has an unindexed suffix")
        if previous is not None and _requires_shard_reload(
            previous,
            fingerprint,
            path=self._claims_path,
        ):
            self._clear_claim_index()
            self._index.commit()
            previous = None
        self._read_claims(
            fingerprint=fingerprint,
            offset=0 if previous is None else previous.offset,
            line_number=0 if previous is None else previous.line_number,
        )
        if sample_id is not None:
            self._load_active_claim(sample_id, local=local, shard=shard)

    def _append_cost_unlocked(self, sample_id: str, cost: int) -> None:
        self._append_costs_unlocked(((sample_id, cost),))

    def _append_costs_unlocked(
        self,
        costs: Sequence[tuple[str, int]],
        *,
        cleanup_failures: Sequence[tuple[str, str]] = (),
    ) -> None:
        """Append and index a validated batch while the shard lock is held."""

        if not costs:
            return
        normalized_rows: list[tuple[str, int]] = []
        for entry in _materialize_cost_batch(
            costs,
            label="cost manifest row batch",
        ):
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise TypeError("cost manifest rows must be (sample_id, cost) pairs.")
            normalized_rows.append(
                (
                    _nonempty_string(entry[0], "sample_id"),
                    _positive_int(entry[1], "cost"),
                )
            )
        normalized_cleanup: list[tuple[str, str]] = []
        for entry in _materialize_cost_batch(
            cleanup_failures,
            label="cost failure cleanup batch",
        ):
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise TypeError(
                    "cost failure cleanup rows must be (shard, sample_id) pairs."
                )
            normalized_cleanup.append(
                (
                    _nonempty_string(entry[0], "failure shard"),
                    _nonempty_string(entry[1], "sample_id"),
                )
            )
        _repair_incomplete_tail(self._shard_path)
        # Reload the durable cursor while the caller still owns the shard
        # lock.  A sibling process may have appended a row after this object
        # last refreshed; never advance a stale cursor over that suffix.
        previous = self._load_shard_state(self._shard_path)
        if previous is None:
            self._shard_state.pop(self._shard_path, None)
        else:
            self._shard_state[self._shard_path] = previous
        before = _file_state(self._shard_path)
        cursor_current = _cursor_matches(previous, before)
        with self._shard_path.open("ab") as handle:
            for sample_id, cost in normalized_rows:
                handle.write(
                    _encode_bounded_jsonl_row(
                        {"sample_id": sample_id, "cost": cost},
                        path=self._shard_path,
                        label="cost manifest row",
                    )
                )
            handle.flush()
        fingerprint = _file_state(self._shard_path)
        if fingerprint is not None:
            state = _ShardState(
                fingerprint=fingerprint,
                offset=fingerprint[2],
                line_number=(0 if previous is None else previous.line_number)
                + len(normalized_rows),
            )
            try:
                self._index.execute("BEGIN")
                self._index_rows(normalized_rows, self._shard_path)
                if normalized_cleanup:
                    self._index.executemany(
                        "DELETE FROM local_failure_rows "
                        "WHERE shard = ? AND sample_id = ?",
                        normalized_cleanup,
                    )
                    self._index.executemany(
                        "DELETE FROM legacy_failure_rows "
                        "WHERE shard = ? AND sample_id = ?",
                        normalized_cleanup,
                    )
                if cursor_current:
                    self._save_shard_state(self._shard_path, state)
                self._index.commit()
            except BaseException:
                # The append-only row is intentionally retained as the
                # recovery source of truth.  Roll back the cursor/index so a
                # later refresh can replay that row after SQLite contention.
                try:
                    self._index.rollback()
                except BaseException:
                    pass
                raise
            if cursor_current:
                self._shard_state[self._shard_path] = state
            self._revision += 1

    def _index_rows(self, costs: Sequence[tuple[str, int]], shard: Path) -> None:
        """Index one newly appended batch in the active SQLite transaction."""

        shard_name = shard.name
        self._index.executemany(
            """
            INSERT INTO cost_rows(sample_id, shard, cost)
            VALUES (?, ?, ?)
            ON CONFLICT(sample_id, shard) DO UPDATE SET cost = excluded.cost
            """,
            ((sample_id, shard_name, cost) for sample_id, cost in costs),
        )
        self._index.executemany(
            "DELETE FROM local_failure_rows WHERE shard = ? AND sample_id = ?",
            ((shard_name, sample_id) for sample_id, _cost in costs),
        )
        self._index.executemany(
            "DELETE FROM legacy_failure_rows WHERE shard = ? AND sample_id = ?",
            ((shard_name, sample_id) for sample_id, _cost in costs),
        )

        # The inserts above acquire SQLite's write lock before the global
        # distinct-count probe.  Concurrent ranks therefore cannot both count
        # the same newly introduced sample ID.
        introduced = 0
        sample_ids = tuple(sample_id for sample_id, _cost in costs)
        for start in range(0, len(sample_ids), _INDEX_BATCH_ROWS):
            chunk = sample_ids[start : start + _INDEX_BATCH_ROWS]
            placeholders = ",".join("?" for _ in chunk)
            rows = self._index.execute(
                "SELECT sample_id, COUNT(*) FROM cost_rows "
                f"WHERE sample_id IN ({placeholders}) GROUP BY sample_id",
                chunk,
            ).fetchall()
            introduced += sum(1 for _sample_id, count in rows if int(count) == 1)
        if introduced:
            self._index.execute(
                """
                UPDATE manifest_stats
                SET cost_count = cost_count + ?
                WHERE singleton = 1
                """,
                (introduced,),
            )

    def _append_claim_event_unlocked(self, event: Mapping[str, object]) -> None:
        self._append_claim_events_unlocked((event,))

    def _append_claim_events_unlocked(
        self,
        events: Iterable[Mapping[str, object]],
    ) -> None:
        """Append claim events and advance the claim cursor in one commit."""

        normalized = _materialize_cost_batch(
            events,
            label="cost claim event batch",
        )
        if not normalized:
            return
        # Validate the scalar fields before opening the append file.  Claim
        # events are generated internally, but this boundary is also used by
        # migration/test adapters and must not serialize an unbounded caller
        # supplied sample ID or token.
        validated_events: list[dict[str, object]] = []
        for event in normalized:
            if not isinstance(event, Mapping):
                raise TypeError("cost claim events must be mappings.")
            validated = cast(
                dict[str, object],
                _bounded_mapping_copy(
                    cast(Mapping[object, object], event),
                    label="cost claim event",
                ),
            )
            for field_name in ("op", "sample_id", "token", "shard"):
                if field_name in validated and validated[field_name] is not None:
                    validated[field_name] = _nonempty_string(
                        validated[field_name],
                        f"claim {field_name}",
                    )
            validated_events.append(validated)
        normalized = validated_events
        _repair_incomplete_tail(self._claims_path)
        # As with cost shards, do not let a stale claim cursor jump over an
        # event appended by another process.  The active-claim row can still
        # be updated immediately; the append-only log will be replayed from
        # the old cursor by a later maintenance refresh.
        previous = self._load_claim_cursor()
        self._claims_state = previous
        before = _file_state(self._claims_path)
        cursor_current = _cursor_matches(previous, before)
        with self._claims_path.open("ab") as handle:
            # Serialize and release one event at a time.  The entry count is
            # bounded above, but individual sample metadata can still be large;
            # retaining a parallel tuple of every JSON payload needlessly
            # doubles the batch's peak memory.
            for event in normalized:
                handle.write(
                    _encode_bounded_jsonl_row(
                        event,
                        path=self._claims_path,
                        label="cost claim event",
                    )
                )
            handle.flush()
        fingerprint = _file_state(self._claims_path)
        if fingerprint is None:
            return
        previous = self._claims_state
        state = _ClaimState(
            fingerprint=fingerprint,
            offset=fingerprint[2],
            line_number=(0 if previous is None else previous.line_number)
            + len(normalized),
        )
        try:
            self._index.execute("BEGIN")
            for offset, event in enumerate(normalized, start=1):
                self._apply_claim_event(
                    event,
                    line_number=(
                        (0 if previous is None else previous.line_number) + offset
                    ),
                )
            if cursor_current:
                self._save_claim_state(state)
            self._index.commit()
        except BaseException:
            try:
                self._index.rollback()
            except BaseException:
                pass
            # Restore only the affected sample.  This path is also used by
            # nonblocking foreground calls, so reloading every active claim
            # after a SQLite contention would recreate the cold-start scan we
            # are avoiding. Cleanup must not replace the original error.
            try:
                self._claims_state = self._load_claim_cursor()
            except BaseException:
                pass
            affected: set[tuple[str | None, str]] = set()
            for event in normalized:
                sample_id = event.get("sample_id")
                if not isinstance(sample_id, str) or not sample_id:
                    continue
                raw_shard = event.get("shard")
                shard_name = (
                    None
                    if raw_shard is None
                    else self._claim_shard_name(
                        raw_shard if isinstance(raw_shard, str) else None
                    )
                )
                if raw_shard is not None and not isinstance(raw_shard, str):
                    continue
                affected.add((shard_name, sample_id))
            for shard_name, sample_id in affected:
                try:
                    self._load_active_claim(
                        sample_id,
                        local=shard_name is not None,
                        shard=shard_name,
                    )
                except BaseException:
                    pass
            raise
        if cursor_current:
            self._claims_state = state

    def _release_claim_unlocked(self, claim: _CostClaim) -> None:
        local = claim.shard is not None
        if local:
            # ``local`` is derived from the nullable shard field; narrowing it
            # explicitly keeps the tuple-keyed namespace type-safe and avoids
            # allowing a malformed claim to address the global map.
            shard_name = claim.shard
            if shard_name is None:  # pragma: no cover - guarded by ``local``
                return
            current = self._local_claims.get((shard_name, claim.sample_id))
            if current is None:
                current = self._load_active_claim(
                    claim.sample_id,
                    local=True,
                    shard=shard_name,
                )
        else:
            current = self._claims.get(claim.sample_id)
            if current is None:
                current = self._load_active_claim(claim.sample_id)
        if current is None or current.token != claim.token:
            return
        event: dict[str, object] = {
            "op": "release",
            "sample_id": claim.sample_id,
            "token": claim.token,
        }
        if claim.shard is not None:
            event["shard"] = claim.shard
        self._append_claim_event_unlocked(event)

    def _refresh_unlocked(
        self,
        *,
        assume_locked: bool = False,
        blocking: bool = True,
    ) -> bool:
        if type(assume_locked) is not bool:
            raise TypeError("assume_locked must be a boolean.")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        snapshots: list[tuple[Path, StatFingerprint]] = []
        for shard in _bounded_artifact_paths(
            self.path,
            "costs.rank-*.jsonl",
            label="cost shard listing",
        ):
            fingerprint = _file_state(shard)
            if fingerprint is not None:
                snapshots.append((shard, fingerprint))
        snapshot_by_shard = dict(snapshots)
        changed = any(
            shard not in snapshot_by_shard
            or previous.offset != snapshot_by_shard[shard][2]
            or not _same_file_version(previous.fingerprint, snapshot_by_shard[shard])
            for shard, previous in self._shard_state.items()
        )
        changed = changed or any(
            shard not in self._shard_state for shard in snapshot_by_shard
        )
        if not changed:
            self._unindexed_shards.clear()
            return False
        # A foreground planner must never turn a changed/legacy log into a
        # synchronous replay.  The SQLite index is still a safe point lookup;
        # an explicit blocking maintenance/read call can advance the cursor
        # below when the append-only log has not been indexed yet.
        if not blocking:
            self._unindexed_shards = {
                shard
                for shard, previous in self._shard_state.items()
                if shard not in snapshot_by_shard
                or previous.offset != snapshot_by_shard[shard][2]
                or not _same_file_version(
                    previous.fingerprint, snapshot_by_shard[shard]
                )
            }
            self._unindexed_shards.update(
                shard for shard in snapshot_by_shard if shard not in self._shard_state
            )
            return True

        # Another process may already have imported the changed suffix into
        # the shared index while this instance retained an older local cursor.
        self._load_shard_states()
        # Recheck each file while holding only its rank-local append lock. This
        # lets rank 0 and rank 1 refresh concurrently; SQLite serializes only
        # the short index transactions performed by _read_shard().
        snapshots = []
        for shard in _bounded_artifact_paths(
            self.path,
            "costs.rank-*.jsonl",
            label="cost shard listing",
        ):
            fingerprint = _file_state(shard)
            if fingerprint is not None:
                snapshots.append((shard, fingerprint))
        snapshot_by_shard = dict(snapshots)
        for shard in tuple(self._shard_state):
            if shard not in snapshot_by_shard:
                # A replace/delete can make a shard disappear briefly. Take
                # its lock and recheck before deleting the durable index.
                with self._shard_lock(shard, blocking=True):
                    if _file_state(shard) is None:
                        self._delete_shard_index(shard)
                        self._shard_state.pop(shard, None)
                    else:
                        fingerprint = _file_state(shard)
                        if fingerprint is not None:
                            snapshots.append((shard, fingerprint))
                            snapshot_by_shard[shard] = fingerprint

        for shard, fingerprint in snapshots:
            lock_context = (
                nullcontext()
                if assume_locked
                else self._shard_lock(shard, blocking=True)
            )
            with lock_context:
                current_fingerprint = _file_state(shard)
                if current_fingerprint is None:
                    continue
                fingerprint = current_fingerprint
                previous = self._shard_state.get(shard)
                if previous is not None and _requires_shard_reload(
                    previous,
                    fingerprint,
                    path=shard,
                ):
                    self._delete_shard_index(shard)
                    self._shard_state.pop(shard, None)
                    self._index.commit()

                previous = self._shard_state.get(shard)
                if (
                    previous is not None
                    and previous.offset == fingerprint[2]
                    and _same_file_version(previous.fingerprint, fingerprint)
                ):
                    continue
                self._read_shard(
                    shard,
                    fingerprint=fingerprint,
                    offset=0 if previous is None else previous.offset,
                    line_number=0 if previous is None else previous.line_number,
                )
        self._index.commit()
        # Keep a conservative dirty set for a growing/incomplete file or a
        # writer that committed its log before its cursor transaction. A
        # nonblocking publisher must quarantine itself until maintenance has
        # indexed that suffix; extra direct computation is safe and bounded.
        current_snapshots: list[tuple[Path, StatFingerprint]] = []
        for shard in _bounded_artifact_paths(
            self.path,
            "costs.rank-*.jsonl",
            label="cost shard listing",
        ):
            fingerprint = _file_state(shard)
            if fingerprint is not None:
                current_snapshots.append((shard, fingerprint))
        current_by_shard = dict(current_snapshots)
        self._unindexed_shards = {
            shard
            for shard, state in self._shard_state.items()
            if shard not in current_by_shard
            or state.offset != current_by_shard[shard][2]
            or not _same_file_version(state.fingerprint, current_by_shard[shard])
        }
        self._unindexed_shards.update(
            shard for shard in current_by_shard if shard not in self._shard_state
        )
        self._revision += 1
        return bool(self._unindexed_shards)

    def _refresh_claims_unlocked(
        self,
        *,
        assume_locked: bool = False,
        blocking: bool = True,
    ) -> None:
        if type(assume_locked) is not bool:
            raise TypeError("assume_locked must be a boolean.")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        fingerprint = _file_state(self._claims_path)
        previous = self._claims_state
        changed = (
            previous is not None or bool(self._claims) or bool(self._local_claims)
            if fingerprint is None
            else previous is None
            or previous.offset != fingerprint[2]
            or not _same_file_version(previous.fingerprint, fingerprint)
        )
        if not changed:
            return
        if not blocking:
            # New writers update ``active_claims`` in the same short SQLite
            # transaction as the claim-log append.  Do not replay or select
            # the whole claim table on a planner thread; callers that need a
            # claim use ``_load_active_claim(sample_id)`` under the claim
            # lock.  Refreshing the durable cursor here is a single-row
            # operation and is useful to a later append path.
            self._claims_state = self._load_claim_cursor()
            return
        if not assume_locked:
            with self._claims_lock(blocking=True):
                self._refresh_claims_unlocked(
                    assume_locked=True,
                    blocking=True,
                )
            return

        # Reuse a cursor and active-claim set advanced by another process.
        self._load_claim_state()
        fingerprint = _file_state(self._claims_path)
        previous = self._claims_state
        if fingerprint is None:
            if previous is not None or self._claims or self._local_claims:
                self._clear_claim_index()
                self._index.commit()
            return
        if previous is not None:
            if previous.offset == fingerprint[2] and _same_file_version(
                previous.fingerprint, fingerprint
            ):
                return
            if _requires_shard_reload(
                previous,
                fingerprint,
                path=self._claims_path,
            ):
                self._clear_claim_index()
                self._index.commit()
                previous = None
        self._read_claims(
            fingerprint=fingerprint,
            offset=0 if previous is None else previous.offset,
            line_number=0 if previous is None else previous.line_number,
        )

    def _read_claims(
        self,
        *,
        fingerprint: StatFingerprint,
        offset: int,
        line_number: int,
    ) -> None:
        try:
            with self._claims_path.open("rb") as handle:
                handle.seek(offset)
                consumed = offset
                pending = 0
                pending_claim_keys: set[tuple[str | None, str]] = set()
                transaction_open = False

                def commit_chunk() -> None:
                    nonlocal fingerprint, pending, transaction_open
                    current_fingerprint = _file_state(self._claims_path)
                    if (
                        current_fingerprint is not None
                        and current_fingerprint[2] == consumed
                    ):
                        fingerprint = current_fingerprint
                    state = _ClaimState(
                        fingerprint=fingerprint,
                        offset=consumed,
                        line_number=line_number,
                    )
                    self._save_claim_state(state)
                    self._index.commit()
                    self._claims_state = state
                    pending = 0
                    pending_claim_keys.clear()
                    transaction_open = False

                try:
                    while True:
                        raw_line = _bounded_jsonl_line(
                            handle,
                            self._claims_path,
                            line_number=line_number + 1,
                        )
                        if not raw_line:
                            break
                        if not raw_line.endswith(b"\n"):
                            break
                        consumed = handle.tell()
                        line_number += 1
                        raw_line = raw_line[:-1]
                        if not raw_line:
                            continue
                        line = raw_line.decode("utf-8")
                        try:
                            event = json.loads(line, parse_int=_bounded_json_int)
                        except json.JSONDecodeError as error:
                            raise ValueError(
                                "invalid cost claim row: "
                                f"{self._claims_path}:{line_number}"
                            ) from error
                        if not transaction_open:
                            self._index.execute("BEGIN")
                            transaction_open = True
                        if isinstance(event, Mapping):
                            sample_id = event.get("sample_id")
                            if isinstance(sample_id, str) and sample_id:
                                sample_id = _nonempty_string(
                                    sample_id,
                                    "sample_id",
                                )
                                raw_shard = event.get("shard")
                                shard_name = (
                                    None
                                    if raw_shard is None
                                    else self._claim_shard_name(raw_shard)
                                )
                                pending_claim_keys.add((shard_name, sample_id))
                        self._apply_claim_event(event, line_number=line_number)
                        pending += 1
                        if pending >= _INDEX_BATCH_ROWS:
                            commit_chunk()
                    if not transaction_open:
                        self._index.execute("BEGIN")
                        transaction_open = True
                    commit_chunk()
                except BaseException:
                    if transaction_open or self._index.in_transaction:
                        try:
                            self._index.rollback()
                        except BaseException:
                            pass
                    # ``_apply_claim_event`` updates the in-memory claim map
                    # before SQLite writes. Restore only samples touched by
                    # the rolled-back chunk; reloading the whole active-claim
                    # table here would turn an error path into another large
                    # foreground scan and could mask the original exception.
                    for shard_name, sample_id in tuple(pending_claim_keys):
                        try:
                            self._load_active_claim(
                                sample_id,
                                local=shard_name is not None,
                                shard=shard_name,
                            )
                        except BaseException:
                            pass
                    raise
        except FileNotFoundError:
            return

    def _apply_claim_event(self, event: object, *, line_number: int) -> None:
        if not isinstance(event, Mapping):
            raise TypeError(
                f"cost claim row must be an object: {self._claims_path}:{line_number}"
            )
        operation = event.get("op")
        sample_id = _nonempty_string(event.get("sample_id"), "sample_id")
        token = _nonempty_string(event.get("token"), "claim token")
        raw_shard = event.get("shard")
        if raw_shard is None:
            shard_name: str | None = None
        else:
            shard_name = self._claim_shard_name(raw_shard)
        if operation == "claim":
            expires_at = _finite_positive_float(
                event.get("expires_at"), "claim expires_at"
            )
            claim = _CostClaim(sample_id, token, expires_at, shard_name)
            if shard_name is None:
                self._cache_active_claim(claim)
                self._index.execute(
                    """
                    INSERT INTO active_claims(sample_id, token, expires_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(sample_id) DO UPDATE SET
                        token = excluded.token,
                        expires_at = excluded.expires_at
                    """,
                    (claim.sample_id, claim.token, claim.expires_at),
                )
            else:
                self._cache_active_claim(claim)
                self._index.execute(
                    """
                    INSERT INTO local_active_claims(shard, sample_id, token, expires_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(shard, sample_id) DO UPDATE SET
                        token = excluded.token,
                        expires_at = excluded.expires_at
                    """,
                    (shard_name, claim.sample_id, claim.token, claim.expires_at),
                )
            return
        if operation == "renew":
            expires_at = _finite_positive_float(
                event.get("expires_at"), "claim expires_at"
            )
            if shard_name is None:
                current = self._claims.get(sample_id)
                if current is None:
                    # The in-process cache is intentionally bounded.  Recover
                    # an evicted claim from the indexed primary key before
                    # deciding whether this renewal is owned by the token.
                    current = self._load_active_claim(sample_id)
                if current is not None and current.token == token:
                    renewed = _CostClaim(sample_id, token, expires_at)
                    self._cache_active_claim(renewed)
                    self._index.execute(
                        """
                        UPDATE active_claims
                        SET expires_at = ?
                        WHERE sample_id = ? AND token = ?
                        """,
                        (expires_at, sample_id, token),
                    )
            else:
                current = self._local_claims.get((shard_name, sample_id))
                if current is None:
                    current = self._load_active_claim(
                        sample_id,
                        local=True,
                        shard=shard_name,
                    )
                if current is not None and current.token == token:
                    renewed = _CostClaim(sample_id, token, expires_at, shard_name)
                    self._cache_active_claim(renewed)
                    self._index.execute(
                        """
                        UPDATE local_active_claims
                        SET expires_at = ?
                        WHERE shard = ? AND sample_id = ? AND token = ?
                        """,
                        (expires_at, shard_name, sample_id, token),
                    )
            return
        if operation == "release":
            if shard_name is None:
                current = self._claims.get(sample_id)
                if current is None:
                    current = self._load_active_claim(sample_id)
            else:
                current = self._local_claims.get((shard_name, sample_id))
                if current is None:
                    current = self._load_active_claim(
                        sample_id,
                        local=True,
                        shard=shard_name,
                    )
            if current is not None and current.token == token:
                if shard_name is None:
                    self._claims.pop(sample_id, None)
                    self._index.execute(
                        "DELETE FROM active_claims WHERE sample_id = ? AND token = ?",
                        (sample_id, token),
                    )
                else:
                    self._local_claims.pop((shard_name, sample_id), None)
                    self._index.execute(
                        """
                        DELETE FROM local_active_claims
                        WHERE shard = ? AND sample_id = ? AND token = ?
                        """,
                        (shard_name, sample_id, token),
                    )
            return
        raise ValueError(
            f"invalid cost claim operation at {self._claims_path}:{line_number}"
        )

    def _read_shard(
        self,
        shard: Path,
        *,
        fingerprint: StatFingerprint,
        offset: int,
        line_number: int,
    ) -> None:
        """Read complete JSONL rows from ``offset`` to the current EOF."""

        try:
            with shard.open("rb") as handle:
                handle.seek(offset)
                consumed = offset
                pending = 0
                transaction_open = False

                def commit_chunk() -> None:
                    nonlocal fingerprint, pending, transaction_open
                    current_fingerprint = _file_state(shard)
                    if (
                        current_fingerprint is not None
                        and current_fingerprint[2] == consumed
                    ):
                        fingerprint = current_fingerprint
                    state = _ShardState(
                        fingerprint=fingerprint,
                        offset=consumed,
                        line_number=line_number,
                    )
                    self._save_shard_state(shard, state)
                    self._index.commit()
                    self._shard_state[shard] = state
                    pending = 0
                    transaction_open = False

                try:
                    while True:
                        raw_line = _bounded_jsonl_line(
                            handle,
                            shard,
                            line_number=line_number + 1,
                        )
                        if not raw_line:
                            break
                        if not raw_line.endswith(b"\n"):
                            break
                        consumed = handle.tell()
                        line_number += 1
                        raw_line = raw_line[:-1]
                        if not raw_line:
                            continue
                        line = raw_line.decode("utf-8")
                        try:
                            row = json.loads(line, parse_int=_bounded_json_int)
                        except json.JSONDecodeError as error:
                            raise ValueError(
                                f"invalid cost manifest row: {shard}:{line_number}"
                            ) from error
                        if not isinstance(row, Mapping):
                            raise TypeError(
                                "cost manifest row must be an object: "
                                f"{shard}:{line_number}"
                            )
                        sample_id = _nonempty_string(row.get("sample_id"), "sample_id")
                        cost = _positive_int(row.get("cost"), "cost")
                        if not transaction_open:
                            self._index.execute("BEGIN")
                            transaction_open = True
                        self._index_row(sample_id, shard, cost)
                        pending += 1
                        if pending >= _INDEX_BATCH_ROWS:
                            commit_chunk()
                    if not transaction_open:
                        self._index.execute("BEGIN")
                        transaction_open = True
                    commit_chunk()
                except BaseException:
                    if transaction_open or self._index.in_transaction:
                        try:
                            self._index.rollback()
                        except BaseException:
                            pass
                    raise
        except FileNotFoundError:
            return


class CostReader:
    """Read-only view over durable costs and an optional producer session.

    A reader performs bounded point lookups and condition/poll waits only.  It
    never owns a row callback, claims a sample, starts a producer, or changes
    epoch ordering.  A producer may live in another process; in that case the
    reader simply polls the shared SQLite sidecar until the requested deadline.
    """

    def __init__(
        self,
        manifest: CostManifest,
        sample_id: Callable[[int], str],
        *,
        producer: CostProducer | None = None,
        scope: LocalShardScope | None = None,
        identity: CostIdentity | CostContext | None = None,
        wait_timeout: float = _DEFAULT_WAIT_TIMEOUT,
        poll_interval: float = 0.05,
    ) -> None:
        if not isinstance(manifest, CostManifest):
            raise TypeError("manifest must be a CostManifest.")
        if not callable(sample_id):
            raise TypeError("sample_id must be callable.")
        if producer is not None and not isinstance(producer, CostProducer):
            raise TypeError("producer must be a CostProducer or None.")
        if scope is not None and not isinstance(scope, LocalShardScope):
            raise TypeError("scope must be a LocalShardScope or None.")
        # A reader's scope selects the rank-local manifest namespace.  Do this
        # check at construction time as well as in ``declare_scope`` so a
        # caller cannot accidentally pair rank ``r``'s bounds with another
        # rank's manifest shard and wait on an impossible publication.
        if scope is not None and scope.rank_id != manifest.rank:
            raise CostScopeError(
                "cost reader scope rank does not match manifest rank: "
                f"scope_rank={scope.rank_id}, manifest_rank={manifest.rank}."
            )
        if identity is not None and not isinstance(
            identity, (CostIdentity, CostContext)
        ):
            raise TypeError("identity must be CostIdentity, CostContext, or None.")
        producer_scope: LocalShardScope | None = None
        producer_identity: CostIdentity | CostContext | None = None
        if producer is not None:
            if producer.manifest.path.resolve() != manifest.path.resolve():
                raise CostScopeError(
                    "cost reader producer and manifest must use the same path."
                )
            if producer.manifest.rank != manifest.rank:
                raise CostScopeError(
                    "cost reader producer rank does not match manifest rank: "
                    f"producer_rank={producer.manifest.rank}, "
                    f"manifest_rank={manifest.rank}."
                )
            producer_scope = producer.scope
            if producer_scope is None:
                producer_scope = producer._initial_scope
            if producer_scope is not None:
                if producer_scope.rank_id != manifest.rank:
                    raise CostScopeError(
                        "cost reader producer scope rank does not match manifest rank: "
                        f"scope_rank={producer_scope.rank_id}, "
                        f"manifest_rank={manifest.rank}."
                    )
                if scope is not None and producer_scope.digest != scope.digest:
                    raise CostScopeError(
                        "cost reader producer and reader scopes must have the "
                        "same scope_digest."
                    )
            producer_identity = producer.identity or producer._initial_identity
            if identity is not None and producer_identity is not None:
                _assert_identity_match(
                    identity,
                    producer_identity,
                    scope=(scope if scope is not None else producer_scope),
                    label="cost reader identity",
                )
            if identity is None:
                identity = producer_identity
        effective_scope = scope if scope is not None else producer_scope
        if effective_scope is not None:
            # This is a read-only validation.  It accepts a not-yet-started
            # producer (no identity file yet), but rejects a persisted row
            # universe whose rank-local declaration belongs to another scope.
            identity = manifest._validate_scope_identity(effective_scope, identity)
        elif identity is not None:
            # Validate an explicitly supplied identity even for a legacy
            # manifest-wide reader.  Without this check a mismatched identity
            # would be ignored until a cached hit happened to be returned.
            manifest._validate_identity_context(
                identity,
                label="requested cost identity",
            )
        else:
            # A context-only opener may have loaded a persisted rank identity;
            # validate its root context/rank before exposing global lookup.
            persisted = manifest.identity
            if isinstance(persisted, CostIdentity):
                manifest._validate_identity_context(
                    persisted,
                    label="persisted cost identity",
                )
        self.manifest = manifest
        self.sample_id = sample_id
        self.producer = producer
        # ``producer.scope`` is intentionally ``None`` until ``start`` has
        # published the selected scope.  A producer can nevertheless carry a
        # deferred ``_initial_scope``; dropping that declaration here would
        # make this reader select the manifest-wide lookup namespace and could
        # satisfy a cache miss with another rank's row.  Preserve the same
        # effective scope used by the validation above.
        producer_scope = None if producer is None else producer.scope
        if producer is not None and producer_scope is None:
            producer_scope = producer._initial_scope
        self.scope = scope if scope is not None else producer_scope
        self.identity = identity
        self.wait_timeout = positive_float("wait_timeout", wait_timeout)
        self.poll_interval = positive_float("poll_interval", poll_interval)
        # Persisted rank identity is a startup handshake.  Once one read has
        # validated it successfully, avoid re-reading the identity JSON for
        # every point lookup; marker validation remains per-session below.
        self._persisted_identity_validated = bool(
            self.scope is None or isinstance(manifest.identity, CostIdentity)
        )
        self._lock = threading.RLock()
        self._closed = False
        # A reader can be closed while another thread is blocked in ``get``.
        # Use an event rather than relying solely on the producer condition so
        # closing the view wakes that wait promptly without stopping the
        # externally-owned producer.
        self._closed_event = threading.Event()
        self._wait_count = 0
        self._wait_total_seconds = 0.0
        self._last_wait_seconds = 0.0
        self._request_count = 0
        self._immediate_hit_count = 0
        self._waited_miss_count = 0
        self._max_wait_seconds = 0.0
        self._first_wait_request: int | None = None
        self._first_immediate_hit_request: int | None = None
        self._wait_events: deque[CostReaderWaitEvent] = deque(
            maxlen=_READER_WAIT_EVENT_CAPACITY
        )
        self._wait_events_dropped = 0
        self._steady_state_warning_emitted = False
        self._consumer_watermark = -1
        self._epoch = -1
        self._order_id: str | None = None
        self._seed: int | None = None
        if producer is not None:
            producer._register_reader(self)

    def declare_scope(
        self,
        scope: LocalShardScope,
        *,
        identity: CostIdentity | CostContext | None = None,
    ) -> None:
        """Declare (or verify) the immutable rank-local read scope.

        This is a consistency handshake, not a production request.  It is
        safe to call once per epoch; repeated declarations must be identical
        and therefore cannot accidentally retarget a reader at another rank's
        shard.
        """

        self._validate_open()
        if not isinstance(scope, LocalShardScope):
            raise TypeError("scope must be a LocalShardScope.")
        if scope.rank_id != self.manifest.rank:
            raise CostScopeError(
                "cost reader scope rank does not match manifest rank: "
                f"scope_rank={scope.rank_id}, manifest_rank={self.manifest.rank}."
            )
        if identity is not None and not isinstance(
            identity, (CostIdentity, CostContext)
        ):
            raise TypeError("identity must be CostIdentity, CostContext, or None.")
        # ``declare_scope`` may be the first handshake on a reader created
        # before ``CostProducer.start``.  If the producer already carries an
        # initial/deferred scope, reject a different declaration now instead
        # of allowing the reader to wait forever on indexes that producer will
        # never publish.
        producer = self.producer
        producer_lock = nullcontext() if producer is None else producer._lock
        # Scope declarations and producer startup use the same producer ->
        # reader lock order. This makes a deferred reader either adopt the
        # final started scope or fail immediately on a conflicting declaration.
        with producer_lock:
            producer_scope: LocalShardScope | None = None
            producer_identity: CostIdentity | CostContext | None = None
            if producer is not None:
                producer_scope = producer._scope
                if producer_scope is None and producer._phase is CostProducerPhase.IDLE:
                    producer_scope = producer._initial_scope
                if producer_scope is not None and producer_scope.digest != scope.digest:
                    raise CostScopeError(
                        "cost reader scope does not match the attached producer "
                        "scope_digest."
                    )
                producer_identity = producer._identity
                if (
                    producer_identity is None
                    and producer._phase is CostProducerPhase.IDLE
                ):
                    producer_identity = producer._initial_identity
            with self._lock:
                if self._closed:
                    raise RuntimeError("CostReader is closed.")
                declared_scope = self.scope
                declared_identity = self.identity
                if declared_scope is not None and declared_scope.digest != scope.digest:
                    raise CostScopeError(
                        "cost reader scope cannot change after declaration."
                    )
                if identity is not None and declared_identity is not None:
                    _assert_identity_match(
                        identity,
                        declared_identity,
                        scope=scope,
                        label="cost reader identity declaration",
                    )
                selected_identity = identity
                if selected_identity is None:
                    selected_identity = declared_identity
                if selected_identity is None:
                    selected_identity = producer_identity
                if selected_identity is not None and producer_identity is not None:
                    _assert_identity_match(
                        selected_identity,
                        producer_identity,
                        scope=scope,
                        label="cost reader identity",
                    )
                validated_identity = self.manifest._validate_scope_identity(
                    scope,
                    selected_identity,
                )
                self.scope = scope
                self._persisted_identity_validated = False
                self.identity = validated_identity

    def _validate_open(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("CostReader is closed.")

    def _validate_index(self, index: int) -> int:
        resolved = _non_negative_int(index, "index")
        # A reader can be obtained before ``CostProducer.start``. Synchronize
        # its deferred declaration under producer -> reader locks before every
        # lookup, so a start racing the first read cannot leave this operation
        # on the manifest-wide namespace.
        self._sync_producer_declaration()
        # Snapshot the immutable scope once. ``declare_scope`` may run
        # concurrently with a detached reader; choosing bounds and namespace
        # from one reader-lock snapshot prevents a local/global mix. Membership
        # uses the scope's shared binary-search/set representation rather than
        # copying an O(N) frozenset into every reader.
        with self._lock:
            declared_scope = self.scope
            producer = self.producer
        if producer is not None and declared_scope is None:
            # A reader attached to an explicit producer must never fall back
            # to the manifest-wide namespace while that producer is still
            # waiting for its rank-local scope.  Another rank may already
            # have published the same sample_id there, and serving that row
            # would silently mix shards.  The producer can still be started
            # later with ``start(scope=...)``; the next lookup will adopt the
            # declaration through ``_sync_producer_declaration``.
            raise CostScopeError(
                "producer-bound cost reader has no declared rank-local scope; "
                "start the producer with a LocalShardScope before reading."
            )
        if declared_scope is not None and resolved not in declared_scope:
            raise CostScopeError(
                "cost index is outside the declared rank-local scope: "
                f"index={resolved}, rank={self.manifest.rank}, "
                f"scope_digest={declared_scope.digest}."
            )
        return resolved

    def _scope_position(self, index: int) -> int | None:
        """Return the canonical cursor position without adding an O(N) index."""

        with self._lock:
            scope = self.scope
        if scope is None or not scope._strictly_increasing:
            return None
        position = bisect_left(scope.indexes, index)
        if position >= len(scope) or scope.indexes[position] != index:
            return None
        return position

    def _sync_producer_declaration(self) -> CostProducer | None:
        """Adopt a producer's final scope/identity under the canonical lock order."""

        with self._lock:
            producer = self.producer
        if producer is None:
            return None
        with producer._lock:
            with self._lock:
                if self._closed:
                    raise RuntimeError("CostReader is closed.")
                # A source attachment may have rebound this reader while we
                # waited for the producer lock. The new binding will be
                # synchronized by its own handshake; use the current pointer
                # for this read rather than applying stale state.
                if self.producer is not producer:
                    return self.producer
                current_scope = producer._scope
                if current_scope is None and producer._phase is CostProducerPhase.IDLE:
                    current_scope = producer._initial_scope
                if current_scope is None:
                    return producer
                declared_scope = self.scope
                if declared_scope is not None:
                    if (
                        current_scope.rank_id != declared_scope.rank_id
                        or current_scope.world_size != declared_scope.world_size
                        or current_scope.digest != declared_scope.digest
                    ):
                        raise CostScopeError(
                            "cost reader producer scope does not match its "
                            "declared scope: "
                            f"reader_scope_digest={declared_scope.digest}, "
                            f"producer_scope_digest={current_scope.digest}."
                        )
                current_identity = producer._identity
                if (
                    current_identity is None
                    and producer._phase is CostProducerPhase.IDLE
                ):
                    current_identity = producer._initial_identity
                if current_identity is not None and self.identity is not None:
                    _assert_identity_match(
                        self.identity,
                        current_identity,
                        scope=current_scope,
                        label="cost reader and producer identities",
                    )
                validated_identity = self.manifest._validate_scope_identity(
                    current_scope,
                    current_identity if current_identity is not None else self.identity,
                )
                if self.scope is None:
                    self.scope = current_scope
                    self._persisted_identity_validated = False
                if self.identity is None and validated_identity is not None:
                    self.identity = validated_identity
                return producer

    def _sample_id(self, index: int) -> str:
        return _nonempty_string(self.sample_id(index), "sample_id")

    def _identity_ready_for_read(
        self,
        producer_status: CostProducerStatus | None,
    ) -> bool:
        """Ensure a scoped reader never serves rows without its identity.

        A rank shard can outlive the process that produced it.  Looking up a
        row before the per-rank identity file is present would therefore make
        a context-only/legacy row look valid and silently reuse data from an
        unrelated scope.  The producer writes the identity before entering
        ``STARTING``; while that startup write is still in flight we simply
        poll.  Detached readers have no safe way to establish ownership and
        fail explicitly instead of serving a stale hit.
        """

        with self._lock:
            if self._persisted_identity_validated:
                return True
            scope = self.scope
        if scope is None:
            return True
        with self._lock:
            if self._persisted_identity_validated:
                return True
        persisted = self.manifest._read_identity_file()
        if persisted is None:
            # An attached producer may be created before ``start`` and an
            # external producer may be launched after this reader.  In both
            # cases the identity file is the readiness handshake.  Returning
            # False keeps ``try_get`` non-blocking and makes ``get`` poll
            # until the bounded deadline; importantly, a legacy row is never
            # served merely because its sample ID happens to match.
            del producer_status
            return False
        # Validate every persisted field, including cost implementation
        # versions projected into the root context.  Do not rely solely on
        # the identity object captured at reader construction: another
        # process may have started the producer after this reader was made.
        validated = self.manifest._validate_scope_identity(
            scope,
            self.identity,
            require_persisted=True,
            persisted_identity=persisted,
        )
        if validated is not None:
            with self._lock:
                self.identity = validated
                self._persisted_identity_validated = True
        return True

    def _lookup_method(self) -> Callable[..., Any]:
        """Select the rank-local or legacy manifest lookup namespace."""

        with self._lock:
            scoped = self.scope is not None
        return self.manifest._lookup_local if scoped else self.manifest._lookup

    def _failure_lookup_method(self) -> Callable[..., Any]:
        """Select the rank-local or legacy failure namespace."""

        with self._lock:
            scoped = self.scope is not None
        return (
            self.manifest._lookup_failure_local
            if scoped
            else self.manifest._lookup_failure
        )

    def _lookup_cached(
        self,
        sample_id: str,
        producer_status: CostProducerStatus | None,
    ) -> tuple[int | None, bool]:
        """Atomically choose the reader namespace and perform one lookup."""

        with self._lock:
            if self._closed:
                raise RuntimeError("CostReader is closed.")
            identity_ready = self._identity_ready_for_read(producer_status)
            if not identity_ready:
                return None, False
            method = (
                self.manifest._lookup_local
                if self.scope is not None
                else self.manifest._lookup
            )
            try:
                value = _manifest_call(
                    lambda: _call_manifest_method(
                        method,
                        sample_id,
                        blocking=False,
                    )
                )
            except _CostManifestBusy:
                return None, True
            return value, True

    def _producer_snapshot(
        self,
    ) -> tuple[CostProducer | None, int | None]:
        """Capture the attached producer and its change generation together.

        Producer binding follows the producer -> reader lock order.  Read the
        pointer first, then acquire that producer's condition and recheck the
        pointer under the same order so a concurrent attachment cannot pair a
        generation from one producer with a different producer handle.
        """

        while True:
            with self._lock:
                producer = self.producer
            if producer is None:
                return None, None
            with producer._condition:
                with self._lock:
                    if self.producer is producer:
                        return producer, producer._change_generation

    def _binding_snapshot(self) -> tuple[CostProducer | None, str | None]:
        """Capture the producer and rank-local namespace used by one lookup.

        Reader binding is committed while holding ``self._lock``.  Taking the
        producer pointer and scope digest in the same critical section keeps a
        batch probe from pairing a pre-attachment producer with a post-
        attachment namespace (or vice versa).
        """

        with self._lock:
            scope = self.scope
            return (
                self.producer,
                None if scope is None else scope.digest,
            )

    def _binding_matches(
        self,
        producer: CostProducer | None,
        scope_digest: str | None,
    ) -> bool:
        """Return whether a lookup snapshot still describes this reader."""

        with self._lock:
            return self._binding_matches_locked(producer, scope_digest)

    def _binding_matches_locked(
        self,
        producer: CostProducer | None,
        scope_digest: str | None,
    ) -> bool:
        """Check a binding snapshot while ``self._lock`` is already held."""

        scope = self.scope
        return self.producer is producer and (
            (scope is None and scope_digest is None)
            or (scope is not None and scope.digest == scope_digest)
        )

    def try_get(self, index: int) -> int | None:
        """Return a published cost immediately, or ``None`` on a miss."""

        self._validate_open()
        resolved = self._validate_index(index)
        producer = self.producer
        producer_status = None if producer is None else producer.status()
        sample_id = self._sample_id(resolved)
        value, identity_ready = self._lookup_cached(sample_id, producer_status)
        if not identity_ready:
            return None
        if value is not None:
            self._record_request(waited=False, elapsed=0.0)
            return value
        failure = self._lookup_failure(sample_id)
        if failure is not None:
            raise CostProductionError.from_failure(failure)
        detached_result = self._check_detached_session(resolved, sample_id)
        if type(detached_result) is int:
            self._record_request(waited=False, elapsed=0.0)
            return detached_result
        return None

    def get(
        self,
        index: int,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
        # ``wait_for`` uses these private hints after a successful batched
        # lookup has already established that this index was absent.  Keeping
        # the hint on the original implementation preserves the public
        # ``get`` signature for callers that replace/override it, while
        # closing the publication race between the batch probe and this
        # point-query.
        _initial_miss: bool = False,
        _initial_miss_producer_status: CostProducerStatus | None = None,
        _initial_miss_scope_position: int | None = None,
    ) -> int:
        """Return a durable cost, waiting only up to ``timeout`` seconds."""

        if cancel_event is not None and not isinstance(cancel_event, threading.Event):
            raise TypeError("cancel_event must be a threading.Event or None.")
        if type(_initial_miss) is not bool:
            raise TypeError("_initial_miss must be a boolean.")
        self._validate_open()
        resolved = self._validate_index(index)
        sample_id = self._sample_id(resolved)
        wait_timeout = self.wait_timeout if timeout is None else _timeout(timeout)
        deadline = time.monotonic() + wait_timeout
        started = time.monotonic()
        waited = _initial_miss
        miss_producer_status: CostProducerStatus | None = (
            _initial_miss_producer_status if _initial_miss else None
        )
        miss_scope_position: int | None = (
            _initial_miss_scope_position if _initial_miss else None
        )
        # A successful batch lookup has already taken the first miss snapshot.
        # Do not overwrite it with a post-publication hit's producer status.
        miss_snapshot_taken = _initial_miss
        wait_warning_emitted = False
        completed_missing_since: float | None = None
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise CostProducerCancelled("cost reader wait was cancelled")
            self._validate_open()
            producer, producer_generation = self._producer_snapshot()
            # Capture the producer generation before taking the first
            # read-side snapshot.  A publication or terminal transition can
            # happen while ``status``/the manifest lookup is in progress;
            # carrying this generation into ``_wait_once`` lets it observe
            # that notification instead of taking a full polling interval.
            producer_status = None if producer is None else producer.status()
            cached, identity_ready = self._lookup_cached(sample_id, producer_status)
            if cached is not None:
                elapsed = time.monotonic() - started
                if waited:
                    completed_status = self._record_wait(elapsed, index=resolved)
                    self._record_request(
                        waited=True,
                        elapsed=elapsed,
                        index=resolved,
                        scope_position=miss_scope_position,
                        producer_status_at_miss=miss_producer_status,
                        producer_status_at_resolve=completed_status,
                    )
                else:
                    self._record_request(waited=False, elapsed=0.0)
                return cached
            if not miss_snapshot_taken:
                miss_producer_status = producer_status
                miss_scope_position = self._scope_position(resolved)
                miss_snapshot_taken = True
            failure = None if not identity_ready else self._lookup_failure(sample_id)
            if failure is not None:
                raise CostProductionError.from_failure(failure)

            if producer is None and self.scope is not None:
                detached_result = self._check_detached_session(
                    resolved,
                    sample_id,
                    deadline=deadline,
                    cancel_event=cancel_event,
                )
                if type(detached_result) is int:
                    elapsed = time.monotonic() - started
                    if waited:
                        completed_status = self._record_wait(elapsed, index=resolved)
                        self._record_request(
                            waited=True,
                            elapsed=elapsed,
                            index=resolved,
                            scope_position=miss_scope_position,
                            producer_status_at_miss=miss_producer_status,
                            producer_status_at_resolve=completed_status,
                        )
                    else:
                        self._record_request(waited=False, elapsed=0.0)
                    return detached_result

            if producer is None and self.scope is None:
                raise RuntimeError(
                    "cost manifest miss has no producer; no explicit "
                    "CostProducer is attached; start a "
                    "rank-local whole-shard producer before reading costs."
                )
            if producer_status is not None:
                if producer_status.cancel_requested:
                    raise CostProducerCancelled(
                        "cost producer cancellation was requested while waiting "
                        f"for index={resolved}, sample_id={sample_id!r}."
                    )
                if producer_status.phase is CostProducerPhase.IDLE:
                    raise CostProducerError(
                        "cost producer has not been started while waiting for "
                        f"index={resolved}, sample_id={sample_id!r}."
                    )
                if producer_status.phase is CostProducerPhase.CANCELLED:
                    raise CostProducerCancelled(
                        "cost producer was cancelled while waiting for "
                        f"index={resolved}, sample_id={sample_id!r}."
                    )
                if producer_status.phase is CostProducerPhase.FAILED:
                    detail = producer_status.last_error
                    suffix = "" if detail is None else f": {detail.message}"
                    raise CostProducerError(
                        "cost producer failed while waiting for "
                        f"index={resolved}, sample_id={sample_id!r}{suffix}"
                    )
                if producer_status.phase is CostProducerPhase.COMPLETED:
                    # The producer marks COMPLETED only after its final
                    # publication returns.  A reader on another manifest
                    # handle may need one or two non-blocking probes for that
                    # SQLite commit to become visible; after that short grace
                    # period a missing row is a structural scope/identity
                    # error, not an indefinitely waiting cache miss.
                    if completed_missing_since is None:
                        completed_missing_since = time.monotonic()
                    elif time.monotonic() - completed_missing_since >= max(
                        2.0 * self.poll_interval, 0.05
                    ):
                        raise CostProducerError(
                            "cost producer completed without publishing or "
                            "marking the requested index: "
                            f"index={resolved}, sample_id={sample_id!r}, "
                            f"coverage={producer_status.published_count}/"
                            f"{producer_status.total_count}, "
                            f"scope_digest={producer_status.scope_digest}."
                        )
                else:
                    completed_missing_since = None
            # A slow producer must be visible while the reader is blocked,
            # including the case where no consumer watermark has been
            # reported yet (for example during the first planning window).
            # Keep this local guard so a polling loop emits at most one
            # reader-wait warning for this indexed request; the producer has a
            # separate throttle for persistent frontier lag.
            elapsed = time.monotonic() - started
            if not wait_warning_emitted:
                wait_warning_emitted = self._maybe_report_slow_wait(
                    elapsed,
                    index=resolved,
                    wait_timeout=wait_timeout,
                    producer=producer,
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                elapsed = time.monotonic() - started
                if not wait_warning_emitted:
                    wait_warning_emitted = self._maybe_report_slow_wait(
                        elapsed,
                        index=resolved,
                        wait_timeout=wait_timeout,
                        producer=producer,
                    )
                _write_cost_diagnostic(
                    write_warning,
                    "timed out waiting for a producer-published cost",
                    event="cost_wait_timeout",
                    fields={
                        "index": resolved,
                        "sample_id": sample_id,
                        "wait_seconds": elapsed,
                        "wait_timeout_seconds": wait_timeout,
                        "manifest_path": self.manifest.path,
                        "rank": self.manifest.rank,
                        "rank_id": self.manifest.rank,
                        "scope_digest": (
                            None if self.scope is None else self.scope.digest
                        ),
                        "identity_ready": identity_ready,
                        "identity_missing": (
                            self.scope is not None and not identity_ready
                        ),
                        "reader_mode": ("detached" if producer is None else "attached"),
                        "execution_scope": "background_or_foreground_reader",
                        "blocks_train_loop": None,
                        "producer_phase": (
                            None
                            if producer_status is None
                            else producer_status.phase.value
                        ),
                        "published_frontier": (
                            None
                            if producer_status is None
                            else producer_status.published_frontier
                        ),
                        "published_coverage": (
                            None
                            if producer_status is None
                            else producer_status.published_coverage
                        ),
                        "consumer_watermark": (
                            None
                            if producer_status is None
                            else producer_status.consumer_watermark
                        ),
                        "consumer_coverage": (
                            None
                            if producer_status is None
                            else producer_status.consumer_coverage
                        ),
                        "frontier_lag": (
                            None
                            if producer_status is None
                            else producer_status.frontier_lag
                        ),
                        "frontier_delta": (
                            None
                            if producer_status is None
                            else producer_status.frontier_delta
                        ),
                        "current_index": (
                            None
                            if producer_status is None
                            else producer_status.current_index
                        ),
                        "current_stage": (
                            None
                            if producer_status is None
                            else producer_status.current_stage
                        ),
                        "last_error": (
                            None
                            if producer_status is None
                            or producer_status.last_error is None
                            else producer_status.last_error.message
                        ),
                    },
                )
                raise TimeoutError(
                    "timed out waiting for a producer-published cost: "
                    f"index={resolved}, sample_id={sample_id!r}, "
                    f"wait_seconds={elapsed:.3f}."
                )
            waited = True
            self._wait_once(
                min(self.poll_interval, remaining),
                producer,
                generation=producer_generation,
                cancel_event=cancel_event,
            )

    def wait_for(
        self,
        indexes: Iterable[int],
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[int, int]:
        """Return every requested cost under one group deadline.

        The request iterable is probed through the shared bounded batch
        helper before any sample-id conversion or manifest lookup.  This
        keeps accidental/infinite caller streams from retaining an
        unbounded request set in the reader.
        """

        if cancel_event is not None and not isinstance(cancel_event, threading.Event):
            raise TypeError("cancel_event must be a threading.Event or None.")
        self._validate_open()
        if cancel_event is not None and cancel_event.is_set():
            raise CostProducerCancelled("cost reader wait was cancelled")
        wait_timeout = self.wait_timeout if timeout is None else _timeout(timeout)
        deadline = time.monotonic() + wait_timeout
        normalized = tuple(
            self._validate_index(index)
            for index in _materialize_cost_batch(
                indexes,
                label="cost reader wait_for indexes",
                limit=_MAX_COST_BATCH_ENTRIES,
            )
        )
        if len(set(normalized)) != len(normalized):
            raise ValueError("cost reader wait_for requires unique indexes.")
        if not normalized:
            return {}
        # Warm manifests are the steady-state training path. Resolve a whole
        # planning window under one lock and bounded SQL IN queries before
        # falling back to the existing per-index wait state machine. The
        # fallback keeps cold publication, terminal failures, cancellation,
        # and deadline diagnostics byte-for-byte on their established path.
        # Synchronize a deferred attachment before selecting the namespace for
        # the warm batch probe. A source may bind its producer concurrently
        # with this call; the probe must never pair a pre-bind ``local=False``
        # decision with a post-bind rank-local reader.
        self._sync_producer_declaration()
        producer, binding_scope_digest = self._binding_snapshot()
        producer_status = None if producer is None else producer.status()
        sample_ids = tuple(self._sample_id(index) for index in normalized)
        if cancel_event is not None and cancel_event.is_set():
            raise CostProducerCancelled("cost reader wait was cancelled")
        self._validate_open()
        cached: dict[str, int] = {}
        batch_lookup_succeeded = False
        # Binding is immutable after the first successful attachment, but a
        # reader can race that one transition (or a deferred scope handshake).
        # Retry the bounded batch probe once when its namespace changes while
        # SQLite is being queried; never return rows from the stale namespace.
        for _binding_attempt in range(2):
            if not self._identity_ready_for_read(producer_status):
                break
            producer, binding_scope_digest = self._binding_snapshot()
            producer_status = None if producer is None else producer.status()
            with self._lock:
                local = self.scope is not None
            try:
                cached = _manifest_call(
                    lambda: self.manifest._lookup_many(
                        sample_ids,
                        blocking=False,
                        local=local,
                    )
                )
                batch_lookup_succeeded = True
            except _CostManifestBusy:
                cached = {}
                break
            if self._binding_matches(producer, binding_scope_digest):
                break
            # The result was queried against a namespace that is no longer
            # attached to this reader.  Discard it before any hit accounting
            # or fallback use; a second attempt observes the committed bind.
            cached = {}
            batch_lookup_succeeded = False
            if _binding_attempt == 0:
                self._sync_producer_declaration()
                producer, binding_scope_digest = self._binding_snapshot()
                producer_status = None if producer is None else producer.status()
        if cancel_event is not None and cancel_event.is_set():
            raise CostProducerCancelled("cost reader wait was cancelled")
        self._validate_open()
        with self._lock:
            stable_batch = self._binding_matches_locked(
                producer, binding_scope_digest
            )
            complete_batch = len(cached) == len(sample_ids) and all(
                sample_id in cached for sample_id in sample_ids
            )
            if batch_lookup_succeeded and stable_batch and complete_batch:
                self._record_request_batch(len(normalized))
                result = {
                    index: cached[sample_id]
                    for index, sample_id in zip(normalized, sample_ids, strict=True)
                }
            else:
                result = None
        if result is not None:
            if cancel_event is not None and cancel_event.is_set():
                raise CostProducerCancelled("cost reader wait was cancelled")
            self._validate_open()
            return result
        published: dict[int, int] = {}
        for index, sample_id in zip(normalized, sample_ids, strict=True):
            with self._lock:
                stable_binding = self._binding_matches_locked(
                    producer, binding_scope_digest
                )
                value = cached.get(sample_id) if stable_binding else None
            if value is None and not stable_binding:
                # A bind that happened after the stable-probe check invalidates
                # every remaining cached value.  Point ``get`` calls below
                # re-snapshot the current producer/namespace independently.
                cached = {}
                batch_lookup_succeeded = False
            if value is not None:
                published[index] = value
                self._record_request(waited=False, elapsed=0.0)
                continue
            remaining = max(0.0, deadline - time.monotonic())
            # If the bounded batch probe completed successfully, absence from
            # its result is an observed miss even when a producer publishes the
            # row before the fallback point lookup starts.  Pass that fact to
            # the built-in implementation so telemetry remains deterministic.
            # An instance/subclass override may intentionally expose the old
            # narrower ``get`` signature; call it without private hints rather
            # than changing its dispatch contract.
            known_miss = batch_lookup_succeeded and sample_id not in cached
            get_method = self.get
            is_builtin_get = (
                getattr(get_method, "__self__", None) is self
                and getattr(get_method, "__func__", None) is CostReader.get
            )
            if known_miss and is_builtin_get:
                published[index] = get_method(
                    index,
                    timeout=remaining,
                    cancel_event=cancel_event,
                    _initial_miss=True,
                    _initial_miss_producer_status=producer_status,
                    _initial_miss_scope_position=self._scope_position(index),
                )
            else:
                published[index] = get_method(
                    index,
                    timeout=remaining,
                    cancel_event=cancel_event,
                )
        return published

    def _wait_for_cancelable(
        self,
        indexes: Iterable[int],
        *,
        timeout: float | None = None,
        cancel_event: threading.Event,
    ) -> dict[int, int]:
        """Private bucket-runtime hook for interruptible pool waits."""

        return self.wait_for(indexes, timeout=timeout, cancel_event=cancel_event)

    def report_consumed(self, watermark: int) -> None:
        """Record an optional exclusive raw-index prefix watermark.

        Only an external coordinator that can prove monotonic contiguous
        raw-index consumption should report this telemetry. The batching
        planner deliberately does not derive it from shuffled/bucketed plans.
        Sparse scopes translate the raw value to positional coverage without
        confusing an index with a row count.
        """

        self._validate_open()
        resolved = _non_negative_int(watermark, "watermark")
        with self._lock:
            if resolved > self._consumer_watermark:
                self._consumer_watermark = resolved
        producer = self.producer
        if producer is not None:
            producer._report_consumed(resolved)

    def report_consumed_indexes(self, indexes: Iterable[int]) -> None:
        """Record exact indexes consumed by shuffled or bucketed plans."""

        self._validate_open()
        self._sync_producer_declaration()
        with self._lock:
            producer = self.producer
            scope = self.scope
        # Materialize neither the caller's iterable nor the validated stream.
        # Keep an explicit iterator reference so a producer that reaches full
        # scope coverage (or a bounded rejection) can close a suspended
        # generator and release its caller-owned frame immediately.
        source_iterator: Iterator[object] | None = iter(indexes)

        def validated_indexes() -> Iterator[int]:
            nonlocal source_iterator
            active = source_iterator
            source_iterator = None
            if active is None:
                return
            try:
                for raw_index in active:
                    index = _non_negative_int(raw_index, "index")
                    if scope is not None and index not in scope:
                        raise CostScopeError(
                            "consumed indexes are outside the declared rank-local scope: "
                            f"indexes=({index!r},), scope_digest={scope.digest}."
                        )
                    yield index
            finally:
                _close_consumed_index_iterator(active)

        validated: Iterator[int] | None = validated_indexes()
        try:
            if producer is not None:
                # Keep the report stream bounded end-to-end. The producer
                # consumes this generator in fixed-size chunks and owns the
                # coverage lock; it also stops when a declared scope is full.
                producer._report_consumed_indexes(validated)
                return

            # A detached reader has no consumer state to update, but still
            # validates the stream so scope mistakes fail at the reporting
            # boundary. Use a bounded recent-index window to detect a stream
            # that repeats forever, plus a hard scan ceiling for streams whose
            # pattern keeps changing without making useful progress.
            recent: OrderedDict[int, None] = OrderedDict()
            tracked_scope: set[int] | None = None
            scope_size: int | None = None
            if scope is not None:
                scope_size = len(scope)
                if scope_size <= _MAX_CONSUMER_REPORT_SCAN_ENTRIES:
                    tracked_scope = set()
            reported = 0
            no_progress_chunks = 0
            while True:
                chunk = tuple(islice(validated, _CONSUMER_REPORT_BATCH_SIZE))
                if not chunk:
                    break
                next_reported = reported + len(chunk)
                if next_reported > _MAX_CONSUMER_REPORT_SCAN_ENTRIES:
                    _write_cost_diagnostic(
                        write_warning,
                        "detached consumed-index reporting exceeded its bounded scan limit",
                        event="cost_consumer_tracking_limit_rejected",
                        fields={
                            "reported_index_count": next_reported,
                            "scan_entry_limit": _MAX_CONSUMER_REPORT_SCAN_ENTRIES,
                            "retention_bounded": True,
                            "memory_retention_bounded": True,
                            "disk_retention_bounded": True,
                            "reader_mode": "detached",
                            "scope_digest": (
                                None if scope is None else scope.digest
                            ),
                            "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                        },
                    )
                    raise CostScopeError(
                        "detached consumed-index reporting exceeded the bounded "
                        f"scan limit of {_MAX_CONSUMER_REPORT_SCAN_ENTRIES} entries."
                    )
                if tracked_scope is not None:
                    before = len(tracked_scope)
                    tracked_scope.update(chunk)
                    progress = len(tracked_scope) - before
                    complete = len(tracked_scope) >= (scope_size or 0)
                else:
                    progress = 0
                    for index in chunk:
                        if index not in recent:
                            progress += 1
                        recent[index] = None
                        recent.move_to_end(index)
                        while len(recent) > _CONSUMER_REPORT_RECENT_ENTRIES:
                            recent.popitem(last=False)
                    complete = False
                reported = next_reported
                if progress == 0:
                    no_progress_chunks += 1
                else:
                    no_progress_chunks = 0
                if complete:
                    _write_cost_diagnostic(
                        write_info,
                        "detached consumed-index reporting stopped at complete scope coverage",
                        event="cost_consumer_tracking_scope_complete",
                        fields={
                            "reported_index_count": reported,
                            "scope_entry_count": scope_size,
                            "remaining_stream_ignored": True,
                            "retention_bounded": True,
                            "memory_retention_bounded": True,
                            "disk_retention_bounded": True,
                            "reader_mode": "detached",
                            "scope_digest": scope.digest if scope is not None else None,
                            "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                        },
                    )
                    break
                if no_progress_chunks >= _MAX_CONSUMER_REPORT_NO_PROGRESS_CHUNKS:
                    _write_cost_diagnostic(
                        write_warning,
                        "detached consumed-index reporting made no coverage progress",
                        event="cost_consumer_tracking_no_progress",
                        fields={
                            "reported_index_count": reported,
                            "no_progress_chunks": no_progress_chunks,
                            "no_progress_chunk_limit": (
                                _MAX_CONSUMER_REPORT_NO_PROGRESS_CHUNKS
                            ),
                            "report_batch_size": _CONSUMER_REPORT_BATCH_SIZE,
                            "retention_bounded": True,
                            "memory_retention_bounded": True,
                            "disk_retention_bounded": True,
                            "reader_mode": "detached",
                            "scope_digest": (
                                None if scope is None else scope.digest
                            ),
                            "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                        },
                    )
                    raise CostScopeError(
                        "detached consumed-index reporting made no coverage progress "
                        f"for {_MAX_CONSUMER_REPORT_NO_PROGRESS_CHUNKS} chunks; "
                        "stop reporting duplicate indexes."
                    )
                if len(chunk) < _CONSUMER_REPORT_BATCH_SIZE:
                    break
        finally:
            active_validated = validated
            validated = None
            if active_validated is not None:
                _close_consumed_index_iterator(active_validated)
            active_validated = None
            # If the delegated producer rejected before it ever started the
            # validation generator, that generator's ``finally`` block never
            # runs. Close the original iterator explicitly in that narrow
            # case as well; once the generator starts it clears this reference
            # and owns the close operation itself.
            active_source = source_iterator
            source_iterator = None
            _close_consumed_index_iterator(active_source)
            # Avoid retaining a caller-owned iterable through an exception
            # traceback after the bounded report has returned or failed.
            indexes = ()

    def declare_epoch(self, epoch: int, *, order_id: str, seed: int) -> None:
        """Record read-side ordering metadata without changing cost scope."""

        self._validate_open()
        resolved_epoch = _non_negative_int(epoch, "epoch")
        order_id = _nonempty_string(order_id, "order_id")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer.")
        seed = _bounded_cost_integer(seed, name="reader seed")
        with self._lock:
            if self._epoch > resolved_epoch:
                raise ValueError("cost reader epoch cannot move backwards.")
            self._epoch = resolved_epoch
            self._order_id = order_id
            self._seed = seed

    def status(self) -> CostReaderStatus:
        """Return a non-blocking reader/producer snapshot."""

        with self._lock:
            wait_count = self._wait_count
            wait_total = self._wait_total_seconds
            last_wait = self._last_wait_seconds
            request_count = self._request_count
            immediate_hit_count = self._immediate_hit_count
            waited_miss_count = self._waited_miss_count
            max_wait_seconds = self._max_wait_seconds
            first_wait_request = self._first_wait_request
            first_immediate_hit_request = self._first_immediate_hit_request
            wait_events = tuple(self._wait_events)
            wait_events_dropped = self._wait_events_dropped
            watermark = self._consumer_watermark
        producer = self.producer
        return CostReaderStatus(
            producer=None if producer is None else producer.status(),
            wait_count=wait_count,
            wait_total_seconds=wait_total,
            last_wait_seconds=last_wait,
            consumer_watermark=watermark,
            request_count=request_count,
            immediate_hit_count=immediate_hit_count,
            waited_miss_count=waited_miss_count,
            max_wait_seconds=max_wait_seconds,
            first_wait_request=first_wait_request,
            first_immediate_hit_request=first_immediate_hit_request,
            wait_events=wait_events,
            wait_events_dropped=wait_events_dropped,
        )

    def close(self) -> None:
        """Close this view without stopping an externally owned producer."""

        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._closed_event.set()
            producer = self.producer
        if producer is not None:
            producer._unregister_reader(self)

    def __getstate__(self) -> NoReturn:
        """Reject pickling a reader with process-local locks and callbacks."""

        raise TypeError(
            "CostReader is process-local and cannot be pickled; construct a "
            "fresh reader against a child-process CostManifest."
        )

    def _bind_producer(
        self,
        producer: CostProducer,
        *,
        scope: LocalShardScope | None,
        identity: CostIdentity | CostContext | None,
    ) -> None:
        """Bind an external producer to an early-created reader.

        ``ManifestCostSource.reader()`` may be called before
        ``attach_producer``.  Reusing that reader avoids leaving a caller with
        a permanently detached view while the source silently swaps in a new
        object.  The source performs the full manifest validation before this
        method is called; the lock below only closes the remaining mutation
        race with ``get``/``close`` and rechecks immutable declarations.
        """

        if not isinstance(producer, CostProducer):
            raise TypeError("producer must be a CostProducer.")
        # Keep the lock order producer -> reader.  ``CostProducer.start`` uses
        # the same order while validating attached readers, so a concurrent
        # attach cannot leave a reader half-bound after startup has committed.
        with producer._lock:
            producer_scope = producer._scope
            if producer_scope is None and producer._phase is CostProducerPhase.IDLE:
                producer_scope = producer._initial_scope
            producer_identity = producer._identity
            if producer_identity is None and producer._phase is CostProducerPhase.IDLE:
                producer_identity = producer._initial_identity
            with self._lock:
                if self._closed:
                    raise RuntimeError("CostReader is closed.")
                if self.producer is not None and self.producer is not producer:
                    raise RuntimeError(
                        "CostReader is already attached to another producer."
                    )
                selected_scope = (
                    scope
                    if scope is not None
                    else self.scope
                    if self.scope is not None
                    else producer_scope
                )
                if self.scope is not None and selected_scope is not None:
                    if self.scope.digest != selected_scope.digest:
                        raise CostScopeError(
                            "cost reader producer and reader scopes must have the "
                            "same scope_digest."
                        )
                if producer_scope is not None and selected_scope is not None:
                    if (
                        producer_scope.rank_id != selected_scope.rank_id
                        or producer_scope.world_size != selected_scope.world_size
                        or producer_scope.digest != selected_scope.digest
                    ):
                        raise CostScopeError(
                            "cost reader producer and reader scopes must have the "
                            "same rank-local scope."
                        )
                selected_identity = (
                    identity
                    if identity is not None
                    else self.identity
                    if self.identity is not None
                    else producer_identity
                )
                if self.identity is not None and selected_identity is not None:
                    _assert_identity_match(
                        self.identity,
                        selected_identity,
                        scope=selected_scope,
                        label="cost reader identities",
                    )
                if producer_identity is not None and selected_identity is not None:
                    _assert_identity_match(
                        selected_identity,
                        producer_identity,
                        scope=selected_scope,
                        label="cost reader and producer identities",
                    )
                if selected_scope is not None:
                    selected_identity = self.manifest._validate_scope_identity(
                        selected_scope,
                        selected_identity,
                    )
                elif selected_identity is not None:
                    selected_identity = self.manifest._validate_identity_context(
                        selected_identity,
                        label="cost reader and producer identity",
                    )

                old_producer = self.producer
                old_scope = self.scope
                old_identity = self.identity
                self.producer = producer
                if selected_scope is not None:
                    self.scope = selected_scope
                    self._persisted_identity_validated = False
                self.identity = selected_identity
                try:
                    producer._register_reader_locked(self)
                except BaseException:
                    self.producer = old_producer
                    self.scope = old_scope
                    self.identity = old_identity
                    raise

    def _lookup_failure(self, sample_id: str) -> CostFailure | None:
        try:
            return _manifest_call(
                lambda: _call_manifest_method(
                    self._failure_lookup_method(),
                    sample_id,
                    blocking=False,
                )
            )
        except _CostManifestBusy:
            return None

    def _check_detached_session(
        self,
        index: int,
        sample_id: str,
        *,
        deadline: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> CostProducerPhase | int | None:
        """Apply the rank-local durable session contract for a detached read.

        ``None`` means no marker has been published yet and the caller should
        continue its normal bounded wait.  A live ``STARTING``/``RUNNING``
        session is also returned so the caller can wait; all terminal phases
        raise their typed public exception here.  A positive integer is a row
        found by the final terminal-state recheck and can be returned directly.

        ``deadline`` is supplied only by the blocking ``get`` path.  A
        non-blocking ``try_get`` must never sleep while giving a replacement
        producer a chance to publish its ``STARTING`` marker.
        """

        with self._lock:
            scope = self.scope
            producer = self.producer
            declared_identity = self.identity
        if producer is not None or scope is None:
            return None
        session = self.manifest._read_producer_session()
        # A terminal transition and lease release can race the first marker
        # read. Interpret a changed atomic snapshot immediately instead of
        # classifying its older RUNNING predecessor as stale. Bound the local
        # retry: sustained producer replacement remains subject to get()'s
        # normal deadline.
        for _attempt in range(3):
            if session is None:
                return None
            snapshot, session_identity = session
            if snapshot["scope_digest"] != scope.digest:
                raise CostManifestMismatch(
                    "producer session scope_digest does not match reader scope: "
                    f"index={index}, rank={self.manifest.rank}."
                )
            # The atomic marker carries a complete identity, so this binds the
            # detached reader to the current cost universe without accepting a
            # context-only or foreign-rank row.
            validated = self.manifest._validate_scope_identity(
                scope,
                declared_identity,
                persisted_identity=session_identity,
            )
            if validated is not None:
                with self._lock:
                    self.identity = validated
                declared_identity = validated
            phase = CostProducerPhase(snapshot["phase"])
            if phase in {CostProducerPhase.STARTING, CostProducerPhase.RUNNING}:
                if self.manifest._producer_lease_active():
                    return phase
                refreshed = self.manifest._read_producer_session()
                if refreshed is not None and refreshed[0] != snapshot:
                    session = refreshed
                    continue
                # Lease acquisition is the next session's linearization point.
                # Probe it again after refreshing the marker so a replacement
                # paused before its STARTING write is treated as live.
                if self.manifest._producer_lease_active():
                    return CostProducerPhase.STARTING
                # Give a replacement one bounded scheduling interval to take
                # the lease and publish its STARTING marker.  Without this
                # grace, a detached reader can observe the old RUNNING marker
                # in the gap between the old process exit and the replacement
                # startup, turning a recoverable restart into a false stale
                # failure.  The stale-session test still fails promptly after
                # this single poll when no replacement appears.
                if deadline is None:
                    # ``try_get`` is explicitly non-blocking.  Returning a
                    # live phase makes it report a miss while allowing a
                    # subsequent blocking read to perform the grace probe.
                    return CostProducerPhase.STARTING
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    # Let the caller's normal deadline path emit its timeout
                    # diagnostic; never sleep beyond the caller's budget.
                    return CostProducerPhase.STARTING
                self._wait_once(
                    min(
                        max(self.poll_interval, _READER_CANCEL_POLL_SECONDS), remaining
                    ),
                    None,
                    cancel_event=cancel_event,
                )
                if cancel_event is not None and cancel_event.is_set():
                    raise CostProducerCancelled("cost reader wait was cancelled")
                if self._closed_event.is_set():
                    return CostProducerPhase.STARTING
                refreshed = self.manifest._read_producer_session()
                if refreshed is not None and refreshed[0] != snapshot:
                    session = refreshed
                    continue
                if self.manifest._producer_lease_active():
                    return CostProducerPhase.STARTING
                raise CostProducerError(
                    "stale producer session: rank-local producer lease is no "
                    "longer active while the session marker remains "
                    f"{phase.value}: index={index}, sample_id={sample_id!r}."
                )

            # A replacement producer may own the lease while the old terminal
            # marker is still visible. Keep the reader waiting in that window.
            if self.manifest._producer_lease_active():
                return CostProducerPhase.STARTING

            # The caller's first lookup can precede the terminal marker commit.
            # Re-probe both durable namespaces after observing terminal state;
            # a busy probe is not evidence of missing coverage.
            try:
                cached = _manifest_call(
                    lambda: _call_manifest_method(
                        self.manifest._lookup_local,
                        sample_id,
                        blocking=False,
                    )
                )
                if cached is not None:
                    return cached
                failure = _manifest_call(
                    lambda: _call_manifest_method(
                        self.manifest._lookup_failure_local,
                        sample_id,
                        blocking=False,
                    )
                )
            except _CostManifestBusy:
                return CostProducerPhase.STARTING
            if failure is not None:
                raise CostProductionError.from_failure(failure)

            if self.manifest._producer_lease_active():
                return CostProducerPhase.STARTING
            refreshed = self.manifest._read_producer_session()
            if refreshed is not None and refreshed[0] != snapshot:
                session = refreshed
                continue
            if phase is CostProducerPhase.COMPLETED:
                raise CostProducerError(
                    "cost producer session completed without publishing or "
                    "marking the requested index: "
                    f"index={index}, sample_id={sample_id!r}, "
                    f"coverage={snapshot['published_count']}/"
                    f"{snapshot['total_count']}, "
                    f"scope_digest={snapshot['scope_digest']}."
                )
            if phase is CostProducerPhase.CANCELLED:
                raise CostProducerCancelled(
                    "cost producer session was cancelled while waiting for "
                    f"index={index}, sample_id={sample_id!r}."
                )
            raw_error = snapshot.get("error")
            if isinstance(raw_error, Mapping):
                detail = raw_error.get("message")
                stage = raw_error.get("stage")
                error_type = raw_error.get("type")
                suffix = f": {detail}" if isinstance(detail, str) and detail else ""
                if isinstance(stage, str) and stage:
                    suffix = f" (stage={stage})" + suffix
                if isinstance(error_type, str) and error_type:
                    suffix = f" [{error_type}]" + suffix
            else:
                suffix = ""
            raise CostProducerError(
                "cost producer session failed while waiting for "
                f"index={index}, sample_id={sample_id!r}{suffix}"
            )
        return CostProducerPhase.STARTING

    def _wait_once(
        self,
        delay: float,
        producer: CostProducer | None,
        *,
        generation: int | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        # Polling through a local event makes ``close()`` interrupt a blocked
        # reader even when the producer is executing an uninterruptible user
        # callback.  Also wait on the producer's cancellation event when one
        # is attached; this avoids making cancellation latency proportional to
        # a caller's large ``poll_interval``.
        if cancel_event is not None and not isinstance(cancel_event, threading.Event):
            raise TypeError("cancel_event must be a threading.Event or None.")
        if self._closed_event.is_set() or (
            cancel_event is not None and cancel_event.is_set()
        ):
            return
        if producer is not None:
            # Use the producer condition for in-process readers so publication
            # and terminal transitions wake promptly. The generation predicate
            # closes the check-then-wait race: a notification that happened
            # before this method acquired the lock is observed without
            # sleeping. Cross-process readers still fall back to the bounded
            # timeout because their producer condition is not shared memory.
            with producer._condition:
                # ``generation`` was captured before this iteration's lookup.
                # If the producer changed while the lookup was running, do
                # not sleep: the next loop will observe the new durable row or
                # terminal state.  A direct/private caller that omits it gets
                # the old behaviour of waiting on the current generation.
                observed_generation = (
                    producer._change_generation if generation is None else generation
                )
                if generation is not None and producer._change_generation != generation:
                    return
                if producer._cancel_event.is_set() or producer._phase in {
                    CostProducerPhase.COMPLETED,
                    CostProducerPhase.CANCELLED,
                    CostProducerPhase.FAILED,
                }:
                    return
                producer._condition.wait_for(
                    lambda: (
                        self._closed_event.is_set()
                        or (cancel_event is not None and cancel_event.is_set())
                        or producer._cancel_event.is_set()
                        or producer._phase
                        in {
                            CostProducerPhase.COMPLETED,
                            CostProducerPhase.CANCELLED,
                            CostProducerPhase.FAILED,
                        }
                        or producer._change_generation != observed_generation
                    ),
                    timeout=(
                        min(delay, _READER_CANCEL_POLL_SECONDS)
                        if cancel_event is not None
                        else delay
                    ),
                )
            return
        if cancel_event is None:
            self._closed_event.wait(delay)
        else:
            cancel_event.wait(delay)

    def _maybe_report_slow_wait(
        self,
        elapsed: float,
        *,
        index: int,
        wait_timeout: float,
        producer: CostProducer | None,
    ) -> bool:
        """Emit one warning once this reader wait crosses ``warn_after``."""

        if producer is not None:
            threshold = max(0.0, float(producer.warn_after))
        else:
            # A detached reader has no producer-level configuration.  Keep a
            # small default so a scoped reader still explains a stalled
            # request instead of remaining silent until timeout.
            threshold = 1.0
        if threshold <= 0.0 or elapsed < threshold:
            return False
        if producer is not None:
            producer._report_reader_wait(elapsed, index=index)
        else:
            _write_cost_diagnostic(
                write_warning,
                "cost reader wait is slow",
                event="cost_producer_slow",
                fields={
                    "reason": "reader_wait",
                    "stage": "schedule",
                    "dominant_stage": "schedule",
                    "execution_scope": "background_or_foreground_reader",
                    "blocks_train_loop": None,
                    "index": index,
                    "wait_seconds": elapsed,
                    "wait_timeout_seconds": wait_timeout,
                    "manifest_path": self.manifest.path,
                    "rank": self.manifest.rank,
                    "rank_id": self.manifest.rank,
                    "scope_digest": (None if self.scope is None else self.scope.digest),
                },
            )
        return True

    def _record_wait(
        self, elapsed: float, *, index: int | None = None
    ) -> CostProducerStatus | None:
        if elapsed <= 0.0:
            return None
        producer = self.producer
        if producer is not None:
            producer._report_reader_wait(elapsed, index=index)
            producer_status = producer.status()
        else:
            producer_status = None
        with self._lock:
            self._wait_count += 1
            self._wait_total_seconds += elapsed
            self._last_wait_seconds = elapsed
            count = self._wait_count
            total = self._wait_total_seconds
        _write_cost_diagnostic(
            write_info,
            "waited for producer-published costs",
            event="cost_wait",
            fields={
                "last_wait_seconds": elapsed,
                "total_wait_seconds": total,
                "average_wait_seconds": total / count,
                "wait_count": count,
                "manifest_path": self.manifest.path,
                "rank": self.manifest.rank,
                "rank_id": self.manifest.rank,
                "index": index,
                "execution_scope": "background_or_foreground_reader",
                "blocks_train_loop": None,
                "scope_digest": None if self.scope is None else self.scope.digest,
                "producer_phase": (
                    None if producer_status is None else producer_status.phase.value
                ),
                "frontier_lag": (
                    None if producer_status is None else producer_status.frontier_lag
                ),
            },
        )
        return producer_status

    def _record_request(
        self,
        *,
        waited: bool,
        elapsed: float,
        index: int | None = None,
        scope_position: int | None = None,
        producer_status_at_miss: CostProducerStatus | None = None,
        producer_status_at_resolve: CostProducerStatus | None = None,
    ) -> None:
        """Record request-time hit classification for benchmark telemetry."""

        elapsed = max(0.0, float(elapsed))
        warn_steady_state = False
        with self._lock:
            request_number = self._request_count + 1
            self._request_count += 1
            if waited:
                self._waited_miss_count += 1
                self._max_wait_seconds = max(self._max_wait_seconds, elapsed)
                if self._first_wait_request is None:
                    self._first_wait_request = request_number
                if index is not None:
                    published_count_at_miss = (
                        None
                        if producer_status_at_miss is None
                        else producer_status_at_miss.published_count
                    )
                    published_count_at_resolve = (
                        None
                        if producer_status_at_resolve is None
                        else producer_status_at_resolve.published_count
                    )
                    producer_position_at_miss = (
                        None
                        if producer_status_at_miss is None
                        else producer_status_at_miss.next_position
                    )
                    producer_position_at_resolve = (
                        None
                        if producer_status_at_resolve is None
                        else producer_status_at_resolve.next_position
                    )
                    if len(self._wait_events) == _READER_WAIT_EVENT_CAPACITY:
                        self._wait_events_dropped += 1
                    self._wait_events.append(
                        CostReaderWaitEvent(
                            index=index,
                            scope_position=scope_position,
                            request_number=request_number,
                            elapsed_seconds=elapsed,
                            published_count_at_miss=published_count_at_miss,
                            published_count_at_resolve=published_count_at_resolve,
                            published_count_delta=(
                                None
                                if published_count_at_miss is None
                                or published_count_at_resolve is None
                                else published_count_at_resolve
                                - published_count_at_miss
                            ),
                            producer_position_at_miss=producer_position_at_miss,
                            producer_position_at_resolve=producer_position_at_resolve,
                            position_gap_at_miss=(
                                None
                                if scope_position is None
                                or producer_position_at_miss is None
                                else scope_position + 1 - producer_position_at_miss
                            ),
                            position_gap_at_resolve=(
                                None
                                if scope_position is None
                                or producer_position_at_resolve is None
                                else scope_position + 1 - producer_position_at_resolve
                            ),
                            publication_buffer_count_at_miss=(
                                None
                                if producer_status_at_miss is None
                                else producer_status_at_miss.queue_depth
                            ),
                            producer_stage_at_miss=(
                                None
                                if producer_status_at_miss is None
                                else producer_status_at_miss.current_stage
                            ),
                        )
                    )
                if (
                    self._first_immediate_hit_request is not None
                    and not self._steady_state_warning_emitted
                ):
                    self._steady_state_warning_emitted = True
                    warn_steady_state = True
            else:
                self._immediate_hit_count += 1
                if self._first_immediate_hit_request is None:
                    self._first_immediate_hit_request = request_number
        if warn_steady_state:
            self._report_steady_state_wait(request_number, elapsed)

    def _report_steady_state_wait(
        self,
        request_number: int,
        elapsed: float,
    ) -> None:
        """Warn once about a background reader wait after an earlier hit."""

        producer = self.producer
        status = None if producer is None else producer.status()
        now = time.monotonic()
        producer_elapsed = (
            0.0
            if status is None or status.started_at is None
            else max(0.0, now - status.started_at)
        )
        producer_rate = (
            0.0
            if status is None or producer_elapsed <= 0.0
            else status.published_count / producer_elapsed
        )
        consumer_rate = (
            0.0 if producer_elapsed <= 0.0 else request_number / producer_elapsed
        )
        dominant_stage = None
        if status is not None and status.stage_metrics:
            dominant_stage = max(
                status.stage_metrics.items(),
                key=lambda item: item[1].total_seconds,
            )[0]
        _write_cost_diagnostic(
            write_warning,
            "cost reader waited for publication after an earlier immediate hit",
            event="cost_producer_steady_state_wait",
            fields={
                "reason": "steady_state_wait",
                "request_number": request_number,
                "wait_seconds": elapsed,
                "rank": self.manifest.rank,
                "rank_id": self.manifest.rank,
                "scope_digest": None if self.scope is None else self.scope.digest,
                "manifest_path": self.manifest.path,
                "producer_phase": None if status is None else status.phase.value,
                "published_coverage": (
                    None if status is None else status.published_coverage
                ),
                "consumer_requests": request_number,
                "producer_rate_rows_per_second": producer_rate,
                "consumer_rate_requests_per_second": consumer_rate,
                "rate_gap_rows_per_second": producer_rate - consumer_rate,
                "dominant_stage": dominant_stage,
                "current_stage": None if status is None else status.current_stage,
                "execution_scope": "background_or_foreground_reader",
                "blocks_train_loop": None,
            },
        )

    def _record_request_batch(self, count: int) -> None:
        """Record an all-hit ``wait_for`` batch without per-index fallback."""

        if count <= 0:
            return
        with self._lock:
            first_request = self._request_count + 1
            self._request_count += count
            self._immediate_hit_count += count
            if self._first_immediate_hit_request is None:
                self._first_immediate_hit_request = first_request


class CostProducer:
    """Explicit continuous producer for one rank-local whole-shard scope."""

    def __init__(
        self,
        manifest: CostManifest,
        cost_fn: Callable[[Any], int] | CostSpec,
        sample_id: Callable[[int], str],
        cost_row: Callable[[int], Any] | None = None,
        *,
        scope: LocalShardScope | Iterable[int] | None = None,
        identity: CostIdentity | CostContext | None = None,
        sample_fn: Callable[[int], Any] | None = None,
        cost_spec: CostSpec | None = None,
        retries: int = 2,
        publish_retries: int = 2,
        publish_batch_size: int = _DEFAULT_PUBLISH_BATCH_SIZE,
        retry_delay: float = 0.05,
        wait_timeout: float = _DEFAULT_WAIT_TIMEOUT,
        claim_timeout: float | None = None,
        poll_interval: float = _PRODUCER_QUEUE_POLL_SECONDS,
        warn_after: float = 1.0,
        allow_degraded: bool = False,
        row_fn: Callable[[int], Any] | None = None,
        max_retries: int | None = None,
        failure_detail_limit: int = _DEFAULT_FAILURE_DETAIL_LIMIT,
    ) -> None:
        if not isinstance(manifest, CostManifest):
            raise TypeError("manifest must be a CostManifest.")
        if not isinstance(cost_fn, CostSpec) and not callable(cost_fn):
            raise TypeError("cost_fn must be callable or a CostSpec.")
        if not callable(sample_id):
            raise TypeError("sample_id must be callable.")
        if cost_row is not None and not callable(cost_row):
            raise TypeError("cost_row must be callable or None.")
        if row_fn is not None and not callable(row_fn):
            raise TypeError("row_fn must be callable or None.")
        if cost_row is not None and row_fn is not None:
            raise TypeError("pass only one of cost_row and row_fn.")
        if cost_row is None:
            cost_row = row_fn
        if sample_fn is not None and not callable(sample_fn):
            raise TypeError("sample_fn must be callable or None.")
        if cost_spec is not None and not isinstance(cost_spec, CostSpec):
            raise TypeError("cost_spec must be a CostSpec or None.")
        if isinstance(cost_fn, CostSpec):
            if cost_spec is not None:
                raise TypeError(
                    "pass the CostSpec either as cost_fn or cost_spec, not both."
                )
            cost_spec = cost_fn
            cost_fn = cost_spec.provider
        elif cost_spec is not None and cost_fn is not cost_spec.provider:
            raise ValueError(
                "cost_fn and cost_spec.provider must refer to the same callback; "
                "pass the CostSpec as cost_fn when possible."
            )
        if cost_spec is not None:
            if cost_spec.domain == "sample":
                if sample_fn is not None and cost_row is not None:
                    raise TypeError(
                        "pass only one of sample_fn and cost_row for a sample CostSpec."
                    )
                if sample_fn is not None:
                    cost_row = sample_fn
                if cost_row is None:
                    raise TypeError(
                        "sample-domain CostSpec requires sample_fn (the producer-side "
                        "payload loader)."
                    )
            elif sample_fn is not None:
                raise TypeError(
                    "sample_fn is only valid with a sample-domain CostSpec."
                )
        elif sample_fn is not None:
            raise TypeError("sample_fn requires a sample-domain CostSpec.")
        if scope is not None and not isinstance(scope, LocalShardScope):
            scope = LocalShardScope(
                scope,
                rank_id=manifest.rank,
                world_size=_world_size(),
            )
        if scope is not None and not isinstance(scope, LocalShardScope):
            raise TypeError("scope must be a LocalShardScope or iterable of indexes.")
        if identity is not None and not isinstance(
            identity, (CostIdentity, CostContext)
        ):
            raise TypeError("identity must be CostIdentity, CostContext, or None.")
        if max_retries is not None:
            retries = max_retries
        retries = _non_negative_int(retries, "retries")
        publish_retries = _non_negative_int(publish_retries, "publish_retries")
        publish_batch_size = _bounded_positive_int(
            publish_batch_size,
            "publish_batch_size",
        )
        retry_delay = _finite_non_negative_float(retry_delay, "retry_delay")
        wait_timeout = positive_float("wait_timeout", wait_timeout)
        if claim_timeout is None:
            claim_timeout = _DEFAULT_CLAIM_TIMEOUT
        claim_timeout = positive_float("claim_timeout", claim_timeout)
        poll_interval = positive_float("poll_interval", poll_interval)
        warn_after = _finite_non_negative_float(warn_after, "warn_after")
        failure_detail_limit = _bounded_positive_int(
            failure_detail_limit,
            "failure_detail_limit",
        )
        if type(allow_degraded) is not bool:
            raise TypeError("allow_degraded must be a boolean.")
        self.manifest = manifest
        self.cost_fn = cost_fn
        self.cost_spec = cost_spec
        self.sample_id = sample_id
        self.cost_row = cost_row
        self._initial_scope = scope
        self._initial_identity = identity
        self.retries = retries
        self.publish_retries = publish_retries
        self.publish_batch_size = publish_batch_size
        self.retry_delay = retry_delay
        self.wait_timeout = wait_timeout
        self.claim_timeout = claim_timeout
        self.poll_interval = poll_interval
        self.failure_detail_limit = failure_detail_limit
        self.warn_after = warn_after
        # Strict coverage is the default: a durable per-index failure must
        # make the producer terminally FAILED so orchestration cannot mistake
        # a sparse/degraded shard for a complete one.  The opt-in escape hatch
        # is deliberately explicit and remains visible through
        # ``CostProducerStatus.degraded``.
        self.allow_degraded = allow_degraded
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        # Cancellation and the final durable success/failure transition share
        # one producer-local linearization gate.  A cancellation request that
        # wins this gate is observed before the manifest call starts; a
        # publication that wins it is allowed to finish before cancellation is
        # recorded.  This closes the check-then-publish race without using the
        # legacy process-wide durable-write gate.
        self._publication_gate = threading.Lock()
        self._cancel_event = threading.Event()
        # One live producer is allowed for a manifest/rank.  The lease is
        # process-owned and therefore also protects against a second producer
        # created in another DDP-related process; the in-process flock path
        # covers two handles created by the same rank process.
        self._producer_lease: FileLease | None = None
        # Closing is a lifecycle boundary for the producer handle.  Keep it
        # separate from the production phase so a draining close can let the
        # worker reach COMPLETED while rejecting new reader registrations.
        self._closed = False
        self._change_generation = 0
        self._thread: threading.Thread | None = None
        self._phase = CostProducerPhase.IDLE
        self._scope: LocalShardScope | None = None
        self._identity: CostIdentity | None = None
        self._position = 0
        self._processed_count = 0
        self._published_count = 0
        self._failed_count = 0
        self._pending_publication_count = 0
        self._current_index: int | None = None
        self._current_stage: str | None = None
        self._consumer_watermark = -1
        self._legacy_consumer_watermark = -1
        self._consumer_coverage = 0
        # Keep only a bounded hand-off set when no scope was declared yet.  As
        # soon as an initial scope is known, reports use the fixed-size bitset
        # directly, including the pre-start reader path.
        self._consumed_indexes: set[int] = set()
        self._consumed_bits: bytearray | None = (
            None
            if scope is None
            else bytearray(
                _scope_tracking_bytes(
                    scope.indexes,
                    label="producer scope coverage",
                )
            )
        )
        self._consumed_bit_count = 0
        self._exact_bit_floor_position = 0
        self._scope_index_order: Sequence[int] | None = None
        # Resolve sample IDs in the worker as its cursor advances.  Eagerly
        # materializing them in start() delays the first publication by O(N)
        # and calls user code before the producer thread owns the lifecycle.
        self._started_at: float | None = None
        self._first_published_at: float | None = None
        self._completed_at: float | None = None
        self._lag_since: float | None = None
        self._last_slow_warning_at: float | None = None
        self._first_consumed_at: float | None = None
        self._last_consumed_at: float | None = None
        self._last_consumed_coverage = 0
        self._last_error: CostFailure | None = None
        self._errors: dict[int, CostFailure] = {}
        self._error_order: deque[int] = deque()
        self._failure_detail_seen_count = 0
        self._failure_detail_evicted_count = 0
        self._failure_detail_truncation_logged = False
        self._next_error_retention_log = 1
        self._stage_metrics: dict[str, CostStageStats] = {}
        self._reader: CostReader | None = None
        # ``_reader`` is the canonical convenience view returned by
        # ``producer.reader()``. Keep all explicitly attached readers too so
        # startup can fail fast on a scope/identity mismatch even when a
        # caller constructed ``CostReader(producer=...)`` directly.
        # Readers are caller-owned views. Retaining them strongly here would
        # make every short-lived ``CostReader(producer=...)`` a permanent
        # producer child unless callers remembered to close it explicitly.
        # Keep weak references for startup validation and close-time fanout;
        # the canonical ``_reader`` below remains strong by design.
        self._readers: weakref.WeakSet[CostReader] = weakref.WeakSet()
        # The session id changes on every successful ``start``.  It binds the
        # durable marker to one producer lifecycle so a previous terminal
        # snapshot can never be reused for a replacement producer.
        self._session_id: str | None = None
        self._session_started_at: float | None = None

    @property
    def scope(self) -> LocalShardScope | None:
        with self._lock:
            return self._scope

    @property
    def identity(self) -> CostIdentity | None:
        with self._lock:
            return self._identity

    @property
    def phase(self) -> CostProducerPhase:
        return self.status().phase

    @property
    def done(self) -> bool:
        return self.status().done

    def start(
        self,
        scope: LocalShardScope | Iterable[int] | None = None,
        identity: CostIdentity | CostContext | None = None,
    ) -> CostProducer:
        """Validate and start continuous production for one immutable scope."""

        selected_scope = self._initial_scope if scope is None else scope
        if selected_scope is None:
            raise TypeError("CostProducer.start requires a LocalShardScope.")
        if not isinstance(selected_scope, LocalShardScope):
            selected_scope = LocalShardScope(
                selected_scope,
                rank_id=self.manifest.rank,
                world_size=_world_size(),
            )
        selected_identity = self._initial_identity if identity is None else identity
        normalized_identity = self._normalize_identity(
            selected_scope, selected_identity
        )
        if self.cost_spec is not None:
            declared_version = self.cost_spec.version
            if (
                normalized_identity.cost_fn_version is not None
                and normalized_identity.cost_fn_version != declared_version
            ):
                raise CostManifestMismatch(
                    "cost identity cost_fn_version does not match CostSpec.version: "
                    f"identity={normalized_identity.cost_fn_version!r}, "
                    f"spec={declared_version!r}."
                )
            if normalized_identity.cost_fn_version is None:
                normalized_identity = CostIdentity(
                    signature=normalized_identity.signature,
                    universe_id=normalized_identity.universe_id,
                    rank_id=normalized_identity.rank_id,
                    world_size=normalized_identity.world_size,
                    dataset_revision=normalized_identity.dataset_revision,
                    sharding_version=normalized_identity.sharding_version,
                    scope_digest=normalized_identity.scope_digest,
                    cost_row_version=normalized_identity.cost_row_version,
                    cost_fn_version=declared_version,
                    metadata=normalized_identity.metadata,
                )
        if self.cost_row is None:
            raise TypeError(
                "CostProducer requires an explicit cost_row callback; "
                "the cost_row -> __getitem__ fallback is not supported."
            )
        from .audit import _cost_producer_start_guard

        with _cost_producer_start_guard(), self._condition:
            if self._closed:
                raise RuntimeError("CostProducer is closed.")
            if self._phase is not CostProducerPhase.IDLE:
                raise RuntimeError(
                    "CostProducer.start may only be called once from the IDLE state."
                )
            outside = tuple(
                index for index in self._consumed_indexes if index not in selected_scope
            )
            if outside:
                raise CostScopeError(
                    "consumed indexes are outside the producer scope: "
                    f"indexes={outside[:8]!r}, "
                    f"scope_digest={selected_scope.digest}."
                )
            # Readers may be created before ``start``. Their declarations must
            # remain aligned with the scope that is actually started;
            # otherwise a later lookup would use stale bounds and report a
            # misleading timeout instead of a structural mismatch. Validate
            # every explicitly attached reader, not only the canonical view
            # returned by ``producer.reader()``.
            readers = tuple(self._readers)
            reader = self._reader
            if reader is not None and reader not in readers:
                readers = (*readers, reader)
            # Validate all declarations before mutating any reader.  In
            # particular, ``_ensure_identity`` below can reject a persisted
            # identity/scope generation; a failed start must not leave a
            # deferred reader carrying a declaration that the producer never
            # accepted.
            reader_updates: list[CostReader] = []
            for attached_reader in readers:
                # A reader may have been created before ``start`` while the
                # producer had no initial declaration. Adopt the final
                # rank-local scope/identity under the producer lock so that
                # this reader cannot later select the manifest-wide lookup
                # namespace. Existing declarations are checked before any
                # mutation; the producer -> reader lock order is shared with
                # ``_register_reader_locked`` and ``_bind_producer``.
                with attached_reader._lock:
                    if attached_reader._closed:
                        continue
                    reader_scope = attached_reader.scope
                    if (
                        reader_scope is not None
                        and reader_scope.digest != selected_scope.digest
                    ):
                        raise CostScopeError(
                            "cost producer start scope does not match an attached "
                            "reader scope_digest."
                        )
                    reader_identity = attached_reader.identity
                    if reader_identity is not None:
                        _assert_identity_match(
                            reader_identity,
                            normalized_identity,
                            scope=selected_scope,
                            label="cost producer and reader identities",
                        )
                    reader_updates.append(attached_reader)
            # Persist/validate the complete rank-local identity while the
            # producer lock is held.  This closes the small window in which a
            # reader could be created between the scope check and identity
            # initialization, and avoids leaving an identity file behind when
            # startup is rejected for a scope mismatch.
            normalized_identity = self.manifest._ensure_identity(normalized_identity)
            producer_lease = FileLease(
                self.manifest.producer_lease_path,
                mode="exclusive",
            )
            try:
                # FileLease.acquire() is nonblocking when no wait timeout is
                # supplied.  A second live producer therefore fails at the
                # ownership boundary instead of silently competing for claims.
                producer_lease.acquire()
            except FileLockError as error:
                raise RuntimeError(
                    "a live CostProducer already owns this rank-local manifest: "
                    f"rank={self.manifest.rank}, "
                    f"manifest={self.manifest.path}"
                ) from error
            self._producer_lease = producer_lease
            # Commit deferred reader declarations only after the durable
            # identity has been accepted.  A reader may close while manifest
            # validation is in progress; closed views are intentionally not
            # rebound and will be rejected on their next operation.
            for attached_reader in reader_updates:
                with attached_reader._lock:
                    if attached_reader._closed:
                        continue
                    if attached_reader.scope is None:
                        attached_reader.scope = selected_scope
                    if attached_reader.identity is None:
                        attached_reader.identity = normalized_identity
            self._scope = selected_scope
            self._identity = normalized_identity
            # Exact consumption is tracked by a fixed-size bitset for every
            # declared scope. Increasing scopes use binary search; arbitrary
            # scopes scan their immutable declaration when translating reports.
            # No sorted/index-position copy is retained, so the only mutable
            # coverage storage is one bit per declared scope entry.
            self._scope_index_order = (
                selected_scope.indexes if selected_scope._strictly_increasing else None
            )
            pending_consumed = self._consumed_indexes
            pending_bits = self._consumed_bits
            pending_bit_count = self._consumed_bit_count
            pending_scope = self._initial_scope
            self._consumed_indexes = set()
            self._consumed_bits = bytearray(
                _scope_tracking_bytes(
                    selected_scope.indexes,
                    label="producer scope coverage",
                )
            )
            self._consumed_bit_count = 0
            self._exact_bit_floor_position = 0
            if (
                pending_bits is not None
                and pending_scope is not None
                and pending_scope.digest == selected_scope.digest
            ):
                # Deferred readers can transfer the existing fixed-size map
                # directly when start uses the declared initial scope.
                self._consumed_bits = pending_bits
                self._consumed_bit_count = pending_bit_count
            elif pending_bits is not None and pending_scope is not None:
                # If start intentionally replaces the initial scope, translate
                # the already reported positions once and release the old map.
                for old_position, index in enumerate(pending_scope.indexes):
                    old_byte, old_bit = divmod(old_position, 8)
                    if not pending_bits[old_byte] & (1 << old_bit):
                        continue
                    position = self._scope_position_locked(selected_scope, index)
                    if position is not None:
                        self._mark_consumed_position_locked(position)
            if pending_consumed:
                for index in pending_consumed:
                    position = self._scope_position_locked(selected_scope, index)
                    if position is not None:
                        self._mark_consumed_position_locked(position)
            if self._legacy_consumer_watermark >= 0:
                if selected_scope._strictly_increasing:
                    self._clear_exact_bits_before_locked(
                        self._scope_prefix_count_locked(
                            selected_scope,
                            self._legacy_consumer_watermark,
                        )
                    )
                else:
                    self._clear_exact_bits_below_raw_locked(
                        selected_scope,
                        self._legacy_consumer_watermark,
                    )
            self._consumer_coverage = self._consumer_coverage_locked()
            self._lag_since = None
            self._last_slow_warning_at = None
            self._first_consumed_at = None
            self._last_consumed_at = None
            self._last_consumed_coverage = 0
            self._phase = CostProducerPhase.STARTING
            self._started_at = time.monotonic()
            self._session_id = uuid.uuid4().hex
            self._session_started_at = time.time()
            try:
                self.manifest._begin_producer_scope_tracking()
                # Publish STARTING while the exclusive lease is held and
                # before the worker can execute user callbacks.  This replaces
                # any previous terminal marker with a fresh session id.
                self._write_session_marker_locked()
                self._thread = threading.Thread(
                    target=self._run,
                    name="anydataset-cost-producer",
                    daemon=True,
                )
                self._thread.start()
            except BaseException:
                self.manifest._clear_producer_scope_tracking()
                self._producer_lease.close()
                self._producer_lease = None
                self._thread = None
                self._phase = CostProducerPhase.IDLE
                self._started_at = None
                self._session_id = None
                self._session_started_at = None
                raise
            self._notify_change_locked()
        _write_cost_diagnostic(
            write_info,
            "cost producer started local shard",
            event="cost_producer_started",
            fields={
                "rank": self.manifest.rank,
                "rank_id": self.manifest.rank,
                "producer_phase": CostProducerPhase.STARTING.value,
                "scope_digest": selected_scope.digest,
                "scope_index_count": len(selected_scope),
                "scope_index_storage": (
                    "range"
                    if isinstance(selected_scope.indexes, range)
                    else _bounded_error_type_name(selected_scope.indexes)
                ),
                "publication_buffer_limit": self.publish_batch_size,
                "config_entry_limit": _MAX_COST_CONFIG_ENTRIES,
                "failure_detail_retention_bounded": True,
                "failure_detail_limit": self.failure_detail_limit,
                "failure_detail_upper_bound": self.failure_detail_limit,
                "failure_detail_count": 0,
                "failure_detail_evicted_count": 0,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            },
        )
        return self

    def _register_reader(self, reader: CostReader) -> None:
        """Register a reader for startup scope/identity validation."""

        if not isinstance(reader, CostReader):
            raise TypeError("reader must be a CostReader.")
        with self._lock:
            self._register_reader_locked(reader)

    def _register_reader_locked(self, reader: CostReader) -> None:
        """Validate/register a reader while ``self._lock`` is held."""

        if self._closed:
            raise RuntimeError("CostProducer is closed.")
        if self._cancel_event.is_set() or self._phase is CostProducerPhase.CANCELLED:
            raise CostProducerCancelled(
                "cannot attach a reader to a cancelled cost producer."
            )
        if self._phase is CostProducerPhase.FAILED:
            detail = self._last_error
            suffix = "" if detail is None else f": {detail.message}"
            raise CostProducerError(
                "cannot attach a reader to a failed cost producer" + suffix
            )

        current_scope = self._scope
        if current_scope is None and self._phase is CostProducerPhase.IDLE:
            current_scope = self._initial_scope
        current_identity = self._identity
        if current_identity is None and self._phase is CostProducerPhase.IDLE:
            current_identity = self._initial_identity
        if self._phase is CostProducerPhase.COMPLETED:
            # A completed producer is still a valid read-only replay source.
            # Revalidate the durable per-rank header while holding the
            # producer lock so a late reader cannot attach to an in-memory
            # terminal snapshot whose persisted identity was replaced or
            # removed by another process.  Missing rows are handled by
            # ``CostReader.get`` as a typed coverage error; registration must
            # not start a wait after the terminal broadcast.
            if current_scope is None or current_identity is None:
                raise CostScopeError(
                    "completed cost producer has no rank-local scope/identity "
                    "for read-only replay."
                )
            self.manifest._validate_scope_identity(
                current_scope,
                current_identity,
                require_persisted=True,
            )
        # Keep the producer lock -> reader lock order. A reader can be
        # constructed concurrently with ``start()``: it may have observed
        # ``producer.scope is None`` before startup published the declaration.
        # Adopt the producer's immutable scope while holding both locks so it
        # cannot accidentally fall back to the manifest-wide namespace.
        with reader._lock:
            if reader._closed:
                return
            reader_scope = reader.scope
            if current_scope is not None and reader_scope is not None:
                if (
                    current_scope.rank_id != reader_scope.rank_id
                    or current_scope.world_size != reader_scope.world_size
                    or current_scope.digest != reader_scope.digest
                ):
                    raise CostScopeError(
                        "cost reader scope does not match the producer scope "
                        "during attachment."
                    )
            if current_scope is not None and reader_scope is None:
                reader.scope = current_scope
        with reader._lock:
            reader_identity = reader.identity
            if current_identity is not None and reader_identity is not None:
                _assert_identity_match(
                    reader_identity,
                    current_identity,
                    scope=(reader.scope if reader.scope is not None else current_scope),
                    label="cost reader and producer identities",
                )
            if current_identity is not None and reader_identity is None:
                reader.identity = current_identity
        self._readers.add(reader)

    def _unregister_reader(self, reader: CostReader) -> None:
        """Remove a closed reader from startup validation bookkeeping."""

        with self._condition:
            self._readers.discard(reader)
            self._notify_change_locked()

    def reader(self) -> CostReader:
        """Return a read-only view bound to this producer's scope."""

        with self._lock:
            if self._closed:
                raise RuntimeError("CostProducer is closed.")
            reader = self._reader
            if reader is not None:
                with reader._lock:
                    if reader._closed:
                        self._reader = None
                        reader = None
            scope = self._scope
            if scope is None:
                scope = self._initial_scope
            if reader is None:
                # Construct and register while the producer lock is held. The
                # constructor re-enters this RLock to register the reader, so
                # concurrent callers cannot each create a duplicate view and
                # leave the losing readers in ``_readers`` forever.
                reader = CostReader(
                    self.manifest,
                    self.sample_id,
                    producer=self,
                    scope=scope if isinstance(scope, LocalShardScope) else None,
                    wait_timeout=self.wait_timeout,
                    poll_interval=self.poll_interval,
                )
                self._reader = reader
        return reader

    def status(self) -> CostProducerStatus:
        # ``status`` is intentionally non-blocking, but it is also the
        # coordinator's usual heartbeat while a reader waits.  Run the
        # throttled lag check here so a consumer that reports a watermark only
        # once still gets a warning when the producer remains behind.
        self._maybe_report_lag()
        with self._lock:
            return CostProducerStatus(
                phase=self._phase,
                scope=self._scope,
                identity=self._identity,
                total_count=0 if self._scope is None else len(self._scope),
                processed_count=self._processed_count,
                published_count=self._published_count,
                failed_count=self._failed_count,
                next_position=self._position,
                current_index=self._current_index,
                current_stage=self._current_stage,
                queue_depth=self._pending_publication_count,
                consumer_watermark=self._consumer_watermark,
                first_published_at=self._first_published_at,
                started_at=self._started_at,
                completed_at=self._completed_at,
                last_error=self._last_error,
                errors=tuple(self._errors.values()),
                stage_metrics=dict(self._stage_metrics),
                degraded=self._failed_count > 0,
                cancel_requested=self._cancel_event.is_set(),
                consumer_coverage=self._consumer_coverage,
                retained_error_count=len(self._errors),
                error_detail_limit=self.failure_detail_limit,
                errors_truncated=self._failure_detail_evicted_count > 0,
            )

    def wait(self, timeout: float | None = None) -> CostProducerStatus:
        """Wait for a terminal producer phase and return its status."""

        with self._lock:
            if self._thread is threading.current_thread() and self._phase not in {
                CostProducerPhase.COMPLETED,
                CostProducerPhase.CANCELLED,
                CostProducerPhase.FAILED,
            }:
                raise RuntimeError(
                    "a CostProducer worker cannot wait for its own terminal state"
                )
        wait_timeout = None if timeout is None else _timeout(timeout)
        deadline = None if wait_timeout is None else time.monotonic() + wait_timeout
        while True:
            status = self.status()
            if status.phase is CostProducerPhase.IDLE:
                raise RuntimeError("cost producer has not been started")
            if status.done:
                if status.phase is CostProducerPhase.FAILED:
                    detail = status.last_error
                    if detail is not None:
                        raise CostProducerError(str(detail.message))
                    raise CostProducerError("cost producer failed")
                if status.phase is CostProducerPhase.CANCELLED:
                    raise CostProducerCancelled("cost producer was cancelled")
                return status
            with self._condition:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0.0:
                    raise TimeoutError("cost producer did not finish within timeout")
                self._condition.wait(
                    timeout=self.poll_interval
                    if remaining is None
                    else min(self.poll_interval, remaining)
                )

    def cancel(self) -> None:
        """Cancel production while retaining already durable rows."""

        # Publish cancellation before touching the publication gate.  A
        # manifest backend can block while committing one batch; cancellation
        # must still become visible to readers immediately instead of waiting
        # behind that arbitrary I/O.  A publication that already acquired the
        # gate is allowed to finish; the worker observes this event before
        # advancing to the next cursor entry and transitions to CANCELLED.
        with self._condition:
            if self._phase in {
                CostProducerPhase.COMPLETED,
                CostProducerPhase.CANCELLED,
                CostProducerPhase.FAILED,
            }:
                return
            self._cancel_event.set()
            if self._phase is CostProducerPhase.IDLE:
                self._phase = CostProducerPhase.CANCELLED
                self._completed_at = time.monotonic()
            self._notify_change_locked()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            # User callbacks are not forcibly interruptible.  Do not block
            # cancellation for the full producer wait timeout; readers see
            # ``cancel_requested`` immediately and fail fast while the worker
            # finishes its current callback and releases its claim.
            join_timeout = min(0.1, self.wait_timeout)
            thread.join(timeout=join_timeout)
            if thread.is_alive():
                _write_cost_diagnostic(
                    write_warning,
                    "cost producer cancellation is pending on an active callback",
                    event="cost_producer_cancel_pending",
                    fields={
                        "rank": self.manifest.rank,
                        "index": self._current_index,
                        "stage": self._current_stage,
                        "scope_digest": (
                            None if self._scope is None else self._scope.digest
                        ),
                        "join_timeout_seconds": join_timeout,
                    },
                )

    def close(self, *, drain: bool = True) -> None:
        """Close the producer and join its worker.

        ``drain=False`` cancels the remaining cursor, but an arbitrary user
        callback cannot be interrupted safely. Closing therefore waits for
        the current callback and any already-started atomic publication to
        leave before returning. Call :meth:`cancel` when only a prompt
        cancellation request is required; call ``close`` before closing the
        manifest handle shared with this producer.
        """

        if type(drain) is not bool:
            raise TypeError("drain must be a boolean.")
        with self._lock:
            if (
                drain
                and self._thread is threading.current_thread()
                and self._phase
                not in {
                    CostProducerPhase.COMPLETED,
                    CostProducerPhase.CANCELLED,
                    CostProducerPhase.FAILED,
                }
            ):
                raise RuntimeError(
                    "a CostProducer worker cannot close itself with drain=True; "
                    "use drain=False to request cancellation"
                )
        with self._condition:
            # Mark the handle closed before waiting so a concurrent reader
            # registration cannot slip in after the snapshot below. Existing
            # readers are closed in the finally block after an optional drain.
            self._closed = True
            readers = list(self._readers)
            if self._reader is not None and self._reader not in readers:
                readers.append(self._reader)
            self._notify_change_locked()
        if not drain:
            # Match ``cancel``'s prompt intent publication.  The subsequent
            # join is the resource barrier: it waits for an already-entered
            # publication to leave before the caller can close the manifest.
            with self._condition:
                if self._phase not in {
                    CostProducerPhase.COMPLETED,
                    CostProducerPhase.CANCELLED,
                    CostProducerPhase.FAILED,
                }:
                    self._cancel_event.set()
                    if self._phase is CostProducerPhase.IDLE:
                        self._phase = CostProducerPhase.CANCELLED
                        self._completed_at = time.monotonic()
                    self._notify_change_locked()
        try:
            if drain:
                status = self.status()
                if not status.done and status.phase is not CostProducerPhase.IDLE:
                    self.wait()
        finally:
            # A terminal phase becomes observable just before the worker's
            # final diagnostics return.  Join for both drain modes, including
            # when wait() raised a terminal error, so close remains a true
            # resource boundary for the caller-owned manifest handle.
            thread = self._thread
            if thread is not None and thread is not threading.current_thread():
                thread.join()
            # A terminal marker write can fail after the worker has already
            # transitioned in memory.  In that case ``_finish_terminal_locked``
            # deliberately keeps the lease until the worker exits so a
            # detached reader can classify the old RUNNING marker as stale.
            # ``close`` is the explicit resource boundary that releases such
            # a post-exit lease; never release it while the worker is current.
            with self._condition:
                thread = self._thread
                if thread is None or (
                    thread is not threading.current_thread() and not thread.is_alive()
                ):
                    self._release_producer_lease_locked()
            # Closing a producer also closes every attached reader, including
            # views constructed directly with ``CostReader(producer=...)``.
            # Snapshotting and de-duplicating keeps reader.close()'s
            # unregister callback from mutating the list we iterate.
            for reader in tuple(dict.fromkeys(readers)):
                reader.close()

    def __getstate__(self) -> NoReturn:
        """Reject pickling a live producer thread, lease, and callbacks."""

        raise TypeError(
            "CostProducer is process-local and cannot be pickled; construct it "
            "inside the owning rank process from a lightweight descriptor."
        )

    def _normalize_identity(
        self,
        scope: LocalShardScope,
        identity: CostIdentity | CostContext | None,
    ) -> CostIdentity:
        if scope.rank_id != self.manifest.rank:
            raise CostScopeError(
                "local shard scope rank does not match manifest rank: "
                f"scope_rank={scope.rank_id}, manifest_rank={self.manifest.rank}."
            )
        if isinstance(identity, CostContext):
            result = CostIdentity.from_context(
                identity,
                rank_id=scope.rank_id,
                world_size=scope.world_size,
                dataset_revision=scope.dataset_revision,
                sharding_version=scope.sharding_version,
                scope_digest=scope.digest,
            )
        elif identity is None:
            # A manifest opened with a full ``CostIdentity`` (or one that
            # reloaded its per-rank identity file) already carries immutable
            # version fields such as ``cost_fn_version``.  Reusing only the
            # projected root ``CostContext`` here would silently discard
            # those fields and allow a producer with a different callback
            # version to attach to the same shard.
            persisted = self.manifest.identity
            if isinstance(persisted, CostIdentity):
                result = persisted
            else:
                result = CostIdentity.from_context(
                    self.manifest.context,
                    rank_id=scope.rank_id,
                    world_size=scope.world_size,
                    dataset_revision=scope.dataset_revision,
                    sharding_version=scope.sharding_version,
                    scope_digest=scope.digest,
                )
        elif isinstance(identity, CostIdentity):
            result = identity
        else:
            raise TypeError("identity must be CostIdentity, CostContext, or None.")
        context = self.manifest.context
        if result.signature != context.signature:
            raise CostManifestMismatch(
                "cost producer identity signature does not match manifest context: "
                f"identity={result.signature!r}, manifest={context.signature!r}."
            )
        if result.universe_id is not None and result.universe_id != context.universe_id:
            raise CostManifestMismatch(
                "cost producer universe_id does not match manifest context."
            )
        if result.rank_id != scope.rank_id or result.world_size != scope.world_size:
            raise CostScopeError("cost identity rank/world_size does not match scope.")
        if (
            result.dataset_revision is not None
            and result.dataset_revision != scope.dataset_revision
        ):
            raise CostScopeError("cost identity dataset_revision does not match scope.")
        if result.sharding_version != scope.sharding_version:
            raise CostScopeError("cost identity sharding_version does not match scope.")
        if result.scope_digest is not None and result.scope_digest != scope.digest:
            raise CostScopeError("cost identity scope_digest does not match scope.")
        if result.scope_digest is None or result.dataset_revision is None:
            result = CostIdentity(
                signature=result.signature,
                universe_id=result.universe_id,
                rank_id=result.rank_id,
                world_size=result.world_size,
                dataset_revision=scope.dataset_revision,
                sharding_version=result.sharding_version,
                scope_digest=scope.digest,
                cost_row_version=result.cost_row_version,
                cost_fn_version=result.cost_fn_version,
                metadata=result.metadata,
            )
        return result

    def _session_snapshot_locked(
        self,
        *,
        phase: CostProducerPhase | None = None,
    ) -> dict[str, Any]:
        """Build the bounded durable snapshot; caller holds ``_condition``."""

        if self._session_id is None:
            raise RuntimeError("cost producer session has not been initialized")
        scope = self._scope
        identity = self._identity
        if scope is None or identity is None:
            raise RuntimeError("cost producer session has no scope/identity")
        selected_phase = self._phase if phase is None else phase
        now = time.time()
        snapshot: dict[str, Any] = {
            "schema_version": _PRODUCER_SESSION_SCHEMA_VERSION,
            "session_id": self._session_id,
            "phase": selected_phase.value,
            "rank_id": scope.rank_id,
            "world_size": scope.world_size,
            "scope_digest": scope.digest,
            "identity": identity.to_dict(),
            "started_at": self._session_started_at,
            "updated_at": now,
            "completed_at": now
            if selected_phase
            in {
                CostProducerPhase.COMPLETED,
                CostProducerPhase.CANCELLED,
                CostProducerPhase.FAILED,
            }
            else None,
            "total_count": len(scope),
            "processed_count": self._processed_count,
            "published_count": self._published_count,
            "failed_count": self._failed_count,
            "next_position": self._position,
            "current_index": self._current_index,
            "current_stage": self._current_stage,
        }
        if self._last_error is not None:
            failure = self._last_error
            snapshot["error"] = {
                "stage": failure.stage,
                "type": failure.error_type,
                "message": failure.message,
                "index": failure.index,
            }
        else:
            snapshot["error"] = None
        return snapshot

    def _write_session_marker_locked(
        self,
        *,
        phase: CostProducerPhase | None = None,
    ) -> None:
        """Atomically publish the current session snapshot."""

        self.manifest._write_producer_session(
            self._session_snapshot_locked(phase=phase)
        )

    def _finish_terminal_locked(
        self,
        phase: CostProducerPhase,
        *,
        error: BaseException | None = None,
    ) -> CostProducerPhase:
        """Publish a terminal marker before releasing the rank lease.

        If the marker write itself fails, retain the lease until a best-effort
        ``FAILED`` marker has been written.  A detached reader then either sees
        that explicit failure or, after the owner exits and the lease is
        released by cleanup, classifies the old RUNNING marker as stale.
        """

        if phase not in {
            CostProducerPhase.COMPLETED,
            CostProducerPhase.CANCELLED,
            CostProducerPhase.FAILED,
        }:
            raise ValueError("terminal producer phase required")
        terminal_stage = self._current_stage or "producer"
        self._phase = phase
        self._completed_at = time.monotonic()
        self._current_stage = None
        if error is not None:
            self._last_error = CostFailure(
                sample_id="<producer>",
                stage=terminal_stage,
                error_type=_bounded_error_type_name(error),
                message=_bounded_error_message(error),
                attempts=1,
                index=self._current_index,
                created_at=time.time(),
            )
        marker_published = False
        try:
            self._write_session_marker_locked()
            marker_published = True
        except BaseException as marker_error:
            # Do not expose a clean terminal state to detached readers when
            # the atomic control-plane write failed.  Keep the original cause
            # when possible, but make the marker failure observable locally.
            self._phase = CostProducerPhase.FAILED
            self._completed_at = time.monotonic()
            self._last_error = CostFailure(
                sample_id="<producer>",
                stage="session_marker",
                error_type=_bounded_error_type_name(marker_error),
                message=_bounded_error_message(marker_error),
                attempts=1,
                index=self._current_index,
                created_at=time.time(),
            )
            try:
                self._write_session_marker_locked()
                marker_published = True
            except BaseException:
                # The lease intentionally remains held.  ``close``/process
                # teardown will release it, allowing a detached reader to
                # report the stale RUNNING session instead of hanging.
                marker_published = False
            _write_cost_diagnostic(
                write_warning,
                "cost producer terminal session marker failed",
                event="cost_producer_session_marker_error",
                fields={
                    "rank": self.manifest.rank,
                    "rank_id": self.manifest.rank,
                    "requested_phase": phase.value,
                    "error_type": _bounded_error_type_name(marker_error),
                    "error": _bounded_error_message(marker_error, limit=500),
                    "index": self._current_index,
                    "scope_digest": (
                        None if self._scope is None else self._scope.digest
                    ),
                },
            )
        if marker_published:
            self._release_producer_lease_locked()
        self._notify_change_locked()
        return self._phase

    def _run(self) -> None:
        """Run the worker and always release its rank-local lease on exit."""

        try:
            self._run_impl()
        except BaseException as error:
            # ``_run_impl`` owns the expected callback/manifest failure paths,
            # but keep the thread entry point fail-closed as well.  A future
            # stage or a monkeypatched integration must not let the worker die
            # while leaving readers on a live-looking STARTING/RUNNING marker.
            with self._condition:
                terminal = self._phase in {
                    CostProducerPhase.COMPLETED,
                    CostProducerPhase.CANCELLED,
                    CostProducerPhase.FAILED,
                }
                cancelled = self._cancel_event.is_set()
            if not terminal:
                if cancelled and isinstance(error, CostProducerCancelled):
                    self._set_cancelled()
                else:
                    self._fail_terminal(error)
        finally:
            # ``_finish_terminal_locked`` normally releases the lease after a
            # successful marker write.  Keep a worker-level fallback for a
            # marker sink that fails twice or for an unexpected exception while
            # emitting terminal diagnostics; a dead daemon thread must never
            # strand the rank-local lease indefinitely.
            with self._condition:
                if self._thread is threading.current_thread():
                    self._release_producer_lease_locked()
                    self._notify_change_locked()
            self.manifest._clear_producer_scope_tracking()

    def _run_impl(self) -> None:
        with self._condition:
            if self._cancel_event.is_set():
                self._finish_terminal_locked(CostProducerPhase.CANCELLED)
                return
            self._phase = CostProducerPhase.RUNNING
            try:
                self._write_session_marker_locked()
            except BaseException as error:
                self._finish_terminal_locked(CostProducerPhase.FAILED, error=error)
                return
            self._notify_change_locked()
        scope = self._scope
        if scope is None:
            self._fail_terminal(RuntimeError("producer scope was lost"))
            return
        pending: list[tuple[int, str, int]] = []
        batched_lookup = self._supports_batched_local_lookup()
        prefetched: deque[tuple[int, str, tuple[int | None, CostFailure | None]]] = (
            deque()
        )
        scope_sample_ids: list[str] = []
        try:
            while self._position + len(pending) < len(scope):
                if self._cancel_event.is_set():
                    raise CostProducerCancelled("cost producer cancelled")
                if batched_lookup and not prefetched:
                    candidates: list[tuple[int, str]] = []
                    while self._position + len(pending) + len(candidates) < len(
                        scope
                    ) and len(candidates) < min(
                        self.publish_batch_size, _INDEX_BATCH_ROWS
                    ):
                        candidate_index = scope.indexes[
                            self._position + len(pending) + len(candidates)
                        ]
                        with self._condition:
                            self._current_index = candidate_index
                            self._current_stage = "sample_id"
                            self._notify_change_locked()
                        with self._stage("sample_id"):
                            candidate_sample_id = _nonempty_string(
                                self.sample_id(candidate_index),
                                "sample_id",
                            )
                        if self._cancel_event.is_set():
                            raise CostProducerCancelled("cost producer cancelled")
                        if candidate_sample_id in scope_sample_ids:
                            raise CostScopeError(
                                "local shard scope maps more than one index to the same "
                                f"sample_id within one batch: sample_id={candidate_sample_id!r}, "
                                f"index={candidate_index}."
                            )
                        candidates.append((candidate_index, candidate_sample_id))
                        scope_sample_ids.append(candidate_sample_id)
                    if len(scope_sample_ids) >= self.publish_batch_size:
                        self.manifest._record_producer_scope_sample_ids(
                            scope_sample_ids
                        )
                        scope_sample_ids.clear()
                    with self._condition:
                        self._current_index = candidates[0][0]
                        self._current_stage = "lookup"
                        self._notify_change_locked()
                    terminal_states = self._run_manifest_stage(
                        "lookup",
                        lambda: self.manifest._lookup_local_result_many(
                            tuple(sample_id for _index, sample_id in candidates),
                            blocking=False,
                        ),
                    )
                    prefetched.extend(
                        (index, sample_id, terminal_states[sample_id])
                        for index, sample_id in candidates
                    )
                prefetched_lookup: tuple[int | None, CostFailure | None] | None = None
                if prefetched:
                    index, sample_id, prefetched_lookup = prefetched.popleft()
                else:
                    index = scope.indexes[self._position + len(pending)]
                    with self._condition:
                        self._current_index = index
                        self._current_stage = "lookup"
                        self._notify_change_locked()
                    with self._stage("sample_id"):
                        sample_id = _nonempty_string(
                            self.sample_id(index),
                            "sample_id",
                        )
                    if self._cancel_event.is_set():
                        raise CostProducerCancelled("cost producer cancelled")
                    if sample_id in scope_sample_ids:
                        raise CostScopeError(
                            "local shard scope maps more than one index to the same "
                            f"sample_id within one batch: sample_id={sample_id!r}, "
                            f"index={index}."
                        )
                    scope_sample_ids.append(sample_id)
                    if len(scope_sample_ids) >= self.publish_batch_size:
                        self.manifest._record_producer_scope_sample_ids(
                            scope_sample_ids
                        )
                        scope_sample_ids.clear()
                with self._condition:
                    self._current_index = index
                    self._current_stage = "lookup"
                    self._notify_change_locked()
                if batched_lookup:
                    result = self._produce_index(
                        index,
                        sample_id,
                        lookup_result=prefetched_lookup,
                    )
                else:
                    result = self._produce_index(index, sample_id)
                if (
                    result != "published"
                    and result != "failed"
                    and (isinstance(result, bool) or not isinstance(result, int))
                ):
                    raise RuntimeError(
                        "cost producer index preparation returned an invalid result: "
                        f"index={index}, result={result!r}."
                    )
                if pending and result in {"published", "failed"}:
                    # Keep the unpublished batch as a contiguous suffix of the
                    # durable cursor. This lets cancellation or publication
                    # failure retain a valid resumable session frontier even
                    # when later indexes were already cached or failed.
                    self._publish_prepared_batch(pending)
                    pending.clear()
                with self._condition:
                    if result == "published":
                        self._published_count += 1
                        if self._first_published_at is None:
                            self._first_published_at = time.monotonic()
                    elif result == "failed":
                        self._failed_count += 1
                    elif isinstance(result, int) and not isinstance(result, bool):
                        pending.append((index, sample_id, result))
                        self._pending_publication_count = len(pending)
                    else:
                        raise AssertionError("validated cost preparation result lost")
                    if result in {"published", "failed"}:
                        self._processed_count += 1
                        self._position += 1
                    self._current_index = None
                    self._current_stage = None
                    self._notify_change_locked()
                if pending and (
                    len(pending) >= self.publish_batch_size
                    or self._position + len(pending) >= len(scope)
                ):
                    self._publish_prepared_batch(pending)
                    pending.clear()
            if scope_sample_ids:
                self.manifest._record_producer_scope_sample_ids(scope_sample_ids)
                scope_sample_ids.clear()
            self._validate_completion()
            with self._condition:
                terminal_phase = (
                    CostProducerPhase.CANCELLED
                    if self._cancel_event.is_set()
                    else CostProducerPhase.COMPLETED
                )
                terminal_phase = self._finish_terminal_locked(terminal_phase)
            if terminal_phase is not CostProducerPhase.COMPLETED:
                return
            self._emit_completion_diagnostic()
        except CostProducerCancelled:
            # Cancellation is a normal terminal outcome, not a producer
            # failure.  Keep the explicit phase so readers can distinguish a
            # requested stop from an unexpected structural error, and wake
            # every reader waiting on the producer condition.
            with self._condition:
                self._pending_publication_count = 0
            self._set_cancelled()
        except BaseException as error:
            with self._condition:
                self._pending_publication_count = 0
            self._fail_terminal(error)

    def _validate_completion(self) -> None:
        """Enforce the whole-local-shard coverage invariant before COMPLETED."""

        with self._condition:
            scope = self._scope
            processed = self._processed_count
            published = self._published_count
            failed = self._failed_count
            failures = tuple(self._errors.values())
        if scope is None:
            raise CostProducerError("producer scope was lost before completion")
        total = len(scope)
        if processed != total or published + failed != total:
            raise CostProducerError(
                "cost producer coverage counters are inconsistent: "
                f"processed={processed}, published={published}, failed={failed}, "
                f"total={total}, scope_digest={scope.digest}."
            )
        # A failed index is durable coverage of an error, not successful cost
        # coverage.  Treating ``published + failed == total`` as COMPLETED
        # makes a reader/launcher silently accept a sparse cost universe.  A
        # caller that intentionally accepts this policy must opt in with
        # ``allow_degraded=True``; the terminal marker then remains
        # COMPLETED, with ``status.degraded`` and the durable typed failures
        # making the trade-off explicit.
        if failed and not self.allow_degraded and not self._cancel_event.is_set():
            preview = tuple(
                f"index={failure.index!r}, stage={failure.stage!r}, "
                f"type={failure.error_type}, message={failure.message[:200]}"
                for failure in failures[:8]
            )
            suffix = "..." if len(failures) > len(preview) else ""
            raise CostProducerError(
                "cost producer completed with durable per-index failures; "
                "strict coverage refuses COMPLETED: "
                f"failed={failed}, total={total}, failures={preview!r}{suffix}, "
                f"scope_digest={scope.digest}. Set allow_degraded=True only "
                "when sparse cost coverage is an explicit policy."
            )
        try:
            missing = self.manifest._missing_local_coverage(
                self.manifest._iter_producer_scope_sample_ids(),
                max_entries=total,
            )
            if missing:
                preview = missing.preview
                suffix = "..." if missing.count > len(preview) else ""
                _write_cost_diagnostic(
                    write_warning,
                    "cost producer completion found missing durable coverage",
                    event="cost_producer_coverage_gap",
                    fields={
                        "rank": self.manifest.rank,
                        "rank_id": self.manifest.rank,
                        "scope_digest": scope.digest,
                        "missing_count": missing.count,
                        "missing_preview": preview,
                        "missing_preview_limit": 8,
                        "missing_preview_truncated": missing.count > len(preview),
                        "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                    },
                )
                raise CostProducerError(
                    "cost producer reached the end of its cursor without durable "
                    "coverage for local sample IDs "
                    f"{preview!r}{suffix}; total_missing={missing.count}, "
                    f"scope_digest={scope.digest}."
                )
        finally:
            self.manifest._clear_producer_scope_tracking()

    def _supports_batched_local_lookup(self) -> bool:
        """Return whether the manifest has the built-in batch lookup contract."""

        producer_method = self._produce_index
        manifest_methods = (
            (self.manifest._lookup_local_result, CostManifest._lookup_local_result),
            (self.manifest._lookup_local, CostManifest._lookup_local),
            (
                self.manifest._lookup_failure_local,
                CostManifest._lookup_failure_local,
            ),
        )
        return (
            getattr(producer_method, "__self__", None) is self
            and getattr(producer_method, "__func__", None)
            is CostProducer._produce_index
            and all(
                getattr(method, "__self__", None) is self.manifest
                and getattr(method, "__func__", None) is implementation
                for method, implementation in manifest_methods
            )
        )

    def _produce_index(
        self,
        index: int,
        sample_id: str,
        *,
        lookup_result: tuple[int | None, CostFailure | None] | None = None,
    ) -> str | int:
        """Resolve one cursor entry or return a cost for batched publication."""

        if lookup_result is None:
            cached, failure = self._run_manifest_stage(
                "lookup",
                lambda: _call_manifest_method(
                    self.manifest._lookup_local_result,
                    sample_id,
                    blocking=False,
                ),
            )
        else:
            cached, failure = lookup_result
        if cached is not None:
            return "published"
        if failure is not None:
            self._remember_error(index, failure)
            return "failed"

        row: Any
        try:
            row = self._run_stage(
                "cost_row",
                lambda: self.cost_row(index),  # type: ignore[misc]
            )
            if self._cancel_event.is_set():
                raise CostProducerCancelled("cost producer cancelled")
        except CostProducerCancelled:
            raise
        except BaseException as error:
            # Cancellation discards the result of an in-flight callback.  A
            # callback may raise only after ``cancel()`` has set the event, so
            # checking solely on entry to ``_run_stage`` is insufficient.  Do
            # not turn that cancelled attempt into a sticky failure that would
            # poison a later producer restart for the same cost identity.
            if self._cancel_event.is_set():
                raise CostProducerCancelled("cost producer cancelled") from error
            failure = self._record_failure_with_cancellation_boundary(
                index,
                sample_id,
                "cost_row",
                error,
            )
            if failure is None:
                return "published"
            self._remember_error(index, failure)
            return "failed"
        try:
            cost = _positive_int(
                self._run_stage("cost_fn", lambda: self.cost_fn(row)),
                "cost",
            )
            if self._cancel_event.is_set():
                raise CostProducerCancelled("cost producer cancelled")
        except CostProducerCancelled:
            raise
        except BaseException as error:
            # This also covers validation after the callback (for example a
            # non-positive cost) when cancellation raced the callback return.
            # As with a successful callback result, cancellation wins before a
            # new durable row/failure transition has started.
            if self._cancel_event.is_set():
                raise CostProducerCancelled("cost producer cancelled") from error
            failure = self._record_failure_with_cancellation_boundary(
                index,
                sample_id,
                "cost_fn",
                error,
            )
            if failure is None:
                return "published"
            self._remember_error(index, failure)
            return "failed"
        return cost

    def _publish_prepared_batch(
        self,
        pending: Sequence[tuple[int, str, int]],
    ) -> None:
        """Durably publish computed costs without recomputing on contention."""

        if not pending:
            return
        indexes = tuple(index for index, _sample_id, _cost in pending)
        costs = tuple((sample_id, cost) for _index, sample_id, cost in pending)
        with self._condition:
            self._current_index = indexes[0]
            self._pending_publication_count = len(pending)
            self._notify_change_locked()
        try:
            published = self._run_manifest_stage(
                "publish",
                lambda: self._publish_batch_with_cancellation_boundary(costs),
            )
        except CostProducerCancelled:
            raise
        except BaseException as error:
            # Publication is the durable success boundary. Keep the complete
            # computed batch across retries and fail explicitly if its deadline
            # expires rather than recomputing or silently degrading.
            raise CostProducerError(
                "manifest batch publication failed for "
                f"indexes={indexes!r}: {_bounded_error_message(error, limit=1000)}"
            ) from error
        missing = tuple(
            sample_id for sample_id, _cost in costs if sample_id not in published
        )
        if missing:
            raise CostProducerError(
                "manifest batch publication returned incomplete results for "
                f"sample_ids={missing!r}."
            )
        with self._condition:
            self._published_count += len(pending)
            self._processed_count += len(pending)
            self._position += len(pending)
            self._pending_publication_count = 0
            self._current_index = None
            if self._first_published_at is None:
                self._first_published_at = time.monotonic()
            self._notify_change_locked()

    def _publish_batch_with_cancellation_boundary(
        self,
        costs: Sequence[tuple[str, int]],
    ) -> dict[str, int]:
        """Run one durable batch publication after a linearized cancel check."""

        with self._publication_gate:
            if self._cancel_event.is_set():
                raise CostProducerCancelled("cost producer cancelled")
            return _call_manifest_method(
                self.manifest._publish_local_many,
                costs,
                # Publication is the durable success boundary. It must
                # reconcile any JSONL suffix left by a prior failed SQLite
                # commit before trying the append again.
                blocking=True,
            )

    def _record_failure_with_cancellation_boundary(
        self,
        index: int,
        sample_id: str,
        stage: str,
        error: BaseException,
    ) -> CostFailure | None:
        """Persist a per-index failure only after a linearized cancel check."""

        with self._publication_gate:
            if self._cancel_event.is_set():
                raise CostProducerCancelled("cost producer cancelled")
            return self._record_index_failure(index, sample_id, stage, error)

    def _run_manifest_stage(
        self,
        stage: str,
        operation: Callable[[], Any],
    ) -> Any:
        """Retry one rank-local manifest operation without recomputing cost."""

        deadline = time.monotonic() + self.wait_timeout
        attempts = 0
        budget_warning_emitted = False
        with self._stage(stage):
            while True:
                if self._cancel_event.is_set():
                    raise CostProducerCancelled("cost producer cancelled")
                try:
                    return _manifest_call(operation)
                except _CostManifestBusy:
                    if self._cancel_event.is_set():
                        raise CostProducerCancelled("cost producer cancelled")
                    remaining = deadline - time.monotonic()
                    # A nonblocking lookup is advisory, but it still runs on
                    # the producer's only cursor.  In DDP another rank can
                    # hold the shared SQLite sidecar for several short
                    # transactions; treating the retry hint as a hard cap
                    # would terminate this producer with a false per-index
                    # failure (and make strict coverage fail).  Keep every
                    # manifest stage retrying until its explicit deadline.
                    # The configured retry count remains a warning threshold,
                    # not a correctness limit.  Publication has the same
                    # rule because its computed value must not be discarded.
                    if remaining <= 0.0:
                        raise
                    attempts += 1
                    if not budget_warning_emitted and attempts > self.publish_retries:
                        budget_warning_emitted = True
                        _write_cost_diagnostic(
                            write_warning,
                            "cost producer manifest operation is contended; continuing until wait timeout",
                            event="cost_producer_manifest_contention",
                            fields={
                                "rank": self.manifest.rank,
                                "rank_id": self.manifest.rank,
                                "stage": stage,
                                "attempts": attempts,
                                "configured_publish_retries": self.publish_retries,
                                "wait_timeout_seconds": self.wait_timeout,
                                "remaining_seconds": remaining,
                                "scope_digest": (
                                    None if self._scope is None else self._scope.digest
                                ),
                                "current_index": self._current_index,
                            },
                        )
                    delay = min(self.retry_delay, remaining)
                    if delay > 0.0:
                        self._wait_for_change(delay)

    def _record_index_failure(
        self,
        index: int,
        sample_id: str,
        stage: str,
        error: BaseException,
    ) -> CostFailure | None:
        failure = self.manifest._record_failure_if_unpublished(
            sample_id,
            stage=stage,
            error=error,
            attempts=self.retries + 1,
            index=index,
            metadata={
                "rank": str(self.manifest.rank),
                "scope_digest": "" if self._scope is None else self._scope.digest,
            },
        )
        if failure is None:
            return None
        _write_cost_diagnostic(
            write_warning,
            "cost producer marked an index failed",
            event="cost_producer_index_failed",
            fields={
                "index": index,
                "sample_id": sample_id,
                "stage": stage,
                "error_type": failure.error_type,
                "error": failure.message[:500],
                "rank": self.manifest.rank,
                "rank_id": self.manifest.rank,
                "scope_digest": None if self._scope is None else self._scope.digest,
            },
        )
        return failure

    def _run_stage(self, stage: str, operation: Callable[[], Any]) -> Any:
        last_error: BaseException | None = None
        for attempt in range(self.retries + 1):
            if self._cancel_event.is_set():
                raise CostProducerCancelled("cost producer cancelled")
            try:
                with self._stage(stage):
                    return operation()
            except BaseException as error:
                last_error = error
                # The cancellation notification may arrive while arbitrary
                # user code is running.  Observe it before retry backoff so a
                # missed condition notification cannot strand cancellation for
                # a large configured retry_delay, and so the callback error is
                # not later persisted as a sticky production failure.
                if self._cancel_event.is_set():
                    raise CostProducerCancelled("cost producer cancelled") from error
                if attempt >= self.retries:
                    break
                if self.retry_delay > 0.0:
                    self._wait_for_change(self.retry_delay)
        if last_error is None:
            raise RuntimeError(f"{stage} failed without an exception")
        raise last_error

    @contextmanager
    def _stage(self, stage: str) -> Iterator[None]:
        started = time.monotonic()
        with self._condition:
            self._current_stage = stage
            self._notify_change_locked()
        try:
            yield
        finally:
            elapsed = time.monotonic() - started
            with self._condition:
                previous = self._stage_metrics.get(stage, CostStageStats())
                self._stage_metrics[stage] = CostStageStats(
                    count=previous.count + 1,
                    total_seconds=previous.total_seconds + elapsed,
                    last_seconds=elapsed,
                )
                self._notify_change_locked()
            if self.warn_after > 0.0 and elapsed >= self.warn_after:
                _write_cost_diagnostic(
                    write_warning,
                    "cost producer stage is slow",
                    event="cost_producer_slow",
                    fields={
                        "reason": "stage_latency",
                        "stage": stage,
                        "dominant_stage": stage,
                        "elapsed_seconds": elapsed,
                        "rank": self.manifest.rank,
                        "rank_id": self.manifest.rank,
                        "index": self._current_index,
                        "scope_digest": None
                        if self._scope is None
                        else self._scope.digest,
                    },
                )
            # A stage completion may be the only progress heartbeat between
            # consumer notifications.  Check the frontier timer after
            # updating metrics, while retaining the same throttled warning
            # stream as reader waits.
            self._maybe_report_lag()

    def _set_cancelled(self) -> None:
        with self._condition:
            self._finish_terminal_locked(CostProducerPhase.CANCELLED)

    def _fail_terminal(self, error: BaseException) -> None:
        with self._condition:
            failure_stage = self._current_stage
            failure_index = self._current_index
            retained_failure_detail_count = len(self._errors)
            failure_detail_count = self._failure_detail_seen_count
            failure_detail_evicted_count = self._failure_detail_evicted_count
        with self._condition:
            self._finish_terminal_locked(CostProducerPhase.FAILED, error=error)
        _write_cost_diagnostic(
            write_warning,
            "cost producer failed",
            event="cost_producer_error",
            fields={
                "rank": self.manifest.rank,
                "rank_id": self.manifest.rank,
                "error_type": _bounded_error_type_name(error),
                "error": _bounded_error_message(error, limit=500),
                "stage": failure_stage,
                "index": failure_index,
                "scope_digest": None if self._scope is None else self._scope.digest,
                "retained_failure_detail_count": retained_failure_detail_count,
                "failure_detail_retention_bounded": True,
                "failure_detail_limit": self.failure_detail_limit,
                "failure_detail_upper_bound": self.failure_detail_limit,
                "failure_detail_count": failure_detail_count,
                "failure_detail_evicted_count": failure_detail_evicted_count,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            },
        )

    def _release_producer_lease_locked(self) -> None:
        """Release the live-producer lease; caller holds ``self._condition``."""

        lease = self._producer_lease
        self._producer_lease = None
        if lease is not None:
            lease.close()

    def _emit_completion_diagnostic(self) -> None:
        with self._condition:
            scope = self._scope
            published_count = self._published_count
            failed_count = self._failed_count
            retained_failure_detail_count = len(self._errors)
            failure_detail_count = self._failure_detail_seen_count
            failure_detail_evicted_count = self._failure_detail_evicted_count
            started_at = self._started_at
            completed_at = self._completed_at
        _write_cost_diagnostic(
            write_info,
            "cost producer completed local shard",
            event="cost_producer_complete",
            fields={
                "rank": self.manifest.rank,
                "rank_id": self.manifest.rank,
                "published_count": published_count,
                "failed_count": failed_count,
                "total_count": 0 if scope is None else len(scope),
                "publish_batch_size": self.publish_batch_size,
                "retained_failure_detail_count": retained_failure_detail_count,
                "failure_detail_retention_bounded": True,
                "failure_detail_limit": self.failure_detail_limit,
                "failure_detail_upper_bound": self.failure_detail_limit,
                "failure_detail_count": failure_detail_count,
                "failure_detail_evicted_count": failure_detail_evicted_count,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                "scope_digest": None if scope is None else scope.digest,
                "elapsed_seconds": (
                    None
                    if started_at is None or completed_at is None
                    else completed_at - started_at
                ),
            },
        )

    def _wait_for_change(self, timeout: float) -> None:
        if timeout <= 0.0:
            return
        with self._condition:
            self._condition.wait(timeout=timeout)

    def _notify_change_locked(self) -> None:
        """Wake producer and reader waiters after a state transition.

        Callers must hold ``self._condition``. The generation counter lets a
        reader distinguish a notification that happened before it acquired
        the condition lock from an idle interval, avoiding a check-then-wait
        lost wakeup while retaining polling as a cross-process backstop.
        """

        self._change_generation += 1
        self._condition.notify_all()

    def _scope_position_locked(
        self,
        scope: LocalShardScope,
        index: int,
    ) -> int | None:
        """Resolve a raw index to its declaration position with O(1) memory."""

        if scope._strictly_increasing:
            position = bisect_left(scope.indexes, index)
            if position < len(scope) and scope.indexes[position] == index:
                return position
            return None
        # An arbitrary-order scope already owns a compact membership set for
        # validation.  Do not retain another index->position dictionary: scan
        # the immutable declaration when translating the occasional exact
        # report.  The bitset remains fixed at one bit per scope entry.
        for position, candidate in enumerate(scope.indexes):
            if candidate == index:
                return position
        return None

    def _scope_prefix_count_locked(
        self,
        scope: LocalShardScope,
        watermark: int,
    ) -> int:
        """Count declared raw indexes below a watermark without sorting."""

        if scope._strictly_increasing:
            return bisect_left(scope.indexes, watermark)
        return sum(index < watermark for index in scope.indexes)

    def _report_consumed(self, watermark: int) -> None:
        """Update the legacy rank-local consumer high-water mark."""

        with self._condition:
            if watermark > self._consumer_watermark:
                self._consumer_watermark = watermark
            if watermark > self._legacy_consumer_watermark:
                self._legacy_consumer_watermark = watermark
                # Exact indexes below the legacy watermark are already
                # covered by that prefix. Keep a set union, not two counters.
                if self._consumed_bits is not None and (
                    self._scope is not None or self._initial_scope is not None
                ):
                    selected_scope = (
                        self._scope if self._scope is not None else self._initial_scope
                    )
                    if selected_scope is not None:
                        if selected_scope._strictly_increasing:
                            self._clear_exact_bits_before_locked(
                                self._scope_prefix_count_locked(
                                    selected_scope,
                                    watermark,
                                )
                            )
                        else:
                            self._clear_exact_bits_below_raw_locked(
                                selected_scope,
                                watermark,
                            )
                elif self._consumed_indexes:
                    self._consumed_indexes = {
                        index for index in self._consumed_indexes if index >= watermark
                    }
            self._consumer_coverage = self._consumer_coverage_locked()
            now = time.monotonic()
            if self._consumer_watermark >= 0 and (
                self._first_consumed_at is None
                or self._consumer_coverage > self._last_consumed_coverage
            ):
                if self._first_consumed_at is None:
                    self._first_consumed_at = now
                self._last_consumed_at = now
                self._last_consumed_coverage = self._consumer_coverage
            self._notify_change_locked()
        self._maybe_report_lag()

    def _report_consumed_indexes(self, indexes: Iterable[int]) -> None:
        """Update consumer coverage from exact, potentially shuffled indexes."""

        iterator: Iterator[object] | None = iter(indexes)
        reported = 0
        no_progress_chunks = 0
        try:
            while True:
                chunk: list[int] = []
                exhausted = False
                active_iterator = iterator
                if active_iterator is None:
                    break
                try:
                    for _ in range(_CONSUMER_REPORT_BATCH_SIZE):
                        try:
                            raw_index = next(active_iterator)
                        except StopIteration:
                            exhausted = True
                            break
                        chunk.append(_non_negative_int(raw_index, "index"))
                finally:
                    # Do not keep the last caller-owned value alive across a
                    # limit/validation failure; the bounded chunk is enough
                    # for diagnostics and coverage updates.
                    raw_index = None
                if not chunk:
                    break
                with self._condition:
                    if self._closed:
                        raise RuntimeError("CostProducer is closed.")
                    scope = self._scope
                    if scope is None and self._phase is CostProducerPhase.IDLE:
                        scope = self._initial_scope
                    before_coverage = self._consumer_coverage
                    if scope is not None:
                        outside = tuple(
                            index
                            for index in dict.fromkeys(chunk)
                            if index not in scope
                        )
                        if outside:
                            raise CostScopeError(
                                "consumed indexes are outside the producer scope: "
                                f"indexes={outside[:8]!r}, "
                                f"scope_digest={scope.digest}."
                            )
                    if self._consumed_bits is not None and scope is not None:
                        self._mark_consumed_chunk_locked(scope, chunk)
                    else:
                        retained = {
                            index
                            for index in chunk
                            if index >= self._legacy_consumer_watermark
                        }
                        new_count = len(retained.difference(self._consumed_indexes))
                        if (
                            len(self._consumed_indexes) + new_count
                            > _MAX_PRESTART_CONSUMED_INDEXES
                        ):
                            _write_cost_diagnostic(
                                write_warning,
                                "unscoped consumed-index reports exceeded the bounded hand-off limit",
                                event="cost_producer_consumer_tracking_error",
                                fields={
                                    "rank": self.manifest.rank,
                                    "rank_id": self.manifest.rank,
                                    "reported_index_count": reported + len(chunk),
                                    "retained_index_count": len(self._consumed_indexes),
                                    "retention_bounded": True,
                                    "retention_limit": _MAX_PRESTART_CONSUMED_INDEXES,
                                    "consumer_tracking_backend": "bounded_prestart_set",
                                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                                },
                            )
                            raise CostScopeError(
                                "exact consumed-index reports require a declared scope "
                                f"or at most {_MAX_PRESTART_CONSUMED_INDEXES} pending indexes; "
                                "declare the producer scope before reporting an unbounded stream."
                            )
                        self._consumed_indexes.update(retained)
                    self._consumer_coverage = self._consumer_coverage_locked()
                    after_coverage = self._consumer_coverage
                    now = time.monotonic()
                    if self._first_consumed_at is None:
                        self._first_consumed_at = now
                    if self._consumer_coverage > self._last_consumed_coverage:
                        self._last_consumed_at = now
                        self._last_consumed_coverage = self._consumer_coverage
                    self._notify_change_locked()
                reported += len(chunk)
                if after_coverage > before_coverage:
                    no_progress_chunks = 0
                else:
                    no_progress_chunks += 1
                self._maybe_report_lag()

                # A declared scope has a fixed-size bitmap. Once every
                # declared index is covered, consuming the rest of a caller's
                # iterable can only retain/execute duplicate values. Stop now
                # and let the finally block close a suspended generator.
                if scope is not None and after_coverage >= len(scope):
                    _write_cost_diagnostic(
                        write_info,
                        "cost producer consumed-index reporting reached complete scope coverage",
                        event="cost_producer_consumer_tracking_scope_complete",
                        fields={
                            "rank": self.manifest.rank,
                            "rank_id": self.manifest.rank,
                            "reported_index_count": reported,
                            "scope_entry_count": len(scope),
                            "remaining_stream_ignored": True,
                            "retention_bounded": True,
                            "memory_retention_bounded": True,
                            "disk_retention_bounded": True,
                            "consumer_tracking_backend": (
                                "bytearray_bitset"
                                if self._consumed_bits is not None
                                else "bounded_prestart_set"
                            ),
                            "scope_digest": scope.digest,
                            "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                        },
                    )
                    break
                if no_progress_chunks >= _MAX_CONSUMER_REPORT_NO_PROGRESS_CHUNKS:
                    _write_cost_diagnostic(
                        write_warning,
                        "cost producer consumed-index reporting made no coverage progress",
                        event="cost_producer_consumer_tracking_no_progress",
                        fields={
                            "rank": self.manifest.rank,
                            "rank_id": self.manifest.rank,
                            "reported_index_count": reported,
                            "no_progress_chunks": no_progress_chunks,
                            "no_progress_chunk_limit": (
                                _MAX_CONSUMER_REPORT_NO_PROGRESS_CHUNKS
                            ),
                            "report_batch_size": _CONSUMER_REPORT_BATCH_SIZE,
                            "consumer_coverage": after_coverage,
                            "scope_entry_count": (
                                None if scope is None else len(scope)
                            ),
                            "retention_bounded": True,
                            "memory_retention_bounded": True,
                            "disk_retention_bounded": True,
                            "consumer_tracking_backend": (
                                "bytearray_bitset"
                                if self._consumed_bits is not None
                                else "bounded_prestart_set"
                            ),
                            "scope_digest": (
                                None if scope is None else scope.digest
                            ),
                            "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                        },
                    )
                    raise CostScopeError(
                        "cost producer consumed-index reporting made no coverage "
                        f"progress for {_MAX_CONSUMER_REPORT_NO_PROGRESS_CHUNKS} "
                        "chunks; stop reporting duplicate indexes."
                    )
                if exhausted or len(chunk) < _CONSUMER_REPORT_BATCH_SIZE:
                    break
        finally:
            active_iterator = iterator
            iterator = None
            _close_consumed_index_iterator(active_iterator)
            active_iterator = None
            indexes = ()
        if reported:
            _write_cost_diagnostic(
                write_info,
                "cost producer consumed-index report applied in bounded chunks",
                event="cost_producer_consumer_tracking_report",
                fields={
                    "rank": self.manifest.rank,
                    "rank_id": self.manifest.rank,
                    "reported_index_count": reported,
                    "report_batch_size": _CONSUMER_REPORT_BATCH_SIZE,
                    "consumer_tracking_retention_bounded": self._consumed_bits
                    is not None,
                    "consumer_tracking_backend": (
                        "bytearray_bitset"
                        if self._consumed_bits is not None
                        else "bounded_prestart_set"
                    ),
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                },
            )

    def _mark_consumed_chunk_locked(
        self,
        scope: LocalShardScope,
        indexes: Sequence[int],
    ) -> None:
        """Mark one bounded report batch in the fixed-size coverage bitset."""

        if scope._strictly_increasing:
            for index in indexes:
                position = self._scope_position_locked(scope, index)
                if position is not None and position >= self._exact_bit_floor_position:
                    self._mark_consumed_position_locked(position)
            return
        wanted = {
            index for index in indexes if index >= self._legacy_consumer_watermark
        }
        if not wanted:
            return
        # Resolve all positions in one declaration pass. ``wanted`` is bounded
        # by the report chunk size, and no index->position table is retained.
        for position, candidate in enumerate(scope.indexes):
            if candidate in wanted:
                self._mark_consumed_position_locked(position)
                wanted.remove(candidate)
                if not wanted:
                    break

    def _consumer_coverage_locked(self) -> int:
        """Return distinct legacy-prefix plus exact-index coverage."""

        legacy_watermark = self._legacy_consumer_watermark
        scope = self._scope
        if scope is None and self._phase is CostProducerPhase.IDLE:
            scope = self._initial_scope
        if scope is None:
            # Without a declared scope the raw watermark is provisional. The
            # bounded pre-start hand-off set is the only exact state available.
            legacy_coverage = max(0, legacy_watermark)
        elif legacy_watermark < 0:
            legacy_coverage = 0
        else:
            legacy_coverage = self._scope_prefix_count_locked(scope, legacy_watermark)
        if self._consumed_bits is not None:
            return legacy_coverage + self._consumed_bit_count
        return legacy_coverage + len(self._consumed_indexes)

    def _mark_consumed_position_locked(self, position: int) -> None:
        """Set one exact-coverage bit; caller holds ``self._condition``."""

        bits = self._consumed_bits
        if bits is None:
            return
        byte_index, bit_index = divmod(position, 8)
        mask = 1 << bit_index
        if not bits[byte_index] & mask:
            bits[byte_index] |= mask
            self._consumed_bit_count += 1

    def _clear_exact_bits_before_locked(self, boundary: int) -> None:
        """Drop exact bits subsumed by a legacy prefix watermark."""

        bits = self._consumed_bits
        if bits is None:
            return
        boundary = min(len(bits) * 8, max(self._exact_bit_floor_position, boundary))
        position = self._exact_bit_floor_position
        while position < boundary and position % 8:
            byte_index, bit_index = divmod(position, 8)
            mask = 1 << bit_index
            if bits[byte_index] & mask:
                bits[byte_index] &= ~mask
                self._consumed_bit_count -= 1
            position += 1
        full_byte_stop = boundary // 8
        for byte_index in range(position // 8, full_byte_stop):
            self._consumed_bit_count -= bits[byte_index].bit_count()
            bits[byte_index] = 0
        position = full_byte_stop * 8
        while position < boundary:
            byte_index, bit_index = divmod(position, 8)
            mask = 1 << bit_index
            if bits[byte_index] & mask:
                bits[byte_index] &= ~mask
                self._consumed_bit_count -= 1
            position += 1
        self._exact_bit_floor_position = boundary

    def _clear_exact_bits_below_raw_locked(
        self,
        scope: LocalShardScope,
        watermark: int,
    ) -> None:
        """Clear exact bits subsumed by a raw watermark in arbitrary order."""

        bits = self._consumed_bits
        if bits is None:
            return
        # Declaration order is intentionally preserved for the cursor, so a
        # raw prefix is not a contiguous bit range for shuffled scopes. Scan
        # the immutable scope and clear only matching bits; this uses constant
        # additional memory and avoids retaining a sorted O(N) copy.
        for position, index in enumerate(scope.indexes):
            if index >= watermark:
                continue
            byte_index, bit_index = divmod(position, 8)
            mask = 1 << bit_index
            if bits[byte_index] & mask:
                bits[byte_index] &= ~mask
                self._consumed_bit_count -= 1

    def _report_reader_wait(self, elapsed: float, *, index: int | None) -> None:
        """Report a reader wait that crossed the producer's warning budget."""

        elapsed = _finite_non_negative_float(elapsed, "elapsed")
        self._maybe_report_lag(wait_seconds=elapsed, wait_index=index)

    def _maybe_report_lag(
        self,
        *,
        wait_seconds: float | None = None,
        wait_index: int | None = None,
    ) -> None:
        """Emit a throttled, rank-local slow-producer diagnostic.

        This method only observes producer state.  It never changes the
        cursor, retries a row, or alters reader scheduling.  A warning is
        emitted when either a reader wait crosses ``warn_after`` or the
        consumer's positional coverage has remained ahead of publication for
        that interval.  The latter is checked from ``status()`` as well as
        ``report_consumed()`` so a single consumer notification is sufficient
        to diagnose a persistently lagging producer.
        """

        now = time.monotonic()
        warning_fields: dict[str, object] | None = None
        with self._condition:
            threshold = self.warn_after
            if threshold <= 0.0:
                return
            phase = self._phase
            active = phase in {
                CostProducerPhase.STARTING,
                CostProducerPhase.RUNNING,
            }
            if not active and (wait_seconds is None or wait_seconds < threshold):
                # A terminal producer cannot be the source of an ongoing
                # producer-vs-consumer lag.  A completed producer may still
                # have caused a reader wait, however; that one-shot wait
                # warning is handled below when ``wait_seconds`` is given.
                self._lag_since = None
                return

            consumer_coverage = self._consumer_coverage
            published_coverage = self._published_count
            lag = max(0, consumer_coverage - published_coverage)
            if active and lag > 0:
                if self._lag_since is None:
                    self._lag_since = now
            elif active:
                self._lag_since = None

            lag_seconds = (
                0.0 if self._lag_since is None else max(0.0, now - self._lag_since)
            )
            wait_due = wait_seconds is not None and wait_seconds >= threshold
            lag_due = active and lag > 0 and lag_seconds >= threshold
            if not wait_due and not lag_due:
                return

            # Avoid one warning per polling tick while a slow callback or a
            # large manifest lock remains active.  Use the larger of the
            # configured threshold and poll interval so tiny test thresholds
            # still produce a useful, bounded stream in production.
            throttle = max(threshold, self.poll_interval)
            if (
                self._last_slow_warning_at is not None
                and now - self._last_slow_warning_at < throttle
            ):
                return
            self._last_slow_warning_at = now

            dominant_stage = self._dominant_stage_locked()
            stage_metrics = {
                name: {
                    "count": stats.count,
                    "total_seconds": stats.total_seconds,
                    "average_seconds": stats.average_seconds,
                    "last_seconds": stats.last_seconds,
                }
                for name, stats in self._stage_metrics.items()
            }
            elapsed = (
                0.0 if self._started_at is None else max(0.0, now - self._started_at)
            )
            published_rate = 0.0 if elapsed <= 0.0 else self._published_count / elapsed
            consumer_elapsed = (
                0.0
                if self._first_consumed_at is None
                else max(0.0, now - self._first_consumed_at)
            )
            consumer_rate = (
                0.0
                if consumer_elapsed <= 0.0
                else self._consumer_coverage / consumer_elapsed
            )
            detail = self._last_error
            scope = self._scope
            rank_id = self.manifest.rank if scope is None else scope.rank_id
            warning_fields = {
                "reason": ("coverage_lag" if lag_due else "reader_wait"),
                "execution_scope": (
                    "rank_local_producer"
                    if lag_due
                    else "background_or_foreground_reader"
                ),
                "blocks_train_loop": None,
                "stage": dominant_stage,
                "dominant_stage": dominant_stage,
                "last_progress_stage": (
                    dominant_stage
                    if self._current_stage in {None, "lookup", "claim"}
                    else self._current_stage
                ),
                "rank": rank_id,
                "rank_id": rank_id,
                "world_size": None if scope is None else scope.world_size,
                "scope_digest": None if scope is None else scope.digest,
                "manifest_path": self.manifest.path,
                "producer_phase": phase.value,
                "index": (
                    wait_index if wait_index is not None else self._current_index
                ),
                "current_index": self._current_index,
                "current_stage": self._current_stage,
                "next_position": self._position,
                "cursor_frontier": self._position,
                "published_frontier": published_coverage,
                "published_coverage": published_coverage,
                "processed_count": self._processed_count,
                "failed_count": self._failed_count,
                "total_count": 0 if scope is None else len(scope),
                "consumer_watermark": self._consumer_watermark,
                "consumer_coverage": consumer_coverage,
                "frontier_delta": consumer_coverage - published_coverage,
                "frontier_lag": lag,
                "coverage_lag": lag,
                "lag_seconds": lag_seconds,
                "wait_seconds": wait_seconds,
                "reader_wait_seconds": wait_seconds,
                "warn_after_seconds": threshold,
                "producer_rate_rows_per_second": published_rate,
                "published_rate_rows_per_second": published_rate,
                "consumer_rate_rows_per_second": consumer_rate,
                "queue_depth": self._pending_publication_count,
                "publish_batch_size": self.publish_batch_size,
                "stage_metrics": stage_metrics,
                "last_error": (
                    None
                    if detail is None
                    else {
                        "stage": detail.stage,
                        "error_type": detail.error_type,
                        "message": detail.message,
                        "index": detail.index,
                    }
                ),
            }
        assert warning_fields is not None
        message = (
            "cost producer is behind reported rank-local consumption"
            if warning_fields["reason"] == "coverage_lag"
            else "cost publication did not satisfy a reader wait within the warning budget"
        )
        _write_cost_diagnostic(
            write_warning,
            message,
            event="cost_producer_slow",
            fields=warning_fields,
        )

    def _dominant_stage_locked(self) -> str:
        """Return the active or historically slowest producer stage."""

        if self._current_stage is not None:
            # Lookup/claim polling is scheduler work from the consumer's
            # point of view.  Keep the more detailed ``current_stage`` in the
            # event, but use the stable stage vocabulary for attribution.
            if self._current_stage in {"lookup", "claim"}:
                return "schedule"
            return self._current_stage
        if self._stage_metrics:
            return max(
                self._stage_metrics.items(),
                key=lambda item: item[1].total_seconds,
            )[0]
        return "schedule"

    def _remember_error(self, index: int, failure: CostFailure) -> None:
        """Store one per-index failure in a bounded status preview.

        The manifest has already persisted the complete failure, so retaining
        every ``CostFailure`` object here would only duplicate potentially
        large messages/metadata.  Keep the newest entries for local status
        diagnostics and expose truncation through the status snapshot.
        """

        growth_fields: dict[str, object] | None = None
        truncation_fields: dict[str, object] | None = None
        with self._condition:
            is_new = index not in self._errors
            if not is_new:
                # A repeated lookup can refresh a detail without consuming a
                # new preview slot or changing the recency order.
                self._errors[index] = failure
            else:
                if len(self._errors) >= self.failure_detail_limit:
                    evicted_index = self._error_order.popleft()
                    self._errors.pop(evicted_index, None)
                    self._failure_detail_evicted_count += 1
                    if not self._failure_detail_truncation_logged:
                        self._failure_detail_truncation_logged = True
                        truncation_fields = {
                            "rank": self.manifest.rank,
                            "rank_id": self.manifest.rank,
                            "index": index,
                            "evicted_index": evicted_index,
                            "retained_failure_detail_count": len(self._errors),
                            "failure_detail_count": self._failure_detail_seen_count + 1,
                            "failure_detail_evicted_count": self._failure_detail_evicted_count,
                            "failure_detail_retention_bounded": True,
                            "failure_detail_limit": self.failure_detail_limit,
                            "failure_detail_upper_bound": self.failure_detail_limit,
                            "scope_digest": (
                                None if self._scope is None else self._scope.digest
                            ),
                            "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                        }
                self._errors[index] = failure
                self._error_order.append(index)
            if is_new:
                self._failure_detail_seen_count += 1
            retained = len(self._errors)
            if retained >= self._next_error_retention_log:
                while self._next_error_retention_log <= retained:
                    self._next_error_retention_log = (
                        1024
                        if self._next_error_retention_log < 1024
                        else self._next_error_retention_log * 4
                    )
                growth_fields = {
                    "rank": self.manifest.rank,
                    "rank_id": self.manifest.rank,
                    "index": index,
                    "stage": failure.stage,
                    "retained_failure_detail_count": retained,
                    "failure_detail_count": self._failure_detail_seen_count,
                    "failure_detail_evicted_count": self._failure_detail_evicted_count,
                    "failure_detail_retention_bounded": True,
                    "failure_detail_limit": self.failure_detail_limit,
                    "failure_detail_upper_bound": self.failure_detail_limit,
                    "status_snapshot_copies_failure_details": True,
                    "scope_digest": (
                        None if self._scope is None else self._scope.digest
                    ),
                    "scope_index_count": (
                        0 if self._scope is None else len(self._scope)
                    ),
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                }
            self._notify_change_locked()
        if growth_fields is not None:
            _write_cost_diagnostic(
                write_warning,
                "cost producer retained failure-detail table is growing",
                event="cost_producer_failure_retention_growth",
                fields=growth_fields,
            )
        if truncation_fields is not None:
            _write_cost_diagnostic(
                write_warning,
                "cost producer failure-detail preview reached its configured limit",
                event="cost_producer_failure_retention_truncated",
                fields=truncation_fields,
            )


@runtime_checkable
class CostSource(Protocol):
    """Planner protocol for cost sources needing the sample index."""

    def cost_for(self, index: int, row: Any) -> int: ...


class ManifestCostSource:
    """Read durable costs, with explicit legacy producer-side helpers."""

    cost_row_required = False

    def __init__(
        self,
        manifest: CostManifest,
        cost_fn: Callable[[Any], int] | None,
        sample_id: Callable[[int], str],
        prefetch: Callable[[int], bool] | None = None,
        prefetch_window: int = _DEFAULT_PREFETCH_WINDOW,
        *,
        claim_timeout: float = 300.0,
        wait_timeout: float = _DEFAULT_WAIT_TIMEOUT,
        poll_interval: float = 0.05,
        producer: CostProducer | None = None,
        scope: LocalShardScope | None = None,
        identity: CostIdentity | CostContext | None = None,
        failure_detail_limit: int = _DEFAULT_FAILURE_DETAIL_LIMIT,
    ) -> None:
        if not isinstance(manifest, CostManifest):
            raise TypeError("manifest must be a CostManifest.")
        if cost_fn is not None and not callable(cost_fn):
            raise TypeError("cost_fn must be callable or None.")
        if not callable(sample_id):
            raise TypeError("sample_id must be callable.")
        if prefetch is not None and not callable(prefetch):
            raise TypeError("prefetch must be callable or None.")
        if isinstance(prefetch_window, bool) or not isinstance(prefetch_window, int):
            raise TypeError("prefetch_window must be an integer.")
        if prefetch_window < 0:
            raise ValueError("prefetch_window must be non-negative.")
        if prefetch_window > _MAX_COST_CONFIG_ENTRIES:
            _cost_limit_diagnostic(
                "prefetch_window exceeds the bounded configuration limit",
                event="cost_config_limit_rejected",
                fields={
                    "field": "prefetch_window",
                    "config_limit": _MAX_COST_CONFIG_ENTRIES,
                    "observed_value": prefetch_window,
                    "retention_bounded": True,
                    "memory_retention_bounded": True,
                    "disk_retention_bounded": True,
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                },
            )
            raise ValueError(
                "prefetch_window must not exceed "
                f"{_MAX_COST_CONFIG_ENTRIES} to keep cost buffers bounded."
            )
        if producer is not None and not isinstance(producer, CostProducer):
            raise TypeError("producer must be a CostProducer or None.")
        if scope is not None and not isinstance(scope, LocalShardScope):
            raise TypeError("scope must be a LocalShardScope or None.")
        if identity is not None and not isinstance(
            identity, (CostIdentity, CostContext)
        ):
            raise TypeError("identity must be CostIdentity, CostContext, or None.")
        if scope is not None and scope.rank_id != manifest.rank:
            raise CostScopeError(
                "cost source scope rank does not match manifest rank: "
                f"scope_rank={scope.rank_id}, manifest_rank={manifest.rank}."
            )
        if scope is not None:
            # This is a read-only handshake.  It validates both the
            # rank-local fields (rank/world/revision/sharding/scope digest)
            # and the root identity (signature/universe/metadata), while
            # still allowing a source to be constructed before its producer
            # has persisted an identity file.
            identity = manifest._validate_scope_identity(scope, identity)
        elif identity is not None:
            # An identity declaration is meaningful even when the caller has
            # not supplied a scope.  Validate its root context eagerly so a
            # cached/global reader cannot be attached to a different cost
            # universe and only fail after the first lookup.
            identity = manifest._validate_identity_context(
                identity,
                label="requested cost identity",
            )
        if producer is not None and producer.manifest.rank != manifest.rank:
            raise CostScopeError(
                "cost source producer rank does not match manifest rank: "
                f"producer_rank={producer.manifest.rank}, "
                f"manifest_rank={manifest.rank}."
            )
        claim_timeout = positive_float("claim_timeout", claim_timeout)
        wait_timeout = positive_float("wait_timeout", wait_timeout)
        poll_interval = positive_float("poll_interval", poll_interval)
        failure_detail_limit = _bounded_positive_int(
            failure_detail_limit,
            "failure_detail_limit",
        )
        self.manifest = manifest
        self.cost_fn = cost_fn
        self.sample_id = sample_id
        self._prefetch_submit = prefetch
        self.prefetch_window = prefetch_window
        self.claim_timeout = claim_timeout
        self.wait_timeout = wait_timeout
        self.poll_interval = poll_interval
        self.failure_detail_limit = failure_detail_limit
        self._producer_lock = threading.Lock()
        self._producer_queue: Queue[int] = Queue(maxsize=max(1, prefetch_window))
        self._producer_pending: set[int] = set()
        # Never retain user exception objects here: an exception carries its
        # traceback, whose frames can keep arbitrary callback locals alive.
        # The durable ledger and this bounded text snapshot preserve the
        # diagnostic contract without retaining those object graphs.
        self._producer_errors: dict[int, _LegacyFailureCause] = {}
        self._producer_error_seen_count = 0
        self._producer_error_evicted_count = 0
        self._producer_error_truncation_logged = False
        self._next_producer_error_retention_log = 1
        self._producer_thread: threading.Thread | None = None
        self._producer_closed = threading.Event()
        self._cost_row: Callable[[int], Any] | None = None
        self._producer: CostProducer | None = None
        self._reader: CostReader | None = None
        self._scope = scope
        self._identity = identity
        self._wait_stats_lock = threading.Lock()
        self._wait_count = 0
        self._wait_total_seconds = 0.0
        self._ready_lock = threading.Lock()
        self._ready_frontier = 0
        self._ready_manifest_revision: int | None = None
        if producer is not None:
            self.attach_producer(producer, scope=scope, identity=identity)

    def bind(self, cost_row: Callable[[int], Any]) -> None:
        """Bind a row accessor for an explicit producer-side computation.

        Binding alone never starts work.  New code should pass the callback to
        :class:`CostProducer` directly; this method remains as a narrow
        compatibility hook for callers that construct the source first.
        """

        if not callable(cost_row):
            raise TypeError("cost_row must be callable.")
        with self._producer_lock:
            if self._producer_closed.is_set():
                raise RuntimeError("ManifestCostSource is closed.")
            if self._cost_row is not None and self._cost_row != cost_row:
                raise RuntimeError(
                    "ManifestCostSource is already bound to another dataset."
                )
            self._cost_row = cost_row

    def attach_producer(
        self,
        producer: CostProducer,
        *,
        scope: LocalShardScope | None = None,
        identity: CostIdentity | CostContext | None = None,
    ) -> CostReader:
        """Attach an already-started producer and return a read-only reader."""

        if not isinstance(producer, CostProducer):
            raise TypeError("producer must be a CostProducer.")
        if producer.manifest is not self.manifest:
            # Distinct handles may point to the same path.  Comparing the
            # canonical path keeps attachment useful across those handles
            # while still rejecting an unrelated manifest.
            if producer.manifest.path.resolve() != self.manifest.path.resolve():
                raise ValueError("producer and source must use the same manifest.")
        if producer.manifest.rank != self.manifest.rank:
            raise CostScopeError(
                "producer and source manifest ranks must match: "
                f"producer_rank={producer.manifest.rank}, "
                f"source_rank={self.manifest.rank}."
            )
        if scope is not None and not isinstance(scope, LocalShardScope):
            raise TypeError("scope must be a LocalShardScope or None.")
        if identity is not None and not isinstance(
            identity, (CostIdentity, CostContext)
        ):
            raise TypeError("identity must be CostIdentity, CostContext, or None.")
        with self._producer_lock:
            if self._producer_closed.is_set():
                raise RuntimeError("ManifestCostSource is closed.")
            if self._producer is not None and self._producer is not producer:
                raise RuntimeError(
                    "ManifestCostSource is already attached to a producer."
                )
            # Resolve the producer declaration while its lock is held. The
            # reader bind below takes the same producer -> reader order, so an
            # interleaved start either exposes the final scope or fails with a
            # structural mismatch instead of leaving this source global.
            with producer._lock:
                producer_scope = producer._scope
                if producer_scope is None and producer._phase is CostProducerPhase.IDLE:
                    producer_scope = producer._initial_scope
                producer_identity = producer._identity
                if (
                    producer_identity is None
                    and producer._phase is CostProducerPhase.IDLE
                ):
                    producer_identity = producer._initial_identity
            declared_scope = self._scope
            declared_identity = self._identity
            # A source scope is an immutable declaration.  Do not silently
            # retarget it when an unstarted/started producer is attached.
            for candidate, label in (
                (scope, "source and requested scopes"),
                (producer_scope, "source and producer scopes"),
            ):
                if declared_scope is not None and candidate is not None:
                    if candidate.rank_id != declared_scope.rank_id or (
                        candidate.world_size != declared_scope.world_size
                    ):
                        raise CostScopeError(f"{label} disagree on rank/world_size.")
                    if candidate.digest != declared_scope.digest:
                        raise CostScopeError(
                            f"{label} must have the same scope_digest."
                        )
            if scope is not None and producer_scope is not None:
                if scope.rank_id != producer_scope.rank_id or (
                    scope.world_size != producer_scope.world_size
                ):
                    raise CostScopeError(
                        "producer and source scopes disagree on rank/world_size."
                    )
                if scope.digest != producer_scope.digest:
                    raise CostScopeError(
                        "producer and source scopes must have the same scope_digest."
                    )

            if scope is not None:
                selected_scope = scope
            elif producer_scope is not None:
                selected_scope = producer_scope
            else:
                selected_scope = declared_scope
            if selected_scope is not None:
                if selected_scope.rank_id != self.manifest.rank:
                    raise CostScopeError(
                        "producer scope rank does not match source manifest rank: "
                        f"scope_rank={selected_scope.rank_id}, "
                        f"manifest_rank={self.manifest.rank}."
                    )

            selected_identity = identity
            if selected_identity is None:
                selected_identity = declared_identity
            if selected_identity is None:
                selected_identity = producer_identity
            if selected_identity is not None and producer_identity is not None:
                _assert_identity_match(
                    selected_identity,
                    producer_identity,
                    scope=selected_scope,
                    label="producer/source identity",
                )
            if selected_scope is not None:
                selected_identity = self.manifest._validate_scope_identity(
                    selected_scope,
                    selected_identity,
                )
            elif selected_identity is not None:
                selected_identity = self.manifest._validate_identity_context(
                    selected_identity,
                    label="producer/source identity",
                )
            elif isinstance(self.manifest.identity, CostIdentity):
                selected_identity = self.manifest._validate_identity_context(
                    self.manifest.identity,
                    label="persisted cost identity",
                )

            # ``reader()`` is intentionally allowed before a producer is
            # attached.  Keep that object as the source's single consumer
            # surface and bind it in place here; replacing it would leave a
            # caller holding a permanently detached reader while the source
            # silently switched to a different object.  A reader that was
            # explicitly closed is the one exception: it cannot be rebound,
            # so create a fresh view for the new attachment.
            reader = self._reader
            if reader is not None:
                try:
                    reader._bind_producer(
                        producer,
                        scope=selected_scope,
                        identity=selected_identity,
                    )
                except RuntimeError:
                    # ``CostReader._bind_producer`` raises this exact class
                    # for a closed view.  Do not mask the other RuntimeError
                    # (which means the view is already bound to another
                    # producer) by silently replacing a live reader.
                    with reader._lock:
                        closed = reader._closed
                    if not closed:
                        raise
                    reader = None
            if reader is None:
                reader = CostReader(
                    self.manifest,
                    self.sample_id,
                    producer=producer,
                    scope=selected_scope,
                    identity=selected_identity,
                    wait_timeout=self.wait_timeout,
                    poll_interval=self.poll_interval,
                )
            # All fallible validation and reader binding is complete.  Commit
            # the source-level attachment only after those operations have
            # succeeded so a concurrent identity/scope conflict cannot leave
            # ``_producer``, ``_scope`` and ``_identity`` pointing at a
            # producer that the returned reader did not accept.
            # ``_bind_producer`` may have observed a scope published by
            # ``start()`` after the earlier snapshot.  Use the bound reader
            # as the commit source so the source cannot remain global while
            # its consumer is already rank-local.
            with reader._lock:
                bound_scope = reader.scope
                bound_identity = reader.identity
            if bound_scope is not None:
                selected_scope = bound_scope
            if bound_identity is not None:
                selected_identity = bound_identity
            self._producer = producer
            self._scope = selected_scope
            self._identity = selected_identity
            self._reader = reader
            return reader

    @property
    def producer(self) -> CostProducer | None:
        """Return the explicitly attached producer, if any."""

        return self._producer

    def reader(self) -> CostReader:
        """Return the consumer-only reader surface for this source."""

        # Serialize creation with ``attach_producer``.  In particular, a
        # caller racing ``reader()`` against attachment must observe the same
        # object that gets rebound above, never a second detached reader.
        with self._producer_lock:
            if self._producer_closed.is_set():
                raise RuntimeError("ManifestCostSource is closed.")
            reader = self._reader
            if reader is None:
                reader = CostReader(
                    self.manifest,
                    self.sample_id,
                    producer=self._producer,
                    scope=self._scope,
                    identity=self._identity,
                    wait_timeout=self.wait_timeout,
                    poll_interval=self.poll_interval,
                )
                self._reader = reader
            return reader

    def _sync_reader_declaration(
        self,
    ) -> tuple[LocalShardScope | None, CostIdentity | CostContext | None]:
        """Mirror a producer-bound reader's deferred declaration.

        A source may be attached before its producer receives a scope in
        ``start(scope)``.  The reader handshake is authoritative in that
        interval; sync it back before selecting a manifest namespace so the
        source never remains on a manifest-wide lookup after startup.
        """

        with self._producer_lock:
            scope = self._scope
            identity = self._identity
            reader = self._reader
            if reader is None:
                return scope, identity
            with reader._lock:
                reader_scope = reader.scope
                reader_identity = reader.identity
            if scope is not None and reader_scope is not None:
                if scope.digest != reader_scope.digest:
                    raise CostScopeError(
                        "cost source and reader scopes must have the same scope_digest."
                    )
            elif scope is None and reader_scope is not None:
                scope = reader_scope
                self._scope = scope
            if identity is not None and reader_identity is not None:
                _assert_identity_match(
                    identity,
                    reader_identity,
                    scope=scope,
                    label="cost source and reader identities",
                )
            elif identity is None and reader_identity is not None:
                identity = reader_identity
                self._identity = identity
            return scope, identity

    @property
    def scope(self) -> LocalShardScope | None:
        """Return the effective rank-local scope, including deferred startup."""

        scope, _identity = self._sync_reader_declaration()
        return scope

    @property
    def identity(self) -> CostIdentity | CostContext | None:
        """Return the effective identity, including deferred startup."""

        _scope, identity = self._sync_reader_declaration()
        return identity

    def _lookup_method(self) -> Callable[..., Any]:
        """Select the local namespace for an explicitly scoped source."""

        scope, _identity = self._sync_reader_declaration()
        return (
            self.manifest._lookup_local if scope is not None else self.manifest._lookup
        )

    def _failure_lookup_method(self) -> Callable[..., Any]:
        """Select the local failure namespace for an explicitly scoped source."""

        scope, _identity = self._sync_reader_declaration()
        return (
            self.manifest._lookup_failure_local
            if scope is not None
            else self.manifest._lookup_failure
        )

    @property
    def _local_namespace(self) -> bool:
        """Whether producer-side compatibility paths are rank-local."""

        scope, _identity = self._sync_reader_declaration()
        return scope is not None

    def _clear_legacy_failure(
        self,
        sample_id: str,
        *,
        blocking: bool = True,
    ) -> None:
        """Clear one retryable background failure marker best-effort."""

        try:
            _manifest_call(
                lambda: self.manifest._clear_legacy_failure(
                    sample_id,
                    blocking=blocking,
                )
            )
        except _CostManifestBusy:
            # A marker is advisory coordination state.  A busy cleanup can be
            # retried by the next direct call; never turn a successful cost
            # publication into a user-visible lock error.
            return

    def _legacy_failure_for_sample(
        self,
        sample_id: str,
        *,
        blocking: bool = False,
    ) -> _LegacyFailureDetail | None:
        """Return a durable retryable legacy failure, if the probe is free."""

        try:
            return _manifest_call(
                lambda: self.manifest._lookup_legacy_failure(
                    sample_id,
                    blocking=blocking,
                )
            )
        except _CostManifestBusy:
            # Nonblocking probes are advisory.  The caller's normal bounded
            # wait path remains responsible for the definitive lookup.
            return None

    def _legacy_failure_for_index(
        self,
        index: int,
        *,
        sample_id: str | None = None,
        blocking: bool = False,
    ) -> _LegacyFailureDetail | None:
        """Look up a durable retryable failure for an indexed request."""

        resolved_sample_id = (
            _nonempty_string(sample_id, "sample_id")
            if sample_id is not None
            else _nonempty_string(self.sample_id(index), "sample_id")
        )
        return self._legacy_failure_for_sample(
            resolved_sample_id,
            blocking=blocking,
        )

    def get(
        self,
        index: int,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> int:
        """Read one durable cost; never compute or enqueue a miss."""

        return self.reader().get(
            index,
            timeout=timeout,
            cancel_event=cancel_event,
        )

    def try_get(self, index: int) -> int | None:
        """Return a published cost without waiting or invoking callbacks."""

        return self.reader().try_get(index)

    def wait_for(
        self,
        indexes: Iterable[int],
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[int, int]:
        """Return a group of durable costs using one bounded deadline."""

        return self.reader().wait_for(
            indexes,
            timeout=timeout,
            cancel_event=cancel_event,
        )

    def _wait_for_cancelable(
        self,
        indexes: Iterable[int],
        *,
        timeout: float | None = None,
        cancel_event: threading.Event,
    ) -> dict[int, int]:
        """Private bucket-runtime hook for interruptible pool waits."""

        return self.wait_for(indexes, timeout=timeout, cancel_event=cancel_event)

    def declare_scope(
        self,
        scope: LocalShardScope,
        *,
        identity: CostIdentity | CostContext | None = None,
    ) -> None:
        """Verify the reader's rank-local scope without starting production."""

        reader = self.reader()
        reader.declare_scope(scope, identity=identity)
        # Keep the source-level declaration in sync with its reader.  Without
        # this assignment a later ``attach_producer`` call could observe
        # ``self._scope is None`` and silently replace the scope just declared
        # by the caller.
        with self._producer_lock:
            if self._scope is not None and self._scope.digest != scope.digest:
                raise CostScopeError(
                    "cost source scope cannot change after declaration."
                )
            self._scope = scope
            self._identity = reader.identity

    def declare_epoch(self, epoch: int, *, order_id: str, seed: int) -> None:
        """Record read-side epoch/order metadata on the consumer surface."""

        self.reader().declare_epoch(epoch, order_id=order_id, seed=seed)

    def report_consumed(self, watermark: int) -> None:
        """Forward a coordinator-proven exclusive raw-prefix watermark."""

        self.reader().report_consumed(watermark)

    def report_consumed_indexes(self, indexes: Iterable[int]) -> None:
        """Report exact consumed indexes without triggering producer work."""

        self.reader().report_consumed_indexes(indexes)

    def status(self) -> CostReaderStatus:
        """Return reader and producer progress without blocking."""

        return self.reader().status()

    @property
    def prefetch_enabled(self) -> bool:
        """Whether a legacy explicit demand callback is available.

        This flag is retained for introspection only.  ``cost_for`` and the
        planner never use it to start work; a whole-shard :class:`CostProducer`
        must be started explicitly.
        """

        return (
            not self._producer_closed.is_set()
            and self.prefetch_window > 0
            and (self._prefetch_submit is not None)
        )

    def ready(self, sample_count: int) -> bool:
        """Return whether the durable manifest covers this dataset revision.

        Row count is only a cheap negative gate: stale or unrelated rows cannot
        substitute for a missing expected sample ID. The source verifies the
        current dataset's IDs against the durable random-access index and keeps
        a process-local dense frontier so incomplete warmup epochs only revisit
        the first previously missing suffix.
        """

        expected = _non_negative_int(sample_count, "sample_count")
        declared_scope, declared_identity = self._sync_reader_declaration()
        if declared_scope is not None:
            # ``ready`` is often used as a cheap cache probe before planning.
            # A row in the rank shard is not trustworthy until the matching
            # per-rank identity is durable; otherwise a legacy/context-only
            # row from an older scope could make this source report ready.
            if self.manifest._read_identity_file() is None:
                return False
            # Preserve identity conflicts as hard errors.  At this point a
            # file is present, so ``require_persisted`` can only succeed or
            # report a real rank/revision/signature mismatch.
            validated_identity = self.manifest._validate_scope_identity(
                declared_scope,
                declared_identity,
                require_persisted=True,
            )
            with self._producer_lock:
                self._identity = validated_identity
        # For an explicitly scoped source, ``sample_count`` is commonly the
        # global dataset length while the manifest only owns a sparse rank
        # shard.  Treat it as an upper bound on the number of declared scope
        # entries rather than probing indexes ``0..sample_count`` (which can
        # belong to another rank).  Passing the local scope length retains the
        # natural "check the complete scope" interpretation.
        scope_indexes = None if declared_scope is None else declared_scope.indexes
        target_count = (
            expected if scope_indexes is None else min(expected, len(scope_indexes))
        )
        with self._ready_lock:
            while True:
                actual = (
                    len(self.manifest)
                    if scope_indexes is None
                    else self.manifest._count(local=True)
                )
                if actual < target_count:
                    return False
                revision = self.manifest._revision
                if self._ready_manifest_revision != revision:
                    self._ready_frontier = 0
                    self._ready_manifest_revision = revision
                if self._ready_frontier > target_count:
                    raise RuntimeError(
                        "cost readiness sample_count decreased after coverage was verified."
                    )
                if self._ready_frontier == target_count:
                    return True
                start = self._ready_frontier
                if scope_indexes is None:
                    requested = (
                        self.sample_id(index) for index in range(start, target_count)
                    )
                else:
                    requested = (
                        self.sample_id(index)
                        for index in scope_indexes[start:target_count]
                    )
                covered = self.manifest._covered_prefix(
                    requested,
                    local=declared_scope is not None,
                    max_entries=target_count - start,
                )
                self._ready_frontier += covered
                if self.manifest._revision != revision:
                    self._ready_frontier = 0
                    continue
                return self._ready_frontier == target_count

    def cost_for(self, index: int, row: Any = None) -> int:
        """Wait for and return a producer-published cost.

        ``row`` remains in the signature for the planner protocol, but it is
        intentionally ignored.  A miss is handled by the attached explicit
        producer (or reported immediately when no producer is attached); this
        method never calls ``cost_row``, ``cost_fn`` or a per-index demand API.
        """

        del row
        return self.get(index)

    def _acquire_legacy_writer_lease(self) -> FileLease:
        """Acquire the shared rank writer lease without waiting on a producer."""

        lease = FileLease(
            self.manifest.producer_lease_path,
            mode="shared",
        )
        try:
            lease.acquire()
        except FileLockError as error:
            raise _CostProducerLeaseBusy(
                "an explicit CostProducer owns this rank-local manifest"
            ) from error
        return lease

    def _try_compute(
        self,
        sample_id: str,
        row: Any,
        *,
        blocking: bool,
        deadline: float | None = None,
    ) -> int | None:
        """Compute and publish one miss without waiting for another owner."""

        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        if self._producer is not None:
            raise RuntimeError(
                "ManifestCostSource is attached to an explicit CostProducer; "
                "demand computation is disabled on the reader surface."
            )
        if self.cost_fn is None:
            raise RuntimeError(
                "ManifestCostSource has no cost_fn; attach an explicit "
                "CostProducer or call only its read-only methods."
            )
        # A legacy background failure is a retryable coordination marker, not
        # the sticky failure contract exposed by ``failure_rows``.  Explicit
        # demand computation therefore clears it before checking terminal
        # sticky state, preserving the historical retry behavior.
        self._clear_legacy_failure(sample_id, blocking=blocking)
        existing_failure = _manifest_call(
            lambda: _call_manifest_method(
                self._failure_lookup_method(),
                sample_id,
                blocking=blocking,
            )
        )
        if existing_failure is not None:
            raise CostProductionError.from_failure(existing_failure)
        cached = _manifest_call(
            lambda: _call_manifest_method(
                self._lookup_method(),
                sample_id,
                blocking=blocking,
            )
        )
        if cached is not None:
            return cached

        # Legacy demand writers may still run concurrently with each other;
        # their per-sample claims retain that single-flight behavior.  The
        # shared rank lease prevents either one from entering its callback
        # while a whole-shard explicit producer owns the exclusive lane.
        writer_lease = self._acquire_legacy_writer_lease()
        try:
            # The cache may have been filled between the optimistic lookup and
            # lease acquisition.  Recheck both terminal states while holding
            # the lease so an explicit producer cannot start between this
            # decision and the callback.
            self._clear_legacy_failure(sample_id, blocking=blocking)
            existing_failure = _manifest_call(
                lambda: _call_manifest_method(
                    self._failure_lookup_method(),
                    sample_id,
                    blocking=blocking,
                )
            )
            if existing_failure is not None:
                raise CostProductionError.from_failure(existing_failure)
            cached = _manifest_call(
                lambda: _call_manifest_method(
                    self._lookup_method(),
                    sample_id,
                    blocking=blocking,
                )
            )
            if cached is not None:
                return cached
            with _durable_write_gate(
                self.manifest,
                blocking=blocking,
                deadline=deadline,
            ):
                claim = _manifest_call(
                    lambda: _call_manifest_method(
                        self.manifest._try_claim,
                        sample_id,
                        lease_seconds=self.claim_timeout,
                        blocking=blocking,
                        local=self._local_namespace,
                    )
                )
            if claim is None:
                # A concurrent legacy publisher may have completed between
                # the second lookup and the claim transition.
                return _manifest_call(
                    lambda: _call_manifest_method(
                        self._lookup_method(),
                        sample_id,
                        blocking=blocking,
                    )
                )
            try:
                cost = _positive_int(self.cost_fn(row), "cost")
                published = self._publish_claim_with_retry(
                    claim,
                    cost,
                    blocking=blocking,
                    deadline=deadline,
                )
                return published
            except _CostManifestBusy:
                # Publication can lose the lock after an expensive
                # calculation. Keep the legacy cleanup best effort; the rank
                # lease remains held until this attempt has fully unwound.
                _release_claim_best_effort(
                    self.manifest,
                    claim,
                    blocking=blocking,
                )
                raise
            except BaseException:
                _release_claim_best_effort(
                    self.manifest,
                    claim,
                    blocking=blocking,
                )
                raise
        finally:
            writer_lease.close()

    def _publish_claim_with_retry(
        self,
        claim: _CostClaim,
        cost: int,
        *,
        blocking: bool,
        deadline: float | None,
        max_retries: int | None = None,
        retry_delay: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> int | None:
        """Publish one computed value without abandoning its ownership claim.

        Durable publication is deliberately serialized by
        :func:`_durable_write_gate`, while the expensive cost calculation stays
        outside that gate.  A blocking producer keeps retrying the same claim
        when SQLite or a file lock is busy, so contention cannot force a
        second expensive computation (or leave an unreleased claim behind).
        """

        if max_retries is not None:
            max_retries = _non_negative_int(max_retries, "publish_retries")
        if retry_delay is not None:
            retry_delay = _finite_non_negative_float(retry_delay, "retry_delay")
        if cancel_event is not None and not isinstance(cancel_event, threading.Event):
            raise TypeError("cancel_event must be a threading.Event or None.")
        attempts = 0
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise CostProducerCancelled("cost producer cancelled")
            # A single manifest append/commit is the in-flight publication
            # boundary and is allowed to finish once it has acquired the
            # durable-write gate. Before that boundary, cap each lock attempt
            # to one polling slice so cancellation can interrupt contention.
            attempt_deadline = deadline
            if cancel_event is not None:
                slice_deadline = time.monotonic() + self.poll_interval
                if attempt_deadline is None or slice_deadline < attempt_deadline:
                    attempt_deadline = slice_deadline
            try:
                with _durable_write_gate(
                    self.manifest,
                    blocking=blocking,
                    deadline=attempt_deadline,
                ):
                    return _manifest_call(
                        lambda: _call_manifest_method(
                            self.manifest._publish_claim,
                            claim,
                            cost,
                            blocking=blocking,
                        )
                    )
            except _CostManifestBusy:
                if cancel_event is not None and cancel_event.is_set():
                    raise CostProducerCancelled("cost producer cancelled")
                # An explicit producer may cap publication retries while
                # retaining the same claim token.  Direct source callers that
                # omit ``max_retries`` remain bounded by their deadline.
                if not blocking or (
                    max_retries is not None and attempts >= max_retries
                ):
                    raise
                attempts += 1
                delay = self.poll_interval if retry_delay is None else retry_delay
                if deadline is None:
                    if delay > 0.0:
                        if cancel_event is None:
                            time.sleep(delay)
                        elif cancel_event.wait(delay):
                            raise CostProducerCancelled("cost producer cancelled")
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise
                delay = min(delay, remaining)
                if cancel_event is None:
                    time.sleep(delay)
                elif cancel_event.wait(delay):
                    raise CostProducerCancelled("cost producer cancelled")

    def _publish_claims_with_retry(
        self,
        claim_costs: Iterable[tuple[_CostClaim, int]],
        *,
        blocking: bool,
        deadline: float | None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, int | None]:
        """Retry one batch publication without recomputing its costs."""

        if cancel_event is not None and not isinstance(cancel_event, threading.Event):
            raise TypeError("cancel_event must be a threading.Event or None.")
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise CostProducerCancelled("cost producer cancelled")
            attempt_deadline = deadline
            if cancel_event is not None:
                slice_deadline = time.monotonic() + self.poll_interval
                if attempt_deadline is None or slice_deadline < attempt_deadline:
                    attempt_deadline = slice_deadline
            try:
                with _durable_write_gate(
                    self.manifest,
                    blocking=blocking,
                    deadline=attempt_deadline,
                ):
                    return _manifest_call(
                        lambda: _call_manifest_method(
                            self.manifest._publish_claims,
                            claim_costs,
                            blocking=blocking,
                        )
                    )
            except _CostManifestBusy:
                if cancel_event is not None and cancel_event.is_set():
                    raise CostProducerCancelled("cost producer cancelled")
                if not blocking or deadline is None:
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise
                delay = min(self.poll_interval, remaining)
                if cancel_event is None:
                    time.sleep(delay)
                elif cancel_event.wait(delay):
                    raise CostProducerCancelled("cost producer cancelled")

    def try_compute_if_missing(self, index: int, row: Any) -> int | None:
        """Try one indexed miss without waiting for an active owner.

        A cached or durably published cost is returned as an integer. ``None``
        means that another process currently owns the sample, or that this
        caller lost its lease before it could publish; callers can then move
        on to an independent sample.
        """

        return self._try_compute_index(index, row, blocking=False)

    def _try_compute_index(
        self,
        index: int,
        row: Any,
        *,
        blocking: bool,
    ) -> int | None:
        resolved_index = _non_negative_int(index, "index")
        sample_id = _nonempty_string(self.sample_id(resolved_index), "sample_id")
        try:
            result = self._try_compute(sample_id, row, blocking=blocking)
            if result is not None:
                self._clear_producer_error(resolved_index)
            return result
        except (_CostManifestBusy, _CostProducerLeaseBusy):
            return None

    def _wait_for_cost(
        self,
        index: int,
        sample_id: str,
        *,
        deadline: float,
        started: float,
    ) -> int:
        """Wait read-only after observing an explicit producer's rank lease."""

        while True:
            if self._producer_closed.is_set():
                raise CostProducerCancelled(
                    "legacy cost wait was cancelled because the source closed"
                )
            try:
                cached = _manifest_call(
                    lambda: _call_manifest_method(
                        self._lookup_method(),
                        sample_id,
                        blocking=False,
                    )
                )
            except _CostManifestBusy:
                cached = None
            if cached is not None:
                self._clear_producer_error(index)
                self._record_wait(index, time.monotonic() - started)
                return cached
            try:
                failure = _manifest_call(
                    lambda: _call_manifest_method(
                        self._failure_lookup_method(),
                        sample_id,
                        blocking=False,
                    )
                )
            except _CostManifestBusy:
                failure = None
            if failure is not None:
                raise CostProductionError.from_failure(failure)
            if time.monotonic() < deadline:
                delay = min(
                    self.poll_interval,
                    max(0.0, deadline - time.monotonic()),
                )
                if delay > 0.0:
                    time.sleep(delay)
                continue
            # A publication can become visible between the last polling
            # iteration and the deadline. Take one final point lookup before
            # consulting the compatibility failure preview so a stale marker
            # cannot turn a successful cross-rank publication into an error.
            try:
                cached = _manifest_call(
                    lambda: _call_manifest_method(
                        self._lookup_method(),
                        sample_id,
                        blocking=False,
                    )
                )
            except _CostManifestBusy:
                cached = None
            if cached is not None:
                self._clear_producer_error(index)
                self._record_wait(index, time.monotonic() - started)
                return cached
            self._raise_producer_error(index)
            elapsed = time.monotonic() - started
            _write_cost_diagnostic(
                write_warning,
                "timed out waiting for a producer-published cost",
                event="cost_wait_timeout",
                fields={
                    "index": index,
                    "wait_seconds": elapsed,
                    "wait_timeout_seconds": self.wait_timeout,
                    "reason": "explicit_producer_lease",
                    "manifest_path": self.manifest.path,
                    "rank": self.manifest.rank,
                },
            )
            raise TimeoutError(
                "timed out waiting for a producer-published cost: "
                f"index={index}, sample_id={sample_id!r}, "
                f"wait_seconds={elapsed:.3f}."
            )

    def prefetch_indexes(self, indexes: Iterable[int]) -> int:
        """Submit legacy work for explicit caller-provided indexes."""

        if self._producer is not None:
            raise RuntimeError(
                "per-index cost prefetch is not supported with an explicit "
                "CostProducer; production covers the complete rank-local shard"
            )
        if not self.prefetch_enabled:
            return 0
        iterator = iter(indexes)
        try:
            return self._prefetch_indexes_from_iterator(iterator)
        finally:
            # The planner frequently passes a generator that owns row/payload
            # state.  Release it on exhaustion, cancellation, validation
            # failure, or a user callback exception; this is cleanup only and
            # never replaces the operation's original outcome.
            _close_consumed_index_iterator(iterator)

    def _prefetch_indexes_from_iterator(self, iterator: Iterator[object]) -> int:
        """Run the bounded legacy prefetch loop on an owned iterator."""

        accepted = 0
        # A legacy caller may pass a generator whose every candidate is
        # already cached/claimed.  Scanning until ``accepted`` reaches the
        # window would then retain no list but could still run forever on an
        # infinite source, tying up the planner thread indefinitely.  Consume
        # lazily so a successful early window keeps its historical short-circuit,
        # while rejecting a source that cannot produce an accepted candidate
        # within the shared bound.
        scanned = 0
        while accepted < self.prefetch_window:
            try:
                index = next(iterator)
            except StopIteration:
                break
            scanned += 1
            if scanned > _MAX_COST_BATCH_ENTRIES:
                _cost_limit_diagnostic(
                    "legacy cost prefetch index stream exceeds the bounded scan limit",
                    event="cost_batch_materialization_limit_rejected",
                    fields={
                        "field": "legacy cost prefetch index batch",
                        "batch_entry_limit": _MAX_COST_BATCH_ENTRIES,
                        "observed_entry_count": scanned,
                        "retention_bounded": True,
                        "memory_retention_bounded": True,
                        "disk_retention_bounded": True,
                        "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                    },
                )
                close = getattr(iterator, "close", None)
                if callable(close):
                    try:
                        close()
                    except BaseException:
                        pass
                raise ValueError(
                    "legacy cost prefetch index batch exceeds the maximum "
                    f"batch size of {_MAX_COST_BATCH_ENTRIES}."
                )
            if accepted >= self.prefetch_window:
                break
            resolved = _non_negative_int(index, "index")
            sample_id = _nonempty_string(self.sample_id(resolved), "sample_id")
            try:
                cached = _manifest_call(
                    lambda: _call_manifest_method(
                        self._lookup_method(),
                        sample_id,
                        blocking=False,
                    )
                )
                durable_failure = _manifest_call(
                    lambda: _call_manifest_method(
                        self._failure_lookup_method(),
                        sample_id,
                        blocking=False,
                    )
                )
                legacy_failure = self._legacy_failure_for_sample(
                    sample_id,
                    blocking=False,
                )
                active = _manifest_call(
                    lambda: _call_manifest_method(
                        self.manifest._has_active_claim,
                        sample_id,
                        blocking=False,
                        local=self._local_namespace,
                    )
                )
            except _CostManifestBusy:
                continue
            if (
                cached is not None
                or durable_failure is not None
                or legacy_failure is not None
                or active
            ):
                continue
            if self._prefetch_submit is not None:
                accepted += int(self._prefetch_submit(resolved))
                continue
            accepted += int(self._submit_internal(resolved))
        return accepted

    def compute_if_missing(self, index: int, row: Any) -> int:
        """Run the explicit legacy demand API, or wait for an active producer."""

        if self._producer is not None:
            raise RuntimeError(
                "ManifestCostSource is attached to an explicit CostProducer; "
                "demand computation is disabled on the reader surface."
            )
        resolved_index = _non_negative_int(index, "index")
        sample_id = _nonempty_string(self.sample_id(resolved_index), "sample_id")
        deadline = time.monotonic() + self.wait_timeout
        started = time.monotonic()
        waited = False
        while True:
            try:
                published = self._try_compute(
                    sample_id,
                    row,
                    blocking=True,
                    deadline=deadline,
                )
            except _CostProducerLeaseBusy:
                # Once an exclusive owner is observed, this invocation stays
                # read-only.  Retrying writer-lease acquisition after the
                # explicit producer exits could recompute a failed/missing
                # entry and hide that producer's terminal state.
                return self._wait_for_cost(
                    resolved_index,
                    sample_id,
                    deadline=deadline,
                    started=started,
                )
            except _CostManifestBusy:
                published = None
                waited = True
            if published is not None:
                self._clear_producer_error(resolved_index)
                if waited:
                    self._record_wait(resolved_index, time.monotonic() - started)
                return published
            if time.monotonic() >= deadline:
                elapsed = time.monotonic() - started
                _write_cost_diagnostic(
                    write_warning,
                    "timed out waiting to compute or observe a durable cost",
                    event="cost_producer_wait_timeout",
                    fields={
                        "index": resolved_index,
                        "wait_seconds": elapsed,
                        "wait_timeout_seconds": self.wait_timeout,
                        "manifest_path": self.manifest.path,
                        "rank": self.manifest.rank,
                    },
                )
                raise TimeoutError(
                    "timed out waiting to compute or observe a durable cost: "
                    f"index={resolved_index}, sample_id={sample_id!r}, "
                    f"wait_seconds={elapsed:.3f}."
                )
            waited = True
            time.sleep(min(self.poll_interval, max(0.0, deadline - time.monotonic())))

    def close(self) -> None:
        """Close this source without stopping an attached external producer.

        A source may still own the legacy process-local demand worker when no
        explicit :class:`CostProducer` is attached; that worker is drained
        and stopped here.  An attached whole-shard producer has an independent
        lifecycle and is deliberately never cancelled by this method.
        """

        with self._producer_lock:
            # Serialize the terminal transition with ``reader()`` and
            # ``attach_producer``.  Taking the snapshot before setting the
            # closed flag would let a concurrent attachment create a reader
            # after this method had decided which view to close.
            reader = self._reader
            self._producer_closed.set()
            thread = self._producer_thread
        try:
            if thread is not None and thread is not threading.current_thread():
                # A cost function may be in the middle of an expensive call.
                # Wait for it to leave before draining the queue so close()
                # guarantees no background publication can occur after it
                # returns.
                thread.join()
            if thread is not threading.current_thread():
                self._discard_pending_work()
        finally:
            if reader is not None:
                reader.close()

    def _submit_internal(self, index: int) -> bool:
        # A bounded in-memory preview may have evicted this index.  Consult
        # the durable failure table before accepting it again so a sticky
        # failure can never be recomputed merely because its preview expired.
        resolved_index = _non_negative_int(index, "index")
        sample_id = _nonempty_string(
            self.sample_id(resolved_index),
            "sample_id",
        )
        # Resolve the hook before taking ``_producer_lock``.  The normal source
        # selector synchronizes deferred reader declarations and would
        # deadlock if invoked while that lock is held.
        failure_method = self._failure_lookup_method()
        if (
            self._durable_failure_for_index(
                resolved_index,
                sample_id=sample_id,
                failure_method=failure_method,
            )
            is not None
        ):
            return False
        if self._legacy_failure_for_sample(sample_id, blocking=False) is not None:
            return False
        with self._producer_lock:
            if self._producer_closed.is_set():
                return False
            if (
                resolved_index in self._producer_errors
                or resolved_index in self._producer_pending
            ):
                return False
            if self._cost_row is None:
                return False
            # The worker records the durable legacy marker before it updates
            # the bounded in-memory preview. Recheck under the submission lock
            # to close the probe/eviction race without retaining another set.
            if (
                self._durable_failure_for_index(
                    resolved_index,
                    sample_id=sample_id,
                    failure_method=failure_method,
                )
                is not None
            ):
                return False
            if self._legacy_failure_for_sample(sample_id, blocking=False) is not None:
                return False
            try:
                self._producer_pending.add(resolved_index)
                self._producer_queue.put_nowait(resolved_index)
            except Full:
                self._producer_pending.remove(resolved_index)
                return False
            # Enqueue before starting/restarting the worker. This closes the
            # empty-queue exit race where a worker could observe no work,
            # release the lock, and retire just after a submitter saw it as
            # alive, leaving the newly queued index stranded forever.
            if self._producer_thread is None or not self._producer_thread.is_alive():
                self._producer_thread = threading.Thread(
                    target=self._produce,
                    name="anydataset-cost-producer",
                    daemon=True,
                )
                self._producer_thread.start()
            return True

    def _durable_failure_for_index(
        self,
        index: int,
        *,
        sample_id: str | None = None,
        failure_method: Callable[..., Any] | None = None,
        blocking: bool = False,
    ) -> CostFailure | None:
        """Return a durable failure for an index, when the nonblocking probe succeeds."""

        sample_id = (
            _nonempty_string(sample_id, "sample_id")
            if sample_id is not None
            else _nonempty_string(self.sample_id(index), "sample_id")
        )
        if failure_method is None:
            failure_method = self._failure_lookup_method()
        try:
            return _manifest_call(
                lambda: _call_manifest_method(
                    failure_method,
                    sample_id,
                    blocking=blocking,
                )
            )
        except _CostManifestBusy:
            # A busy probe is advisory; the worker/request path will perform a
            # bounded retry and must not reject unrelated prefetch work.
            return None

    def _produce_batch(self, indexes: list[int]) -> dict[int, BaseException]:
        """Run one legacy batch under the shared rank writer lease."""

        try:
            writer_lease = self._acquire_legacy_writer_lease()
        except _CostProducerLeaseBusy:
            # A whole-shard producer owns the rank. Keep this invocation
            # read-only even if that lease is released before all requested
            # rows become visible.
            errors: dict[int, BaseException] = {}
            deadline = time.monotonic() + self.wait_timeout
            started = time.monotonic()
            for index in indexes:
                try:
                    sample_id = _nonempty_string(self.sample_id(index), "sample_id")
                    self._wait_for_cost(
                        index,
                        sample_id,
                        deadline=deadline,
                        started=started,
                    )
                except BaseException as error:
                    errors[index] = error
            return errors
        try:
            return self._produce_batch_with_writer_lease(indexes)
        finally:
            writer_lease.close()

    def _produce_batch_with_writer_lease(
        self,
        indexes: list[int],
    ) -> dict[int, BaseException]:
        """Compute a FIFO group and publish owned results together."""

        cost_row = self._cost_row
        if cost_row is None:
            raise RuntimeError("cost producer lost its dataset binding.")

        def finish_unclaimed(index: int, sample_id: str) -> BaseException | None:
            """Finish a row that became cached/claimed during batch setup."""

            try:
                cached = _manifest_call(
                    lambda: _call_manifest_method(
                        self._lookup_method(),
                        sample_id,
                        blocking=True,
                    )
                )
                if cached is not None:
                    return None
                active = _manifest_call(
                    lambda: _call_manifest_method(
                        self.manifest._has_active_claim,
                        sample_id,
                        blocking=True,
                        local=self._local_namespace,
                    )
                )
                if active:
                    self.compute_if_missing(index, cost_row(index))
                    return None
                self.compute_if_missing(index, cost_row(index))
                return None
            except BaseException as error:
                return error

        if len(indexes) == 1:
            index = indexes[0]
            sample_id = _nonempty_string(self.sample_id(index), "sample_id")
            error = finish_unclaimed(index, sample_id)
            return {} if error is None else {index: error}

        errors: dict[int, BaseException] = {}
        sample_ids = tuple(
            _nonempty_string(self.sample_id(index), "sample_id") for index in indexes
        )
        if len(set(sample_ids)) != len(sample_ids):
            # A duplicated sample ID cannot be claimed twice in one batch. Keep
            # the established single-item semantics for this unusual mapping.
            for index in indexes:
                try:
                    self.compute_if_missing(index, cost_row(index))
                except BaseException as error:
                    errors[index] = error
            return errors

        deadline = time.monotonic() + self.wait_timeout
        try:
            with _durable_write_gate(
                self.manifest,
                blocking=True,
                deadline=deadline,
            ):
                claims = _manifest_call(
                    lambda: _call_manifest_method(
                        self.manifest._try_claim_many,
                        sample_ids,
                        lease_seconds=self.claim_timeout,
                        blocking=True,
                        local=self._local_namespace,
                    )
                )
        except _CostManifestBusy:
            for index in indexes:
                try:
                    self.compute_if_missing(index, cost_row(index))
                except BaseException as error:
                    errors[index] = error
            return errors

        claimed_costs: list[tuple[_CostClaim, int]] = []
        claimed_rows: dict[str, Any] = {}
        for index, sample_id in zip(indexes, sample_ids, strict=True):
            claim = claims.get(sample_id)
            if claim is None:
                error = finish_unclaimed(index, sample_id)
                if error is not None:
                    errors[index] = error
                continue
            try:
                row = cost_row(index)
                claimed_rows[sample_id] = row
                cost_fn = self.cost_fn
                if cost_fn is None:
                    raise RuntimeError(
                        "ManifestCostSource has no cost_fn for producer computation."
                    )
                claimed_costs.append((claim, _positive_int(cost_fn(row), "cost")))
            except BaseException as error:
                errors[index] = error
                _release_claim_best_effort(self.manifest, claim, blocking=True)

        if not claimed_costs:
            return errors
        claimed_sample_ids = {claim.sample_id for claim, _cost in claimed_costs}
        try:
            published = self._publish_claims_with_retry(
                claimed_costs,
                blocking=True,
                deadline=deadline,
                cancel_event=self._producer_closed,
            )
        except BaseException as error:
            for claim, _cost in claimed_costs:
                _release_claim_best_effort(self.manifest, claim, blocking=True)
            for index, sample_id in zip(indexes, sample_ids, strict=True):
                if sample_id in claimed_sample_ids:
                    errors.setdefault(index, error)
            return errors

        for index, sample_id in zip(indexes, sample_ids, strict=True):
            if sample_id not in claimed_sample_ids:
                continue
            result = published.get(sample_id)
            if result is not None:
                continue
            # The lease was replaced while the cost was being calculated. Use
            # the normal single-flight path to observe or reacquire ownership.
            try:
                self.compute_if_missing(index, claimed_rows[sample_id])
            except BaseException as error:
                errors[index] = error
        return errors

    def _produce(self) -> None:
        try:
            while not self._producer_closed.is_set():
                try:
                    index = self._producer_queue.get(
                        timeout=_PRODUCER_QUEUE_POLL_SECONDS
                    )
                except Empty:
                    with self._producer_lock:
                        if self._producer_queue.empty():
                            # Mark the worker stopped while holding the same
                            # lock used by _submit_internal. A concurrent
                            # submitter will therefore enqueue first and
                            # start a replacement worker instead of racing a
                            # false ``is_alive`` observation.
                            if self._producer_thread is threading.current_thread():
                                self._producer_thread = None
                            return
                    continue
                batch = [index]
                while len(batch) < _PRODUCER_BATCH_SIZE:
                    try:
                        batch.append(self._producer_queue.get_nowait())
                    except Empty:
                        break
                errors: dict[int, BaseException]
                try:
                    if self._producer_closed.is_set():
                        errors = {}
                    else:
                        errors = self._produce_batch(batch)
                except BaseException as error:
                    errors = {item: error for item in batch}
                for item in batch:
                    error = errors.get(item)
                    if error is not None:
                        retained_error_count = self._remember_producer_error(
                            item, error
                        )
                        try:
                            write_warning(
                                "cost",
                                "background cost producer failed",
                                event="cost_producer_error",
                                fields={
                                    "index": item,
                                    "error_type": _bounded_error_type_name(error),
                                    "error": _bounded_error_message(error, limit=500),
                                    "manifest_path": self.manifest.path,
                                    "rank": self.manifest.rank,
                                    "retained_error_count": retained_error_count,
                                    "error_retention_bounded": True,
                                    "error_detail_limit": self.failure_detail_limit,
                                    "error_retention_upper_bound": self.failure_detail_limit,
                                    "error_detail_count": self._producer_error_seen_count,
                                    "error_detail_evicted_count": (
                                        self._producer_error_evicted_count
                                    ),
                                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                                },
                            )
                        except BaseException:
                            # Logging is diagnostic and must not leave the worker
                            # thread dead with its queue item marked unfinished.
                            pass
                with self._producer_lock:
                    for item in batch:
                        self._producer_pending.discard(item)
                for _item in batch:
                    self._producer_queue.task_done()
        finally:
            with self._producer_lock:
                if self._producer_thread is threading.current_thread():
                    self._producer_thread = None

    def _remember_producer_error(self, index: int, error: BaseException) -> int:
        """Retain a bounded compatibility-path exception preview."""

        # Persist the lightweight detail before publishing the in-memory
        # preview.  Submission checks can then safely reject an index even if
        # its exception object is evicted immediately afterwards.  Failure to
        # write this advisory ledger must not kill the worker; the bounded
        # local preview remains available for the current process.
        try:
            sample_id = _nonempty_string(self.sample_id(index), "sample_id")
        except BaseException as sample_id_error:
            sample_id = None
            _write_cost_diagnostic(
                write_warning,
                "could not derive sample ID for legacy cost failure ledger",
                event="cost_source_failure_ledger_error",
                fields={
                    "index": index,
                    "error_type": _bounded_error_type_name(sample_id_error),
                    "error": _bounded_error_message(sample_id_error, limit=500),
                    "manifest_path": self.manifest.path,
                    "rank": self.manifest.rank,
                },
            )
        if sample_id is not None:
            try:
                _manifest_call(
                    lambda: self.manifest._record_legacy_failure(
                        sample_id,
                        error=error,
                        index=index,
                        blocking=True,
                        local=self._local_namespace,
                    )
                )
            except BaseException as ledger_error:
                _write_cost_diagnostic(
                    write_warning,
                    "could not persist legacy cost failure detail",
                    event="cost_source_failure_ledger_error",
                    fields={
                        "index": index,
                        "sample_id": sample_id,
                        "error_type": _bounded_error_type_name(ledger_error),
                        "error": _bounded_error_message(ledger_error, limit=500),
                        "manifest_path": self.manifest.path,
                        "rank": self.manifest.rank,
                    },
                )

        # Snapshot only after the ledger attempt so the temporary snapshot
        # itself is not live while SQLite serializes the same error text.
        snapshot = _LegacyFailureCause.from_error(error)
        growth_fields: dict[str, object] | None = None
        truncation_fields: dict[str, object] | None = None
        with self._producer_lock:
            if index in self._producer_errors:
                self._producer_errors[index] = snapshot
            else:
                if len(self._producer_errors) >= self.failure_detail_limit:
                    evicted_index = next(iter(self._producer_errors))
                    self._producer_errors.pop(evicted_index)
                    self._producer_error_evicted_count += 1
                    if not self._producer_error_truncation_logged:
                        self._producer_error_truncation_logged = True
                        truncation_fields = {
                            "index": index,
                            "evicted_index": evicted_index,
                            "retained_error_count": self.failure_detail_limit,
                            "error_detail_count": self._producer_error_seen_count + 1,
                            "error_detail_evicted_count": self._producer_error_evicted_count,
                            "error_retention_bounded": True,
                            "error_detail_limit": self.failure_detail_limit,
                            "error_retention_upper_bound": self.failure_detail_limit,
                            "manifest_path": self.manifest.path,
                            "rank": self.manifest.rank,
                            "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                        }
                self._producer_errors[index] = snapshot
            self._producer_error_seen_count += 1
            retained_error_count = len(self._producer_errors)
            if retained_error_count >= self._next_producer_error_retention_log:
                while self._next_producer_error_retention_log <= retained_error_count:
                    self._next_producer_error_retention_log = (
                        1024
                        if self._next_producer_error_retention_log < 1024
                        else self._next_producer_error_retention_log * 4
                    )
                growth_fields = {
                    "index": index,
                    "retained_error_count": retained_error_count,
                    "error_detail_count": self._producer_error_seen_count,
                    "error_detail_evicted_count": self._producer_error_evicted_count,
                    "error_retention_bounded": True,
                    "error_detail_limit": self.failure_detail_limit,
                    "error_retention_upper_bound": self.failure_detail_limit,
                    "manifest_path": self.manifest.path,
                    "rank": self.manifest.rank,
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                }
        if growth_fields is not None:
            _write_cost_diagnostic(
                write_warning,
                "legacy cost source retained failure table is growing",
                event="cost_source_failure_retention_growth",
                fields=growth_fields,
            )
        if truncation_fields is not None:
            _write_cost_diagnostic(
                write_warning,
                "legacy cost source failure preview reached its configured limit",
                event="cost_source_failure_retention_truncated",
                fields=truncation_fields,
            )
        return retained_error_count

    def _discard_pending_work(self) -> None:
        """Drop queued process-local work after the worker has stopped."""

        with self._producer_lock:
            self._producer_pending.clear()
            while True:
                try:
                    self._producer_queue.get_nowait()
                except Empty:
                    break
                else:
                    self._producer_queue.task_done()

    def _raise_producer_error(self, index: int) -> None:
        # Direct maintenance/test callers can arrive after another rank has
        # published the cost but before the local compatibility marker is
        # cleared. Costs are authoritative, so suppress a stale preview in
        # that case as well as in the normal wait loop.
        try:
            sample_id = _nonempty_string(self.sample_id(index), "sample_id")
            cached = _manifest_call(
                lambda: _call_manifest_method(
                    self._lookup_method(),
                    sample_id,
                    blocking=False,
                )
            )
        except _CostManifestBusy:
            cached = None
        if cached is not None:
            self._clear_producer_error(index)
            return
        durable_failure = self._durable_failure_for_index(index)
        if durable_failure is not None:
            raise CostProductionError.from_failure(durable_failure)
        with self._producer_lock:
            snapshot = self._producer_errors.get(index)
        error: BaseException | None = (
            None if snapshot is None else snapshot.as_exception()
        )
        if error is None:
            detail = self._legacy_failure_for_index(index, blocking=False)
            if detail is not None:
                # Reconstruct only a small exception wrapper when the original
                # preview was evicted. The durable record remains available
                # after process restart and preserves the wrapper/message
                # contract without retaining callback traceback frames.
                error = RuntimeError(f"{detail.error_type}: {detail.message}")
        if error is not None:
            raise RuntimeError(
                f"background cost producer failed for index={index}."
            ) from error

    def _clear_producer_error(self, index: int) -> None:
        with self._producer_lock:
            self._producer_errors.pop(index, None)
        try:
            sample_id = _nonempty_string(self.sample_id(index), "sample_id")
        except BaseException:
            return
        self._clear_legacy_failure(sample_id, blocking=True)

    def _record_wait(self, index: int, elapsed: float) -> None:
        with self._wait_stats_lock:
            self._wait_count += 1
            self._wait_total_seconds += elapsed
            count = self._wait_count
            total = self._wait_total_seconds
        _write_cost_diagnostic(
            write_info,
            "waited for producer-published costs",
            event="cost_wait",
            fields={
                "index": index,
                "last_wait_seconds": elapsed,
                "total_wait_seconds": total,
                "average_wait_seconds": total / count,
                "wait_count": count,
                "manifest_path": self.manifest.path,
                "rank": self.manifest.rank,
            },
        )

    def __call__(self, row: Any) -> int:
        raise TypeError(
            "ManifestCostSource needs the sample index; pass it to LoadingPlan.costs()."
        )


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


@contextmanager
def _durable_write_gate(
    manifest: CostManifest,
    *,
    blocking: bool,
    deadline: float | None = None,
) -> Iterator[None]:
    """Serialize short durable writes for one manifest in this process."""

    if type(blocking) is not bool:
        raise TypeError("blocking must be a boolean.")
    key = str(manifest.path.expanduser().resolve())
    with _DURABLE_WRITE_LOCKS_GUARD:
        gate = _DURABLE_WRITE_LOCKS.get(key)
        if gate is None:
            gate = _DurableWriteGate()
            _DURABLE_WRITE_LOCKS[key] = gate
    if not blocking:
        acquired = gate.lock.acquire(blocking=False)
    elif deadline is None:
        gate.lock.acquire()
        acquired = True
    else:
        remaining = deadline - time.monotonic()
        acquired = remaining > 0.0 and gate.lock.acquire(timeout=remaining)
    if not acquired:
        raise _CostManifestBusy("cost manifest durable write gate is busy")
    try:
        yield
    finally:
        gate.lock.release()


def _manifest_call(operation: Callable[[], Any]) -> Any:
    """Convert bounded lock contention into a source-local busy signal."""

    try:
        return operation()
    except (FileLockError, TimeoutError) as error:
        raise _CostManifestBusy("cost manifest is busy") from error
    except sqlite3.OperationalError as error:
        if "locked" in _bounded_error_message(error).lower():
            raise _CostManifestBusy("cost manifest index is busy") from error
        raise


def _call_manifest_method(
    method: Callable[..., Any],
    *args: Any,
    blocking: bool,
    **kwargs: Any,
) -> Any:
    """Call a manifest operation with compatibility for older test doubles."""

    try:
        return method(*args, blocking=blocking, **kwargs)
    except TypeError as error:
        # ``_try_claim`` and friends are private hooks, but callers/tests may
        # provide a pre-split implementation without the optional keyword.
        # Retry only for that precise signature mismatch; never hide a real
        # TypeError raised by the operation body.
        if "unexpected keyword argument 'blocking'" not in _bounded_error_message(
            error
        ):
            raise
        return method(*args, **kwargs)


def _release_claim_best_effort(
    manifest: CostManifest,
    claim: _CostClaim,
    *,
    blocking: bool = True,
) -> None:
    """Release a claim without masking the operation that owns cleanup."""

    try:
        with _durable_write_gate(manifest, blocking=blocking):
            _call_manifest_method(
                manifest._release_claim,
                claim,
                blocking=blocking,
            )
    except BaseException:
        # This helper is called from an exception handler around the cost
        # function or publication.  Releasing a claim may need to replay a
        # stale suffix, and that replay can fail independently (for example,
        # on a malformed row or a closed SQLite handle).  Never let cleanup
        # replace the exception that explains the failed computation.
        return


def _file_state(path: Path) -> StatFingerprint | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat_fingerprint(stat)


def _bounded_artifact_paths(
    root: Path,
    pattern: str,
    *,
    label: str,
    limit: int = _MAX_COST_ARTIFACT_FILES,
) -> tuple[Path, ...]:
    """Enumerate manifest artifacts without retaining an unbounded listing."""

    paths: list[Path] = []
    iterator = iter(root.glob(pattern))
    for _ in range(limit):
        try:
            paths.append(next(iterator))
        except StopIteration:
            return tuple(sorted(paths))
    try:
        next(iterator)
    except StopIteration:
        return tuple(sorted(paths))
    _cost_limit_diagnostic(
        f"{label} exceeds the bounded artifact count of {limit}",
        event="cost_artifact_count_limit_rejected",
        fields={
            "artifact_pattern": pattern,
            "artifact_count_limit": limit,
            "observed_artifact_count": limit + 1,
            "retention_bounded": True,
            "memory_retention_bounded": True,
            "disk_retention_bounded": False,
            "process_max_rss_bytes": _safe_process_max_rss_bytes(),
        },
    )
    raise ValueError(f"{label} exceeds the bounded artifact count of {limit}.")


def _bounded_sqlite_text_set(
    cursor: Any,
    *,
    label: str,
    limit: int = _MAX_COST_ARTIFACT_FILES,
) -> set[str]:
    """Consume a SQLite text column without retaining an unbounded set."""

    values: set[str] = set()
    for _ in range(limit):
        row = cursor.fetchone()
        if row is None:
            return values
        if not row:
            continue
        values.add(_bounded_cost_string(row[0], label))
    if cursor.fetchone() is not None:
        _cost_limit_diagnostic(
            f"{label} exceeds the bounded artifact count of {limit}",
            event="cost_artifact_count_limit_rejected",
            fields={
                "artifact_count_limit": limit,
                "observed_artifact_count": limit + 1,
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": False,
                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
            },
        )
        raise ValueError(f"{label} exceeds the bounded artifact count of {limit}.")
    return values


def _repair_incomplete_tail(path: Path) -> None:
    """Drop an unterminated JSONL suffix before appending a new row.

    A malformed tail with no newline can otherwise make repair scan the whole
    append-only log backwards.  Keep this write-side recovery bounded; a
    larger tail belongs in an explicit maintenance repair rather than a
    foreground planner call.
    """

    try:
        with path.open("r+b") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            if size == 0:
                return
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) == b"\n":
                return
            search_end = size
            scanned = 0
            while search_end > 0 and scanned < _MAX_TAIL_REPAIR_BYTES:
                chunk_start = max(
                    0,
                    search_end - min(64 * 1024, _MAX_TAIL_REPAIR_BYTES - scanned),
                )
                handle.seek(chunk_start)
                chunk = handle.read(search_end - chunk_start)
                newline = chunk.rfind(b"\n")
                if newline >= 0:
                    handle.truncate(chunk_start + newline + 1)
                    return
                scanned += search_end - chunk_start
                search_end = chunk_start
            if search_end > 0:
                raise _CostManifestBusy(
                    "incomplete cost-manifest tail exceeds the bounded "
                    f"repair window of {_MAX_TAIL_REPAIR_BYTES} bytes"
                )
            handle.truncate(0)
    except FileNotFoundError:
        return


def _requires_shard_reload(
    previous: _ShardState | _ClaimState,
    fingerprint: StatFingerprint,
    *,
    path: Path,
) -> bool:
    """Return whether an append-only cursor can no longer be trusted.

    A file rewritten in place can grow beyond the old cursor, which is
    indistinguishable from an append using stat metadata alone.  Verify that
    the cursor still lands between complete JSONL records before accepting a
    growing file as an append; otherwise rebuild the shard index from zero.
    """

    _device, inode, size, mtime_ns, ctime_ns = fingerprint
    (
        _previous_device,
        previous_inode,
        previous_size,
        previous_mtime_ns,
        previous_ctime_ns,
    ) = previous.fingerprint
    if inode != previous_inode or size < previous.offset:
        return True
    metadata_changed = (mtime_ns, ctime_ns) != (
        previous_mtime_ns,
        previous_ctime_ns,
    )
    if not metadata_changed:
        return False
    if size <= previous_size:
        return True
    return not _jsonl_cursor_boundary(path, previous.offset, size)


def _jsonl_cursor_boundary(path: Path, offset: int, size: int) -> bool:
    """Return whether ``offset`` is a complete JSONL record boundary."""

    if offset < 0 or offset > size:
        return False
    if offset == 0:
        return True
    try:
        with path.open("rb") as handle:
            handle.seek(offset - 1)
            if handle.read(1) != b"\n":
                return False
            if offset == size:
                return True
            return handle.read(1) == b"{"
    except (FileNotFoundError, OSError):
        return False


def _same_file_version(
    left: StatFingerprint,
    right: StatFingerprint,
) -> bool:
    """Compare a shared file without its host-local device identifier."""

    return left[1:] == right[1:]


def _cursor_matches(
    previous: _ShardState | _ClaimState | None,
    fingerprint: StatFingerprint | None,
) -> bool:
    """Return whether a durable cursor reaches the current file boundary."""

    if previous is None or fingerprint is None:
        return previous is None and fingerprint is None
    return previous.offset == fingerprint[2] and _same_file_version(
        previous.fingerprint,
        fingerprint,
    )


def _rank() -> int:
    try:
        if dist.is_available() and dist.is_initialized():
            return _bounded_cost_integer(
                dist.get_rank(),
                name="DDP rank",
                require_non_negative=True,
            )
    except RuntimeError:
        # A process group can be torn down while a child is starting. The
        # launcher environment remains the next reliable identity source.
        pass
    value = os.environ.get("RANK", "0")
    try:
        value = _bounded_cost_string(value, "RANK", maximum=32)
        return _bounded_cost_integer(
            int(value),
            name="RANK",
            require_non_negative=True,
        )
    except (TypeError, ValueError) as error:
        raise ValueError("RANK must be an integer.") from error


def _world_size() -> int:
    """Return the launcher world size, defaulting to a single rank."""

    try:
        if dist.is_available() and dist.is_initialized():
            return _bounded_world_size(
                dist.get_world_size(),
                name="DDP world size",
            )
    except RuntimeError:
        pass
    value = os.environ.get("WORLD_SIZE", "1")
    try:
        value = _bounded_cost_string(value, "WORLD_SIZE", maximum=32)
        return _bounded_world_size(int(value), name="WORLD_SIZE")
    except (TypeError, ValueError) as error:
        raise ValueError("WORLD_SIZE must be a positive integer.") from error


def _nonempty_string(value: object, name: str) -> str:
    # Sample IDs are copied into SQLite keys, transient lookup dictionaries,
    # and JSONL rows.  Keep them below the tighter dedicated cap so one
    # planner-sized batch cannot retain hundreds of megabytes merely through
    # caller-controlled identifier text.  Other identity/control strings use
    # the broader generic bound.
    maximum = (
        _MAX_COST_SAMPLE_ID_BYTES
        if name == "sample_id"
        else _MAX_COST_STRING_BYTES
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
            raise TypeError("metadata must map non-empty strings to strings.") from error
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


def _group_identity(identity: CostIdentity) -> _CostGroupIdentity:
    """Project one rank identity onto its immutable DDP-wide fields."""

    if not isinstance(identity, CostIdentity):
        raise TypeError("identity must be a CostIdentity.")
    metadata = dict(identity.metadata)

    def committed_field(name: str, value: str | None) -> str | None:
        metadata_value = metadata.pop(name, None)
        if metadata_value is not None and value is not None and metadata_value != value:
            raise CostManifestMismatch(
                f"cost identity field {name!r} conflicts with identity metadata: "
                f"field={value!r}, metadata={metadata_value!r}."
            )
        return value if value is not None else metadata_value

    metadata_world_size = metadata.pop("world_size", None)
    if metadata_world_size is not None and metadata_world_size != str(
        identity.world_size
    ):
        raise CostManifestMismatch(
            "cost identity world_size conflicts with identity metadata: "
            f"field={identity.world_size}, metadata={metadata_world_size!r}."
        )
    metadata.pop("rank_id", None)
    metadata.pop("scope_digest", None)
    dataset_revision = committed_field(
        "dataset_revision",
        identity.dataset_revision,
    )
    if dataset_revision is None:
        raise CostManifestMismatch(
            "a complete cost group identity requires dataset_revision."
        )
    sharding_version = committed_field(
        "sharding_version",
        identity.sharding_version,
    )
    assert sharding_version is not None
    cost_row_version = committed_field(
        "cost_row_version",
        identity.cost_row_version,
    )
    cost_fn_version = committed_field(
        "cost_fn_version",
        identity.cost_fn_version,
    )
    return _CostGroupIdentity(
        signature=identity.signature,
        universe_id=identity.universe_id,
        world_size=identity.world_size,
        dataset_revision=dataset_revision,
        sharding_version=sharding_version,
        cost_row_version=cost_row_version,
        cost_fn_version=cost_fn_version,
        metadata=tuple(sorted(metadata.items())),
    )


def _planner_group_identity(
    identity: CostIdentity | CostContext | None,
    *,
    world_size: int | None = None,
    dataset_revision: str | None = None,
    sharding_version: str | None = None,
    cost_row_version: str | None = None,
    cost_fn_version: str | None = None,
) -> dict[str, object] | None:
    """Project a cost declaration onto the rank-invariant planner identity.

    The persisted group header and the DDP planner handshake must use the same
    field rules.  In particular, rank and scope digest are deliberately
    excluded while topology and all result-affecting versions remain part of
    the projection.  A declaration can be partial before producer startup;
    the planner keeps the explicit ``None`` values in that case and fills
    fields supplied by the live scope when available.

    This helper is intentionally private: it is a serialization primitive for
    the dataset planner, not a second public manifest identity API.
    """

    if identity is None:
        return None
    if not isinstance(identity, (CostIdentity, CostContext)):
        raise TypeError("identity must be CostIdentity, CostContext, or None.")
    if world_size is not None:
        world_size = _bounded_world_size(world_size, name="planner world_size")

    metadata = dict(identity.metadata)

    def selected(
        name: str,
        value: str | None,
        fallback: str | None = None,
    ) -> str | None:
        metadata_value = metadata.pop(name, None)
        if metadata_value is not None and value is not None and metadata_value != value:
            raise CostManifestMismatch(
                f"cost identity field {name!r} conflicts with identity metadata: "
                f"field={value!r}, metadata={metadata_value!r}."
            )
        if value is not None:
            return value
        if metadata_value is not None:
            return metadata_value
        return fallback

    if isinstance(identity, CostIdentity):
        declared_world_size: int | None = identity.world_size
        declared_sharding = identity.sharding_version
        declared_revision = identity.dataset_revision
        declared_row_version = identity.cost_row_version
        declared_fn_version = identity.cost_fn_version
    else:
        declared_world_size = None
        declared_sharding = None
        declared_revision = None
        declared_row_version = None
        declared_fn_version = None

    metadata_world_size = metadata.pop("world_size", None)
    if metadata_world_size is not None:
        try:
            parsed_world_size = _bounded_world_size(
                int(metadata_world_size),
                name="cost identity metadata world_size",
            )
        except (TypeError, ValueError) as error:
            raise CostManifestMismatch(
                "cost identity metadata world_size must be an integer."
            ) from error
        if declared_world_size is not None and parsed_world_size != declared_world_size:
            raise CostManifestMismatch(
                "cost identity world_size conflicts with identity metadata: "
                f"field={declared_world_size}, metadata={metadata_world_size!r}."
            )
        declared_world_size = parsed_world_size
    # ``CostIdentity.to_rank_context()`` is useful for diagnostics and may be
    # carried through a generic CostContext declaration.  Its rank and local
    # scope fields must never become part of the DDP-wide planner identity;
    # world size is handled above as the shared topology field.
    metadata.pop("rank_id", None)
    metadata.pop("scope_digest", None)
    if world_size is not None:
        if declared_world_size is not None and declared_world_size != world_size:
            raise CostManifestMismatch(
                "cost identity world_size does not match planner world_size: "
                f"identity={declared_world_size}, planner={world_size}."
            )
        declared_world_size = world_size

    selected_revision = selected(
        "dataset_revision",
        declared_revision,
        dataset_revision,
    )
    selected_sharding = selected(
        "sharding_version",
        declared_sharding,
        sharding_version or "v1",
    )
    selected_row_version = selected(
        "cost_row_version",
        declared_row_version,
        cost_row_version,
    )
    selected_fn_version = selected(
        "cost_fn_version",
        declared_fn_version,
        cost_fn_version,
    )

    # ``_group_identity`` is the authority for complete declarations.  Use it
    # whenever the required revision is known, so metadata ordering and
    # reserved-field handling cannot drift from manifest validation.
    if selected_revision is not None and declared_world_size is not None:
        normalized = CostIdentity(
            signature=identity.signature,
            universe_id=identity.universe_id,
            rank_id=(identity.rank_id if isinstance(identity, CostIdentity) else 0),
            world_size=declared_world_size,
            dataset_revision=selected_revision,
            sharding_version=selected_sharding or "v1",
            scope_digest=(
                identity.scope_digest if isinstance(identity, CostIdentity) else None
            ),
            cost_row_version=selected_row_version,
            cost_fn_version=selected_fn_version,
            metadata=metadata,
        )
        return _group_identity(normalized).to_dict()

    # A partial context is valid before a producer has attached its concrete
    # scope. Keep the same key shape as a group header but do not pretend it is
    # persistable: ``dataset_revision`` remains explicitly ``None``.
    return {
        "schema_version": _GROUP_IDENTITY_SCHEMA_VERSION,
        "signature": identity.signature,
        "universe_id": identity.universe_id,
        "world_size": declared_world_size,
        "dataset_revision": selected_revision,
        "sharding_version": selected_sharding or "v1",
        "cost_row_version": selected_row_version,
        "cost_fn_version": selected_fn_version,
        "metadata": dict(sorted(metadata.items())),
    }


def _parse_group_identity(value: object) -> _CostGroupIdentity:
    """Parse one versioned group header without accepting implicit upgrades."""

    if not isinstance(value, Mapping):
        raise TypeError("group identity must be an object")
    required_fields = {
        "schema_version",
        "signature",
        "universe_id",
        "world_size",
        "dataset_revision",
        "sharding_version",
        "cost_row_version",
        "cost_fn_version",
        "metadata",
    }
    try:
        bounded_value = _bounded_mapping_copy(
            cast(Mapping[object, object], value),
            label="group identity",
        )
    except (TypeError, ValueError):
        raise
    if set(bounded_value) != required_fields:
        raise ValueError(
            "group identity fields do not match schema: "
            f"expected={sorted(required_fields)!r}, found={sorted(value)!r}"
        )
    schema_version = value.get("schema_version")
    if (
        type(schema_version) is not int
        or schema_version != _GROUP_IDENTITY_SCHEMA_VERSION
    ):
        raise ValueError(
            f"unsupported group identity schema_version: {schema_version!r}"
        )
    value = bounded_value
    signature = _nonempty_string(value.get("signature"), "group signature")
    universe_id = value.get("universe_id")
    if universe_id is not None:
        universe_id = _nonempty_string(universe_id, "group universe_id")
    world_size = _bounded_world_size(value.get("world_size"), name="group world_size")
    dataset_revision = _nonempty_string(
        value.get("dataset_revision"),
        "group dataset_revision",
    )
    sharding_version = _nonempty_string(
        value.get("sharding_version"),
        "group sharding_version",
    )

    def optional_string(name: str) -> str | None:
        item = value.get(name)
        return None if item is None else _nonempty_string(item, f"group {name}")

    metadata_value = value.get("metadata")
    if not isinstance(metadata_value, Mapping):
        raise TypeError("group identity metadata must be a mapping")
    metadata = _normalize_string_metadata(metadata_value)
    reserved = (
        _RANK_LOCAL_IDENTITY_FIELDS | _ROOT_OPTIONAL_IDENTITY_FIELDS
    ).intersection(metadata)
    if reserved:
        raise ValueError(
            f"group identity metadata duplicates reserved fields: {sorted(reserved)!r}"
        )
    return _CostGroupIdentity(
        signature=signature,
        universe_id=universe_id,
        world_size=world_size,
        dataset_revision=dataset_revision,
        sharding_version=sharding_version,
        cost_row_version=optional_string("cost_row_version"),
        cost_fn_version=optional_string("cost_fn_version"),
        metadata=tuple(sorted(metadata.items())),
    )


def _group_context(group: _CostGroupIdentity) -> CostContext:
    """Reconstruct the rank-invariant context represented by a group header."""

    metadata = dict(group.metadata)
    metadata["dataset_revision"] = group.dataset_revision
    metadata["sharding_version"] = group.sharding_version
    if group.cost_row_version is not None:
        metadata["cost_row_version"] = group.cost_row_version
    if group.cost_fn_version is not None:
        metadata["cost_fn_version"] = group.cost_fn_version
    return CostContext(group.signature, group.universe_id, metadata)


def _validate_group_identity(
    committed: _CostGroupIdentity,
    requested: _CostGroupIdentity,
) -> None:
    """Reject a conflicting rank while allowing omitted optional versions."""

    required = (
        "signature",
        "universe_id",
        "world_size",
        "dataset_revision",
        "sharding_version",
        "metadata",
    )
    conflicts = [
        name
        for name in required
        if getattr(committed, name) != getattr(requested, name)
    ]
    for name in ("cost_row_version", "cost_fn_version"):
        requested_value = getattr(requested, name)
        if requested_value is not None and requested_value != getattr(committed, name):
            conflicts.append(name)
    if conflicts:
        raise CostManifestMismatch(
            "cost group identity does not match the committed DDP root: "
            f"fields={sorted(conflicts)!r}, "
            f"requested={requested.to_dict()!r}, "
            f"committed={committed.to_dict()!r}."
        )


def _identity_with_group(
    identity: CostIdentity,
    group: _CostGroupIdentity,
) -> CostIdentity:
    """Validate and complete omitted versions from one committed group."""

    if not isinstance(identity, CostIdentity):
        raise TypeError("identity must be a CostIdentity.")
    metadata = dict(identity.metadata)

    def requested_field(name: str, value: str | None) -> str | None:
        metadata_value = metadata.pop(name, None)
        if metadata_value is not None and value is not None and metadata_value != value:
            raise CostManifestMismatch(
                f"cost identity field {name!r} conflicts with identity metadata: "
                f"field={value!r}, metadata={metadata_value!r}."
            )
        return value if value is not None else metadata_value

    metadata_world_size = metadata.pop("world_size", None)
    if metadata_world_size is not None and metadata_world_size != str(
        identity.world_size
    ):
        raise CostManifestMismatch(
            "cost identity world_size conflicts with identity metadata: "
            f"field={identity.world_size}, metadata={metadata_world_size!r}."
        )
    metadata.pop("rank_id", None)
    metadata.pop("scope_digest", None)
    dataset_revision = requested_field(
        "dataset_revision",
        identity.dataset_revision,
    )
    cost_row_version = requested_field(
        "cost_row_version",
        identity.cost_row_version,
    )
    cost_fn_version = requested_field(
        "cost_fn_version",
        identity.cost_fn_version,
    )
    conflicts: list[str] = []
    if identity.signature != group.signature:
        conflicts.append("signature")
    if identity.universe_id != group.universe_id:
        conflicts.append("universe_id")
    if identity.world_size != group.world_size:
        conflicts.append("world_size")
    if identity.sharding_version != group.sharding_version:
        conflicts.append("sharding_version")
    if tuple(sorted(metadata.items())) != group.metadata:
        conflicts.append("metadata")
    for name, requested_value, committed_value in (
        ("dataset_revision", dataset_revision, group.dataset_revision),
        ("cost_row_version", cost_row_version, group.cost_row_version),
        ("cost_fn_version", cost_fn_version, group.cost_fn_version),
    ):
        if requested_value is not None and requested_value != committed_value:
            conflicts.append(name)
    if conflicts:
        raise CostManifestMismatch(
            "cost group identity does not match the committed DDP root: "
            f"fields={sorted(conflicts)!r}, "
            f"requested={identity.to_dict()!r}, "
            f"committed={group.to_dict()!r}."
        )
    return CostIdentity(
        signature=identity.signature,
        universe_id=identity.universe_id,
        rank_id=identity.rank_id,
        world_size=group.world_size,
        dataset_revision=group.dataset_revision,
        sharding_version=group.sharding_version,
        scope_digest=identity.scope_digest,
        cost_row_version=(
            group.cost_row_version if cost_row_version is None else cost_row_version
        ),
        cost_fn_version=(
            group.cost_fn_version if cost_fn_version is None else cost_fn_version
        ),
        metadata=identity.metadata,
    )


def _merge_legacy_group_identities(
    requested: _CostGroupIdentity,
    legacy: tuple[_CostGroupIdentity, ...],
) -> _CostGroupIdentity:
    """Build one header after explicitly validating every legacy rank."""

    if not legacy:
        raise CostManifestMismatch("legacy group migration found no rank identities")
    required = (
        "signature",
        "universe_id",
        "world_size",
        "dataset_revision",
        "sharding_version",
        "metadata",
    )
    for identity in legacy:
        conflicts = [
            name
            for name in required
            if getattr(identity, name) != getattr(requested, name)
        ]
        if conflicts:
            raise CostManifestMismatch(
                "legacy rank identities disagree with the requested group: "
                f"fields={sorted(conflicts)!r}."
            )

    selected_versions: dict[str, str | None] = {}
    for name in ("cost_row_version", "cost_fn_version"):
        values = {
            value
            for value in (
                getattr(requested, name),
                *(getattr(identity, name) for identity in legacy),
            )
            if value is not None
        }
        if len(values) > 1:
            raise CostManifestMismatch(
                "legacy rank identities disagree on group identity field "
                f"{name!r}: {sorted(values)!r}."
            )
        selected_versions[name] = next(iter(values), None)
    return _CostGroupIdentity(
        signature=requested.signature,
        universe_id=requested.universe_id,
        world_size=requested.world_size,
        dataset_revision=requested.dataset_revision,
        sharding_version=requested.sharding_version,
        cost_row_version=selected_versions["cost_row_version"],
        cost_fn_version=selected_versions["cost_fn_version"],
        metadata=requested.metadata,
    )


def _rank_from_artifact_name(
    name: str,
    *,
    prefix: str,
    suffix: str,
    label: str,
) -> int:
    if not name.startswith(prefix) or not name.endswith(suffix):
        raise CostManifestMismatch(f"invalid {label} filename: {name!r}")
    raw_rank = name[len(prefix) : len(name) - len(suffix)]
    if not raw_rank or len(raw_rank) > 32 or not raw_rank.isascii() or not raw_rank.isdigit():
        raise CostManifestMismatch(f"invalid {label} filename: {name!r}")
    try:
        return _bounded_cost_integer(
            int(raw_rank),
            name=f"{label} rank",
            require_non_negative=True,
        )
    except (TypeError, ValueError) as error:
        raise CostManifestMismatch(f"invalid {label} filename: {name!r}") from error


def _contexts_compatible(expected: object, actual: object) -> bool:
    """Compare root contexts while allowing omitted identity extensions.

    ``CostContext`` predates the rank-local producer and callers are allowed
    to initialize a manifest with only a signature.  A later explicit
    producer adds revision/version fields through ``CostIdentity``; requiring
    exact dictionary equality would make that valid upgrade look like a cache
    conflict.  Ordinary user metadata remains exact, and any reserved field
    present on both sides must match.
    """

    if not isinstance(expected, Mapping) or not isinstance(actual, Mapping):
        return False
    if expected.get("signature") != actual.get("signature"):
        return False
    if expected.get("universe_id") != actual.get("universe_id"):
        return False
    expected_metadata = expected.get("metadata", {})
    actual_metadata = actual.get("metadata", {})
    if not isinstance(expected_metadata, Mapping) or not isinstance(
        actual_metadata, Mapping
    ):
        return False
    try:
        expected_metadata = _normalize_string_metadata(expected_metadata)
        actual_metadata = _normalize_string_metadata(actual_metadata)
    except (TypeError, ValueError):
        return False
    ordinary_keys = (
        set(expected_metadata) | set(actual_metadata)
    ) - _ROOT_OPTIONAL_IDENTITY_FIELDS
    for key in ordinary_keys:
        if expected_metadata.get(key) != actual_metadata.get(key):
            return False
    for key in _ROOT_OPTIONAL_IDENTITY_FIELDS:
        if key in expected_metadata and key in actual_metadata:
            if expected_metadata[key] != actual_metadata[key]:
                return False
    return True


def _complete_identity(
    existing: CostIdentity,
    requested: CostIdentity,
) -> CostIdentity:
    """Merge omitted optional identity fields without changing commitments.

    Identity files can be created by a context-only opener before a producer
    has a concrete scope or cost implementation version.  In that case the
    first producer may fill ``None`` fields.  Any two non-empty values must
    still agree; rank, world size, signature, sharding version, and metadata
    are never mergeable.
    """

    if not isinstance(existing, CostIdentity) or not isinstance(
        requested, CostIdentity
    ):
        raise TypeError("identity values must be CostIdentity instances.")
    if (
        existing.signature != requested.signature
        or existing.universe_id != requested.universe_id
        or existing.rank_id != requested.rank_id
        or existing.world_size != requested.world_size
        or existing.sharding_version != requested.sharding_version
        or dict(existing.metadata) != dict(requested.metadata)
    ):
        raise CostManifestMismatch("required cost identity fields differ")

    def choose_optional(name: str) -> str | None:
        old = getattr(existing, name)
        new = getattr(requested, name)
        if old is not None and new is not None and old != new:
            raise CostManifestMismatch(f"identity field {name!r} differs")
        return old if old is not None else new

    return CostIdentity(
        signature=existing.signature,
        universe_id=existing.universe_id,
        rank_id=existing.rank_id,
        world_size=existing.world_size,
        dataset_revision=choose_optional("dataset_revision"),
        sharding_version=existing.sharding_version,
        scope_digest=choose_optional("scope_digest"),
        cost_row_version=choose_optional("cost_row_version"),
        cost_fn_version=choose_optional("cost_fn_version"),
        metadata=existing.metadata,
    )


def _assert_identity_match(
    left: CostIdentity | CostContext,
    right: CostIdentity | CostContext,
    *,
    scope: LocalShardScope | None = None,
    label: str = "cost identities",
) -> None:
    """Require two identity declarations to describe the same universe.

    ``CostContext`` is the legacy/root-only form, while ``CostIdentity`` also
    carries rank-local fields.  When a scope is available, project contexts
    into that scope and use the same optional-field merge rules as manifest
    initialization.  Without a scope, compare the root contexts and any
    local fields present on both full identities.
    """

    if not isinstance(left, (CostIdentity, CostContext)):
        raise TypeError("identity values must be CostIdentity or CostContext.")
    if not isinstance(right, (CostIdentity, CostContext)):
        raise TypeError("identity values must be CostIdentity or CostContext.")

    if scope is not None:

        def project(value: CostIdentity | CostContext) -> CostIdentity:
            if isinstance(value, CostIdentity):
                return value
            return CostIdentity.from_context(
                value,
                rank_id=scope.rank_id,
                world_size=scope.world_size,
                dataset_revision=scope.dataset_revision,
                sharding_version=scope.sharding_version,
                scope_digest=scope.digest,
            )

        try:
            _complete_identity(project(left), project(right))
        except (CostManifestMismatch, CostScopeError, TypeError):
            raise CostManifestMismatch(f"{label} do not match.") from None
        return

    def root_context(value: CostIdentity | CostContext) -> dict[str, object]:
        # ``CostIdentity`` projects to the rank-invariant root context;
        # ``CostContext`` is already in that form and has no ``to_context``
        # method of its own.
        return (
            value.to_context().to_dict()
            if isinstance(value, CostIdentity)
            else value.to_dict()
        )

    if not _contexts_compatible(root_context(left), root_context(right)):
        raise CostManifestMismatch(f"{label} do not match.")
    if isinstance(left, CostIdentity) and isinstance(right, CostIdentity):
        if (
            left.rank_id != right.rank_id
            or left.world_size != right.world_size
            or left.sharding_version != right.sharding_version
            or left.scope_digest != right.scope_digest
        ):
            raise CostManifestMismatch(f"{label} do not match.")


def _validate_scope_identity(
    scope: LocalShardScope,
    identity: CostIdentity,
) -> None:
    """Reject a reader scope that targets another persisted identity."""

    if identity.rank_id != scope.rank_id or identity.world_size != scope.world_size:
        raise CostScopeError(
            "cost reader scope rank/world_size does not match manifest identity."
        )
    if (
        identity.dataset_revision is not None
        and identity.dataset_revision != scope.dataset_revision
    ):
        raise CostScopeError(
            "cost reader scope dataset_revision does not match manifest identity."
        )
    if identity.sharding_version != scope.sharding_version:
        raise CostScopeError(
            "cost reader scope sharding_version does not match manifest identity."
        )
    if identity.scope_digest is not None and identity.scope_digest != scope.digest:
        raise CostScopeError(
            "cost reader scope_digest does not match manifest identity."
        )


def _decode_failure_metadata(value: object) -> dict[str, str]:
    if not isinstance(value, str) or not value:
        return {}
    try:
        if str.__len__(value) > _MAX_METADATA_TOTAL_BYTES:
            _cost_limit_diagnostic(
                "durable failure metadata exceeds the bounded decode limit",
                event="cost_failure_metadata_limit_rejected",
                fields={
                    "metadata_total_byte_limit": _MAX_METADATA_TOTAL_BYTES,
                    "retention_bounded": True,
                    "memory_retention_bounded": True,
                    "disk_retention_bounded": True,
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                },
            )
            return {}
        if len(str.encode(value, "utf-8")) > _MAX_METADATA_TOTAL_BYTES:
            return {}
    except (UnicodeError, TypeError):
        return {}
    try:
        decoded = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return {}
    try:
        return _normalize_string_metadata(decoded)
    except (TypeError, ValueError):
        return {}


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


__all__ = [
    "CostBucketError",
    "CostContext",
    "CostFailure",
    "CostIdentity",
    "CostManifest",
    "CostManifestMismatch",
    "CostProducer",
    "CostProducerCancelled",
    "CostProducerError",
    "CostProducerPhase",
    "CostProducerStatus",
    "CostProductionError",
    "CostReader",
    "CostReaderStatus",
    "CostReaderWaitEvent",
    "CostSpec",
    "CostScopeError",
    "CostSource",
    "CostStageStats",
    "LocalShardScope",
    "ManifestCostSource",
]
