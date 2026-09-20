"""Distributed plan synchronization for cost-aware dataloaders."""

from __future__ import annotations

import hashlib
import builtins
import copyreg
import logging
import operator
import os
import pickle
import pickletools
import sqlite3
import struct
import tempfile
import threading
import traceback
import warnings
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import islice
from pathlib import Path
from time import perf_counter
from typing import Any, BinaryIO, Generic, Literal, SupportsIndex, TypeVar, cast

import torch
import torch.distributed as dist

from .._runtime.logging import process_max_rss_bytes, write_info, write_warning
from .._runtime.sharding import runtime_rank
from .audit import AuditSink, audit_collective, audit_event
from .cost._cost_limits import (
    _MAX_COST_CONFIG_ENTRIES,
)


_DEFAULT_PLAN_WINDOW = 32
_SLOW_EPOCH_PLANNING_SECONDS = 1.0
_EPOCH_PLAN_SPOOL_CACHE_KIB = 1024
_EPOCH_PLAN_SPOOL_COMMIT_INTERVAL = 1024
_EPOCH_PLAN_FRAME = struct.Struct(">Q")
# Epoch mode is an explicit opt-in full-plan snapshot.  Keep the snapshot
# finite even though its payload lives on disk: a malformed/growing cost source
# must fail through the rank count protocol instead of filling the spool or the
# filesystem indefinitely.  These are deliberately generous production caps;
# window mode remains the preferred option for truly open-ended sources.
_MAX_EPOCH_PLAN_COUNT = 10_000_000
_MAX_EPOCH_PLAN_SPOOL_BYTES = 64 * 1024 * 1024 * 1024
# Plans are scheduling metadata, not sample payloads.  A hard per-frame ceiling
# prevents a malformed custom planner from making replay allocate one enormous
# pickle even though aggregate epoch retention lives on disk.
_MAX_EPOCH_PLAN_FRAME_BYTES = 16 * 1024 * 1024
# Replay is deliberately chunked.  A chunk is held only between its preflight
# sentinel and its yields, so a stateful plan is unpickled exactly once while
# Python heap retention remains bounded independently of epoch length.
_EPOCH_PLAN_PREFLIGHT_BATCH = 32
# Pickle framing bounds serialized bytes, but a compact stream can still encode
# a very large object graph.  Static opcode and atom budgets keep malformed
# plans from turning replay into an unbounded allocator.
_MAX_EPOCH_PLAN_PICKLE_OPCODES = 262_144
_MAX_EPOCH_PLAN_PICKLE_MEMO_ENTRIES = 65_536
_MAX_EPOCH_PLAN_PICKLE_MARK_DEPTH = 4_096
_MAX_EPOCH_PLAN_PICKLE_ATOM_BYTES = 4 * 1024 * 1024
# Balance keys are normally small batch costs.  Bound their arbitrary-precision
# encoding before ``int.to_bytes`` can allocate in proportion to a hostile key.
_MAX_EPOCH_PLAN_BALANCE_KEY_BYTES = 4096
# Every rank-sized Python container/tensor allocated by this module is bounded
# by this fixed ceiling.  A malformed process-group metadata value must not turn
# a collective helper into an unbounded allocation site.
_MAX_DDP_WORLD_SIZE = 4096
_MAX_INT64 = (1 << 63) - 1
_MIN_INT64 = -(1 << 63)
_MAX_UINT64 = (1 << 64) - 1
# Identities and operation ids are control-plane metadata.  Keep their
# encoded form finite before concatenation/hashing can copy a caller-owned
# multi-megabyte string into every rank's handshake and diagnostic record.
_MAX_PLAN_IDENTITY_BYTES = 64 * 1024
_MAX_PLAN_OPERATION_ID_BYTES = 64 * 1024
# Audit fields are a diagnostic extension point, not a data transport.  A
# bounded copy prevents a custom Mapping (or an accidental infinite one) from
# being materialized before the audit sink gets a chance to apply its own JSON
# limits.
_MAX_AUDIT_FIELD_ENTRIES = 256
_PLAN_CONFIG_COUNT = 6
_PLAN_IDENTITY_MODULUS = (1 << 63) // _PLAN_CONFIG_COUNT - 1
_COLLECTIVE_STREAM_LOCK = threading.RLock()
_ACTIVE_PLANNER_PROCESS_GROUP: ContextVar[object | None] = ContextVar(
    "anydataset_active_planner_process_group",
    default=None,
)
_VALIDATED_PLANNER_PROCESS_GROUP: ContextVar[object | None] = ContextVar(
    "anydataset_validated_planner_process_group",
    default=None,
)
PLAN_DEBUG_ENV = "ANYDATASET_DEBUG_DDP_PLANS"
_DEBUG_ENV = PLAN_DEBUG_ENV
_LOGGER = logging.getLogger(__name__)
_T = TypeVar("_T")


_MAX_ERROR_TEXT = 1000
_MAX_ERROR_ARGS = 8


def _validate_world_size(value: object, *, context: str = "world_size") -> int:
    """Validate a rank-count value before any world-sized allocation.

    ``torch.distributed`` normally returns a small builtin ``int`` here, but
    several public helpers also accept an explicit world size for test doubles
    and lower-level callers.  Keep that boundary defensive: checking the hard
    ceiling before constructing tuples/tensor lists prevents hostile metadata
    from making memory use proportional to an arbitrary integer.
    """

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{context} must be an integer.")
    resolved = operator.index(cast(SupportsIndex, value))
    if resolved <= 0:
        raise ValueError(f"{context} must be positive.")
    if resolved > _MAX_DDP_WORLD_SIZE:
        bits = resolved.bit_length()
        detail = f"value={resolved}" if bits <= 63 else f"value_bits={bits}"
        raise ValueError(
            f"{context} exceeds the bounded DDP world-size limit: "
            f"{detail} limit={_MAX_DDP_WORLD_SIZE}."
        )
    return resolved


def _bounded_index(value: object, *, name: str, minimum: int, maximum: int) -> int:
    """Normalize an index-sized scalar before tensor/string operations.

    ``torch.tensor(..., dtype=int64)`` and f-string formatting both accept
    arbitrary Python integers, but either operation can allocate or fail very
    late for a hostile bigint.  Validate the signed range at the API boundary
    and avoid interpolating the unbounded value into an exception message.
    """

    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    try:
        resolved = operator.index(cast(SupportsIndex, value))
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be an integer.") from error
    if resolved < minimum or resolved > maximum:
        bits = int.bit_length(resolved)
        raise ValueError(
            f"{name} must be between {minimum} and {maximum}; "
            f"received a value with {bits} bits."
        )
    return int(resolved)


def _bounded_plan_text(
    value: object,
    *,
    name: str,
    limit_bytes: int,
    allow_none: bool = False,
) -> str | None:
    """Copy a control-plane string under a UTF-8 byte ceiling."""

    if value is None and allow_none:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    # Use the builtin descriptor so a str subclass cannot replace ``encode``
    # with an allocator/exception that bypasses the guard.
    try:
        character_count = str.__len__(value)
    except BaseException as error:
        raise TypeError(f"{name} must be a string.") from error
    if character_count > limit_bytes:
        raise ValueError(
            f"{name} exceeds the bounded string limit of {limit_bytes} bytes."
        )
    try:
        encoded = str.encode(value, "utf-8")
    except UnicodeEncodeError as error:
        raise ValueError(f"{name} must be valid UTF-8.") from error
    if len(encoded) > limit_bytes:
        raise ValueError(
            f"{name} exceeds the bounded string limit of {limit_bytes} bytes."
        )
    # Decoding the already bounded bytes produces a plain immutable str and
    # drops any subclass hooks before the value is retained in rank metadata.
    return encoded.decode("utf-8")


def _bounded_mapping_copy(
    fields: Mapping[str, object] | None,
    *,
    limit: int = _MAX_AUDIT_FIELD_ENTRIES,
) -> dict[str, object]:
    """Copy at most ``limit`` mapping entries and mark truncation.

    Calling ``dict(fields)`` directly is unsafe for a caller-owned Mapping:
    its iterator may be effectively unbounded.  Probe one entry beyond the
    limit so finite oversized mappings are diagnosed without retaining their
    tail.  Values remain opaque and are bounded later by the structured log
    serializer.
    """

    if fields is None:
        return {}
    if limit <= 0:
        return {"__anydataset_truncated__": True}
    if type(fields) is dict:
        # The exact builtin descriptor bypasses dict-subclass ``items`` hooks
        # that could materialize an unbounded temporary list.
        iterator = iter(dict.items(fields))
    else:
        # Mapping implementations are allowed to provide only ``__iter__``
        # and ``__getitem__``.  Keep this fallback bounded as well.
        iterator = ((key, fields[key]) for key in fields)
    result: dict[str, object] = {}
    for _ in range(limit):
        try:
            key, value = next(iterator)
        except StopIteration:
            return result
        if not isinstance(key, str):
            # Audit keys are serialized as JSON object names.  Avoid invoking
            # an untrusted ``str(key)`` while still retaining a useful marker.
            key = f"<key:{_exception_type_name(key)}>"
        else:
            try:
                bounded_key = _bounded_plan_text(
                    key,
                    name="audit field key",
                    limit_bytes=_MAX_PLAN_OPERATION_ID_BYTES,
                )
            except BaseException:
                bounded_key = "<key:truncated>"
            key = bounded_key if bounded_key is not None else "<key:truncated>"
        result[key] = value
    try:
        next(iterator)
    except StopIteration:
        return result
    result["__anydataset_truncated__"] = True
    return result


def _exception_type_name(value: object) -> str:
    """Return a bounded exception/type name without invoking user code."""

    try:
        name = type(value).__name__
        return name[:128] if isinstance(name, str) else "object"
    except BaseException:
        return "object"


def _safe_process_max_rss_bytes() -> int | None:
    """Read peak RSS without allowing diagnostics to fail synchronization."""

    try:
        return process_max_rss_bytes()
    except BaseException:
        return None


def _bounded_error_text(error: BaseException, *, limit: int = _MAX_ERROR_TEXT) -> str:
    """Render an exception without calling an untrusted ``__str__`` method."""

    if limit <= 0:
        return ""

    def render(value: object, remaining: int) -> str:
        value_type = type(value)
        if value_type is str:
            return cast(str, value)[:remaining]
        if value_type is bytes:
            return f"<bytes length={len(cast(bytes, value))}>"
        if value is None or value_type is bool:
            return "None" if value is None else ("True" if value else "False")
        if value_type is int:
            integer = cast(int, value)
            bits = integer.bit_length()
            estimated_digits = max(1, (bits * 30103) // 100000 + 1)
            if estimated_digits > remaining:
                sign = "-" if integer < 0 else ""
                return f"<{sign}int bits={bits}>"
            try:
                return str(integer)[:remaining]
            except BaseException:
                return "<int>"
        if value_type is float or value_type is complex:
            try:
                return repr(value)[:remaining]
            except BaseException:
                return f"<{_exception_type_name(value)}>"
        return f"<{_exception_type_name(value)}>"

    try:
        args_descriptor = cast(Any, BaseException.args)
        args = args_descriptor.__get__(error, type(error))
    except BaseException:
        return f"<{_exception_type_name(error)}>"
    if not isinstance(args, tuple):
        return f"<{_exception_type_name(error)}>"
    pieces: list[str] = []
    used = 0
    try:
        for position, value in enumerate(args):
            if position >= _MAX_ERROR_ARGS or used >= limit:
                break
            remaining = max(1, limit - used)
            piece = render(value, remaining)
            if position:
                piece = ", " + piece
            piece = piece[:remaining]
            pieces.append(piece)
            used += len(piece)
    except BaseException:
        return f"<{_exception_type_name(error)}>"
    return "".join(pieces)[:limit]


def _detach_ddp_exception(error: BaseException) -> None:
    """Release callback traceback/context payloads from a retained exception."""

    try:
        traceback.clear_frames(error.__traceback__)
    except BaseException:
        pass
    for attribute in ("__traceback__", "__context__", "__cause__"):
        try:
            setattr(error, attribute, None)
        except BaseException:
            pass
    try:
        args_descriptor = cast(Any, BaseException.args)
        args = args_descriptor.__get__(error, type(error))
        if isinstance(args, tuple):
            bounded: list[object] = []
            for value in args[:_MAX_ERROR_ARGS]:
                if type(value) is str:
                    bounded.append(cast(str, value)[:_MAX_ERROR_TEXT])
                elif value is None or type(value) is bool:
                    bounded.append(value)
                elif type(value) is int:
                    integer = cast(int, value)
                    bits = integer.bit_length()
                    estimated_digits = max(1, (bits * 30103) // 100000 + 1)
                    bounded.append(
                        integer
                        if estimated_digits <= _MAX_ERROR_TEXT
                        else f"<int bits={bits}>"
                    )
                elif type(value) is float or type(value) is complex:
                    bounded.append(value)
                else:
                    bounded.append(f"<{_exception_type_name(value)}>")
            args_descriptor.__set__(error, tuple(bounded))
    except BaseException:
        pass
    try:
        attributes = object.__getattribute__(error, "__dict__")
        if isinstance(attributes, dict):
            attributes.clear()
    except BaseException:
        pass


_PlanFailureStage = Literal[
    "local_planning",
    "count_collective",
    "remote_planning",
    "count_validation",
    "rank_balance",
    "plan_preflight",
    "remote_plan_preflight",
]


def _write_plan_retention_diagnostic(
    writer: Callable[..., None],
    message: str,
    *,
    event: str,
    fields: Mapping[str, object],
) -> None:
    """Keep plan-retention logging from changing DDP collective control flow."""

    try:
        writer("cost", message, event=event, fields=fields)
    except BaseException:
        return


def _safe_spool_count(spool: object | None) -> int | None:
    """Read a spool count for diagnostics without entering a failure path."""

    if spool is None:
        return None
    try:
        value = getattr(spool, "count")
    except BaseException:
        return None
    if type(value) is not int or value < 0:
        return None
    return value


def _safe_spool_bytes(spool: object | None) -> int | None:
    """Read spool byte telemetry without allowing a probe to strand ranks."""

    if spool is None:
        return None
    try:
        value = getattr(spool, "bytes_written")
    except BaseException:
        return None
    if type(value) is not int or value < 0:
        return None
    return value


def _close_ddp_resource(value: object | None, *, label: str) -> None:
    """Best-effort local cleanup with a bounded diagnostic on failure."""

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
    except BaseException as error:
        _write_plan_retention_diagnostic(
            write_warning,
            f"DDP planner resource cleanup failed: {label}",
            event="cost_plan_resource_cleanup_error",
            fields={
                "resource": label,
                "error_type": _exception_type_name(error),
                "error": _bounded_error_text(error, limit=500),
            },
        )
        _detach_ddp_exception(error)


def _close_ddp_resources(*resources: tuple[object | None, str]) -> None:
    """Close each planner resource once, never changing DDP control flow."""

    seen: set[int] = set()
    for resource, label in resources:
        if resource is None or id(resource) in seen:
            continue
        seen.add(id(resource))
        _close_ddp_resource(resource, label=label)


class _EpochPlanFrameTooLarge(ValueError):
    """Internal sentinel raised before an oversized frame reaches disk."""


class _EpochPlanRetentionLimit(ValueError):
    """Internal sentinel for aggregate epoch-plan retention limits."""

    def __init__(
        self,
        *,
        dimension: str,
        observed: int,
        limit: int,
        spool_bytes: int,
    ) -> None:
        self.dimension = dimension
        self.observed = observed
        self.limit = limit
        self.spool_bytes = spool_bytes
        super().__init__(
            "DDP epoch plan spool exceeds its bounded "
            f"{dimension} limit: observed={observed} limit={limit} "
            f"spool_bytes={spool_bytes}."
        )


class _BoundedPlanWriter:
    """Write one pickle directly to disk under an explicit byte ceiling."""

    def __init__(self, output: BinaryIO, *, limit: int) -> None:
        self.output = output
        self.limit = limit
        self.written = 0

    def write(self, payload: bytes) -> int:
        size = len(payload)
        if size > self.limit - self.written:
            raise _EpochPlanFrameTooLarge
        written = self.output.write(payload)
        if written is None:
            written = size
        if written != size:
            raise OSError(
                "epoch plan spool produced a short write: "
                f"expected={size}, written={written}."
            )
        self.written += written
        return written


class _BoundedPlanReader:
    """Expose exactly one framed payload to ``pickle.Unpickler``."""

    def __init__(self, source: BinaryIO, *, size: int) -> None:
        self.source = source
        self.remaining = size

    def read(self, size: int = -1) -> bytes:
        requested = self.remaining if size < 0 else min(size, self.remaining)
        if requested <= 0:
            return b""
        payload = self.source.read(requested)
        if payload is None:
            raise OSError("epoch plan spool returned no payload for a non-empty read")
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise TypeError("epoch plan spool reader returned a non-bytes payload")
        if len(payload) > requested:
            raise OSError(
                "epoch plan spool reader returned more bytes than requested: "
                f"requested={requested} received={len(payload)}."
            )
        self.remaining -= len(payload)
        return bytes(payload)

    def readline(self, size: int = -1) -> bytes:
        requested = self.remaining if size < 0 else min(size, self.remaining)
        if requested <= 0:
            return b""
        payload = self.source.readline(requested)
        if payload is None:
            raise OSError("epoch plan spool returned no payload for a non-empty read")
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise TypeError("epoch plan spool reader returned a non-bytes payload")
        if len(payload) > requested:
            raise OSError(
                "epoch plan spool reader returned more bytes than requested: "
                f"requested={requested} received={len(payload)}."
            )
        self.remaining -= len(payload)
        return bytes(payload)

    def readinto(self, buffer: Any) -> int:
        """Implement the optional file protocol without crossing the frame."""

        view = memoryview(buffer)
        requested = min(len(view), self.remaining)
        if requested <= 0:
            return 0
        readinto = getattr(self.source, "readinto", None)
        if callable(readinto):
            count = readinto(view[:requested])
            if count is None:
                raise OSError("epoch plan spool reader returned no count for readinto")
            if not isinstance(count, int) or count < 0 or count > requested:
                raise OSError(
                    "epoch plan spool reader returned an invalid readinto count"
                )
            self.remaining -= count
            return count
        payload = self.read(requested)
        view[: len(payload)] = payload
        return len(payload)


_SAFE_PLAN_BUILTINS = frozenset(
    {
        "bytearray",
        "bytes",
        "complex",
        "dict",
        "float",
        "frozenset",
        "int",
        "list",
        "set",
        "str",
        "tuple",
    }
)
_SAFE_PLAN_COPYREG = frozenset({"_reconstructor", "__newobj__", "__newobj_ex__"})
_BLOCKED_PLAN_MODULE_PREFIXES = (
    "builtins.",
    "os",
    "posix",
    "nt",
    "subprocess",
    "sys",
    "importlib",
)


class _RestrictedPlanUnpickler(pickle.Unpickler):
    """Unpickle planner metadata while refusing executable globals.

    Epoch spools are process-local, but a corrupted or caller-provided plan can
    still carry a reducer that constructs an enormous object (``range`` is the
    common compact example) or executes an arbitrary global function.  Plans
    may use ordinary user-defined classes, including dataclasses and classes
    with ``__setstate__``; non-type globals and dangerous builtin constructors
    are rejected before they can run.
    """

    def find_class(self, module: str, name: str) -> object:
        if type(module) is not str or type(name) is not str:
            raise pickle.UnpicklingError("epoch plan global name is invalid")
        if module == "builtins":
            if name not in _SAFE_PLAN_BUILTINS:
                raise pickle.UnpicklingError(
                    "epoch plan pickle uses a disallowed builtin global"
                )
            return getattr(builtins, name)
        if module in {"copyreg", "copy_reg"}:
            if name not in _SAFE_PLAN_COPYREG:
                raise pickle.UnpicklingError(
                    "epoch plan pickle uses a disallowed copyreg global"
                )
            return getattr(copyreg, name)
        if module == "range" or any(
            module == prefix.rstrip(".") or module.startswith(prefix)
            for prefix in _BLOCKED_PLAN_MODULE_PREFIXES
        ):
            raise pickle.UnpicklingError(
                "epoch plan pickle uses a disallowed module global"
            )
        value = super().find_class(module, name)
        # A reducer may name any importable object.  Only classes are needed to
        # rebuild planner metadata; rejecting functions prevents arbitrary code
        # execution while preserving custom plan/dataclass types.
        if not isinstance(value, type):
            raise pickle.UnpicklingError(
                "epoch plan pickle global must resolve to a type"
            )
        return value


def _validate_epoch_plan_pickle_stream(
    reader: _BoundedPlanReader,
    *,
    ordinal: int,
) -> None:
    """Statically bound a pickle before invoking its constructors."""

    opcode_count = 0
    memo_count = 0
    mark_depth = 0
    saw_stop = False
    atom_opcodes = frozenset(
        {
            "BINBYTES",
            "BINBYTES8",
            "SHORT_BINBYTES",
            "BINUNICODE",
            "BINUNICODE8",
            "SHORT_BINUNICODE",
            "BINSTRING",
            "SHORT_BINSTRING",
        }
    )
    blocked_opcodes = frozenset({"PERSID", "BINPERSID", "EXT1", "EXT2", "EXT4"})
    # ``MARK`` is not only closed by ``POP_MARK``.  The legacy container and
    # object opcodes below consume the mark together with their stack slice.
    # Tracking those consumers keeps the structural check compatible with
    # ordinary dataclass/tuple pickles while still rejecting unterminated
    # streams.
    mark_consuming_opcodes = frozenset(
        {
            "APPENDS",
            "LIST",
            "TUPLE",
            "DICT",
            "SETITEMS",
            "ADDITEMS",
            "FROZENSET",
            "INST",
            "OBJ",
            "POP_MARK",
        }
    )
    try:
        for opcode, argument, _position in pickletools.genops(cast(BinaryIO, reader)):
            opcode_count += 1
            if opcode_count > _MAX_EPOCH_PLAN_PICKLE_OPCODES:
                raise ValueError("epoch plan pickle exceeds its bounded opcode limit")
            name = opcode.name
            if name in blocked_opcodes:
                raise ValueError(f"epoch plan pickle opcode {name} is not allowed")
            if name == "MARK":
                mark_depth += 1
                if mark_depth > _MAX_EPOCH_PLAN_PICKLE_MARK_DEPTH:
                    raise ValueError("epoch plan pickle exceeds its bounded mark depth")
            elif name in mark_consuming_opcodes:
                mark_depth -= 1
                if mark_depth < 0:
                    raise ValueError("epoch plan pickle consumes an unmatched MARK")
            elif name in {"BINPUT", "LONG_BINPUT", "MEMOIZE"}:
                memo_count += 1
                if memo_count > _MAX_EPOCH_PLAN_PICKLE_MEMO_ENTRIES:
                    raise ValueError("epoch plan pickle exceeds its bounded memo limit")
            elif name == "FRAME":
                if not isinstance(argument, int) or argument < 0:
                    raise ValueError("epoch plan pickle has an invalid frame size")
                if argument > _MAX_EPOCH_PLAN_FRAME_BYTES:
                    raise ValueError(
                        "epoch plan pickle frame exceeds its bounded frame limit"
                    )
                if argument > reader.remaining:
                    raise ValueError("epoch plan pickle frame payload is truncated")
            elif name in atom_opcodes and isinstance(argument, (str, bytes)):
                if len(argument) > _MAX_EPOCH_PLAN_PICKLE_ATOM_BYTES:
                    raise ValueError(
                        "epoch plan pickle atom exceeds its bounded size limit"
                    )
            elif name == "GLOBAL" and isinstance(argument, str):
                # Protocol 0/2 encode a module and name in one argument.  The
                # restricted unpickler repeats this check for STACK_GLOBAL.
                pieces = argument.split(" ", 1)
                if len(pieces) == 2:
                    module, global_name = pieces
                    if module == "builtins" and global_name not in _SAFE_PLAN_BUILTINS:
                        raise ValueError(
                            "epoch plan pickle uses a disallowed builtin global"
                        )
                    if (
                        module in {"copyreg", "copy_reg"}
                        and global_name not in _SAFE_PLAN_COPYREG
                    ):
                        raise ValueError(
                            "epoch plan pickle uses a disallowed copyreg global"
                        )
                    if module == "range" or any(
                        module == prefix.rstrip(".") or module.startswith(prefix)
                        for prefix in _BLOCKED_PLAN_MODULE_PREFIXES
                    ):
                        raise ValueError(
                            "epoch plan pickle uses a disallowed module global"
                        )
            elif name == "STOP":
                saw_stop = True
                break
    except (MemoryError, OSError):
        raise
    except BaseException as error:
        if isinstance(error, ValueError) and not isinstance(
            error, pickle.UnpicklingError
        ):
            raise
        raise RuntimeError(
            f"cannot inspect disk-backed DDP epoch plan {ordinal} pickle stream."
        ) from error
    if not saw_stop:
        raise RuntimeError(
            f"epoch plan spool frame is missing a STOP opcode at plan {ordinal}."
        )
    if mark_depth:
        raise RuntimeError(
            f"epoch plan spool frame has an unterminated MARK at plan {ordinal}."
        )
    if reader.remaining:
        raise RuntimeError(
            f"epoch plan spool frame contains trailing bytes at plan {ordinal}."
        )


class _EpochPlanSpool(Generic[_T]):
    """Disk-backed framed plan sequence with optional stable integer ordering."""

    def __init__(self) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="anydataset-epoch-plans-")
        self._frames: BinaryIO | None = None
        self._index: sqlite3.Connection | None = None
        self._count = 0
        self._balanced_count = 0
        self._pending = 0
        self._closed = False
        try:
            root = Path(self._temporary.name)
            self._frames = (root / "plans.pickle").open("w+b")
            self._index = sqlite3.connect(
                root / "plans.sqlite3",
                check_same_thread=False,
            )
            self._index.execute("PRAGMA journal_mode=OFF")
            self._index.execute("PRAGMA synchronous=OFF")
            self._index.execute("PRAGMA temp_store=FILE")
            self._index.execute(f"PRAGMA cache_size={-_EPOCH_PLAN_SPOOL_CACHE_KIB}")
            self._index.execute("PRAGMA mmap_size=0")
            self._index.execute(
                "CREATE TABLE plans ("
                "ordinal INTEGER PRIMARY KEY, "
                "frame_offset INTEGER NOT NULL, "
                "frame_size INTEGER NOT NULL, "
                "sort_key BLOB"
                ")"
            )
            self._index.execute(
                "CREATE INDEX plans_by_balance ON plans(sort_key, ordinal)"
            )
            self._index.commit()
        except BaseException:
            self.close()
            raise

    @property
    def count(self) -> int:
        return self._count

    @property
    def bytes_written(self) -> int:
        frames, _index = self._open_handles()
        return int(frames.tell())

    def append(self, plan: _T, *, balance_key: int | None = None) -> None:
        frames, index = self._open_handles()
        ordinal = self._count
        if ordinal >= _MAX_EPOCH_PLAN_COUNT:
            raise _EpochPlanRetentionLimit(
                dimension="plan-count",
                observed=ordinal + 1,
                limit=_MAX_EPOCH_PLAN_COUNT,
                spool_bytes=self._safe_position(frames),
            )
        encoded_key = None
        if balance_key is not None:
            encoded_key = _sortable_plan_balance_key(balance_key)
        offset = frames.tell()
        remaining_bytes = _MAX_EPOCH_PLAN_SPOOL_BYTES - offset
        if remaining_bytes < _EPOCH_PLAN_FRAME.size:
            raise _EpochPlanRetentionLimit(
                dimension="spool-bytes",
                observed=offset + _EPOCH_PLAN_FRAME.size,
                limit=_MAX_EPOCH_PLAN_SPOOL_BYTES,
                spool_bytes=offset,
            )
        aggregate_payload_limit = remaining_bytes - _EPOCH_PLAN_FRAME.size
        writer: _BoundedPlanWriter | None = None
        try:
            # Reserve the frame header, then stream the pickle into the file.
            # ``pickle.dumps`` would retain a second bytes object as large as
            # the plan alongside the plan itself until the SQLite row is added.
            header = _EPOCH_PLAN_FRAME.pack(0)
            header_written = frames.write(header)
            if header_written is not None and header_written != len(header):
                raise OSError(
                    "epoch plan spool produced a short frame-header write: "
                    f"expected={len(header)}, written={header_written}."
                )
            writer = _BoundedPlanWriter(
                frames,
                limit=min(
                    _MAX_EPOCH_PLAN_FRAME_BYTES,
                    aggregate_payload_limit,
                ),
            )
            pickle.Pickler(writer, protocol=pickle.HIGHEST_PROTOCOL).dump(plan)
            payload_size = writer.written
            end = frames.tell()
            frames.seek(offset)
            final_header = _EPOCH_PLAN_FRAME.pack(payload_size)
            final_header_written = frames.write(final_header)
            if final_header_written is not None and final_header_written != len(
                final_header
            ):
                raise OSError(
                    "epoch plan spool produced a short frame-header write: "
                    f"expected={len(final_header)}, written={final_header_written}."
                )
            frames.seek(end)
        except _EpochPlanFrameTooLarge:
            self._rollback_frame(frames, offset)
            written = 0 if writer is None else writer.written
            observed_bytes = offset + _EPOCH_PLAN_FRAME.size + written
            if aggregate_payload_limit < _MAX_EPOCH_PLAN_FRAME_BYTES:
                raise _EpochPlanRetentionLimit(
                    dimension="spool-bytes",
                    observed=max(
                        observed_bytes,
                        offset + _EPOCH_PLAN_FRAME.size + aggregate_payload_limit + 1,
                    ),
                    limit=_MAX_EPOCH_PLAN_SPOOL_BYTES,
                    spool_bytes=offset,
                ) from None
            raise ValueError(
                "serialized DDP epoch plan exceeds the bounded frame limit: "
                f"plan_index={ordinal} limit_bytes={_MAX_EPOCH_PLAN_FRAME_BYTES}."
            ) from None
        except (OSError, MemoryError):
            # Preserve resource failures for callers (and the rank sentinel),
            # while removing the partially written frame from the spool.
            self._rollback_frame(frames, offset)
            raise
        except Exception as error:
            self._rollback_frame(frames, offset)
            plan_type = _exception_type_name(plan)
            _detach_ddp_exception(error)
            raise TypeError(
                "distributed_plan_sync='epoch' requires pickleable plans for "
                "bounded disk-backed retention; "
                f"plan_index={ordinal} plan_type={plan_type}."
            ) from error
        try:
            index.execute(
                "INSERT INTO plans(ordinal, frame_offset, frame_size, sort_key) "
                "VALUES (?, ?, ?, ?)",
                (
                    ordinal,
                    offset,
                    payload_size,
                    None if encoded_key is None else sqlite3.Binary(encoded_key),
                ),
            )
        except BaseException:
            # SQLite statements are atomic, but a failing/custom connection can
            # still leave a row behind after writing the frame.  Best-effort
            # deletion keeps the in-memory counters and on-disk index aligned;
            # the original database exception remains authoritative.
            try:
                index.execute("DELETE FROM plans WHERE ordinal = ?", (ordinal,))
            except BaseException:
                pass
            self._rollback_frame(frames, offset)
            raise
        self._count += 1
        if encoded_key is not None:
            self._balanced_count += 1
        self._pending += 1
        if self._pending >= _EPOCH_PLAN_SPOOL_COMMIT_INTERVAL:
            self.finish()

    @staticmethod
    def _rollback_frame(frames: BinaryIO, offset: int) -> None:
        """Drop a partially written frame without masking its root failure."""

        try:
            frames.seek(offset)
            frames.truncate()
            # Keep subsequent appends at the end of the retained prefix even if
            # a file implementation leaves the cursor unspecified after
            # ``truncate``.
            frames.seek(offset)
        except BaseException:
            # The original Pickler/I/O/SQLite exception is more useful to the
            # caller and must not be replaced by best-effort cleanup failure.
            pass

    def finish(self) -> None:
        frames, index = self._open_handles()
        if self._pending:
            frames.flush()
            index.commit()
            self._pending = 0

    def iter_prefix(self, count: int, *, balanced: bool) -> Iterator[_T]:
        if count < 0 or count > self._count:
            raise ValueError(
                f"invalid epoch plan spool prefix: count={count}, total={self._count}."
            )
        if balanced and self._balanced_count != self._count:
            raise RuntimeError("epoch plan spool is missing balance keys.")
        self.finish()
        _frames, index = self._open_handles()
        if balanced:
            query = (
                "SELECT ordinal, frame_offset, frame_size FROM plans "
                "INDEXED BY plans_by_balance WHERE ordinal < ? "
                "ORDER BY sort_key, ordinal"
            )
        else:
            query = (
                "SELECT ordinal, frame_offset, frame_size FROM plans "
                "WHERE ordinal < ? ORDER BY ordinal"
            )
        cursor = index.execute(query, (count,))
        try:
            for ordinal, offset, size in cursor:
                yield self._read_frame(int(ordinal), int(offset), int(size))
        finally:
            cursor.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        index, frames = self._index, self._frames
        self._index = None
        self._frames = None
        try:
            if index is not None:
                index.close()
        except BaseException:
            pass
        try:
            if frames is not None:
                frames.close()
        except BaseException:
            pass
        try:
            self._temporary.cleanup()
        except BaseException:
            pass

    def _read_frame(self, ordinal: int, offset: int, size: int) -> _T:
        frames, _index = self._open_handles()
        if type(offset) is not int or offset < 0:
            raise RuntimeError(
                f"epoch plan spool frame has an invalid offset at plan {ordinal}."
            )
        if type(size) is not int or size < 0 or size > _MAX_EPOCH_PLAN_FRAME_BYTES:
            raise RuntimeError(
                "epoch plan spool frame exceeds its bounded replay limit: "
                f"plan_index={ordinal} frame_size={size} "
                f"limit_bytes={_MAX_EPOCH_PLAN_FRAME_BYTES}."
            )
        payload_offset = offset + _EPOCH_PLAN_FRAME.size
        try:
            file_end = frames.seek(0, 2)
            if file_end < payload_offset or size > file_end - payload_offset:
                raise RuntimeError(
                    "epoch plan spool frame payload is truncated: "
                    f"plan_index={ordinal} frame_offset={offset} "
                    f"frame_size={size} file_bytes={file_end}."
                )
            frames.seek(offset)
            header = frames.read(_EPOCH_PLAN_FRAME.size)
        except RuntimeError:
            raise
        except BaseException as error:
            raise RuntimeError(
                f"epoch plan spool frame could not be read at plan {ordinal}."
            ) from error
        if len(header) != _EPOCH_PLAN_FRAME.size:
            raise RuntimeError(
                f"epoch plan spool frame header is truncated at plan {ordinal}."
            )
        framed_size = _EPOCH_PLAN_FRAME.unpack(header)[0]
        if framed_size != size:
            raise RuntimeError(
                "epoch plan spool frame size does not match its index: "
                f"plan_index={ordinal} frame_size={framed_size} index_size={size}."
            )
        payload_offset = offset + _EPOCH_PLAN_FRAME.size
        frames.seek(payload_offset)
        reader = _BoundedPlanReader(frames, size=size)
        try:
            # Inspect the stream first without constructing any plan objects.
            # The file is seekable, so this does not require a second payload
            # bytes allocation. It catches compact reducers such as
            # ``list(range(...))`` before they can allocate a huge container.
            _validate_epoch_plan_pickle_stream(reader, ordinal=ordinal)
            frames.seek(payload_offset)
            reader = _BoundedPlanReader(frames, size=size)
            plan = cast(_T, _RestrictedPlanUnpickler(reader).load())
        except (OSError, MemoryError):
            raise
        except BaseException as error:
            error_text = _bounded_error_text(error, limit=240)
            _detach_ddp_exception(error)
            raise RuntimeError(
                f"cannot deserialize disk-backed DDP epoch plan {ordinal}"
                + (f": {error_text}" if error_text else ".")
            ) from None
        if reader.remaining:
            raise RuntimeError(
                "epoch plan spool frame payload has trailing bytes at plan "
                f"{ordinal}: remaining={reader.remaining}."
            )
        return plan

    def _open_handles(self) -> tuple[BinaryIO, sqlite3.Connection]:
        if self._closed or self._frames is None or self._index is None:
            raise RuntimeError("epoch plan spool is closed.")
        return self._frames, self._index

    @staticmethod
    def _safe_position(frames: BinaryIO) -> int:
        try:
            position = frames.tell()
        except BaseException:
            return 0
        return position if type(position) is int and position >= 0 else 0


def _sortable_plan_balance_key(value: int) -> bytes:
    """Encode an arbitrary Python integer in lexicographic numeric order."""

    resolved = operator.index(cast(SupportsIndex, value))
    # Inspect the sign/magnitude width before taking ``abs``.  ``abs`` of an
    # enormous negative bigint allocates a second enormous object, so a hostile
    # key could otherwise consume memory before this bounded encoding check.
    bit_length = resolved.bit_length()
    width = max(1, (bit_length + 7) // 8)
    if width > _MAX_EPOCH_PLAN_BALANCE_KEY_BYTES:
        raise ValueError(
            "DDP epoch plan balance key exceeds the bounded encoding limit: "
            f"bytes={width}, limit={_MAX_EPOCH_PLAN_BALANCE_KEY_BYTES}."
        )
    magnitude = abs(resolved)
    encoded = magnitude.to_bytes(width, byteorder="big", signed=False)
    if resolved < 0:
        inverse_width = (_MAX_UINT64 - width).to_bytes(8, "big")
        return b"\x00" + inverse_width + bytes(byte ^ 0xFF for byte in encoded)
    return b"\x01" + width.to_bytes(8, "big") + encoded


class PlannerSetupError(RuntimeError):
    """Carry a setup error whose rank rendezvous already completed."""

    def __init__(self, cause: BaseException) -> None:
        message = _bounded_error_text(cause)
        _detach_ddp_exception(cause)
        super().__init__(message)
        self.cause = cause


def synchronized_plans(
    plans: Iterable[_T],
    *,
    drop_tail: bool,
    mode: Literal["epoch", "window"] = "window",
    plan_window: int = _DEFAULT_PLAN_WINDOW,
    plan_identity: str | Callable[[], str] | None = None,
    balance_key: Callable[[_T], int] | None = None,
    audit_name: str | None = None,
    audit_sink: AuditSink | None = None,
    audit_operation_id: str | None = None,
    audit_fields: dict[str, object] | None = None,
    before_yield: Callable[[_T], None] | None = None,
    rebatch: Callable[[Sequence[_T], int], Sequence[_T]] | None = None,
    plan_count_out: list[int] | None = None,
    process_group: object | None = None,
    _timing_out: dict[str, float] | None = None,
) -> Iterator[_T]:
    """Yield rank-balanced plans after synchronizing fallible preflight work.

    With multiple DDP ranks, ``window`` mode requires an explicitly created
    planner process group that is separate from the default model group.
    ``epoch`` mode may use either group and serializes the complete local plan
    to a process-local temporary spool before its first yield. Plans must be
    pickleable in this mode; replay retains at most a small bounded preflight
    chunk of deserialized plans in Python memory. ``before_yield`` is covered by a synchronized
    failure sentinel, and ``plan_identity`` joins the configuration handshake.
    Before consuming ``plans``, one declaration handshake on the default group
    verifies that every rank selected the same planner group.  Callers must
    therefore enter iterator preflight in the same rank order while the default
    group is quiescent; all later window collectives use the planner group.
    When ``drop_tail`` is false, ``rebatch`` may preserve every plan payload by
    splitting local plans to the largest rank-local count in a bounded window.
    The callback must return exactly the requested number of plans and must
    not duplicate or discard payload.  This function never creates a process
    group.
    """

    process_group = _effective_process_group(process_group)
    if not dist.is_available() or not dist.is_initialized():
        # There is no peer with which to negotiate invalid configuration in
        # the local path.  Validate it before exposing the first plan so the
        # direct helper has the same contract as the DDP path.
        _plan_sync_mode(mode)
        _positive_plan_window(plan_window)
        _plan_drop_tail(drop_tail)
        _plan_rebatch(rebatch, drop_tail=drop_tail, mode=mode)
        _resolve_plan_identity(plan_identity)
        _validate_plan_count_out(plan_count_out)
        yield from _local_plans(
            plans,
            before_yield=before_yield,
            plan_count_out=plan_count_out,
            process_group=process_group,
        )
        return

    # Negotiate the planner-group declaration on the default training group
    # before entering a caller-supplied group.  Otherwise one rank can reject a
    # subgroup locally while a peer blocks forever in a different group's
    # first collective.  This is an iterator-start control-plane rendezvous;
    # all later window/count/preflight collectives remain on the planner group.
    world_size = _validate_world_size(dist.get_world_size())
    if world_size == 1:
        if process_group is not None:
            _validate_process_group(process_group, _world_size(process_group))
        sync_mode = _plan_sync_mode(mode)
        _positive_plan_window(plan_window)
        _plan_drop_tail(drop_tail)
        _plan_rebatch(rebatch, drop_tail=drop_tail, mode=sync_mode)
        _resolve_plan_identity(plan_identity)
        _validate_plan_count_out(plan_count_out)
        yield from _local_plans(
            plans,
            before_yield=before_yield,
            plan_count_out=plan_count_out,
            process_group=process_group,
        )
        return
    process_group_error: BaseException | None = None
    process_group_identity: str | None = None
    try:
        process_group_identity = _planner_process_group_identity(process_group)
    except BaseException as error:
        process_group_error = error
    local_mode_error: ValueError | None = None
    try:
        sync_mode = _plan_sync_mode(mode)
        mode_code = 0 if sync_mode == "epoch" else 1
    except ValueError as error:
        local_mode_error = error
        sync_mode = "epoch"
        mode_code = -1
    window_error: TypeError | ValueError | None = None
    try:
        _positive_plan_window(plan_window)
    except (TypeError, ValueError) as error:
        window_error = error
    drop_tail_error: TypeError | None = None
    try:
        synchronized_drop_tail = _plan_drop_tail(drop_tail)
    except TypeError as error:
        drop_tail_error = error
        synchronized_drop_tail = True
    rebatch_error: TypeError | ValueError | None = None
    try:
        synchronized_rebatch = _plan_rebatch(
            rebatch,
            drop_tail=synchronized_drop_tail,
            mode=sync_mode,
        )
    except (TypeError, ValueError) as error:
        rebatch_error = error
        synchronized_rebatch = None
    identity_error: BaseException | None = None
    try:
        synchronized_identity = _resolve_plan_identity(plan_identity)
    except BaseException as error:
        identity_error = error
        synchronized_identity = None
    plan_count_error: BaseException | None = None
    try:
        _validate_plan_count_out(plan_count_out)
    except BaseException as error:
        plan_count_error = error
    if (
        local_mode_error is not None
        or process_group_error is not None
        or window_error is not None
        or drop_tail_error is not None
        or rebatch_error is not None
        or identity_error is not None
        or plan_count_error is not None
    ):
        agreement_code = -1
    else:
        config_code = (
            mode_code
            if synchronized_drop_tail
            else mode_code + (4 if synchronized_rebatch is not None else 2)
        )
        agreement_code = _plan_agreement_code(
            config_code,
            synchronized_identity,
            world_size=world_size,
            plan_window=plan_window,
            process_group_identity=process_group_identity,
        )
    try:
        mode_codes = _call_default_plan_mode_codes(
            agreement_code,
            world_size,
        )
    except ValueError as error:
        # Some unit callers mock the availability probes without creating a
        # real torch process group.  Preserve the legacy test-double path for
        # that specific malformed harness; an actually initialized process
        # group has a usable backend, so unrelated collective failures still
        # propagate normally.
        if (
            "default process group has not been initialized"
            not in _bounded_error_text(error).lower()
        ):
            raise
        mode_codes = (agreement_code,) * world_size
    if len(set(mode_codes)) != 1:
        raise RuntimeError(
            "DDP ranks disagree on planner configuration or planner process group "
            "before planning: "
            f"rank={_rank_id()} local_mode={mode!r} "
            f"local_window={plan_window!r} "
            f"local_drop_tail={drop_tail!r} "
            f"local_rebatch={rebatch is not None!r} "
            f"local_plan_identity={plan_identity!r} "
            f"local_process_group={process_group_identity!r} "
            f"codes={mode_codes}; configure every rank with the same valid mode "
            "plan window, tail policy, plan identity, and planner process group."
        )
    if process_group_error is not None:
        raise process_group_error
    if local_mode_error is not None:
        raise local_mode_error
    if window_error is not None:
        raise window_error
    if drop_tail_error is not None:
        raise drop_tail_error
    if rebatch_error is not None:
        raise rebatch_error
    if identity_error is not None:
        raise identity_error
    if plan_count_error is not None:
        raise plan_count_error
    if sync_mode == "window" and process_group is None:
        raise RuntimeError(
            "distributed_plan_sync='window' requires an explicit planner process "
            "group. Create it before DataLoader iteration and pass it as "
            "planner_process_group; refusing to fall back to epoch planning "
            "because that would scan the full rank-local shard before batch 1."
        )
    if sync_mode == "window":
        default_group = getattr(getattr(dist, "group", None), "WORLD", None)
        if default_group is not None and process_group is default_group:
            raise ValueError(
                "planner_process_group must be a separate process group; "
                "the default DDP group is reserved for model collectives."
            )
    if sync_mode == "epoch":
        yield from _synchronized_epoch(
            plans,
            drop_tail=synchronized_drop_tail,
            world_size=world_size,
            balance_key=balance_key,
            audit_name=audit_name,
            audit_sink=audit_sink,
            audit_operation_id=audit_operation_id,
            audit_fields=audit_fields,
            before_yield=before_yield,
            plan_count_out=plan_count_out,
            process_group=process_group,
            timing_out=_timing_out,
        )
        return
    if sync_mode == "window":
        yield from _synchronized_windows(
            plans,
            drop_tail=synchronized_drop_tail,
            world_size=world_size,
            window=plan_window,
            balance_key=balance_key,
            audit_name=audit_name,
            audit_sink=audit_sink,
            audit_operation_id=audit_operation_id,
            audit_fields=audit_fields,
            before_yield=before_yield,
            rebatch=synchronized_rebatch,
            plan_count_out=plan_count_out,
            process_group=process_group,
            timing_out=_timing_out,
        )
        return
    raise AssertionError(f"unreachable distributed plan sync mode: {sync_mode}")


def _local_plans(
    plans: Iterable[_T],
    *,
    before_yield: Callable[[_T], None] | None,
    plan_count_out: list[int] | None,
    process_group: object | None = None,
) -> Iterator[_T]:
    _validate_plan_count_out(plan_count_out)
    count = 0
    source: Iterator[_T] | None = None
    try:
        source = iter(plans)
        while True:
            try:
                with _use_planner_process_group(process_group):
                    plan = next(source)
            except StopIteration:
                break
            except PlannerSetupError as error:
                raise error.cause from error.cause
            if before_yield is not None:
                with _use_planner_process_group(process_group):
                    before_yield(plan)
            count += 1
            yield plan
        if plan_count_out is not None:
            # The type was validated before iteration; keep this assignment
            # small and deterministic even when a caller closes the stream
            # immediately after the final plan.
            plan_count_out[:] = [count]
    finally:
        # The local path is also a public generator boundary.  A caller can
        # cancel it before exhaustion, so release both the iterator returned
        # by ``iter(plans)`` and an outer wrapper that owns resources.
        _close_ddp_resources(
            (source, "local_plan_source"),
            (plans, "local_plan_input"),
        )


def _validate_plan_count_out(value: list[int] | None) -> None:
    # A list subclass can override slice assignment and raise (or execute
    # arbitrary code) after the rank-count collective has completed.  Accept
    # only the builtin list so this tiny output box remains a non-fallible
    # post-collective write.
    if value is not None and type(value) is not list:
        raise TypeError("plan_count_out must be a list or None.")


def _synchronized_epoch(
    plans: Iterable[_T],
    *,
    drop_tail: bool,
    world_size: int,
    balance_key: Callable[[_T], int] | None = None,
    audit_name: str | None = None,
    audit_sink: AuditSink | None = None,
    audit_operation_id: str | None = None,
    audit_fields: dict[str, object] | None = None,
    before_yield: Callable[[_T], None] | None = None,
    plan_count_out: list[int] | None = None,
    process_group: object | None = None,
    timing_out: dict[str, float] | None = None,
) -> Iterator[_T]:
    """Run epoch synchronization with bounded process-local plan retention."""

    world_size = _validate_world_size(world_size)
    _validate_plan_count_out(plan_count_out)
    spool: _EpochPlanSpool[_T] | None = None
    spool_error: BaseException | None = None
    try:
        spool = _EpochPlanSpool()
    except BaseException as error:
        # Let the implementation's ordinary rank-local setup/error protocol
        # report a spool allocation failure to every peer.  The helper below
        # accepts a missing spool and emits local_count=-1.
        spool = None
        spool_error = error
    source: Iterator[_T] | None = None
    try:
        source = iter(plans)
    except BaseException as error:
        # Preserve the normal rank-local planning error protocol even when an
        # iterable fails during ``iter(...)`` rather than on its first
        # ``next``.  The tiny deferred iterator also gives the outer finally a
        # concrete resource to close when the caller supplied one.
        source = _failed_plan_iterator(error)
    try:
        yield from _synchronized_epoch_impl(
            source,
            drop_tail=drop_tail,
            world_size=world_size,
            balance_key=balance_key,
            audit_name=audit_name,
            audit_sink=audit_sink,
            audit_operation_id=audit_operation_id,
            audit_fields=audit_fields,
            before_yield=before_yield,
            plan_count_out=plan_count_out,
            process_group=process_group,
            spool=spool,
            spool_error=spool_error,
            timing_out=timing_out,
        )
    finally:
        _close_ddp_resources(
            (source, "epoch_plan_source"),
            (spool, "epoch_plan_spool"),
            (plans, "epoch_plan_input"),
        )


def _failed_plan_iterator(error: BaseException) -> Iterator[Any]:
    """Defer an iterator-construction failure into the planning protocol."""

    raise error
    yield  # pragma: no cover


def _synchronized_epoch_impl(
    plans: Iterable[_T],
    *,
    drop_tail: bool,
    world_size: int,
    balance_key: Callable[[_T], int] | None = None,
    audit_name: str | None = None,
    audit_sink: AuditSink | None = None,
    audit_operation_id: str | None = None,
    audit_fields: dict[str, object] | None = None,
    before_yield: Callable[[_T], None] | None = None,
    plan_count_out: list[int] | None = None,
    process_group: object | None = None,
    spool: _EpochPlanSpool[_T] | None = None,
    spool_error: BaseException | None = None,
    timing_out: dict[str, float] | None = None,
) -> Iterator[_T]:
    world_size = _validate_world_size(world_size)
    _validate_plan_count_out(plan_count_out)
    rank_id = _rank_id(process_group)
    debug_start_error: BaseException | None = None
    if debug_plans_enabled():
        try:
            log_debug_plan(f"epoch planning start rank={rank_id}")
        except BaseException as error:
            # Warnings/log handlers are user-configurable and may be promoted
            # to exceptions.  Treat that diagnostic failure like any other
            # rank-local planning error so peers still rendezvous below.
            debug_start_error = error

    operation_id = _plan_operation_id(audit_operation_id, 0)
    started = perf_counter()
    # Keep the accepted-prefix count in a local scalar.  Spool telemetry is a
    # diagnostic probe and may itself fail (for example after an I/O error); it
    # must never be consulted on the path that enters a collective.
    retained_plan_count = 0
    local_error: BaseException | None = spool_error
    retention_fields = {
        "mode": "epoch",
        "rank": rank_id,
        "rank_id": rank_id,
        "world_size": world_size,
        "retention_bounded": True,
        "memory_retention_bounded": True,
        "disk_retention_bounded": True,
        "retention_backend": "pickle_framed_sqlite_index",
        "retained_plan_upper_bound": _MAX_EPOCH_PLAN_COUNT,
        "max_plan_count": _MAX_EPOCH_PLAN_COUNT,
        "max_spool_bytes": _MAX_EPOCH_PLAN_SPOOL_BYTES,
        "max_plan_frame_bytes": _MAX_EPOCH_PLAN_FRAME_BYTES,
        "max_balance_key_bytes": _MAX_EPOCH_PLAN_BALANCE_KEY_BYTES,
        "distributed_plan_window": None,
        "spool_bytes": _safe_spool_bytes(spool),
        "process_max_rss_bytes": _safe_process_max_rss_bytes(),
    }
    _write_plan_retention_diagnostic(
        write_warning,
        "DDP epoch planning spools the complete rank-local plan before batch 1",
        event="cost_plan_epoch_retention_started",
        fields={**retention_fields, "retained_plan_count": 0},
    )
    if local_error is None:
        try:
            if spool is None:
                raise RuntimeError(
                    "DDP epoch plan spool could not be initialized; refusing "
                    "unbounded in-memory plan retention."
                )
            # Serialize one plan at a time while carrying the validated group
            # into nested dataset-owned planning work.  This bounds Python
            # heap retention by the largest individual serialized plan.
            with _use_planner_process_group(process_group, validated=True):
                next_retention_log = 1
                for plan in plans:
                    key = None
                    if balance_key is not None:
                        key = operator.index(balance_key(plan))
                    spool.append(plan, balance_key=key)
                    retained_plan_count += 1
                    retained = retained_plan_count
                    if retained < next_retention_log:
                        continue
                    _write_plan_retention_diagnostic(
                        write_info,
                        "DDP epoch planning spooled-plan size",
                        event="cost_plan_epoch_retention_growth",
                        fields={
                            **retention_fields,
                            "retained_plan_count": retained,
                            "spool_bytes": _safe_spool_bytes(spool),
                            "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                        },
                    )
                    next_retention_log = (
                        1024 if next_retention_log < 1024 else next_retention_log * 4
                    )
                spool.finish()
        except BaseException as error:
            if isinstance(error, PlannerSetupError):
                raise error.cause from error.cause
            local_error = error
            # A failed/over-limit source must release both sides of the spool
            # before entering the rank count collective.  Cleanup is
            # best-effort; the original planning failure remains authoritative.
            if isinstance(error, _EpochPlanRetentionLimit):
                _write_plan_retention_diagnostic(
                    write_warning,
                    "DDP epoch plan retention limit reached",
                    event="cost_plan_epoch_retention_limit",
                    fields={
                        **retention_fields,
                        "retained_plan_count": retained_plan_count,
                        "observed_plan_count": (
                            error.observed
                            if error.dimension == "plan-count"
                            else retained_plan_count
                        ),
                        "observed_spool_bytes": error.spool_bytes,
                        "retention_limit_dimension": error.dimension,
                        "retention_limit": error.limit,
                        "truncated": True,
                        "failure": True,
                        "resources_released": True,
                        "spool_bytes": error.spool_bytes,
                        "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                    },
                )
            _close_ddp_resource(plans, label="epoch_plan_source_after_failure")
            _close_ddp_resource(spool, label="epoch_plan_spool_after_failure")
    if local_error is None and debug_start_error is not None:
        local_error = debug_start_error
    planning_elapsed = perf_counter() - started
    local_count = (
        -1 if local_error is not None or spool is None else retained_plan_count
    )
    _write_plan_retention_diagnostic(
        write_info if local_error is None else write_warning,
        "DDP epoch planning spooled-plan materialization finished",
        event="cost_plan_epoch_retention_finished",
        fields={
            **retention_fields,
            "retained_plan_count": retained_plan_count,
            "spool_bytes": _safe_spool_bytes(spool),
            "local_count": local_count,
            "status": "ready" if local_error is None else "error",
            "error_type": (
                None if local_error is None else _exception_type_name(local_error)
            ),
            "process_max_rss_bytes": _safe_process_max_rss_bytes(),
        },
    )
    # Diagnostics are not allowed to strand peers before the count
    # collective.  A user-provided sink is application code and may raise;
    # carry that failure through the same rank-local count protocol instead of
    # letting one rank exit while its peers enter ``plan_counts``.
    try:
        _emit_plan_event(
            "plan_sync_start",
            sink=audit_sink,
            audit_name=audit_name,
            operation_id=operation_id,
            planner_operation_id=audit_operation_id,
            chunk=0,
            window_id="epoch",
            mode="epoch",
            window=None,
            rank=rank_id,
            world_size=world_size,
            local_count=local_count,
            planning_ms=planning_elapsed * 1000.0,
            audit_fields=audit_fields,
        )
    except BaseException as error:
        if local_error is None:
            local_error = error
            local_count = -1
    sync_started = perf_counter()
    try:
        counts = tuple(_call_plan_counts(local_count, world_size, process_group))
    except BaseException as error:
        sync_elapsed = perf_counter() - sync_started
        _record_plan_sync_timing(timing_out, sync_elapsed)
        _try_emit_plan_sync_error(
            error=error,
            stage="count_collective",
            sink=audit_sink,
            audit_name=audit_name,
            operation_id=operation_id,
            planner_operation_id=audit_operation_id,
            chunk=0,
            window_id="epoch",
            mode="epoch",
            window=None,
            rank=rank_id,
            world_size=world_size,
            local_count=local_count,
            counts=(),
            planning_ms=planning_elapsed * 1000.0,
            plan_sync_ms=sync_elapsed * 1000.0,
            audit_fields=audit_fields,
        )
        raise
    sync_elapsed = perf_counter() - sync_started
    _record_plan_sync_timing(timing_out, sync_elapsed)
    failure: tuple[_PlanFailureStage, BaseException] | None = None
    kept_count = 0
    if local_error is not None:
        failure = ("local_planning", local_error)
    elif len(counts) != world_size or any(count < -1 for count in counts):
        failure = (
            "count_validation",
            RuntimeError(
                "dataloader received invalid rank-local plan counts: "
                f"rank={rank_id} local_count={local_count} counts={counts}. "
                f"Enable {PLAN_DEBUG_ENV}=1 and inspect dataset length/index groups."
            ),
        )
    elif -1 in counts:
        failure = (
            "remote_planning",
            RuntimeError(
                "dataloader detected a remote planning failure: "
                f"rank={rank_id} local_count={local_count} counts={counts}. "
                f"Enable {PLAN_DEBUG_ENV}=1 and inspect dataset planning errors."
            ),
        )
    else:
        kept_count = min(counts)
        if kept_count == 0 and any(count > 0 for count in counts):
            failure = (
                "rank_balance",
                RuntimeError(
                    "dataloader rank-local planning produced zero batches on at least "
                    "one DDP rank: "
                    f"rank={rank_id} local_count={local_count} counts={counts} "
                    f"kept={kept_count}. "
                    f"Enable {PLAN_DEBUG_ENV}=1 and inspect dataset length/index "
                    "groups."
                ),
            )
        elif any(count != kept_count for count in counts) and not drop_tail:
            failure = (
                "rank_balance",
                RuntimeError("dataloader cannot keep equal rank-local batch counts."),
            )
    post_count_error: BaseException | None = None
    if plan_count_out is not None:
        try:
            # ``plan_count_out`` is restricted to the builtin list at the
            # public boundary, but even this tiny allocation can raise
            # MemoryError.  Do not let one rank exit after the count
            # collective; carry the failure through the preflight sentinel.
            plan_count_out[:] = [kept_count]
        except BaseException as error:
            post_count_error = error
    if failure is not None:
        if post_count_error is not None:
            _detach_ddp_exception(post_count_error)
        stage, error = failure
        _try_emit_plan_sync_error(
            error=error,
            stage=stage,
            sink=audit_sink,
            audit_name=audit_name,
            operation_id=operation_id,
            planner_operation_id=audit_operation_id,
            chunk=0,
            window_id="epoch",
            mode="epoch",
            window=None,
            rank=rank_id,
            world_size=world_size,
            local_count=local_count,
            counts=counts,
            planning_ms=planning_elapsed * 1000.0,
            plan_sync_ms=sync_elapsed * 1000.0,
            audit_fields=audit_fields,
        )
        raise error

    # Every fallible operation that happens after the count collective must be
    # completed before a rank yields.  Replay is therefore done in bounded
    # chunks: a plan is decoded once, observed once, synchronized, yielded, and
    # immediately released.  This avoids both the old double-unpickle pass and
    # an in-memory list proportional to the epoch length.
    delivery_error: BaseException | None = post_count_error
    delivery_error = _capture_delivery_error(
        delivery_error,
        lambda: _emit_plan_event(
            "plan_sync_done",
            sink=audit_sink,
            audit_name=audit_name,
            operation_id=operation_id,
            planner_operation_id=audit_operation_id,
            chunk=0,
            window_id="epoch",
            mode="epoch",
            window=None,
            rank=rank_id,
            world_size=world_size,
            local_count=local_count,
            counts=counts,
            kept_count=kept_count,
            count_skew=max(counts) - min(counts),
            planning_ms=planning_elapsed * 1000.0,
            plan_sync_ms=sync_elapsed * 1000.0,
            latency_ms=sync_elapsed * 1000.0,
            status="done",
            audit_fields=audit_fields,
        ),
    )
    if planning_elapsed >= _SLOW_EPOCH_PLANNING_SECONDS:
        delivery_error = _capture_delivery_error(
            delivery_error,
            lambda: warnings.warn(
                "DDP epoch cost planning consumed the full rank-local plan before "
                "the first batch. This keeps planner collectives ahead of DataLoader "
                "prefetch and model collectives; inspect metadata reads and cost evaluation if "
                "the startup delay is unexpected.",
                RuntimeWarning,
                stacklevel=3,
            ),
        )
    if (
        any(count != kept_count for count in counts)
        and retained_plan_count > kept_count
    ):
        delivery_error = _capture_delivery_error(
            delivery_error,
            lambda: _warn_plan_truncation(
                chunk=0,
                window=None,
                mode="epoch",
                counts=counts,
                kept=kept_count,
                local_count=local_count,
                rank_id=rank_id,
                audit_name=audit_name,
                audit_sink=audit_sink,
                audit_operation_id=audit_operation_id,
                audit_fields=audit_fields,
            ),
        )
    if debug_plans_enabled():
        delivery_error = _capture_delivery_error(
            delivery_error,
            lambda: log_debug_plan(
                "epoch planning completion "
                f"rank={rank_id} local_count={local_count} counts={counts} "
                f"kept={kept_count} planning_seconds={planning_elapsed:.3f} "
                f"sync_seconds={sync_elapsed:.3f}"
            ),
        )

    replay_source: Iterator[_T] | None = None
    replayed_count = 0
    replay_chunk = 0
    # A default-group epoch without an observer has no user callback whose
    # failure must be synchronized after each yield.  Keep the historical
    # one-sentinel cadence in that case so a caller can enter a model
    # collective between two ``next`` calls.  Explicit planner groups and
    # observer-enabled epochs use a sentinel for every bounded chunk.
    chunk_preflight = before_yield is not None or process_group is not None
    try:
        if delivery_error is None:
            if spool is None:
                delivery_error = RuntimeError("DDP epoch plan spool is unavailable.")
            else:
                replay_source = iter(
                    spool.iter_prefix(
                        kept_count,
                        balanced=balance_key is not None,
                    )
                )
                if replay_source is None:
                    delivery_error = RuntimeError(
                        "DDP epoch plan spool did not provide a replay iterator."
                    )
        if delivery_error is not None or kept_count == 0:
            _synchronize_plan_preflight(
                delivery_error,
                world_size=world_size,
                rank_id=rank_id,
                chunk=0,
                mode="epoch",
                window=None,
                operation_id=operation_id,
                audit_name=audit_name,
                audit_sink=audit_sink,
                audit_operation_id=audit_operation_id,
                audit_fields=audit_fields,
                process_group=process_group,
            )
            return

        replay_iterator = replay_source
        if replay_iterator is None:
            raise RuntimeError(
                "DDP epoch plan spool did not provide a replay iterator."
            )
        while replayed_count < kept_count:
            wanted = min(_EPOCH_PLAN_PREFLIGHT_BATCH, kept_count - replayed_count)
            chunk: deque[_T] = deque()
            chunk_error: BaseException | None = None
            try:
                for _ in range(wanted):
                    try:
                        plan = next(replay_iterator)
                    except StopIteration:
                        chunk_error = RuntimeError(
                            "DDP epoch plan spool ended before the accepted prefix: "
                            f"expected={kept_count} actual={replayed_count + len(chunk)}."
                        )
                        break
                    chunk.append(plan)
            except BaseException as error:
                chunk_error = error

            if chunk_error is None and before_yield is not None:
                try:
                    with _use_planner_process_group(process_group, validated=True):
                        for plan in chunk:
                            chunk_error = _capture_delivery_error(
                                chunk_error,
                                lambda plan=plan: before_yield(plan),
                            )
                            if chunk_error is not None:
                                break
                except BaseException as error:
                    chunk_error = error if chunk_error is None else chunk_error

            if chunk_error is not None:
                # Do not retain plans from a failed chunk while the sentinel
                # reports the rank-local failure.
                chunk.clear()

            needs_sentinel = (
                chunk_preflight or replay_chunk == 0 or chunk_error is not None
            )
            if needs_sentinel:
                _synchronize_plan_preflight(
                    chunk_error,
                    world_size=world_size,
                    rank_id=rank_id,
                    chunk=replay_chunk,
                    mode="epoch",
                    window=None,
                    operation_id=_plan_operation_id(audit_operation_id, replay_chunk),
                    audit_name=audit_name,
                    audit_sink=audit_sink,
                    audit_operation_id=audit_operation_id,
                    audit_fields=audit_fields,
                    process_group=process_group,
                )
            elif chunk_error is not None:
                # The branch is defensive (``chunk_error`` forces a sentinel)
                # and keeps static analyzers aware that no failed chunk is
                # yielded.
                raise chunk_error

            if chunk_error is not None:
                return
            chunk_size = len(chunk)
            if chunk_size != wanted:
                raise RuntimeError(
                    "DDP epoch replay produced an incomplete bounded chunk: "
                    f"expected={wanted} actual={chunk_size}."
                )
            while chunk:
                # ``popleft`` drops the only replay-side reference before the
                # caller asks for the next plan, keeping peak heap retention at
                # one bounded chunk (plus the caller's current batch).
                yield chunk.popleft()
            replayed_count += chunk_size
            if replayed_count == kept_count:
                break
            replay_chunk += 1
    finally:
        _close_ddp_resources((replay_source, "epoch_plan_replay"))


def _synchronized_windows(
    plans: Iterable[_T],
    *,
    drop_tail: bool,
    world_size: int,
    window: int,
    balance_key: Callable[[_T], int] | None = None,
    audit_name: str | None = None,
    audit_sink: AuditSink | None = None,
    audit_operation_id: str | None = None,
    audit_fields: dict[str, object] | None = None,
    before_yield: Callable[[_T], None] | None = None,
    rebatch: Callable[[Sequence[_T], int], Sequence[_T]] | None = None,
    plan_count_out: list[int] | None = None,
    process_group: object | None = None,
    timing_out: dict[str, float] | None = None,
) -> Iterator[_T]:
    """Synchronize bounded rank-local planner windows on the planner group."""
    world_size = _validate_world_size(world_size)
    _validate_plan_count_out(plan_count_out)
    source = iter(plans)
    rank_id = _rank_id(process_group)
    chunk = 0
    kept_total = 0
    while True:
        operation_id = _plan_operation_id(audit_operation_id, chunk)
        started = perf_counter()
        local: list[_T] = []
        local_balance_keys: list[int] | None = None
        local_error: BaseException | None = None
        try:
            # Carry the rank-consistent validation only while advancing the
            # nested planner. Reset it before any batch is yielded outward.
            with _use_planner_process_group(process_group, validated=True):
                local = list(islice(source, window))
                local_balance_keys = _balance_keys(local, balance_key)
        except BaseException as error:
            if isinstance(error, PlannerSetupError):
                raise error.cause from error.cause
            local_error = error
        planning_elapsed = perf_counter() - started
        local_count = -1 if local_error is not None else len(local)
        start_error: BaseException | None = None
        try:
            _emit_plan_event(
                "plan_sync_start",
                sink=audit_sink,
                audit_name=audit_name,
                operation_id=operation_id,
                planner_operation_id=audit_operation_id,
                chunk=chunk,
                window_id=chunk,
                mode="window",
                window=window,
                rank=rank_id,
                world_size=world_size,
                local_count=local_count,
                planning_ms=planning_elapsed * 1000.0,
                audit_fields=audit_fields,
            )
        except BaseException as error:
            start_error = error
            local_count = -1
        sync_started = perf_counter()
        try:
            counts = tuple(_call_plan_counts(local_count, world_size, process_group))
        except BaseException as error:
            sync_elapsed = perf_counter() - sync_started
            _record_plan_sync_timing(timing_out, sync_elapsed)
            _try_emit_plan_sync_error(
                error=error,
                stage="count_collective",
                sink=audit_sink,
                audit_name=audit_name,
                operation_id=operation_id,
                planner_operation_id=audit_operation_id,
                chunk=chunk,
                window_id=chunk,
                mode="window",
                window=window,
                rank=rank_id,
                world_size=world_size,
                local_count=local_count,
                counts=(),
                planning_ms=planning_elapsed * 1000.0,
                plan_sync_ms=sync_elapsed * 1000.0,
                audit_fields=audit_fields,
            )
            raise
        sync_elapsed = perf_counter() - sync_started
        _record_plan_sync_timing(timing_out, sync_elapsed)
        failure: tuple[_PlanFailureStage, BaseException] | None = None
        kept = 0
        if local_error is not None:
            failure = ("local_planning", local_error)
        elif start_error is not None:
            failure = ("plan_preflight", start_error)
        elif len(counts) != world_size or any(count < -1 for count in counts):
            failure = (
                "count_validation",
                RuntimeError(
                    "dataloader received invalid rank-local plan counts: "
                    f"rank={rank_id} chunk={chunk} window={window} "
                    f"local_count={local_count} counts={counts}."
                ),
            )
        elif -1 in counts:
            failure = (
                "remote_planning",
                RuntimeError(
                    "dataloader detected a remote planning failure: "
                    f"rank={rank_id} chunk={chunk} window={window} "
                    f"local_count={local_count} counts={counts}."
                ),
            )
        elif any(count > window for count in counts):
            failure = (
                "count_validation",
                RuntimeError(
                    "dataloader received invalid rank-local plan counts: "
                    f"rank={rank_id} chunk={chunk} window={window} counts={counts}."
                ),
            )
        else:
            kept = min(counts) if drop_tail or rebatch is None else max(counts)
            # A zero count in the first window means a rank never produced a
            # batch at all (empty local shard, or a world size wider than the
            # dataset).  Equal steps would require a silent zero-step epoch, so
            # that stays a loud failure.  Past the first window a zero count
            # only means a rank ran out earlier than its peers: end the epoch
            # here instead of planning further, and report the prepared
            # rank-local batches the truncation discarded.
            if kept == 0 and any(count > 0 for count in counts) and kept_total == 0:
                failure = (
                    "rank_balance",
                    RuntimeError(
                        "dataloader rank-local planning produced zero batches on at "
                        "least one DDP rank: "
                        f"rank={rank_id} chunk={chunk} window={window} "
                        f"local_count={local_count} counts={counts} kept={kept}."
                    ),
                )
            elif (
                any(count != kept for count in counts)
                and not drop_tail
                and rebatch is None
            ):
                failure = (
                    "rank_balance",
                    RuntimeError(
                        "dataloader cannot keep equal rank-local batch counts."
                    ),
                )
        if failure is not None:
            stage, error = failure
            _try_emit_plan_sync_error(
                error=error,
                stage=stage,
                sink=audit_sink,
                audit_name=audit_name,
                operation_id=operation_id,
                planner_operation_id=audit_operation_id,
                chunk=chunk,
                window_id=chunk,
                mode="window",
                window=window,
                rank=rank_id,
                world_size=world_size,
                local_count=local_count,
                counts=counts,
                planning_ms=planning_elapsed * 1000.0,
                plan_sync_ms=sync_elapsed * 1000.0,
                audit_fields=audit_fields,
            )
            raise error
        delivery_error: BaseException | None = None
        accepted: list[_T] = local
        accepted_balance_keys = local_balance_keys
        if (
            rebatch is not None
            and not drop_tail
            and any(count != kept for count in counts)
        ):
            try:
                accepted = list(rebatch(local, kept))
                if len(accepted) != kept:
                    raise RuntimeError(
                        "dataloader tail rebatch returned an invalid plan count: "
                        f"rank={rank_id} chunk={chunk} expected={kept} "
                        f"actual={len(accepted)}."
                    )
                accepted_balance_keys = _balance_keys(accepted, balance_key)
            except BaseException as error:
                delivery_error = error
                accepted = []
                accepted_balance_keys = None
        delivery_error = _capture_delivery_error(
            delivery_error,
            lambda: _emit_plan_event(
                "plan_sync_done",
                sink=audit_sink,
                audit_name=audit_name,
                operation_id=operation_id,
                planner_operation_id=audit_operation_id,
                chunk=chunk,
                window_id=chunk,
                mode="window",
                window=window,
                rank=rank_id,
                world_size=world_size,
                local_count=local_count,
                counts=counts,
                kept_count=kept,
                count_skew=max(counts) - min(counts),
                planning_ms=planning_elapsed * 1000.0,
                plan_sync_ms=sync_elapsed * 1000.0,
                latency_ms=sync_elapsed * 1000.0,
                status="done",
                audit_fields=audit_fields,
            ),
        )
        if any(count != kept for count in counts) and len(local) > kept:
            delivery_error = _capture_delivery_error(
                delivery_error,
                lambda: _warn_plan_truncation(
                    chunk=chunk,
                    window=window,
                    mode="window",
                    counts=counts,
                    kept=kept,
                    local_count=local_count,
                    rank_id=rank_id,
                    audit_name=audit_name,
                    audit_sink=audit_sink,
                    audit_operation_id=audit_operation_id,
                    audit_fields=audit_fields,
                ),
            )
        if debug_plans_enabled():
            delivery_error = _capture_delivery_error(
                delivery_error,
                lambda: log_debug_plan(
                    "synchronized rank-local plans "
                    f"rank={rank_id} chunk={chunk} window={window} "
                    f"local_count={local_count} counts={counts} kept={kept} "
                    f"planning_seconds={planning_elapsed:.3f} "
                    f"sync_seconds={sync_elapsed:.3f}"
                ),
            )
        try:
            balanced = _balanced_prefix(accepted, accepted_balance_keys, kept)
        except BaseException as error:
            delivery_error = error if delivery_error is None else delivery_error
            balanced = []
        if before_yield is not None and delivery_error is None:
            with _use_planner_process_group(process_group, validated=True):
                for plan in balanced:
                    delivery_error = _capture_delivery_error(
                        delivery_error,
                        lambda plan=plan: before_yield(plan),
                    )
                    if delivery_error is not None:
                        break
        # Every rank must enter the same preflight collective for every
        # window.  ``delivery_error`` is rank-local: a warning promoted to an
        # exception, an audit sink failure, or a balance-key error on one rank
        # cannot be allowed to choose the collective path independently.
        _synchronize_plan_preflight(
            delivery_error,
            world_size=world_size,
            rank_id=rank_id,
            chunk=chunk,
            mode="window",
            window=window,
            operation_id=operation_id,
            audit_name=audit_name,
            audit_sink=audit_sink,
            audit_operation_id=audit_operation_id,
            audit_fields=audit_fields,
            process_group=process_group,
        )
        kept_total += kept
        yield from balanced
        if kept < window:
            if plan_count_out is not None:
                if type(plan_count_out) is not list:
                    raise TypeError("plan_count_out must be a list or None.")
                plan_count_out[:] = [kept_total]
            return
        chunk += 1


def _balance_keys(
    plans: Sequence[_T],
    balance_key: Callable[[_T], int] | None,
) -> list[int] | None:
    if balance_key is None:
        return None
    keys: list[int] = []
    for plan in plans:
        try:
            resolved = operator.index(balance_key(plan))
        except (TypeError, ValueError):
            # Preserve the callback's ordinary type failure while keeping the
            # planner's own error path deterministic.
            raise
        bit_length = int.bit_length(resolved)
        width = max(1, (bit_length + 7) // 8)
        if width > _MAX_EPOCH_PLAN_BALANCE_KEY_BYTES:
            _write_plan_retention_diagnostic(
                write_warning,
                "DDP plan balance key exceeds the bounded encoding limit",
                event="cost_plan_balance_key_limit_rejected",
                fields={
                    "balance_key_byte_limit": _MAX_EPOCH_PLAN_BALANCE_KEY_BYTES,
                    "observed_byte_count": width,
                    "retention_bounded": True,
                    "memory_retention_bounded": True,
                    "disk_retention_bounded": True,
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                },
            )
            raise ValueError(
                "DDP plan balance key exceeds the bounded encoding limit: "
                f"bytes={width}, limit={_MAX_EPOCH_PLAN_BALANCE_KEY_BYTES}."
            )
        keys.append(int(resolved))
    return keys


def _balanced_prefix(
    plans: list[_T],
    balance_keys: Sequence[int] | None,
    kept: int,
) -> list[_T]:
    if balance_keys is None:
        del plans[kept:]
        return plans
    balanced = plans[:kept]
    positions = sorted(range(kept), key=balance_keys.__getitem__)
    return [balanced[position] for position in positions]


def _capture_delivery_error(
    current: BaseException | None,
    operation: Callable[[], object],
) -> BaseException | None:
    try:
        operation()
    except BaseException as error:
        return error if current is None else current
    return current


def _synchronize_plan_preflight(
    local_error: BaseException | None,
    *,
    world_size: int,
    rank_id: int,
    chunk: int,
    mode: Literal["epoch", "window"],
    window: int | None,
    operation_id: str,
    audit_name: str | None,
    audit_sink: AuditSink | None,
    audit_operation_id: str | None,
    audit_fields: Mapping[str, object] | None,
    process_group: object | None = None,
) -> None:
    try:
        failures = _call_plan_preflight_failures(
            local_error is not None, world_size, process_group
        )
    except BaseException as error:
        _try_emit_plan_sync_error(
            error=error,
            stage="count_collective",
            sink=audit_sink,
            audit_name=audit_name,
            operation_id=operation_id,
            planner_operation_id=audit_operation_id,
            chunk=chunk,
            window_id="epoch" if mode == "epoch" else chunk,
            mode=mode,
            window=window,
            rank=rank_id,
            world_size=world_size,
            local_count=-1 if local_error is not None else 0,
            counts=(),
            planning_ms=0.0,
            plan_sync_ms=0.0,
            audit_fields=audit_fields,
        )
        raise
    invalid = len(failures) != world_size
    if invalid:
        error = RuntimeError(
            "dataloader received invalid rank-local plan preflight statuses: "
            f"rank={rank_id} chunk={chunk} failures={failures}."
        )
        _try_emit_plan_sync_error(
            error=error,
            stage="count_validation",
            sink=audit_sink,
            audit_name=audit_name,
            operation_id=operation_id,
            planner_operation_id=audit_operation_id,
            chunk=chunk,
            window_id="epoch" if mode == "epoch" else chunk,
            mode=mode,
            window=window,
            rank=rank_id,
            world_size=world_size,
            local_count=-1 if local_error is not None else 0,
            counts=failures,
            planning_ms=0.0,
            plan_sync_ms=0.0,
            audit_fields=audit_fields,
        )
        raise error
    if local_error is not None:
        _try_emit_plan_sync_error(
            error=local_error,
            stage="plan_preflight",
            sink=audit_sink,
            audit_name=audit_name,
            operation_id=operation_id,
            planner_operation_id=audit_operation_id,
            chunk=chunk,
            window_id="epoch" if mode == "epoch" else chunk,
            mode=mode,
            window=window,
            rank=rank_id,
            world_size=world_size,
            local_count=-1,
            counts=failures,
            planning_ms=0.0,
            plan_sync_ms=0.0,
            audit_fields=audit_fields,
        )
        raise local_error
    if any(failures):
        error = RuntimeError(
            "dataloader detected a remote accepted-plan preflight failure: "
            f"rank={rank_id} chunk={chunk} failures={failures}. "
            "Inspect the failing rank's plan observer, warning, and audit logs."
        )
        _try_emit_plan_sync_error(
            error=error,
            stage="remote_plan_preflight",
            sink=audit_sink,
            audit_name=audit_name,
            operation_id=operation_id,
            planner_operation_id=audit_operation_id,
            chunk=chunk,
            window_id="epoch" if mode == "epoch" else chunk,
            mode=mode,
            window=window,
            rank=rank_id,
            world_size=world_size,
            local_count=0,
            counts=failures,
            planning_ms=0.0,
            plan_sync_ms=0.0,
            audit_fields=audit_fields,
        )
        raise error


def _try_emit_plan_sync_error(**fields: object) -> None:
    try:
        _emit_plan_sync_error(**fields)  # type: ignore[arg-type]
    except BaseException:
        # The synchronized failure is authoritative; a broken diagnostic sink
        # must not replace it on only one rank after the sentinel completed.
        return


def _try_emit_plan_truncated(**fields: object) -> None:
    try:
        _emit_plan_event("plan_sync_truncated", **fields)  # type: ignore[arg-type]
    except BaseException:
        # Truncation is a diagnostic, never a collective decision.  A broken
        # sink must not let one rank leave the window protocol early.
        return


def _warn_plan_truncation(
    *,
    chunk: int,
    window: int | None,
    mode: Literal["epoch", "window"],
    counts: Sequence[int],
    kept: int,
    local_count: int,
    rank_id: int,
    audit_name: str | None,
    audit_sink: AuditSink | None,
    audit_operation_id: str | None,
    audit_fields: Mapping[str, object] | None,
) -> None:
    """Record dropped rank-local plans durably, then issue the caller's warning.

    Equal-step truncation is data loss, so it must survive Python's ``warnings``
    filter (which is per-location and suppresses repeats) and stay visible
    without grepping a mixed INFO/WARNING source log.  The durable writers
    swallow their own failures so a broken log path cannot pick a different
    collective route on one rank; the final ``warnings.warn`` stays promotable
    because callers may prefer a hard failure over silent loss.
    """

    dropped = sum(int(count) - kept for count in counts if count > kept)
    if dropped <= 0:
        return
    ended_early = mode == "window" and kept == 0
    reason = (
        "epoch ended early on rank-local plan exhaustion"
        if ended_early
        else "equal DDP steps"
    )
    message = (
        f"dataloader dropped rank-local final batches for {reason} (data loss): "
        f"mode={mode} chunk={chunk} window={window} rank={rank_id} kept={kept} "
        f"counts={tuple(counts)} dropped_batches={dropped}"
    )
    fields: dict[str, object] = {
        "mode": mode,
        "chunk": chunk,
        "window": window,
        "rank": rank_id,
        "local_count": local_count,
        "kept_count": kept,
        "counts": list(counts),
        "count_skew": max(counts) - min(counts),
        "dropped_batches": dropped,
        "local_dropped_batches": max(0, int(local_count) - kept),
        "epoch_ended_early": ended_early,
        "data_loss": True,
    }
    _write_plan_retention_diagnostic(
        write_warning,
        message,
        event="cost_plan_rank_tail_truncated",
        fields=fields,
    )
    _try_emit_plan_truncated(
        sink=audit_sink,
        audit_name=audit_name,
        audit_fields=audit_fields,
        operation_id=_plan_operation_id(audit_operation_id, chunk),
        planner_operation_id=audit_operation_id,
        status="truncated",
        **fields,
    )
    warnings.warn(message, RuntimeWarning, stacklevel=3)


def _plan_operation_id(base: str | None, chunk: int) -> str:
    prefix = (
        "planner"
        if base is None
        else _bounded_plan_text(
            base,
            name="audit_operation_id",
            limit_bytes=_MAX_PLAN_OPERATION_ID_BYTES,
            allow_none=True,
        )
    )
    # Chunk identifiers are used in filenames and audit keys downstream; keep
    # them in signed int64 before formatting.
    resolved_chunk = _bounded_index(
        chunk,
        name="planner chunk",
        minimum=0,
        maximum=_MAX_INT64,
    )
    return f"{prefix}:chunk:{resolved_chunk}"


def _record_plan_sync_timing(
    timing_out: dict[str, float] | None,
    elapsed: float,
) -> None:
    """Accumulate count-collective time for the enclosing planner span."""

    if timing_out is not None:
        timing_out["seconds"] = timing_out.get("seconds", 0.0) + max(0.0, elapsed)


def _emit_plan_event(
    event: str,
    *,
    sink: AuditSink | None,
    audit_name: str | None,
    audit_fields: Mapping[str, object] | None = None,
    **fields: object,
) -> None:
    merged = _bounded_mapping_copy(audit_fields)
    # These names are owned by the audit call/span and must not collide with
    # its explicit arguments or alter the foreground planning classification.
    merged.pop("event", None)
    merged.pop("sink", None)
    merged.update(fields)
    if audit_name is not None:
        merged.setdefault("dataloader", audit_name)
        merged.setdefault("planner", "cost_batching")
    merged["execution_scope"] = "foreground"
    merged["blocks_train_loop"] = True
    audit_event(
        event,
        sink=sink,
        **merged,
    )


def _emit_plan_sync_error(
    *,
    error: BaseException,
    stage: _PlanFailureStage,
    sink: AuditSink | None,
    audit_name: str | None,
    audit_fields: Mapping[str, object] | None = None,
    planning_ms: float,
    plan_sync_ms: float,
    **fields: object,
) -> None:
    _emit_plan_event(
        "plan_sync_error",
        sink=sink,
        audit_name=audit_name,
        audit_fields=audit_fields,
        stage=stage,
        status="error",
        planning_ms=planning_ms,
        plan_sync_ms=plan_sync_ms,
        latency_ms=plan_sync_ms,
        error_type=_exception_type_name(error),
        error=_bounded_error_text(error),
        **fields,
    )


def _plan_sync_mode(value: str) -> Literal["epoch", "window"]:
    if value == "epoch":
        return "epoch"
    if value == "window":
        return "window"
    raise ValueError("distributed plan sync mode must be 'epoch' or 'window'.")


def _positive_plan_window(value: int) -> int:
    try:
        resolved = operator.index(cast(SupportsIndex, value))
    except (TypeError, ValueError) as error:
        raise TypeError("distributed plan_window must be an integer.") from error
    if isinstance(value, bool):
        raise TypeError("distributed plan_window must be an integer.")
    if resolved <= 0:
        raise ValueError("distributed plan_window must be positive.")
    if resolved > _MAX_COST_CONFIG_ENTRIES:
        raise ValueError(
            "distributed plan_window must not exceed "
            f"{_MAX_COST_CONFIG_ENTRIES} to keep cost buffers bounded."
        )
    return int(resolved)


def _plan_drop_tail(value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError("drop_tail must be a bool.")
    return value


def _plan_rebatch(
    value: Callable[[Sequence[_T], int], Sequence[_T]] | None,
    *,
    drop_tail: bool,
    mode: Literal["epoch", "window"],
) -> Callable[[Sequence[_T], int], Sequence[_T]] | None:
    if value is not None and not callable(value):
        raise TypeError("rebatch must be callable or None.")
    if value is not None and drop_tail:
        raise ValueError("rebatch requires drop_tail=False.")
    if value is not None and mode != "window":
        raise ValueError("tail rebatching requires mode='window'.")
    return value


def _plan_identity(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("plan_identity must be a non-empty string or None.")
    try:
        empty = str.__len__(value) == 0
    except BaseException as error:
        raise TypeError("plan_identity must be a non-empty string or None.") from error
    if empty:
        raise TypeError("plan_identity must be a non-empty string or None.")
    normalized = _bounded_plan_text(
        value,
        name="plan_identity",
        limit_bytes=_MAX_PLAN_IDENTITY_BYTES,
    )
    if not normalized:
        raise TypeError("plan_identity must be a non-empty string or None.")
    return normalized


def _resolve_plan_identity(
    value: str | Callable[[], str] | None,
) -> str | None:
    """Evaluate and validate a possibly deferred planner identity."""

    candidate = value() if callable(value) else value
    return _plan_identity(candidate)


def _plan_agreement_code(
    config_code: int,
    plan_identity: str | None,
    *,
    world_size: int | None = None,
    plan_window: int | None = None,
    process_group_identity: str | None = None,
) -> int:
    """Pack a stable identity digest and six-way config into signed int64."""

    config_code = _bounded_index(
        config_code,
        name="planner configuration code",
        minimum=0,
        maximum=_MAX_INT64,
    )
    if world_size is not None:
        world_size = _validate_world_size(world_size)
    if plan_window is not None:
        plan_window = _positive_plan_window(plan_window)
    if plan_identity is not None:
        plan_identity = _bounded_plan_text(
            plan_identity,
            name="plan_identity",
            limit_bytes=_MAX_PLAN_IDENTITY_BYTES,
        )
    if process_group_identity is not None:
        process_group_identity = _bounded_plan_text(
            process_group_identity,
            name="process_group_identity",
            limit_bytes=_MAX_PLAN_IDENTITY_BYTES,
        )
    # ``plan_window`` controls the number and cadence of planner collectives in
    # window mode.  It therefore belongs to the rank agreement even when the
    # caller does not provide a separate identity.  Keep the historical low
    # codes for the canonical default window so existing no-identity callers
    # remain wire-compatible; non-default windows receive a bounded digest.
    if plan_window is not None and plan_window != _DEFAULT_PLAN_WINDOW:
        window_identity = f"plan_window={plan_window}"
        plan_identity = (
            window_identity
            if plan_identity is None
            else f"{window_identity}\x00identity={plan_identity}"
        )
    if process_group_identity is not None:
        group_identity = f"process_group={process_group_identity}"
        plan_identity = (
            group_identity
            if plan_identity is None
            else f"{group_identity}\x00identity={plan_identity}"
        )
    if plan_identity is None:
        # Preserve historical mode/tail codes for callers that do not opt into
        # loader/epoch identity checking.
        return config_code
    if world_size is None:
        identity_payload = plan_identity
    else:
        identity_payload = f"world_size={world_size}\x00{plan_identity}"
    digest = hashlib.blake2b(
        identity_payload.encode("utf-8"),
        digest_size=8,
        person=b"anydataset-ddp",
    ).digest()
    identity_code = int.from_bytes(digest, "big") % _PLAN_IDENTITY_MODULUS
    return _PLAN_CONFIG_COUNT + identity_code * _PLAN_CONFIG_COUNT + config_code


def debug_plans_enabled() -> bool:
    value = os.environ.get(PLAN_DEBUG_ENV)
    return value is not None and value.lower() not in {"", "0", "false", "no"}


def _debug_enabled() -> bool:
    return debug_plans_enabled()


def log_debug_plan(message: str) -> None:
    _LOGGER.info(message)
    warnings.warn(message, RuntimeWarning, stacklevel=2)


@contextmanager
def _use_planner_process_group(
    process_group: object | None,
    *,
    validated: bool | None = None,
) -> Iterator[None]:
    """Make one planner group visible to nested dataset-owned collectives."""

    token = _ACTIVE_PLANNER_PROCESS_GROUP.set(process_group)
    validated_token = None
    if validated is True:
        validated_token = _VALIDATED_PLANNER_PROCESS_GROUP.set(process_group)
    elif validated is False and process_group is not None:
        validated_token = _VALIDATED_PLANNER_PROCESS_GROUP.set(None)
    try:
        yield
    finally:
        if validated_token is not None:
            _VALIDATED_PLANNER_PROCESS_GROUP.reset(validated_token)
        _ACTIVE_PLANNER_PROCESS_GROUP.reset(token)


def _process_group_is_validated(process_group: object) -> bool:
    return _VALIDATED_PLANNER_PROCESS_GROUP.get() is process_group


def _effective_process_group(process_group: object | None = None) -> object | None:
    if process_group is not None:
        return process_group
    return _ACTIVE_PLANNER_PROCESS_GROUP.get()


def _torch_process_group(process_group: object) -> dist.ProcessGroup:
    return cast(dist.ProcessGroup, process_group)


def _rank_id(process_group: object | None = None) -> int:
    process_group = _effective_process_group(process_group)
    try:
        if process_group is None:
            candidate = dist.get_rank()
        else:
            candidate = dist.get_rank(group=_torch_process_group(process_group))
        return _bounded_index(
            candidate,
            name="rank",
            minimum=0,
            maximum=_MAX_DDP_WORLD_SIZE - 1,
        )
    except BaseException:
        # Rank lookup is used heavily by diagnostics, including while
        # handling a failed collective.  Never parse an attacker-sized RANK
        # environment string or let a diagnostic probe mask the original
        # planner error; fall back to the conventional rank zero marker.
        raw = os.environ.get("RANK", "0")
        if type(raw) is str and len(raw) <= 32:
            try:
                candidate = int(raw, 10)
                if 0 <= candidate < _MAX_DDP_WORLD_SIZE:
                    return candidate
            except (TypeError, ValueError, OverflowError):
                pass
        return 0


def _call_plan_counts(
    local_count: int, world_size: int, process_group: object | None
) -> tuple[int, ...]:
    world_size = _validate_world_size(world_size)
    if process_group is None:
        return plan_counts(local_count, world_size)
    return plan_counts(local_count, world_size, group=process_group)


def _call_plan_preflight_failures(
    local_failed: bool, world_size: int, process_group: object | None
) -> tuple[bool, ...]:
    world_size = _validate_world_size(world_size)
    if process_group is None:
        return plan_preflight_failures(local_failed, world_size)
    return plan_preflight_failures(local_failed, world_size, group=process_group)


def _call_plan_mode_codes(
    mode_code: int,
    world_size: int,
    process_group: object | None,
) -> tuple[int, ...]:
    world_size = _validate_world_size(world_size)
    if process_group is None:
        return plan_mode_codes(mode_code, world_size)
    return plan_mode_codes(mode_code, world_size, group=process_group)


def _call_default_plan_mode_codes(
    mode_code: int,
    world_size: int,
) -> tuple[int, ...]:
    """Gather planner declarations on the immutable training group."""

    world_size = _validate_world_size(world_size)
    default_group = getattr(getattr(dist, "group", None), "WORLD", None)
    if default_group is None:
        # Preserve lightweight unit-test doubles that mock initialized state
        # without constructing a real default process group.
        return plan_mode_codes(mode_code, world_size)
    return plan_mode_codes(mode_code, world_size, group=default_group)


def plan_counts(
    local_count: int, world_size: int, *, group: object | None = None
) -> tuple[int, ...]:
    local_count = _bounded_index(
        local_count,
        name="local_count",
        minimum=_MIN_INT64,
        maximum=_MAX_INT64,
    )
    world_size = _validate_world_size(world_size)
    group = _effective_process_group(group)
    device = _collective_device(group)
    local = torch.tensor([local_count], dtype=torch.int64, device=device)
    gathered = [
        torch.full((1,), -1, dtype=torch.int64, device=device)
        for _ in range(world_size)
    ]
    # A process can own more than one planner thread/loader. Serialize
    # anydataset-owned default-group collectives within that process so a
    # concurrent iterator cannot interleave individual rendezvous calls. The
    # caller still owns cross-rank loader ordering; this lock only closes the
    # intra-process race.
    with _COLLECTIVE_STREAM_LOCK:
        if group is None:
            dist.all_gather(gathered, local)
        else:
            dist.all_gather(gathered, local, group=_torch_process_group(group))
    values: list[int] = []
    for value in gathered:
        try:
            resolved = _bounded_index(
                value.item(),
                name="gathered local_count",
                minimum=_MIN_INT64,
                maximum=_MAX_INT64,
            )
        except (TypeError, ValueError) as error:
            raise RuntimeError(
                "dataloader received an invalid rank-local plan count."
            ) from error
        values.append(resolved)
    return tuple(values)


def plan_preflight_failures(
    local_failed: bool,
    world_size: int,
    *,
    group: object | None = None,
) -> tuple[bool, ...]:
    """Gather accepted-plan preflight failures before the first DDP yield."""

    if not isinstance(local_failed, bool):
        raise TypeError("local_failed must be a bool.")
    world_size = _validate_world_size(world_size)
    group = _effective_process_group(group)
    device = _collective_device(group)
    local = torch.tensor([int(local_failed)], dtype=torch.int64, device=device)
    gathered = [
        torch.zeros((1,), dtype=torch.int64, device=device) for _ in range(world_size)
    ]
    with _COLLECTIVE_STREAM_LOCK:
        if group is None:
            dist.all_gather(gathered, local)
        else:
            dist.all_gather(gathered, local, group=_torch_process_group(group))
    values = tuple(int(value.item()) for value in gathered)
    if any(value not in {0, 1} for value in values):
        raise RuntimeError(
            f"dataloader received invalid rank-local plan preflight flags: {values}."
        )
    return tuple(bool(value) for value in values)


def plan_mode_codes(
    mode_code: int, world_size: int, *, group: object | None = None
) -> tuple[int, ...]:
    """Gather planner mode/tail/identity configuration before planning."""

    if isinstance(mode_code, bool) or not isinstance(mode_code, int):
        raise TypeError("mode_code must be an integer.")
    if mode_code < -1 or mode_code > _MAX_INT64:
        raise ValueError("mode_code must be -1 or a non-negative signed int64.")
    world_size = _validate_world_size(world_size)
    group = _effective_process_group(group)
    device = _collective_device(group)
    local = torch.tensor([mode_code], dtype=torch.int64, device=device)
    gathered = [
        torch.full((1,), -2, dtype=torch.int64, device=device)
        for _ in range(world_size)
    ]
    with _COLLECTIVE_STREAM_LOCK:
        if group is None:
            dist.all_gather(gathered, local)
        else:
            dist.all_gather(gathered, local, group=_torch_process_group(group))
    values = tuple(int(value.item()) for value in gathered)
    if any(value < -1 or value > _MAX_INT64 for value in values):
        raise RuntimeError(
            f"dataloader received invalid planner agreement codes: {values}."
        )
    return values


def synchronized_plan_identity(
    identity: str | Callable[[], str],
    *,
    context: str = "planner identity",
    process_group: object | None = None,
) -> str:
    """Rendezvous one rank-invariant planner identity before dataset planning.

    ``synchronized_plans`` performs its configuration handshake before it can
    run any rank-local setup.  Some identity inputs (for example a live
    dataset revision or a producer's committed cost-group header) are only
    trustworthy after that setup has refreshed the source.  This helper is the
    second, setup-complete handshake for those values.  Identity construction
    is treated as fallible local work: every rank still enters the all-gather,
    so one malformed/missing declaration cannot strand healthy peers in a
    later dataset-owned collective.

    The comparison uses the same bounded int64 digest protocol as the initial
    planner handshake.  ``rank_id`` and other rank-local fields should not be
    encoded by callers; this function only checks the supplied canonical
    string for equality across ranks.
    """

    if not isinstance(context, str) or not context:
        raise TypeError("context must be a non-empty string.")

    process_group = _effective_process_group(process_group)
    distributed = dist.is_available() and dist.is_initialized()
    world_size = (
        _verified_world_size(process_group, context=context) if distributed else 1
    )
    local_error: BaseException | None = None
    value = ""
    try:
        candidate = identity() if callable(identity) else identity
        normalized = _plan_identity(candidate)
        if normalized is None:
            raise TypeError("plan_identity must be a non-empty string.")
        value = normalized
    except BaseException as error:
        local_error = error

    if not distributed or world_size == 1:
        if local_error is not None:
            raise local_error
        return value

    local_code = (
        -1
        if local_error is not None
        else _plan_agreement_code(0, value, world_size=world_size)
    )
    try:
        codes = tuple(_call_plan_mode_codes(local_code, world_size, process_group))
    except ValueError as error:
        # Keep the lightweight unit-test double path consistent with
        # ``synchronized_plans``.  A real initialized process group has a
        # usable backend, so unrelated collective failures still propagate.
        if (
            "default process group has not been initialized"
            not in _bounded_error_text(error).lower()
        ):
            raise
        codes = (local_code,) * world_size

    if local_error is not None:
        raise local_error
    if any(code < 0 for code in codes):
        raise RuntimeError(
            f"DDP detected a remote {context} failure before planning: "
            f"rank={_rank_id(process_group)} local_plan_identity={value!r} "
            f"codes={codes}."
        )
    if len(set(codes)) != 1:
        raise RuntimeError(
            f"DDP ranks disagree on {context} before planning: "
            f"rank={_rank_id(process_group)} local_plan_identity={value!r} "
            f"codes={codes}."
        )
    return value


def minimum_rank_length(
    local_length: int,
    *,
    audit_name: str | None = None,
    audit_sink: AuditSink | None = None,
    audit_operation_id: str | None = None,
    audit_fields: Mapping[str, object] | None = None,
    process_group: object | None = None,
) -> int:
    """Return the shortest map-style length currently visible across DDP ranks."""

    local_length = _bounded_index(
        local_length,
        name="local_length",
        minimum=0,
        maximum=_MAX_INT64,
    )
    process_group = _effective_process_group(process_group)
    distributed = dist.is_available() and dist.is_initialized()
    world_size = (
        _verified_world_size(process_group, context="minimum rank length")
        if distributed
        else 1
    )
    rank_id = _rank_id(process_group)
    if not distributed or world_size == 1:
        return int(
            audit_collective(
                "anydataset.minimum_rank_length",
                lambda: local_length,
                sink=audit_sink,
                operation_id=audit_operation_id,
                source="anydataset.dataset._ddp.minimum_rank_length",
                dataloader=audit_name,
                local_length=local_length,
                rank=rank_id,
                world_size=1,
                distributed=False,
                collective_op="local",
                **_audit_fields(
                    audit_fields,
                    "dataloader",
                    "local_length",
                    "rank",
                    "world_size",
                    "distributed",
                    "collective_op",
                ),
            )
        )

    def reduce_min() -> int:
        value = torch.tensor(
            local_length,
            dtype=torch.int64,
            device=_collective_device(process_group),
        )
        with _COLLECTIVE_STREAM_LOCK:
            if process_group is None:
                dist.all_reduce(value, op=dist.ReduceOp.MIN)
            else:
                dist.all_reduce(
                    value,
                    op=dist.ReduceOp.MIN,
                    group=_torch_process_group(process_group),
                )
        return int(value.item())

    return int(
        audit_collective(
            "anydataset.minimum_rank_length",
            reduce_min,
            sink=audit_sink,
            operation_id=audit_operation_id,
            source="anydataset.dataset._ddp.minimum_rank_length",
            dataloader=audit_name,
            local_length=local_length,
            rank=rank_id,
            world_size=world_size,
            reduce_op="min",
            **_audit_fields(
                audit_fields,
                "dataloader",
                "local_length",
                "rank",
                "world_size",
                "reduce_op",
            ),
        )
    )


def synchronized_flag(
    operation: Callable[[], bool],
    *,
    context: str,
    audit_name: str | None = None,
    audit_sink: AuditSink | None = None,
    audit_operation_id: str | None = None,
    audit_fields: Mapping[str, object] | None = None,
    process_group: object | None = None,
) -> bool:
    """Evaluate one setup flag without stranding peers after a local error."""

    if not callable(operation):
        raise TypeError("operation must be callable.")
    if not isinstance(context, str) or not context:
        raise TypeError("context must be a non-empty string.")
    process_group = _effective_process_group(process_group)
    distributed = dist.is_available() and dist.is_initialized()
    world_size = (
        _verified_world_size(process_group, context=context) if distributed else 1
    )
    rank_id = _rank_id(process_group)
    if not distributed or world_size == 1:

        def evaluate_local() -> bool:
            with _use_planner_process_group(process_group):
                value = operation()
            if not isinstance(value, bool):
                raise TypeError(f"{context} operation must return a bool.")
            return value

        return bool(
            audit_collective(
                "anydataset.synchronized_flag",
                evaluate_local,
                sink=audit_sink,
                operation_id=audit_operation_id,
                source="anydataset.dataset._ddp.synchronized_flag",
                dataloader=audit_name,
                context=context,
                rank=rank_id,
                world_size=1,
                distributed=False,
                collective_op="local",
                **_audit_fields(
                    audit_fields,
                    "dataloader",
                    "context",
                    "rank",
                    "world_size",
                    "distributed",
                    "collective_op",
                ),
            )
        )

    def synchronize() -> bool:
        local_error: BaseException | None = None
        try:
            with _use_planner_process_group(process_group):
                value = operation()
            if not isinstance(value, bool):
                raise TypeError(f"{context} operation must return a bool.")
            local = int(value)
        except BaseException as error:
            # All ranks must still enter the count collective after a local
            # readiness failure; otherwise healthy peers can wait forever.
            local_error = error
            local = -1
        states = audit_collective(
            "anydataset.plan_counts",
            lambda: _call_plan_counts(local, world_size, process_group),
            sink=audit_sink,
            operation_id=(
                None if audit_operation_id is None else f"{audit_operation_id}:counts"
            ),
            source="anydataset.dataset._ddp.synchronized_flag.plan_counts",
            dataloader=audit_name,
            context=context,
            local_count=local,
            rank=rank_id,
            world_size=world_size,
            collective_op="all_gather",
            **_audit_fields(
                audit_fields,
                "dataloader",
                "context",
                "local_count",
                "rank",
                "world_size",
                "collective_op",
            ),
        )
        if local_error is not None:
            raise local_error
        if any(state < 0 for state in states):
            raise RuntimeError(
                f"dataloader detected a remote {context} failure: "
                f"rank={rank_id} states={states}."
            )
        return all(state == 1 for state in states)

    return bool(
        audit_collective(
            "anydataset.synchronized_flag",
            synchronize,
            sink=audit_sink,
            operation_id=audit_operation_id,
            source="anydataset.dataset._ddp.synchronized_flag",
            dataloader=audit_name,
            context=context,
            rank=rank_id,
            world_size=world_size,
            **_audit_fields(
                audit_fields,
                "dataloader",
                "context",
                "rank",
                "world_size",
            ),
        )
    )


def broadcast_rank_length(
    local_length: int,
    *,
    source: int = 0,
    audit_name: str | None = None,
    audit_sink: AuditSink | None = None,
    audit_operation_id: str | None = None,
    audit_fields: Mapping[str, object] | None = None,
    process_group: object | None = None,
) -> int:
    """Broadcast one setup-time live-source prefix from the source rank.

    A growing source can expose different catalog revisions while ranks enter
    loader setup. The source rank owns the snapshot for that setup; all other
    ranks use the exact prefix it observed instead of independently choosing a
    shorter or newer revision.
    """

    local_length = _bounded_index(
        local_length,
        name="local_length",
        minimum=0,
        maximum=_MAX_INT64,
    )
    source = _bounded_index(
        source,
        name="source",
        minimum=0,
        maximum=_MAX_INT64,
    )
    process_group = _effective_process_group(process_group)
    distributed = dist.is_available() and dist.is_initialized()
    world_size = (
        _verified_world_size(process_group, context="broadcast rank length")
        if distributed
        else 1
    )
    if distributed and source >= world_size:
        raise ValueError("source must be less than the DDP world size.")
    rank_id = _rank_id(process_group)
    if not distributed or world_size == 1:
        return int(
            audit_collective(
                "anydataset.broadcast_rank_length",
                lambda: local_length,
                sink=audit_sink,
                operation_id=audit_operation_id,
                source="anydataset.dataset._ddp.broadcast_rank_length",
                dataloader=audit_name,
                local_length=local_length,
                source_rank=source,
                rank=rank_id,
                world_size=1,
                distributed=False,
                collective_op="local",
                **_audit_fields(
                    audit_fields,
                    "dataloader",
                    "local_length",
                    "source_rank",
                    "rank",
                    "world_size",
                    "distributed",
                    "collective_op",
                ),
            )
        )

    def broadcast() -> int:
        value = torch.tensor(
            local_length if rank_id == source else 0,
            dtype=torch.int64,
            device=_collective_device(process_group),
        )
        with _COLLECTIVE_STREAM_LOCK:
            if process_group is None:
                dist.broadcast(value, src=source)
            else:
                dist.broadcast(
                    value,
                    src=source,
                    group=_torch_process_group(process_group),
                )
        return int(value.item())

    return int(
        audit_collective(
            "anydataset.broadcast_rank_length",
            broadcast,
            sink=audit_sink,
            operation_id=audit_operation_id,
            source="anydataset.dataset._ddp.broadcast_rank_length",
            dataloader=audit_name,
            local_length=local_length,
            source_rank=source,
            rank=rank_id,
            world_size=world_size,
            **_audit_fields(
                audit_fields,
                "dataloader",
                "local_length",
                "source_rank",
                "rank",
                "world_size",
            ),
        )
    )


def _audit_fields(
    fields: Mapping[str, object] | None,
    *owned_names: str,
) -> dict[str, object]:
    """Copy caller fields while protecting collective span ownership."""

    merged = _bounded_mapping_copy(fields)
    for name in (
        "name",
        "operation",
        "event",
        "sink",
        "collective",
        "source",
        "operation_id",
        "collective_seq",
        "execution_scope",
        "blocks_train_loop",
        "schema_version",
        "component",
        "time_ns",
        "monotonic_ns",
        "hostname",
        "run_id",
        "rank",
        "world_size",
        "node_rank",
        "local_rank",
        "local_world_size",
        "device",
        "cuda_visible_devices",
        "worker",
        "worker_count",
        "pid",
        "step_hint",
        *owned_names,
    ):
        merged.pop(name, None)
    return merged


def _world_size(process_group: object | None = None) -> int:
    process_group = _effective_process_group(process_group)
    if process_group is None:
        return _validate_world_size(dist.get_world_size())
    return _validate_world_size(
        dist.get_world_size(group=_torch_process_group(process_group)),
        context="planner_world_size",
    )


def _verified_world_size(
    process_group: object | None,
    *,
    context: str,
) -> int:
    """Validate an explicit planner group through the default-group sentinel."""

    training_world_size = _validate_world_size(
        dist.get_world_size(),
        context="training_world_size",
    )
    if process_group is None:
        return training_world_size
    default_group = getattr(getattr(dist, "group", None), "WORLD", None)
    if default_group is not None and process_group is default_group:
        return training_world_size
    if _process_group_is_validated(process_group):
        return training_world_size

    local_error: BaseException | None = None
    identity: str | None = None
    try:
        identity = _planner_process_group_identity(process_group)
    except BaseException as error:
        local_error = error
    code = (
        -1
        if local_error is not None
        else _plan_agreement_code(
            0,
            f"{context}\x00process_group={identity}",
            world_size=training_world_size,
        )
    )
    codes = _call_default_plan_mode_codes(code, training_world_size)
    if len(codes) != training_world_size or len(set(codes)) != 1:
        raise RuntimeError(
            f"DDP ranks disagree on {context} planner process group before "
            f"entering its collective: rank={_rank_id()} "
            f"local_process_group={identity!r} codes={codes}."
        )
    if local_error is not None:
        raise local_error
    return training_world_size


def _planner_process_group_identity(
    process_group: object | None,
) -> str | None:
    """Return a rank-stable planner-group name after local validation.

    Validation itself is intentionally non-collective.  The caller hashes this
    declaration into a default-group handshake before it is safe to enter the
    supplied process group.
    """

    default_group = getattr(getattr(dist, "group", None), "WORLD", None)
    if process_group is None or (
        default_group is not None and process_group is default_group
    ):
        return None
    non_member = getattr(
        getattr(dist, "GroupMember", None),
        "NON_GROUP_MEMBER",
        None,
    )
    if non_member is not None and process_group == non_member:
        raise ValueError(
            "planner_process_group must contain the current training rank; "
            "received GroupMember.NON_GROUP_MEMBER."
        )
    # A few focused unit tests use an opaque object while mocking all torch
    # collectives. Keep that test-double path stable; a real distributed call
    # rejects the invalid handle before any planner-group collective.
    if not isinstance(process_group, dist.ProcessGroup):
        if default_group is not None:
            raise TypeError(
                "planner_process_group must be a torch.distributed.ProcessGroup."
            )
        kind = type(process_group)
        return f"opaque:{kind.__module__}.{kind.__qualname__}"

    planner_world_size = _world_size(process_group)
    ranks = _validate_process_group(process_group, planner_world_size)
    get_name = getattr(dist, "_get_process_group_name", None)
    name: object = None
    if callable(get_name):
        try:
            name = get_name(_torch_process_group(process_group))
        except (KeyError, RuntimeError, ValueError, TypeError):
            name = None
    if not isinstance(name, str) or not name or name == "None":
        name = getattr(process_group, "group_name", None)
    if not isinstance(name, str) or not name or name == "None":
        raise ValueError(
            "planner_process_group does not expose a stable distributed group "
            "identity; refusing to enter an unverifiable planner collective."
        )
    backend: object = None
    get_backend = getattr(dist, "get_backend", None)
    if callable(get_backend):
        try:
            backend = get_backend(group=_torch_process_group(process_group))
        except (KeyError, RuntimeError, ValueError, TypeError):
            backend = None
    return f"name={name};ranks={ranks!r};backend={backend!s}"


def _process_group_global_ranks(
    process_group: object,
    planner_world_size: int,
) -> tuple[int, ...]:
    """Resolve ordered global ranks without entering a collective."""

    planner_world_size = _validate_world_size(
        planner_world_size,
        context="planner_world_size",
    )
    torch_process_group = _torch_process_group(process_group)
    bulk_failure = "unavailable"
    get_group_ranks = getattr(dist, "get_process_group_ranks", None)
    if callable(get_group_ranks):
        try:
            get_group_ranks_fn = cast(
                Callable[[dist.ProcessGroup], Iterable[int]],
                get_group_ranks,
            )
            ranks = tuple(
                int(rank_id)
                for rank_id in islice(
                    get_group_ranks_fn(torch_process_group),
                    planner_world_size + 1,
                )
            )
            if len(ranks) != planner_world_size:
                raise ValueError(
                    "planner process group rank membership has an unexpected size: "
                    f"expected={planner_world_size}, found_at_most={len(ranks)}."
                )
            return ranks
        except (KeyError, RuntimeError, ValueError, TypeError) as error:
            bulk_failure = (
                f"{_exception_type_name(error)}: {_bounded_error_text(error)}"
            )
            _detach_ddp_exception(error)

    get_global_rank = getattr(dist, "get_global_rank", None)
    if callable(get_global_rank):
        try:
            get_global_rank_fn = cast(
                Callable[[dist.ProcessGroup, int], int],
                get_global_rank,
            )
            return tuple(
                int(get_global_rank_fn(torch_process_group, group_rank))
                for group_rank in range(planner_world_size)
            )
        except Exception as error:
            error_type = _exception_type_name(error)
            error_text = _bounded_error_text(error)
            _detach_ddp_exception(error)
            raise RuntimeError(
                "planner_process_group global rank membership could not be "
                "verified: get_process_group_ranks "
                f"{bulk_failure}; get_global_rank failed with "
                f"{error_type}: {error_text}; "
                "refusing to enter an "
                "unverifiable planner collective."
            ) from error

    raise RuntimeError(
        "planner_process_group global rank membership could not be verified: "
        f"get_process_group_ranks {bulk_failure}; get_global_rank is unavailable; "
        "refusing to enter an unverifiable planner collective."
    )


def _validate_process_group(
    process_group: object,
    planner_world_size: int,
    *,
    require_separate: bool = False,
) -> tuple[int, ...]:
    planner_world_size = _validate_world_size(
        planner_world_size,
        context="planner_world_size",
    )
    training_world_size = _validate_world_size(
        dist.get_world_size(),
        context="training_world_size",
    )
    if planner_world_size != training_world_size:
        raise ValueError(
            "planner_process_group must contain all training ranks: "
            f"planner_world_size={planner_world_size} "
            f"training_world_size={training_world_size}."
        )
    default_group = getattr(getattr(dist, "group", None), "WORLD", None)
    if (
        require_separate
        and default_group is not None
        and process_group is default_group
    ):
        raise ValueError(
            "planner_process_group must be a separate process group; "
            "the default DDP group is reserved for model collectives."
        )
    ranks = _process_group_global_ranks(process_group, planner_world_size)
    if ranks != tuple(range(training_world_size)):
        raise ValueError(
            "planner_process_group must preserve global rank order for "
            f"rank-local ownership; ranks={ranks}."
        )
    return ranks


def _collective_device(process_group: object | None = None) -> torch.device:
    process_group = _effective_process_group(process_group)
    backend = str(
        dist.get_backend()
        if process_group is None
        else dist.get_backend(group=_torch_process_group(process_group))
    ).lower()
    if backend == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def rank() -> tuple[int, int]:
    return runtime_rank()
