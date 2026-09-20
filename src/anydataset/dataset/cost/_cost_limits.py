"""Numeric and allocation bounds for batch planning."""

from __future__ import annotations


import operator


import traceback


from collections.abc import Callable, Iterable, Mapping


from itertools import islice


from types import MemberDescriptorType


from typing import Any, Iterator, SupportsIndex, cast


from ..._runtime.logging import process_max_rss_bytes, write_warning


_MAX_COST_BATCH_ENTRIES = 4096


_MAX_COST_CONFIG_ENTRIES = _MAX_COST_BATCH_ENTRIES


_MAX_COST_BUCKET_RESIDENT_ENTRIES = 65_536


_MAX_COST_VALUE_BYTES = 4 * 1024


_MAX_COST_VALUE_BITS = _MAX_COST_VALUE_BYTES * 8


_MAX_COST_WORLD_SIZE = _MAX_COST_CONFIG_ENTRIES


_MAX_COST_STRING_BYTES = 64 * 1024


_MAX_COST_SAMPLE_ID_BYTES = 16 * 1024


_MAX_CONSUMER_REPORT_NO_PROGRESS_CHUNKS = 8


_MAX_CONSUMER_REPORT_SCAN_ENTRIES = 65_536


_CONSUMER_REPORT_RECENT_ENTRIES = 8_192


_MAX_FAILURE_MESSAGE_LENGTH = 16_384


_MAX_ERROR_TYPE_NAME_LENGTH = 128


_MAX_BUCKET_INDEX_PREVIEW = 64


_MAX_BUCKET_CAUSE_MESSAGE_LENGTH = 4_096


_MAX_ERROR_ARGS = 8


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
    """Return the cost diagnostic sink owned by this implementation layer."""
    return _write_cost_diagnostic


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
