"""Bounded JSON conversion helpers for runtime diagnostics."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Iterator, cast

_MAX_JSON_DEPTH = 16
_MAX_JSON_ITEMS = 256
_MAX_JSON_NODES = 4096
_MAX_JSON_STRING_LENGTH = 4096
_MAX_JSON_STRING_CHARS = 256 * 1024
_MAX_LOG_MESSAGE_LENGTH = 16 * 1024
# Source/report names become filename and logger components.  Keep them below
# common filesystem component limits before an f-string can copy an untrusted
# multi-megabyte value into a path or logging registry key.
_MAX_PATH_COMPONENT_BYTES = 240
_JSON_TRUNCATED = "<truncated>"
_JSON_CYCLE = "<cycle>"
_JSON_SERIALIZATION_ERROR = "<serialization-error>"
_JSON_TRUNCATED_KEY = "__anydataset_truncated__"
_JSON_ERROR_KEY = "__anydataset_serialization_error__"


def _json_value(value: object) -> Any:
    """Convert one runtime value to a bounded JSON-compatible value.

    Runtime diagnostics occasionally receive caller-owned values.  A plain
    recursive comprehension is unsafe here: a complete cost stream can be
    copied into the heap, a cyclic container can recurse forever, and
    ``repr``/``str`` on an opaque object can allocate an arbitrary payload.
    This converter keeps the historical representation for ordinary small
    values while limiting depth, node/entry count, and aggregate text size.
    """

    active: set[int] = set()
    node_count = 0
    remaining_text = _MAX_JSON_STRING_CHARS

    def type_name(item: object) -> str:
        """Read a class name without invoking user formatting hooks."""

        try:
            name = type(item).__name__
        except BaseException:
            return "object"
        if type(name) is not str or not name:
            return "object"
        return name[:128]

    def clip_text(text: str, *, limit: int = _MAX_JSON_STRING_LENGTH) -> str:
        """Return a bounded text prefix and account for its output budget."""

        nonlocal remaining_text
        if type(text) is not str:
            return _JSON_SERIALIZATION_ERROR
        available = min(limit, remaining_text)
        if available <= 0:
            return _JSON_TRUNCATED
        if len(text) <= available:
            result = text
        elif available <= len(_JSON_TRUNCATED):
            result = _JSON_TRUNCATED[:available]
        else:
            result = text[: available - len(_JSON_TRUNCATED)] + _JSON_TRUNCATED
        remaining_text = max(0, remaining_text - len(result))
        return result

    def safe_int_text(integer: int) -> str:
        """Format an integer without first allocating an enormous decimal."""

        bits = integer.bit_length()
        # log10(2) ~= 30103 / 100000.  The estimate is intentionally rounded
        # up so a huge integer is represented by a short diagnostic marker.
        estimated_digits = max(1, (bits * 30103) // 100000 + 1)
        if estimated_digits > min(_MAX_JSON_STRING_LENGTH, remaining_text):
            try:
                marker = f"<int bits={bits}>"
            except BaseException:
                marker = "<int>"
            return clip_text(marker)
        try:
            return clip_text(str(integer))
        except BaseException:
            return _JSON_SERIALIZATION_ERROR

    def safe_key(key: object) -> str:
        """Normalize a mapping key without calling arbitrary ``str``/``repr``."""

        if type(key) is str:
            return clip_text(key)
        if key is None:
            return clip_text("None")
        if type(key) is bool:
            return clip_text("True" if key else "False")
        if type(key) is int:
            return safe_int_text(key)
        if type(key) is float:
            try:
                return clip_text(repr(key))
            except BaseException:
                return _JSON_SERIALIZATION_ERROR
        if type(key) is bytes:
            cap = min(_MAX_JSON_STRING_LENGTH, max(1, remaining_text))
            try:
                chunk = key[:cap]
                return clip_text(
                    chunk.decode("utf-8", errors="replace"),
                )
            except BaseException:
                return _JSON_SERIALIZATION_ERROR
        if isinstance(key, Path):
            try:
                return clip_text(str(key))
            except BaseException:
                return f"<{type_name(key)}>"
        return clip_text(f"<{type_name(key)}>", limit=128)

    def sort_key(item: object) -> str:
        """Sort already-converted set members without invoking user ``repr``."""

        try:
            # ``item`` is produced by ``convert`` and therefore contains only
            # bounded primitive/container values.
            return json.dumps(
                item,
                sort_keys=True,
                ensure_ascii=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        except BaseException:
            return _JSON_SERIALIZATION_ERROR

    def convert(item: object, depth: int) -> Any:
        nonlocal node_count, remaining_text
        if depth > _MAX_JSON_DEPTH:
            return _JSON_TRUNCATED
        if node_count >= _MAX_JSON_NODES:
            return _JSON_TRUNCATED
        node_count += 1

        item_type = type(item)
        if item is None:
            return None
        if item_type is bool:
            return item
        if item_type is int:
            integer = cast(int, item)
            bits = integer.bit_length()
            estimated_digits = max(1, (bits * 30103) // 100000 + 1)
            if estimated_digits > min(_MAX_JSON_STRING_LENGTH, remaining_text):
                return safe_int_text(integer)
            # Keep ordinary integers numeric for compatibility, while
            # reserving equivalent output budget for the eventual encoder.
            remaining_text = max(0, remaining_text - estimated_digits)
            return integer
        if item_type is str:
            return clip_text(cast(str, item))
        if item_type is float:
            try:
                floating = cast(float, item)
                return floating if math.isfinite(floating) else repr(floating)
            except BaseException:
                return _JSON_SERIALIZATION_ERROR
        if item_type is bytes:
            cap = min(_MAX_JSON_STRING_LENGTH, max(1, remaining_text))
            try:
                chunk = cast(bytes, item)[:cap]
                return clip_text(chunk.decode("utf-8", errors="replace"))
            except BaseException:
                return _JSON_SERIALIZATION_ERROR
        if item_type is bytearray:
            cap = min(_MAX_JSON_STRING_LENGTH, max(1, remaining_text))
            try:
                chunk = cast(bytearray, item)[:cap]
                return clip_text(chunk.decode("utf-8", errors="replace"))
            except BaseException:
                return _JSON_SERIALIZATION_ERROR
        if isinstance(item, Path):
            try:
                return clip_text(str(item))
            except BaseException:
                return f"<{type_name(item)}>"

        # Track only the active recursion path.  Repeated references are valid
        # and are serialized independently; a back-edge is represented once.
        container = isinstance(item, (Mapping, Sequence, set, frozenset)) and (
            item_type not in (str, bytes, bytearray)
        )
        if not container:
            return clip_text(f"<{type_name(item)}>", limit=128)
        identity = id(item)
        if identity in active:
            return _JSON_CYCLE
        active.add(identity)
        try:
            if isinstance(item, Mapping):
                return convert_mapping(cast(Mapping[object, object], item), depth)
            if isinstance(item, (set, frozenset)):
                return convert_set(cast(set[object] | frozenset[object], item), depth)
            return convert_sequence(cast(Sequence[object], item), depth)
        finally:
            active.discard(identity)

    def convert_mapping(mapping: Mapping[object, object], depth: int) -> dict[str, Any]:
        output: dict[str, Any] = {}
        iterator: Iterator[object]
        use_pairs = isinstance(mapping, dict)
        try:
            if use_pairs:
                # Calling the built-in descriptor bypasses an overridden
                # ``items`` method on a dict subclass (which could materialize
                # an unbounded list).
                iterator = iter(dict.items(mapping))
            else:
                iterator = iter(mapping)
        except BaseException:
            return {_JSON_ERROR_KEY: True}

        truncated = False
        for _ in range(_MAX_JSON_ITEMS):
            if node_count >= _MAX_JSON_NODES:
                truncated = True
                break
            try:
                raw = next(iterator)
            except StopIteration:
                break
            except BaseException:
                output[_JSON_ERROR_KEY] = True
                break
            try:
                if use_pairs:
                    key, child = raw  # type: ignore[misc]
                else:
                    key = raw
                    child = mapping[key]  # type: ignore[index]
            except BaseException:
                output[_JSON_ERROR_KEY] = True
                continue
            try:
                output[safe_key(key)] = convert(child, depth + 1)
            except BaseException:
                output[_JSON_ERROR_KEY] = True
        else:
            try:
                next(iterator)
            except StopIteration:
                pass
            except BaseException:
                truncated = True
            else:
                truncated = True
        if truncated:
            output[_JSON_TRUNCATED_KEY] = True
        return output

    def convert_sequence(sequence: Sequence[object], depth: int) -> list[Any]:
        output: list[Any] = []
        try:
            if isinstance(sequence, list):
                iterator = iter(list.__iter__(sequence))
            elif isinstance(sequence, tuple):
                iterator = iter(tuple.__iter__(sequence))
            else:
                iterator = iter(sequence)
        except BaseException:
            return [_JSON_SERIALIZATION_ERROR]
        truncated = False
        for _ in range(_MAX_JSON_ITEMS):
            if node_count >= _MAX_JSON_NODES:
                truncated = True
                break
            try:
                output.append(convert(next(iterator), depth + 1))
            except StopIteration:
                break
            except BaseException:
                output.append(_JSON_SERIALIZATION_ERROR)
                break
        else:
            try:
                next(iterator)
            except StopIteration:
                pass
            except BaseException:
                truncated = True
            else:
                truncated = True
        if truncated:
            output.append(_JSON_TRUNCATED)
        return output

    def convert_set(values: set[object] | frozenset[object], depth: int) -> list[Any]:
        output: list[Any] = []
        try:
            if isinstance(values, set):
                iterator = iter(set.__iter__(values))
            elif isinstance(values, frozenset):
                iterator = iter(frozenset.__iter__(values))
            else:
                iterator = iter(values)
        except BaseException:
            return [_JSON_SERIALIZATION_ERROR]
        truncated = False
        for _ in range(_MAX_JSON_ITEMS):
            if node_count >= _MAX_JSON_NODES:
                truncated = True
                break
            try:
                output.append(convert(next(iterator), depth + 1))
            except StopIteration:
                break
            except BaseException:
                output.append(_JSON_SERIALIZATION_ERROR)
                break
        else:
            try:
                next(iterator)
            except StopIteration:
                pass
            except BaseException:
                truncated = True
            else:
                truncated = True
        try:
            output.sort(key=sort_key)
        except BaseException:
            pass
        if truncated:
            output.append(_JSON_TRUNCATED)
        return output

    return convert(value, 0)


def _bounded_path_component(value: object, *, name: str) -> str:
    """Return a finite, filesystem-safe diagnostic path component.

    Logging is best-effort, so an oversized caller label is represented by a
    short marker instead of creating an arbitrarily long path.  Exact builtin
    descriptors avoid invoking hooks on str subclasses while probing length
    and slicing.
    """

    if not isinstance(value, str):
        try:
            return f"<{type(value).__name__[:64]}>"
        except BaseException:
            return "<object>"
    try:
        character_count = str.__len__(value)
    except BaseException:
        return "<invalid>"
    try:
        if character_count <= _MAX_PATH_COMPONENT_BYTES:
            encoded = str.encode(value, "utf-8")
            if len(encoded) <= _MAX_PATH_COMPONENT_BYTES:
                return encoded.decode("utf-8")
    except BaseException:
        return "<invalid>"
    suffix = "-truncated"
    prefix_limit = max(1, _MAX_PATH_COMPONENT_BYTES - len(suffix))
    try:
        prefix = str.__getitem__(value, slice(0, prefix_limit))
        encoded_prefix = str.encode(prefix, "utf-8")
        # Multi-byte characters can make the prefix exceed the byte cap even
        # when its character count did not. Trim by bytes without touching the
        # unbounded tail.
        if len(encoded_prefix) > prefix_limit:
            encoded_prefix = encoded_prefix[:prefix_limit]
            prefix = encoded_prefix.decode("utf-8", "ignore")
        return prefix + suffix
    except BaseException:
        return "<truncated>"


def _bounded_log_text(value: object) -> str:
    """Bound human-readable messages before they reach text and JSON logs."""

    if type(value) is not str:
        try:
            return f"<{type(value).__name__[:128]}>"
        except BaseException:
            return "<object>"
    if len(value) <= _MAX_LOG_MESSAGE_LENGTH:
        return value
    marker = _JSON_TRUNCATED
    if _MAX_LOG_MESSAGE_LENGTH <= len(marker):
        return marker[:_MAX_LOG_MESSAGE_LENGTH]
    return value[: _MAX_LOG_MESSAGE_LENGTH - len(marker)] + marker
