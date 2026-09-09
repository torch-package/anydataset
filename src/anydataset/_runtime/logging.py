"""Internal run-scoped logging paths.

The module owns process-local log run directory discovery under
`ANYDATASET_HOME`. It does not configure application-wide Python logging or
store sample-level audit metrics.
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import os
import sys
import threading
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
from heapq import heappush, heappushpop
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Iterator, cast
from uuid import uuid4

from .._version import __version__
from ..cache import anydataset_home

_RUN_DIR: Path | None = None
_RUN_HOME: Path | None = None
_RUN_OVERRIDE: Path | None = None
_RUN_DIR_LOCK = threading.Lock()

# Event fields are operational diagnostics, not an unbounded data transport.
# Keep conversion bounded even when a caller accidentally passes a complete
# cost/index stream (or a hostile user object) to a logging helper.  The
# limits apply to one JSON value and are deliberately generous for the small
# scalar records emitted by the runtime.
_MAX_JSON_DEPTH = 16
_MAX_JSON_ITEMS = 256
_MAX_JSON_NODES = 4096
_MAX_JSON_STRING_LENGTH = 4096
_MAX_JSON_STRING_CHARS = 256 * 1024
_MAX_LOG_MESSAGE_LENGTH = 16 * 1024
# A run can emit a diagnostic for every planner wait/failure.  Bound the
# append-only files as well as each event payload so a long run cannot exhaust
# the filesystem (or force log readers to retain an ever-growing file).  The
# active file may exceed the limit by at most one bounded JSON line; rotation
# happens before the next append.
_MAX_LOG_FILE_BYTES = 16 * 1024 * 1024
_MAX_LOG_FILE_GENERATIONS = 4
# Reports are immutable snapshots, so retain only a bounded recent set.  The
# byte budget is independent of the count budget because callers may add
# moderately large (but individually bounded) report fields.
_MAX_REPORT_FILES = 256
_MAX_REPORT_BYTES = 256 * 1024 * 1024
_LOG_FILE_LOCK = threading.RLock()
# Source/report names become filename and logger components.  Keep them below
# common filesystem component limits before an f-string can copy an untrusted
# multi-megabyte value into a path or logging registry key.
_MAX_PATH_COMPONENT_BYTES = 240
_JSON_TRUNCATED = "<truncated>"
_JSON_CYCLE = "<cycle>"
_JSON_SERIALIZATION_ERROR = "<serialization-error>"
_JSON_TRUNCATED_KEY = "__anydataset_truncated__"
_JSON_ERROR_KEY = "__anydataset_serialization_error__"


def process_max_rss_bytes() -> int | None:
    """Return peak resident memory in bytes when the platform exposes it."""

    try:
        resource = importlib.import_module("resource")
        usage = resource.getrusage(resource.RUSAGE_SELF)
        value = int(usage.ru_maxrss)
    except BaseException:
        return None
    if value < 0:
        return None
    return value if sys.platform == "darwin" else value * 1024


def run_logs_dir() -> Path:
    global _RUN_DIR, _RUN_HOME
    with _RUN_DIR_LOCK:
        if _RUN_OVERRIDE is not None:
            _RUN_OVERRIDE.mkdir(parents=True, exist_ok=True)
            _ensure_run_metadata(_RUN_OVERRIDE)
            return _RUN_OVERRIDE
        home = anydataset_home()
        if _RUN_DIR is None or _RUN_HOME != home:
            _RUN_HOME = home
            _RUN_DIR = _new_run_logs_dir(home)
        _RUN_DIR.mkdir(parents=True, exist_ok=True)
        _ensure_run_metadata(_RUN_DIR)
        return _RUN_DIR


def write_info(
    source: str,
    message: str,
    *,
    event: str | None = None,
    fields: Mapping[str, object] | None = None,
) -> None:
    _write_log(source, "INFO", message)
    _write_message_event(source, "INFO", message, event=event, fields=fields)


def write_warning(
    source: str,
    message: str,
    *,
    event: str | None = None,
    fields: Mapping[str, object] | None = None,
) -> None:
    _write_log(source, "WARNING", message)
    _write_message_event(source, "WARNING", message, event=event, fields=fields)


def write_event(
    source: str,
    event: str,
    fields: Mapping[str, object] | None = None,
    *,
    level: str = "INFO",
) -> None:
    path = run_logs_dir()
    bounded_source = _bounded_path_component(source, name="source")
    bounded_event = _bounded_path_component(event, name="event")
    entry = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "level": level,
        "source": bounded_source,
        "event": bounded_event,
        "run_id": path.name,
        "pid": os.getpid(),
        # Leave final conversion to the append boundary so one shared budget
        # covers the complete event envelope.
        "fields": fields if fields is not None else {},
    }
    _append_json_line(path / "events.jsonl", entry)


def write_report(
    source: str,
    report: str,
    fields: Mapping[str, object],
) -> Path:
    """Write one immutable structured report sidecar under the active run."""

    run_dir = run_logs_dir()
    reports_dir = run_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    bounded_source = _bounded_path_component(source, name="source")
    bounded_report = _bounded_path_component(report, name="report")
    path = reports_dir / f"{bounded_source}-{bounded_report}-{uuid4().hex}.json"
    entry = {
        "schema_version": 1,
        "source": bounded_source,
        "report": bounded_report,
        "run_id": run_dir.name,
        "pid": os.getpid(),
        "report_path": path,
        "fields": fields,
    }
    temporary = path.with_name(f".{path.name}.tmp")
    encoded = (
        json.dumps(_json_value(entry), sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    with _LOG_FILE_LOCK:
        temporary.write_bytes(encoded)
        os.replace(temporary, path)
        _prune_reports(reports_dir, keep=path)
    return path


def worker_logger(source: str, logs_dir: Path, worker_id: int) -> logging.Logger:
    logs_dir.mkdir(parents=True, exist_ok=True)
    bounded_source = _bounded_path_component(source, name="source")
    logger = logging.getLogger(
        f"anydataset.{bounded_source}.{os.getpid()}.{worker_id}"
    )
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for existing in tuple(logger.handlers):
        logger.removeHandler(existing)
        existing.close()
    path = logs_dir / f"part-{worker_id:05d}.log"
    handler = RotatingFileHandler(
        path,
        maxBytes=_MAX_LOG_FILE_BYTES,
        backupCount=_MAX_LOG_FILE_GENERATIONS,
        encoding="utf-8",
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(processName)s %(message)s")
    )
    logger.addHandler(handler)
    if worker_id == 0:
        formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        stdout = logging.StreamHandler(sys.stdout)
        stdout.addFilter(_BelowErrorFilter())
        stdout.setFormatter(formatter)
        stderr = logging.StreamHandler(sys.stderr)
        stderr.setLevel(logging.ERROR)
        stderr.setFormatter(formatter)
        logger.addHandler(stdout)
        logger.addHandler(stderr)
    logger.info("worker log: %s", path)
    return logger


class _BelowErrorFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno < logging.ERROR


def _write_log(source: str, level: str, message: str) -> None:
    bounded_source = _bounded_path_component(source, name="source")
    path = run_logs_dir() / f"{bounded_source}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().isoformat(timespec="seconds")
    line = f"{timestamp} {level} {_bounded_log_text(message)}\n".encode("utf-8")
    with _LOG_FILE_LOCK:
        _rotate_log_file(path, len(line))
        with path.open("ab") as file:
            file.write(line)


def _write_message_event(
    source: str,
    level: str,
    message: str,
    *,
    event: str | None,
    fields: Mapping[str, object] | None,
) -> None:
    # ``fields`` is caller-owned and may itself be a very large mapping.
    # Normalize it before copying so the human-readable helper cannot bypass
    # the structured logger's entry budget.
    converted_fields = _json_value(fields if fields is not None else {})
    event_fields: dict[str, object] = {"message": _bounded_log_text(message)}
    if isinstance(converted_fields, dict):
        event_fields.update(converted_fields)
    else:
        event_fields[_JSON_ERROR_KEY] = True
    write_event(source, event or "message", event_fields, level=level)


def set_run_logs_dir(path: Path) -> None:
    global _RUN_OVERRIDE
    _RUN_OVERRIDE = path.expanduser()


@contextmanager
def use_run_logs_dir(path: Path) -> Iterator[None]:
    global _RUN_OVERRIDE
    previous = _RUN_OVERRIDE
    _RUN_OVERRIDE = path.expanduser()
    try:
        yield
    finally:
        _RUN_OVERRIDE = previous


def _new_run_logs_dir(home: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return home / "logs" / f"{timestamp}-{os.getpid()}"


def _ensure_run_metadata(path: Path) -> None:
    metadata_path = path / "run.json"
    if metadata_path.exists():
        return
    metadata = {
        "run_id": path.name,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "pid": os.getpid(),
        "cwd": os.getcwd(),
        "argv": sys.argv,
        "anydataset_home": str(anydataset_home()),
        "version": __version__,
    }
    try:
        with metadata_path.open("x", encoding="utf-8") as file:
            json.dump(_json_value(metadata), file, sort_keys=True)
            file.write("\n")
    except FileExistsError:
        return


def _append_json_line(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(_json_value(value), sort_keys=True, allow_nan=False) + "\n"
    encoded = line.encode("utf-8")
    # Keep the rotation lock narrow and process-local.  Cross-process writers
    # still use atomic rename/write operations; a racing append can only add
    # one already-bounded line before the next writer rotates the file.
    with _LOG_FILE_LOCK:
        _rotate_log_file(path, len(encoded))
        with path.open("ab") as file:
            file.write(encoded)


def _rotate_log_file(path: Path, incoming_bytes: int) -> None:
    """Rotate one bounded log before appending a line."""

    if incoming_bytes < 0:
        incoming_bytes = 0
    try:
        current_size = path.stat().st_size if path.exists() else 0
    except OSError:
        current_size = 0
    if current_size + incoming_bytes <= _MAX_LOG_FILE_BYTES:
        return
    # Rename from oldest to newest so each retained generation is replaced at
    # most once.  ``os.replace`` is atomic on the local filesystems used by
    # run logs and avoids a window where a reader sees a half-written file.
    for generation in range(_MAX_LOG_FILE_GENERATIONS, 0, -1):
        source = path.with_name(f"{path.name}.{generation}")
        if generation == _MAX_LOG_FILE_GENERATIONS:
            try:
                source.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                # A stale generation is advisory; continue rotating the base
                # file rather than allowing diagnostics to break the run.
                pass
            continue
        destination = path.with_name(f"{path.name}.{generation + 1}")
        try:
            if source.exists():
                os.replace(source, destination)
        except OSError:
            pass
    try:
        if path.exists():
            os.replace(path, path.with_name(f"{path.name}.1"))
    except OSError:
        # Logging is best effort.  If a filesystem race prevents rotation,
        # append remains bounded by the line-size cap and the next call retries.
        pass


def _prune_reports(reports_dir: Path, *, keep: Path | None = None) -> None:
    """Retain a bounded recent report set and byte budget."""

    # Keep a bounded min-heap of newest files.  The directory may contain an
    # arbitrarily large historical backlog, so scan it fully but retain only a
    # fixed-size heap.  Files that fall out of the heap are deleted immediately;
    # this both enforces retention for an already-overfull directory and keeps
    # Python heap usage independent of the number of reports.
    newest: list[tuple[int, str, Path, int]] = []
    keep_exists = keep is not None and keep.exists()
    capacity = _MAX_REPORT_FILES - (1 if keep_exists else 0)
    capacity = max(0, capacity)
    scanned = 0
    warned_large_scan = False
    try:
        iterator = reports_dir.iterdir()
        for candidate in iterator:
            if candidate.suffix != ".json" or candidate == keep:
                continue
            scanned += 1
            if not warned_large_scan and scanned > _MAX_REPORT_FILES * 256:
                logging.getLogger(__name__).warning(
                    "report directory contains a large historical backlog path=%s",
                    reports_dir,
                )
                warned_large_scan = True
            try:
                stat = candidate.stat()
                key = (int(stat.st_mtime_ns), candidate.name, candidate, int(stat.st_size))
            except OSError:
                continue
            if capacity == 0:
                try:
                    candidate.unlink()
                except OSError:
                    pass
            elif len(newest) < capacity:
                heappush(newest, key)
            elif key[:2] > newest[0][:2]:
                evicted = heappushpop(newest, key)
                try:
                    evicted[2].unlink()
                except OSError:
                    pass
            else:
                try:
                    candidate.unlink()
                except OSError:
                    pass
    except OSError:
        return

    retained = {entry[2] for entry in newest}
    # The just-written report is always retained even when the directory was
    # already over budget.  Add it after the scan so it cannot be evicted by
    # an older file with a clock-skewed mtime.
    if keep_exists:
        retained.add(keep)
    total_bytes = sum(entry[3] for entry in newest)
    if keep_exists and keep is not None:
        try:
            total_bytes += keep.stat().st_size
        except OSError:
            retained.discard(keep)
            keep_exists = False
    # Evict oldest retained reports until the byte budget holds.  The count
    # budget is enforced by the heap capacity above; ``keep`` is the only
    # intentionally extra entry and is never deleted during this pass.
    ordered = sorted(
        (entry for entry in newest if entry[2] in retained),
        key=lambda entry: (entry[0], entry[1]),
    )
    while (
        len(retained) > _MAX_REPORT_FILES
        or total_bytes > _MAX_REPORT_BYTES
    ) and ordered:
        candidate = ordered.pop(0)[2]
        if keep is not None and candidate == keep:
            continue
        try:
            size = candidate.stat().st_size
            candidate.unlink()
            total_bytes = max(0, total_bytes - size)
        except OSError:
            pass
        retained.discard(candidate)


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
