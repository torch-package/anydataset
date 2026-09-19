"""Internal run-scoped logging paths.

The module owns process-local log run directory discovery under
`ANYDATASET_HOME`. It does not configure application-wide Python logging or
store sample-level audit metrics.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import sys
import threading
from collections.abc import Mapping
from contextlib import contextmanager
from datetime import datetime
from heapq import heappush, heappushpop
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Iterator
from uuid import uuid4

from .._version import __version__
from ..cache import anydataset_home
from . import _logging_json as _logging_json
from ._logging_json import (
    _JSON_ERROR_KEY,
    _bounded_log_text,
    _bounded_path_component,
    _json_value,
)

# Preserve the historical private diagnostic constants for integrations/tests
# while keeping their implementation in the focused converter module.
_MAX_JSON_DEPTH = _logging_json._MAX_JSON_DEPTH
_MAX_JSON_ITEMS = _logging_json._MAX_JSON_ITEMS
_MAX_JSON_NODES = _logging_json._MAX_JSON_NODES
_MAX_JSON_STRING_CHARS = _logging_json._MAX_JSON_STRING_CHARS
_MAX_JSON_STRING_LENGTH = _logging_json._MAX_JSON_STRING_LENGTH
_MAX_LOG_MESSAGE_LENGTH = _logging_json._MAX_LOG_MESSAGE_LENGTH
_MAX_PATH_COMPONENT_BYTES = _logging_json._MAX_PATH_COMPONENT_BYTES
_JSON_TRUNCATED = _logging_json._JSON_TRUNCATED
_JSON_CYCLE = _logging_json._JSON_CYCLE
_JSON_SERIALIZATION_ERROR = _logging_json._JSON_SERIALIZATION_ERROR
_JSON_TRUNCATED_KEY = _logging_json._JSON_TRUNCATED_KEY

_RUN_DIR: Path | None = None
_RUN_HOME: Path | None = None
_RUN_OVERRIDE: Path | None = None
_RUN_DIR_LOCK = threading.Lock()

_MAX_LOG_FILE_BYTES = 16 * 1024 * 1024
_MAX_LOG_FILE_GENERATIONS = 4
# ``<source>.log`` interleaves INFO and WARNING, so a long-running source can
# bury the warnings a caller must act on.  The severity log is a single extra
# append-only file per run that carries the same rotation policy; it never
# replaces the existing per-source or structured files.
_WARNINGS_LOG_NAME = "warnings.log"
# Reports are immutable snapshots, so retain only a bounded recent set.  The
# byte budget is independent of the count budget because callers may add
# moderately large (but individually bounded) report fields.
_MAX_REPORT_FILES = 256
_MAX_REPORT_BYTES = 256 * 1024 * 1024
_LOG_FILE_LOCK = threading.RLock()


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
    if level == "WARNING":
        # Severity is the routing key: every WARNING-level record also lands in
        # the short run-level severity log, including structured events that do
        # not pass through ``write_warning``.  Mirror before the JSON append so
        # a failed structured write still leaves the severity record.
        message = fields.get("message") if fields is not None else None
        _write_severity_log(
            bounded_source,
            message if isinstance(message, str) else bounded_event,
        )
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
    logger = logging.getLogger(f"anydataset.{bounded_source}.{os.getpid()}.{worker_id}")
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
    timestamp = datetime.now().isoformat(timespec="seconds")
    _append_log_line(path, f"{timestamp} {level} {_bounded_log_text(message)}\n")


def _write_severity_log(source: str, message: str) -> None:
    """Mirror one warning into the run-level severity log.

    The severity log keeps the warning surface short no matter how many INFO
    lifecycle lines a source emits.  It repeats the source name so a reader can
    still route the entry back to ``<source>.log`` and ``events.jsonl``.
    """

    bounded_source = _bounded_path_component(source, name="source")
    path = run_logs_dir() / _WARNINGS_LOG_NAME
    timestamp = datetime.now().isoformat(timespec="seconds")
    _append_log_line(
        path, f"{timestamp} WARNING {bounded_source} {_bounded_log_text(message)}\n"
    )


def _append_log_line(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = text.encode("utf-8")
    with _LOG_FILE_LOCK:
        _rotate_log_file(path, len(encoded))
        with path.open("ab") as file:
            file.write(encoded)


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
                key = (
                    int(stat.st_mtime_ns),
                    candidate.name,
                    candidate,
                    int(stat.st_size),
                )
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
    if keep_exists and keep is not None:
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
        len(retained) > _MAX_REPORT_FILES or total_bytes > _MAX_REPORT_BYTES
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
