"""Opt-in sample and DataLoader access auditing.

This module records transport facts (rank, worker, index, sample identity,
latency, and exceptions) without depending on Lightning or task-specific
batch types. Applications may provide a compact batch reporter.
"""

from __future__ import annotations

import atexit
import contextlib
import fcntl
import itertools
import json
import logging
import math
import multiprocessing
import os
import socket
import sys
import threading
import time
from collections import OrderedDict, deque
from collections.abc import (
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Reversible,
    Sequence,
    Sized,
)
from contextvars import ContextVar
from multiprocessing.util import Finalize
from pathlib import Path
from typing import Any, TypeVar, cast
from uuid import uuid4

from torch.utils.data import (
    DataLoader,
    Dataset,
    IterableDataset,
    Subset,
    get_worker_info,
)

from .._io.files import atomic_write_bytes
from .._io.permissions import make_directory, open_file_descriptor

_AUDIT_DIR_ENV = "ANYDATASET_AUDIT_DIR"
_AUDIT_STEP_ENV = "ANY_AUDIT_STEP"
_AUDIT_KEEP_STEPS_ENV = "ANYDATASET_AUDIT_KEEP_STEPS"
_AUDIT_FLUSH_INTERVAL_ENV = "ANYDATASET_AUDIT_FLUSH_INTERVAL"
_DEFAULT_KEEP_STEPS = 128
_DEFAULT_FLUSH_INTERVAL = 1.0
_MAX_EVENTS_PER_SINK = 8192
# Collective occurrence numbers are only a diagnostic correlation aid.  Keep
# the call-site tracker bounded so dynamic run/source names cannot turn an
# otherwise long-lived training process into a dictionary retention root.
_MAX_COLLECTIVE_OCCURRENCES = 4096
# Worker finalizers retain a bound method to their sink until process exit.
# A worker normally owns one sink, but integrations may repeatedly construct
# loaders/sinks in one long-lived worker. Bound this registry as well and run
# evicted finalizers immediately so the sink is not leaked merely by eviction.
_MAX_WORKER_SINK_FINALIZERS = 256
_LOGGER = logging.getLogger(__name__)
_SINK_OWNED_FIELDS = frozenset(
    {
        "schema_version",
        "component",
        "event",
        "time_ns",
        "monotonic_ns",
    }
)
_PROCESS_CONTEXT_FIELDS = frozenset(
    {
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
    }
)
_CONTEXT_FIELDS = _SINK_OWNED_FIELDS | _PROCESS_CONTEXT_FIELDS | {"step_hint"}
_audit_step: int | None = None
_dataset_read_sequence = itertools.count()
_dataloader_iterator_sequence = itertools.count()
_fetch_sequence = itertools.count()
_collective_occurrences: OrderedDict[
    tuple[str | None, str, str], tuple[object, int]
] = OrderedDict()
_collective_occurrence_lock = threading.Lock()
_collective_occurrence_evicted_count = 0
_collective_occurrence_truncation_logged = False
_worker_sink_finalizers: OrderedDict[tuple[int, int], Finalize] = OrderedDict()
_worker_sink_finalizers_lock = threading.Lock()
_worker_sink_finalizer_evicted_count = 0
_worker_sink_finalizer_truncation_logged = False
_hostname = socket.gethostname()
_T = TypeVar("_T")
AuditFields = Mapping[str, object]
BatchReporter = Callable[[object], AuditFields]
_audit_context_override: ContextVar[Mapping[str, object] | None] = ContextVar(
    "anydataset_audit_context_override",
    default=None,
)


def audit_enabled() -> bool:
    return audit_directory() is not None or _active_sink.get() is not None


def audit_directory() -> Path | None:
    value = os.environ.get(_AUDIT_DIR_ENV)
    if value is None or not value.strip():
        return None
    return Path(value).expanduser()


def set_audit_step(step: int) -> None:
    global _audit_step
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("audit step must be a non-negative integer.")
    _audit_step = step
    os.environ[_AUDIT_STEP_ENV] = str(step)


class AuditSink:
    """Structural sink used by dataset and loader wrappers."""

    def emit(self, event: str, **fields: object) -> None:
        raise NotImplementedError

    def flush(self) -> None:
        return None

    def close(self) -> None:
        self.flush()


_active_sink: ContextVar[AuditSink | None] = ContextVar(
    "anydataset_active_audit_sink",
    default=None,
)


class JsonlAuditSink(AuditSink):
    """Buffer a bounded recent-step snapshot and flush it asynchronously."""

    def __init__(
        self,
        directory: str | Path,
        *,
        keep_steps: int | None = None,
        flush_interval: float | None = None,
        max_events: int | None = None,
    ) -> None:
        self.directory = Path(directory).expanduser()
        if not str(self.directory):
            raise ValueError("audit directory must not be empty.")
        self.keep_steps = _positive_int(
            keep_steps, _AUDIT_KEEP_STEPS_ENV, _DEFAULT_KEEP_STEPS
        )
        self.flush_interval = _non_negative_float(
            flush_interval, _AUDIT_FLUSH_INTERVAL_ENV, _DEFAULT_FLUSH_INTERVAL
        )
        self.max_events = _positive_int(max_events, None, _MAX_EVENTS_PER_SINK)
        self._pid = os.getpid()
        self._records: deque[dict[str, object]] = deque(maxlen=self.max_events)
        self._lock = threading.RLock()
        self._flush_lock = threading.Lock()
        self._stop = threading.Event()
        self._dirty = False
        self._generation = 0
        self._closed = False
        self._thread: threading.Thread | None = None
        if hasattr(os, "register_at_fork"):
            os.register_at_fork(after_in_child=self._after_fork)
        if self.flush_interval > 0:
            self._thread = threading.Thread(
                target=self._flush_loop,
                name="anydataset-audit-flush",
                daemon=True,
            )
            self._thread.start()
        atexit.register(self.close)

    def emit(self, event: str, **fields: object) -> None:
        if not isinstance(event, str) or not event:
            raise ValueError("audit event must be a non-empty string.")
        context = _process_context()
        trusted_context = _audit_context_override.get()
        if trusted_context:
            context.update(
                {
                    name: value
                    for name, value in trusted_context.items()
                    if name in _PROCESS_CONTEXT_FIELDS and value is not None
                }
            )
        step_context = _step_context()
        record: dict[str, object] = {
            "schema_version": 1,
            "component": "anydataset",
            "event": event,
            "time_ns": time.time_ns(),
            "monotonic_ns": time.monotonic_ns(),
            **context,
            **step_context,
        }
        record.update(
            {
                name: _json_value(value)
                for name, value in fields.items()
                if value is not None and name not in _CONTEXT_FIELDS
            }
        )
        with self._lock:
            if self._closed:
                return
            self._records.append(record)
            self._generation += 1
            self._dirty = True

    def flush(self) -> None:
        if os.getpid() != self._pid:
            return
        with self._lock:
            if not self._dirty or not self._records:
                return
            snapshot = list(self._records)
            generation = self._generation
        try:
            with self._flush_lock:
                make_directory(self.directory, parents=True, exist_ok=True)
                path = self._path(snapshot)
                lock_descriptor = open_file_descriptor(
                    path.with_suffix(".lock"), default_mode=0o644
                )
                try:
                    fcntl.flock(lock_descriptor, fcntl.LOCK_EX)
                    records = _bounded_records(
                        _read_records(path) + snapshot, self.keep_steps, self.max_events
                    )
                    payload = b"".join(
                        (
                            json.dumps(
                                record,
                                sort_keys=True,
                                separators=(",", ":"),
                            )
                            + "\n"
                        ).encode("utf-8")
                        for record in records
                    )
                    atomic_write_bytes(
                        path,
                        payload,
                        durable=False,
                        default_mode=0o666,
                    )
                finally:
                    with contextlib.suppress(OSError):
                        fcntl.flock(lock_descriptor, fcntl.LOCK_UN)
                    os.close(lock_descriptor)
        except (OSError, TypeError, ValueError):
            return
        with self._lock:
            if generation == self._generation:
                self._dirty = False

    def close(self) -> None:
        if os.getpid() != self._pid:
            return
        with self._lock:
            if self._closed:
                return
            self._closed = True
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            self._stop.set()
            thread.join(timeout=max(1.0, self.flush_interval * 2.0))
        self.flush()

    def discard(self) -> None:
        if os.getpid() != self._pid:
            return
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(1.0, self.flush_interval * 2.0))
        with self._lock:
            self._records.clear()
            self._dirty = False

    def __getstate__(self) -> dict[str, object]:
        return {
            "directory": self.directory,
            "keep_steps": self.keep_steps,
            "flush_interval": self.flush_interval,
            "max_events": self.max_events,
        }

    def __setstate__(self, state: Mapping[str, object]) -> None:
        self.__init__(
            cast(str | Path, state["directory"]),
            keep_steps=cast(int, state["keep_steps"]),
            flush_interval=cast(float, state["flush_interval"]),
            max_events=cast(int, state["max_events"]),
        )

    def _flush_loop(self) -> None:
        while not self._stop.wait(self.flush_interval):
            with contextlib.suppress(BaseException):
                self.flush()

    def _after_fork(self) -> None:
        self._pid = os.getpid()
        self._records = deque(maxlen=self.max_events)
        self._lock = threading.RLock()
        self._flush_lock = threading.Lock()
        self._stop = threading.Event()
        self._dirty = False
        self._generation = 0
        self._closed = False
        self._thread = None
        if self.flush_interval > 0:
            self._thread = threading.Thread(
                target=self._flush_loop,
                name="anydataset-audit-flush",
                daemon=True,
            )
            self._thread.start()

    def _path(self, records: Sequence[Mapping[str, object]]) -> Path:
        record = records[-1]
        return (
            self.directory
            / f"rank-{record.get('rank', 0)}-worker-{record.get('worker', 'main')}.jsonl"
        )


_cached_sink: JsonlAuditSink | None = None
_cached_signature: tuple[object, ...] | None = None
_cached_pid: int | None = None
_cached_sink_lock = threading.Lock()

# ``CostProducer`` deliberately owns its lifecycle outside DataLoader, but it
# currently computes in a rank-local background thread.  Forking a worker from
# a process that contains that live thread can inherit locks and half-open
# SQLite state.  Keep the marker here so loader/runtime code can share one
# process-local check without importing the producer implementation.
_COST_PRODUCER_THREAD_NAME = "anydataset-cost-producer"
_cost_producer_fork_lock = threading.RLock()


def active_cost_producer_thread() -> bool:
    """Return whether this process has a live explicit cost producer thread."""

    return any(
        thread.is_alive() and thread.name == _COST_PRODUCER_THREAD_NAME
        for thread in threading.enumerate()
    )


def validate_no_fork_with_active_cost_producer(
    start_method: str | None,
    *,
    num_workers: int,
) -> None:
    """Reject unsafe DataLoader worker forks while a cost producer is live."""

    if num_workers <= 0 or start_method != "fork":
        return
    if active_cost_producer_thread():
        raise RuntimeError(
            "forked worker processes are unsafe while an active CostProducer "
            "thread exists; use multiprocessing_context='spawn' or "
            "'forkserver', or stop the producer before creating/starting the "
            "worker process."
        )


@contextlib.contextmanager
def _cost_producer_start_guard() -> Iterator[None]:
    """Serialize producer thread startup with DataLoader worker forks."""

    with _cost_producer_fork_lock:
        yield


@contextlib.contextmanager
def _dataloader_cost_producer_fork_guard(
    *,
    num_workers: object,
    multiprocessing_context: object,
) -> Iterator[None]:
    """Keep producer state stable while PyTorch creates fork workers."""

    start_method, worker_count = _dataloader_start_method(
        num_workers=num_workers,
        multiprocessing_context=multiprocessing_context,
    )
    if worker_count <= 0 or start_method != "fork":
        yield
        return
    with _cost_producer_fork_lock:
        validate_no_fork_with_active_cost_producer(
            start_method,
            num_workers=worker_count,
        )
        yield


def _after_fork_env_sink() -> None:
    global _cached_pid, _cached_sink_lock, _cost_producer_fork_lock
    global _collective_occurrences, _collective_occurrence_lock
    global _collective_occurrence_evicted_count
    global _collective_occurrence_truncation_logged
    global _worker_sink_finalizers, _worker_sink_finalizers_lock
    global _worker_sink_finalizer_evicted_count
    global _worker_sink_finalizer_truncation_logged
    _cached_sink_lock = threading.Lock()
    _cost_producer_fork_lock = threading.RLock()
    _cached_pid = None if _cached_sink is None else os.getpid()
    # A fork can inherit a lock held by the parent's audit caller.  Reset the
    # occurrence tracker as well so worker-side call sites cannot deadlock or
    # reuse parent occurrence numbers.
    _collective_occurrence_lock = threading.Lock()
    _collective_occurrences = OrderedDict()
    _collective_occurrence_evicted_count = 0
    _collective_occurrence_truncation_logged = False
    _worker_sink_finalizers_lock = threading.Lock()
    _worker_sink_finalizers = OrderedDict()
    _worker_sink_finalizer_evicted_count = 0
    _worker_sink_finalizer_truncation_logged = False


if hasattr(os, "register_at_fork"):
    # Reset audit-only state in children.  Direct ``os.fork`` cannot be made
    # fail-closed from a Python at-fork callback because CPython ignores
    # callback exceptions; DataLoader and runtime construction paths perform
    # the explicit producer-thread guard instead.
    os.register_at_fork(after_in_child=_after_fork_env_sink)


def _env_sink() -> AuditSink | None:
    global _cached_sink, _cached_signature, _cached_pid
    with _cached_sink_lock:
        directory = audit_directory()
        pid = os.getpid()
        if directory is None:
            if _cached_sink is not None and _cached_pid == pid:
                _cached_sink.discard()
            _cached_sink = None
            _cached_signature = None
            _cached_pid = None
            return None
        signature = (str(directory), audit_keep_steps(), audit_flush_interval())
        if (
            _cached_sink is not None
            and _cached_pid == pid
            and _cached_signature == signature
        ):
            return _cached_sink
        if _cached_sink is not None and _cached_pid == pid:
            _cached_sink.close()
        _cached_sink = JsonlAuditSink(
            directory,
            keep_steps=signature[1],
            flush_interval=signature[2],
        )
        _cached_signature, _cached_pid = signature, pid
        return _cached_sink


def audit_event(event: str, *, sink: AuditSink | None = None, **fields: object) -> None:
    actual = sink if sink is not None else _active_sink.get()
    if actual is None:
        actual = _env_sink()
    if actual is not None:
        actual.emit(event, **fields)


def audit_flush(*, sink: AuditSink | None = None) -> None:
    actual = sink if sink is not None else _active_sink.get()
    if actual is None:
        actual = _env_sink()
    if actual is not None:
        actual.flush()


def _best_effort_runtime_audit_log(
    action: str,
    event: str,
    error: BaseException,
) -> None:
    """Report instrumentation failure without changing data-path control flow."""

    try:
        _LOGGER.warning(
            "runtime audit %s failed for event=%s (%s); continuing without this "
            "diagnostic",
            action,
            event,
            type(error).__name__,
        )
    except BaseException:
        # Logging handlers are application callbacks as well. In particular,
        # a rank-local handler failure must not make that rank skip a planner
        # collective reached from DataLoader.__iter__ or iterator.__next__.
        pass


def _best_effort_runtime_event(
    event: str,
    *,
    sink: AuditSink | None,
    **fields: object,
) -> None:
    try:
        audit_event(event, sink=sink, **fields)
    except BaseException as error:
        _best_effort_runtime_audit_log("event", event, error)


def _best_effort_runtime_flush(*, sink: AuditSink | None) -> None:
    try:
        audit_flush(sink=sink)
    except BaseException as error:
        _best_effort_runtime_audit_log("flush", "audit_flush", error)


def _best_effort_collective_audit_log(
    action: str,
    event: str,
    collective: str,
    error: BaseException,
) -> None:
    """Report a collective diagnostic failure without changing control flow."""

    try:
        _LOGGER.warning(
            "collective audit %s failed for event=%s collective=%s (%s); "
            "continuing without this diagnostic",
            action,
            event,
            collective,
            type(error).__name__,
        )
    except BaseException:
        # Logging handlers are application-provided too.  They cannot become
        # a second path that makes one rank skip or leave a collective.
        pass


def _best_effort_collective_event(
    event: str,
    *,
    sink: AuditSink | None,
    collective: str,
    **fields: object,
) -> None:
    try:
        audit_event(event, sink=sink, collective=collective, **fields)
    except BaseException as error:
        _best_effort_collective_audit_log("event", event, collective, error)


def _best_effort_collective_flush(
    *,
    sink: AuditSink | None,
    collective: str,
) -> None:
    try:
        audit_flush(sink=sink)
    except BaseException as error:
        _best_effort_collective_audit_log(
            "flush", "collective_error", collective, error
        )


def audit_collective(
    name: str,
    operation: Callable[[], _T],
    *,
    sink: AuditSink | None = None,
    **fields: object,
) -> _T:
    """Trace a foreground distributed operation with paired JSONL events.

    The operation is deliberately opaque to this module.  Callers provide a
    stable ``name`` (and, when a surrounding span exists, an ``operation_id``)
    while this helper records one ``collective_start`` and terminal
    ``collective_done``/``collective_error`` pair.  When auditing is disabled
    it is a zero-overhead pass-through.
    """

    if not isinstance(name, str) or not name:
        raise ValueError("collective name must be a non-empty string.")
    if not callable(operation):
        raise TypeError("collective operation must be callable.")
    if not audit_enabled() and sink is None:
        return operation()

    # Keep wrapper-owned event fields authoritative and avoid duplicate
    # keyword arguments when a generic caller forwards a broad field mapping.
    fields.pop("event", None)
    fields.pop("sink", None)
    fields.pop("collective", None)
    fields.pop("execution_scope", None)
    fields.pop("blocks_train_loop", None)
    fields.pop("status", None)
    fields.pop("latency_ms", None)
    fields.pop("error_type", None)
    fields.pop("error", None)

    # ``source`` is intentionally explicit in the event schema.  A caller may
    # override it to distinguish two uses of the same helper, while the
    # default remains stable across ranks and processes.
    source_value = fields.pop("source", None)
    source = str(source_value) if source_value is not None else _collective_caller()
    run_id_value = fields.get("run_id")
    run_id = (
        str(run_id_value)
        if run_id_value is not None
        else _first_env(
            ("ANY_AUDIT_RUN_ID", "TORCHELASTIC_RUN_ID", "SLURM_JOB_ID", "JOB_ID")
        )
    )
    step = fields.get("global_step", fields.get("step", _step_context()["step_hint"]))
    collective_seq_value = fields.pop("collective_seq", None)
    if isinstance(collective_seq_value, int) and not isinstance(
        collective_seq_value, bool
    ):
        collective_seq = collective_seq_value
    else:
        collective_seq = _next_collective_occurrence(name, source, step, run_id)
    operation_id_value = fields.pop("operation_id", None)
    operation_id = (
        str(operation_id_value)
        if operation_id_value is not None
        else (
            f"collective:{name}:{source or 'unknown'}:run:{run_id or 'none'}:"
            f"step:{step}:occurrence:{collective_seq}"
        )
    )
    common = {
        **fields,
        "source": source or "anydataset",
        "run_id": run_id,
        "operation_id": operation_id,
        "collective_seq": collective_seq,
        "execution_scope": "foreground",
        "blocks_train_loop": True,
    }
    started = time.perf_counter_ns()
    trusted_context = {
        key: common[key]
        for key in _PROCESS_CONTEXT_FIELDS
        if key in common and common[key] is not None
    }
    with _use_audit_context(trusted_context):
        _best_effort_collective_event(
            "collective_start",
            sink=sink,
            collective=name,
            **common,
        )
        try:
            # Nested dataset instrumentation retains the explicit sink/process
            # context while the collective is in flight.
            with _use_audit_sink(sink):
                result = operation()
        except BaseException as error:
            _best_effort_collective_event(
                "collective_error",
                sink=sink,
                collective=name,
                latency_ms=(time.perf_counter_ns() - started) / 1_000_000.0,
                error_type=type(error).__name__,
                error=str(error)[:500],
                **common,
            )
            _best_effort_collective_flush(sink=sink, collective=name)
            raise
        _best_effort_collective_event(
            "collective_done",
            sink=sink,
            collective=name,
            latency_ms=(time.perf_counter_ns() - started) / 1_000_000.0,
            **common,
        )
    return result


def _next_collective_occurrence(
    name: str,
    source: str | None,
    step: object,
    run_id: str | None,
) -> int:
    """Keep occurrence ids aligned for a given call site and step."""

    global _collective_occurrence_evicted_count
    global _collective_occurrence_truncation_logged
    key = (run_id, name, source or "anydataset")
    with _collective_occurrence_lock:
        previous_step, occurrence = _collective_occurrences.get(key, (step, 0))
        if previous_step != step:
            occurrence = 0
        _collective_occurrences[key] = (step, occurrence + 1)
        _collective_occurrences.move_to_end(key)
        if len(_collective_occurrences) > _MAX_COLLECTIVE_OCCURRENCES:
            _collective_occurrences.popitem(last=False)
            _collective_occurrence_evicted_count += 1
            if not _collective_occurrence_truncation_logged:
                _collective_occurrence_truncation_logged = True
                try:
                    _LOGGER.warning(
                        "collective occurrence tracker reached its bounded "
                        "retention limit; evicting oldest call-site entries "
                        "(limit=%d)",
                        _MAX_COLLECTIVE_OCCURRENCES,
                    )
                except BaseException:
                    # Logging is advisory and must never affect a collective.
                    pass
    return occurrence


def _collective_caller() -> str | None:
    """Return a stable caller module/function for unlabelled call sites."""

    try:
        frame = sys._getframe(2)
    except ValueError:
        return None
    while frame is not None:
        module = frame.f_globals.get("__name__")
        if isinstance(module, str) and module != __name__:
            return f"{module}.{frame.f_code.co_name}"
        frame = frame.f_back
    return None


@contextlib.contextmanager
def _use_audit_context(fields: Mapping[str, object] | None) -> Iterator[None]:
    if not fields:
        yield
        return
    token = _audit_context_override.set(dict(fields))
    try:
        yield
    finally:
        _audit_context_override.reset(token)


@contextlib.contextmanager
def _use_audit_sink(sink: AuditSink | None) -> Iterator[None]:
    if sink is None:
        yield
        return
    token = _active_sink.set(sink)
    try:
        yield
    finally:
        _active_sink.reset(token)


def audit_close(*, sink: AuditSink | None = None) -> None:
    global _cached_sink, _cached_signature, _cached_pid
    if sink is not None:
        sink.close()
        return
    with _cached_sink_lock:
        actual = _cached_sink if _cached_pid == os.getpid() else None
        if actual is not None:
            actual.close()
        _cached_sink = None
        _cached_signature = None
        _cached_pid = None


def audit_keep_steps() -> int:
    return _positive_int(None, _AUDIT_KEEP_STEPS_ENV, _DEFAULT_KEEP_STEPS)


def audit_flush_interval() -> float:
    return _non_negative_float(None, _AUDIT_FLUSH_INTERVAL_ENV, _DEFAULT_FLUSH_INTERVAL)


class AuditedMapDataset(Dataset[Any]):
    """Dataset wrapper observing item access and costs."""

    def __init__(
        self,
        dataset: Dataset[Any],
        *,
        name: str,
        sink: AuditSink | None = None,
        getitems_breakdown: bool = False,
    ) -> None:
        if not isinstance(dataset, Dataset):
            raise TypeError("audited datasets must wrap a torch Dataset.")
        if not isinstance(name, str) or not name:
            raise ValueError("audited dataset name must be a non-empty string.")
        if not isinstance(getitems_breakdown, bool):
            raise TypeError("getitems_breakdown must be a bool.")
        self.dataset, self.name, self.sink = dataset, name, sink
        self.getitems_breakdown = getitems_breakdown

    def __len__(self) -> int:
        return len(cast(Sized, self.dataset))

    def __getitem__(self, index: int) -> Any:
        return self._read("getitem", (index,), lambda: self.dataset[index])

    def __getitems__(self, indexes: Sequence[int]) -> list[Any]:
        values = tuple(indexes)
        parent_operation_id = (
            f"dataset-read-{next(_dataset_read_sequence)}"
            if self.getitems_breakdown
            else None
        )
        method = getattr(self.dataset, "__getitems__", None)
        # Per-item breakdown is deliberately opt-in. It forces the scalar
        # path—even when the wrapped dataset has a native ``__getitems__``—so
        # every child has an exact span. This is a debugging mode and may
        # change the wrapped reader's batching/side-effect behavior.
        if self.getitems_breakdown:

            def reader() -> list[Any]:
                result: list[Any] = []
                for item_position, index in enumerate(values):
                    assert parent_operation_id is not None
                    item_operation_id = (
                        f"{parent_operation_id}:item:{item_position}"
                    )
                    value = self._read(
                        "getitem",
                        (index,),
                        lambda index=index: self.dataset[index],
                        operation_id=item_operation_id,
                        parent_operation_id=parent_operation_id,
                        item_position=item_position,
                    )
                    result.append(value)
                return result

        elif callable(method):
            typed_method = cast(Callable[[list[int]], Iterable[Any]], method)

            def reader() -> list[Any]:
                return list(typed_method(list(values)))
        else:

            def reader() -> list[Any]:
                return [self.dataset[index] for index in values]

        result = self._read(
            "getitems",
            values,
            reader,
            operation_id=parent_operation_id,
        )
        return result

    def cost_row(self, index: int) -> Any:
        method = getattr(self.dataset, "cost_row", None)
        if callable(method):

            def reader() -> Any:
                return method(index)
        else:
            # Without a dedicated cheap row accessor, degrade to the wrapped
            # dataset's row: the cost_row contract must stay total, and
            # raising here pushed HF-backed pipelines into full parsing.
            def reader() -> Any:
                return self.dataset[index]

        return self._read("cost_row", (index,), reader)

    def sample_id(self, index: int) -> str:
        dataset, resolved = _unwrap_subset(self.dataset, index)
        method = getattr(dataset, "sample_id", None)
        if not callable(method):
            return f"index:{index}"
        value = method(resolved)
        if not isinstance(value, str) or not value:
            raise ValueError(
                "audited dataset sample_id() must return a non-empty string."
            )
        return value

    def sample_ids(self, indexes: Sequence[int]) -> tuple[str, ...]:
        dataset, resolved = _unwrap_subset_many(self.dataset, indexes)
        method = getattr(dataset, "sample_ids", None)
        if callable(method):
            typed_method = cast(Callable[[tuple[int, ...]], Iterable[object]], method)
            values = tuple(typed_method(resolved))
        else:
            values = tuple(self.sample_id(index) for index in indexes)
        if any(not isinstance(value, str) or not value for value in values):
            raise ValueError(
                "audited dataset sample_ids() must return non-empty strings."
            )
        return cast(tuple[str, ...], values)

    def global_index(self, index: int) -> int:
        dataset, resolved = _unwrap_subset(self.dataset, index)
        method = getattr(dataset, "global_index", None)
        value = resolved if not callable(method) else method(resolved)
        if type(value) is not int:
            raise TypeError("audited dataset global_index() must return an integer.")
        return value

    def universe_id(self) -> str | None:
        dataset = self.dataset
        while isinstance(dataset, Subset):
            dataset = dataset.dataset
        method = getattr(dataset, "universe_id", None)
        value = method() if callable(method) else None
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError("audited dataset universe_id() must be a string or None.")
        return value

    def __getattr__(self, name: str) -> Any:
        dataset = self.__dict__.get("dataset")
        if dataset is None:
            raise AttributeError(name)
        return getattr(dataset, name)

    def _read(
        self,
        operation: str,
        indexes: Sequence[int],
        reader: Callable[[], _T],
        *,
        operation_id: str | None = None,
        parent_operation_id: str | None = None,
        item_position: int | None = None,
    ) -> _T:
        values = tuple(int(index) for index in indexes)
        operation_id = operation_id or f"dataset-read-{next(_dataset_read_sequence)}"
        started = time.perf_counter_ns()
        self._emit(
            "dataset_read_start",
            dataset=self.name,
            operation=operation,
            indexes=values,
            operation_id=operation_id,
            parent_operation_id=parent_operation_id,
            item_position=item_position,
            execution_scope="worker" if get_worker_info() is not None else "foreground",
            blocks_train_loop=get_worker_info() is None,
        )
        sample_ids: tuple[str, ...] | None = None
        global_indexes: tuple[int, ...] | None = None
        identity_started = time.perf_counter_ns()
        identity_latency_ms = 0.0
        reader_latency_ms = 0.0
        reader_started: int | None = None
        try:
            with _use_audit_sink(self.sink):
                sample_ids = _sample_ids(self, values, self.sink)
                global_indexes = _global_indexes(self, values, self.sink)
                identity_latency_ms = (
                    time.perf_counter_ns() - identity_started
                ) / 1_000_000.0
                reader_started = time.perf_counter_ns()
                result = reader()
                reader_latency_ms = (
                    time.perf_counter_ns() - reader_started
                ) / 1_000_000.0
        except BaseException as error:
            if reader_started is not None:
                reader_latency_ms = (
                    time.perf_counter_ns() - reader_started
                ) / 1_000_000.0
            elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
            self._emit(
                "dataset_read_error",
                dataset=self.name,
                operation=operation,
                indexes=values,
                global_indexes=global_indexes,
                sample_ids=sample_ids,
                operation_id=operation_id,
                parent_operation_id=parent_operation_id,
                item_position=item_position,
                execution_scope="worker"
                if get_worker_info() is not None
                else "foreground",
                blocks_train_loop=get_worker_info() is None,
                latency_ms=elapsed_ms,
                identity_latency_ms=identity_latency_ms,
                reader_latency_ms=reader_latency_ms,
                overhead_latency_ms=max(
                    0.0, elapsed_ms - identity_latency_ms - reader_latency_ms
                ),
                timing_schema_version=1,
                error_type=type(error).__name__,
                error=str(error)[:500],
            )
            raise
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
        self._emit(
            "dataset_read_done",
            dataset=self.name,
            operation=operation,
            indexes=values,
            global_indexes=global_indexes,
            sample_ids=sample_ids,
            operation_id=operation_id,
            parent_operation_id=parent_operation_id,
            item_position=item_position,
            execution_scope="worker" if get_worker_info() is not None else "foreground",
            blocks_train_loop=get_worker_info() is None,
            latency_ms=elapsed_ms,
            identity_latency_ms=identity_latency_ms,
            reader_latency_ms=reader_latency_ms,
            overhead_latency_ms=max(
                0.0, elapsed_ms - identity_latency_ms - reader_latency_ms
            ),
            timing_schema_version=1,
            result_count=_result_count(result),
        )
        return result

    def _emit(self, event: str, **fields: object) -> None:
        _best_effort_runtime_event(event, sink=self.sink, **fields)


class AuditedCollate:
    def __init__(
        self,
        collate: Callable[[Any], Any],
        *,
        name: str,
        sink: AuditSink | None = None,
        batch_report: BatchReporter | None = None,
    ) -> None:
        if not callable(collate):
            raise TypeError("audited collate must be callable.")
        if not isinstance(name, str) or not name:
            raise ValueError("audited collate name must be a non-empty string.")
        self.collate, self.name, self.sink, self.batch_report = (
            collate,
            name,
            sink,
            batch_report,
        )

    def __call__(self, samples: Any) -> Any:
        operation_id = uuid4().hex
        started = time.perf_counter_ns()
        input_count = len(samples) if isinstance(samples, Sequence) else None
        execution_scope = "worker" if get_worker_info() is not None else "foreground"
        _best_effort_runtime_event(
            "collate_start",
            sink=self.sink,
            dataloader=self.name,
            input_count=input_count,
            operation_id=operation_id,
            execution_scope=execution_scope,
            blocks_train_loop=execution_scope == "foreground",
        )
        try:
            # Keep an explicitly supplied sink active while user code runs.
            # A collate function may emit its own audit events or trigger
            # nested dataset work that does not know about this wrapper.
            with _use_audit_sink(self.sink):
                batch = self.collate(samples)
        except BaseException as error:
            _mark_audit_stage(error, "collate")
            _best_effort_runtime_event(
                "collate_error",
                sink=self.sink,
                dataloader=self.name,
                input_count=input_count,
                operation_id=operation_id,
                execution_scope=execution_scope,
                blocks_train_loop=execution_scope == "foreground",
                latency_ms=(time.perf_counter_ns() - started) / 1_000_000.0,
                stage="collate",
                error_type=type(error).__name__,
                error=str(error)[:500],
            )
            raise
        try:
            with _use_audit_sink(self.sink):
                fields = (
                    {} if self.batch_report is None else dict(self.batch_report(batch))
                )
            done_fields = _reported_fields(
                fields,
                dataloader=self.name,
                input_count=input_count,
                operation_id=operation_id,
                execution_scope=execution_scope,
                blocks_train_loop=execution_scope == "foreground",
                latency_ms=(time.perf_counter_ns() - started) / 1_000_000.0,
            )
            _best_effort_runtime_event("collate_done", sink=self.sink, **done_fields)
        except BaseException as error:
            _mark_audit_stage(error, "batch_report")
            _best_effort_runtime_event(
                "collate_error",
                sink=self.sink,
                dataloader=self.name,
                input_count=input_count,
                operation_id=operation_id,
                execution_scope=execution_scope,
                blocks_train_loop=execution_scope == "foreground",
                latency_ms=(time.perf_counter_ns() - started) / 1_000_000.0,
                stage="batch_report",
                error_type=type(error).__name__,
                error=str(error)[:500],
            )
            _best_effort_runtime_flush(sink=self.sink)
            raise
        return batch


class _TimedIterator:
    def __init__(
        self,
        iterator: Any,
        *,
        name: str | None,
        sink: AuditSink | None,
        batch_report: BatchReporter | None,
        wait_recorder: Callable[[object, float], None] | None,
    ) -> None:
        self.iterator, self.name, self.sink, self.batch_report, self.wait_recorder = (
            iterator,
            name,
            sink,
            batch_report,
            wait_recorder,
        )
        self.fetch_sequence = 0

    def __iter__(self) -> _TimedIterator:
        return self

    def __next__(self) -> Any:
        sequence = self.fetch_sequence
        self.fetch_sequence += 1
        operation_id = f"batch-fetch-{self.name or 'loader'}-{next(_fetch_sequence)}"
        started = time.perf_counter()
        _best_effort_runtime_event(
            "batch_fetch_start",
            sink=self.sink,
            dataloader=self.name,
            fetch_sequence=sequence,
            operation_id=operation_id,
            execution_scope="foreground",
            blocks_train_loop=True,
        )
        try:
            # DataLoader may ask its sampler for ``len(dataset)`` before the
            # fetcher invokes the wrapped dataset.  That probe can lazily
            # prepare an AnyDataset, so keep the explicit sink active across
            # the entire producer-side ``next`` rather than only around the
            # dataset wrapper's item reader.
            with _use_audit_sink(self.sink):
                batch = next(self.iterator)
        except StopIteration:
            _best_effort_runtime_event(
                "batch_fetch_exhausted",
                sink=self.sink,
                dataloader=self.name,
                fetch_sequence=sequence,
                operation_id=operation_id,
                execution_scope="foreground",
                blocks_train_loop=True,
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )
            raise
        except BaseException as error:
            stage = getattr(error, "_anydataset_audit_stage", None)
            if not isinstance(stage, str):
                stage = None
            _best_effort_runtime_event(
                "batch_fetch_error",
                sink=self.sink,
                dataloader=self.name,
                fetch_sequence=sequence,
                operation_id=operation_id,
                execution_scope="foreground",
                blocks_train_loop=True,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                stage=stage,
                error_type=type(error).__name__,
                error=str(error)[:500],
            )
            raise
        finished = time.perf_counter()
        elapsed = finished - started
        try:
            if self.wait_recorder is not None:
                with _use_audit_sink(self.sink):
                    self.wait_recorder(batch, elapsed)
        except BaseException as error:
            _best_effort_runtime_event(
                "batch_fetch_error",
                sink=self.sink,
                dataloader=self.name,
                fetch_sequence=sequence,
                operation_id=operation_id,
                execution_scope="foreground",
                blocks_train_loop=True,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                stage="wait_recorder",
                error_type=type(error).__name__,
                error=str(error)[:500],
            )
            _best_effort_runtime_flush(sink=self.sink)
            raise
        try:
            with _use_audit_sink(self.sink):
                fields = (
                    {} if self.batch_report is None else dict(self.batch_report(batch))
                )
            done_fields = _reported_fields(
                fields,
                dataloader=self.name,
                fetch_sequence=sequence,
                operation_id=operation_id,
                execution_scope="foreground",
                blocks_train_loop=True,
                latency_ms=elapsed * 1000.0,
            )
            _best_effort_runtime_event(
                "batch_fetch_done", sink=self.sink, **done_fields
            )
        except BaseException as error:
            _best_effort_runtime_event(
                "batch_fetch_error",
                sink=self.sink,
                dataloader=self.name,
                fetch_sequence=sequence,
                operation_id=operation_id,
                execution_scope="foreground",
                blocks_train_loop=True,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                stage="batch_report",
                error_type=type(error).__name__,
                error=str(error)[:500],
            )
            _best_effort_runtime_flush(sink=self.sink)
            raise
        return batch


class AuditedDataLoader(DataLoader[Any]):
    """PyTorch DataLoader with consumer-side wait and worker markers."""

    def __init__(
        self,
        *args: Any,
        audit_name: str | None = None,
        audit_sink: AuditSink | None = None,
        getitems_breakdown: bool = False,
        batch_report: BatchReporter | None = None,
        wait_recorder: Callable[[object, float], None] | None = None,
        **kwargs: Any,
    ) -> None:
        # ``DataLoader`` keeps ``num_workers`` and ``multiprocessing_context``
        # in its positional signature for backwards compatibility.  Inspect
        # those slots as well as keyword arguments so the fork guard cannot be
        # bypassed by a valid positional call.
        positional_num_workers = args[5] if len(args) > 5 else 0
        # DataLoader's positional slots are: dataset, batch_size, shuffle,
        # sampler, batch_sampler, num_workers, collate_fn, pin_memory,
        # drop_last, timeout, worker_init_fn, multiprocessing_context.
        positional_context = args[11] if len(args) > 11 else None
        validate_dataloader_cost_producer_fork(
            num_workers=kwargs.get("num_workers", positional_num_workers),
            multiprocessing_context=kwargs.get(
                "multiprocessing_context", positional_context
            ),
        )
        if not isinstance(getitems_breakdown, bool):
            raise TypeError("getitems_breakdown must be a bool.")
        auditing = audit_enabled() or audit_sink is not None
        effective_name = audit_name or ("dataloader" if auditing else None)
        if auditing:
            dataset = args[0] if args else kwargs.get("dataset")
            if dataset is not None:
                audited = audit_dataset(
                    dataset,
                    name=effective_name or "dataloader",
                    sink=audit_sink,
                    getitems_breakdown=getitems_breakdown,
                )
                if args:
                    args = (audited, *args[1:])
                else:
                    kwargs["dataset"] = audited
            collate = kwargs.get("collate_fn")
            if callable(collate):
                kwargs["collate_fn"] = audit_collate(
                    collate,
                    name=effective_name or "dataloader",
                    sink=audit_sink,
                )
        if auditing and kwargs.get("num_workers", 0) > 0:
            worker_init = kwargs.get("worker_init_fn")
            if worker_init is None:
                kwargs["worker_init_fn"] = (
                    audit_worker_init
                    if audit_sink is None
                    else _AuditWorkerInit(audit_sink)
                )
            elif worker_init is audit_worker_init and audit_sink is not None:
                kwargs["worker_init_fn"] = _AuditWorkerInit(audit_sink)
            elif worker_init is not audit_worker_init:
                kwargs["worker_init_fn"] = _ChainedWorkerInit(
                    worker_init, sink=audit_sink
                )
        self.audit_name = effective_name
        self.audit_sink = audit_sink
        self.batch_report = batch_report
        self.wait_recorder = wait_recorder
        self.getitems_breakdown = getitems_breakdown
        with _use_audit_sink(audit_sink):
            super().__init__(*args, **kwargs)
        if auditing:
            # DataLoader resolves ``collate_fn=None`` to either
            # ``default_collate`` or ``default_convert`` inside its
            # constructor. Wrap the resolved callable as well, so omitted
            # collate functions do not create an uninstrumented CPU gap.
            self.collate_fn = audit_collate(
                self.collate_fn,
                name=effective_name or "dataloader",
                sink=audit_sink,
            )

    def __iter__(self) -> Any:
        if (
            not audit_enabled()
            and self.audit_sink is None
            and self.batch_report is None
            and self.wait_recorder is None
        ):
            with _dataloader_cost_producer_fork_guard(
                num_workers=self.num_workers,
                multiprocessing_context=self.multiprocessing_context,
            ):
                return super().__iter__()
        sequence = next(_dataloader_iterator_sequence)
        operation_id = f"dataloader-iterator-{self.audit_name or 'loader'}-{sequence}"
        worker_start_method = (
            None
            if self.num_workers == 0
            else (
                multiprocessing.get_context().get_start_method()
                if self.multiprocessing_context is None
                else self.multiprocessing_context.get_start_method()
            )
        )
        fields = {
            "dataloader": self.audit_name,
            "iterator_sequence": sequence,
            "operation_id": operation_id,
            "num_workers": self.num_workers,
            "persistent_workers": self.persistent_workers,
            "prefetch_factor": self.prefetch_factor,
            "pin_memory": self.pin_memory,
            "timeout_seconds": self.timeout,
            "worker_start_method": worker_start_method,
            "worker_restart_expected": (
                self.num_workers > 0 and not self.persistent_workers
            ),
            "execution_scope": "foreground",
            "blocks_train_loop": True,
        }
        started = time.perf_counter()
        _best_effort_runtime_event(
            "dataloader_iterator_start", sink=self.audit_sink, **fields
        )
        try:
            with (
                _dataloader_cost_producer_fork_guard(
                    num_workers=self.num_workers,
                    multiprocessing_context=self.multiprocessing_context,
                ),
                _use_audit_sink(self.audit_sink),
            ):
                iterator = super().__iter__()
        except BaseException as error:
            _best_effort_runtime_event(
                "dataloader_iterator_error",
                sink=self.audit_sink,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                error_type=type(error).__name__,
                error=str(error)[:500],
                status="error",
                **fields,
            )
            _best_effort_runtime_flush(sink=self.audit_sink)
            raise
        _best_effort_runtime_event(
            "dataloader_iterator_done",
            sink=self.audit_sink,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            status="ready",
            **fields,
        )
        return _TimedIterator(
            iterator,
            name=self.audit_name,
            sink=self.audit_sink,
            batch_report=self.batch_report,
            wait_recorder=self.wait_recorder,
        )

    def __len__(self) -> int:
        # ``list(loader)`` and a few consumers call the loader's length hint
        # outside ``__iter__``.  For lazy AnyDataset instances that probe can
        # trigger source preparation, so preserve the explicit sink while the
        # wrapped sampler resolves its length.
        with _use_audit_sink(self.audit_sink):
            return super().__len__()


def validate_dataloader_cost_producer_fork(
    *,
    num_workers: object,
    multiprocessing_context: object,
) -> None:
    """Reject an effective ``fork`` context while a producer thread is live."""

    start_method, worker_count = _dataloader_start_method(
        num_workers=num_workers,
        multiprocessing_context=multiprocessing_context,
    )
    validate_no_fork_with_active_cost_producer(
        start_method,
        num_workers=worker_count,
    )


def _dataloader_start_method(
    *,
    num_workers: object,
    multiprocessing_context: object,
) -> tuple[str | None, int]:
    """Resolve the effective worker count and multiprocessing start method."""

    if not isinstance(num_workers, int):
        return None, 0
    worker_count = int(num_workers)
    if worker_count <= 0:
        return None, worker_count
    if multiprocessing_context is None:
        start_method = multiprocessing.get_context().get_start_method()
    elif isinstance(multiprocessing_context, str):
        start_method = multiprocessing_context
    else:
        getter = getattr(multiprocessing_context, "get_start_method", None)
        candidate = getter() if callable(getter) else None
        start_method = candidate if isinstance(candidate, str) else None
    return start_method, worker_count


def audit_dataset(
    dataset: object,
    *,
    name: str,
    sink: AuditSink | None = None,
    getitems_breakdown: bool = False,
) -> object:
    if not isinstance(getitems_breakdown, bool):
        raise TypeError("getitems_breakdown must be a bool.")
    if not audit_enabled() and sink is None:
        return dataset
    if isinstance(dataset, (AuditedMapDataset, IterableDataset)) or not isinstance(
        dataset, Dataset
    ):
        return dataset
    return AuditedMapDataset(
        dataset,
        name=name,
        sink=sink,
        getitems_breakdown=getitems_breakdown,
    )


def audit_collate(
    collate: Callable[[Any], Any],
    *,
    name: str,
    sink: AuditSink | None = None,
    batch_report: BatchReporter | None = None,
) -> Callable[[Any], Any]:
    if not audit_enabled() and sink is None:
        return collate
    if isinstance(collate, AuditedCollate):
        return collate
    return AuditedCollate(collate, name=name, sink=sink, batch_report=batch_report)


def audit_worker_init(worker_id: int, *, sink: AuditSink | None = None) -> None:
    _best_effort_runtime_event("worker_init", sink=sink, worker_id=worker_id)
    actual = sink if sink is not None else _active_sink.get()
    if actual is None:
        actual = _env_sink()
    if actual is not None and get_worker_info() is not None:
        _register_worker_sink_finalizer(actual)


def _register_worker_sink_finalizer(sink: AuditSink) -> None:
    """Flush worker records before multiprocessing exits with ``os._exit``."""

    global _worker_sink_finalizer_evicted_count
    global _worker_sink_finalizer_truncation_logged
    key = (os.getpid(), id(sink))
    evicted: Finalize | None = None
    log_eviction = False
    with _worker_sink_finalizers_lock:
        existing = _worker_sink_finalizers.get(key)
        if existing is not None:
            _worker_sink_finalizers.move_to_end(key)
            return
        _worker_sink_finalizers[key] = Finalize(None, sink.close, exitpriority=10)
        if len(_worker_sink_finalizers) > _MAX_WORKER_SINK_FINALIZERS:
            _old_key, evicted = _worker_sink_finalizers.popitem(last=False)
            _worker_sink_finalizer_evicted_count += 1
            if not _worker_sink_finalizer_truncation_logged:
                _worker_sink_finalizer_truncation_logged = True
                log_eviction = True
    if evicted is not None:
        try:
            evicted()
        except BaseException:
            # Sink cleanup is diagnostic-only and must not break worker init.
            pass
        if log_eviction:
            try:
                _LOGGER.warning(
                    "worker audit sink finalizer registry reached its bounded "
                    "retention limit; evicted and flushed the oldest sink "
                    "(limit=%d, evicted=%d)",
                    _MAX_WORKER_SINK_FINALIZERS,
                    _worker_sink_finalizer_evicted_count,
                )
            except BaseException:
                pass


class _AuditWorkerInit:
    """Picklable worker hook that preserves an explicitly supplied sink."""

    def __init__(self, sink: AuditSink) -> None:
        self.sink = sink

    def __call__(self, worker_id: int) -> None:
        audit_worker_init(worker_id, sink=self.sink)


class _ChainedWorkerInit:
    """Keep the audit marker when callers provide their own worker hook."""

    def __init__(
        self, user_init: Callable[[int], None], *, sink: AuditSink | None = None
    ) -> None:
        self.user_init, self.sink = user_init, sink

    def __call__(self, worker_id: int) -> None:
        audit_worker_init(worker_id, sink=self.sink)
        self.user_init(worker_id)


def _sample_ids(
    dataset: AuditedMapDataset, indexes: Sequence[int], sink: AuditSink | None
) -> tuple[str, ...] | None:
    if not indexes:
        return ()
    try:
        return dataset.sample_ids(indexes)
    except BaseException as error:
        _best_effort_runtime_event(
            "dataset_identity_failure",
            sink=sink,
            dataset=dataset.name,
            indexes=tuple(indexes),
            error_type=type(error).__name__,
            error=str(error)[:500],
        )
        return None


def _global_indexes(
    dataset: AuditedMapDataset, indexes: Sequence[int], sink: AuditSink | None
) -> tuple[int, ...] | None:
    if not indexes:
        return ()
    try:
        return tuple(dataset.global_index(index) for index in indexes)
    except BaseException as error:
        _best_effort_runtime_event(
            "dataset_identity_failure",
            sink=sink,
            dataset=dataset.name,
            indexes=tuple(indexes),
            error_type=type(error).__name__,
            error=str(error)[:500],
        )
        return None


def _unwrap_subset(dataset: Dataset[Any], index: int) -> tuple[Dataset[Any], int]:
    current, resolved = dataset, index
    while isinstance(current, Subset):
        resolved, current = current.indices[resolved], current.dataset
    return current, int(resolved)


def _unwrap_subset_many(
    dataset: Dataset[Any], indexes: Sequence[int]
) -> tuple[Dataset[Any], tuple[int, ...]]:
    current, resolved = dataset, tuple(indexes)
    while isinstance(current, Subset):
        resolved, current = (
            tuple(current.indices[index] for index in resolved),
            current.dataset,
        )
    return current, tuple(int(index) for index in resolved)


def _result_count(result: object) -> int:
    return (
        len(result)
        if isinstance(result, Sequence)
        and not isinstance(result, (str, bytes, bytearray))
        else 1
    )


def _reported_fields(
    fields: Mapping[str, object],
    **owned: object,
) -> dict[str, object]:
    merged = dict(fields)
    # These names belong to the audit call itself and cannot be forwarded via
    # ``**kwargs``. All remaining wrapper-owned fields win over reporter data.
    merged.pop("event", None)
    merged.pop("sink", None)
    merged.update(owned)
    return merged


def _mark_audit_stage(error: BaseException, stage: str) -> None:
    """Attach the failing wrapper stage for the enclosing fetch span.

    A few exception implementations use slots or otherwise reject arbitrary
    attributes. The original exception must still propagate, so the marker is
    best-effort and intentionally never masks the real failure.
    """

    try:
        setattr(error, "_anydataset_audit_stage", stage)
    except (AttributeError, TypeError):
        pass


def _process_context() -> dict[str, object]:
    worker = get_worker_info()
    rank, world_size = _env_int("RANK"), _env_int("WORLD_SIZE")
    if rank is None or world_size is None:
        try:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                rank = dist.get_rank() if rank is None else rank
                world_size = dist.get_world_size() if world_size is None else world_size
        except (RuntimeError, ValueError):
            pass
    local_rank = _env_int("LOCAL_RANK")
    local_world_size = _env_int("LOCAL_WORLD_SIZE")
    node_rank = _first_env_int(("NODE_RANK", "GROUP_RANK", "SLURM_NODEID"), 0)
    return {
        "hostname": _hostname,
        "run_id": _first_env(
            ("ANY_AUDIT_RUN_ID", "TORCHELASTIC_RUN_ID", "SLURM_JOB_ID", "JOB_ID")
        ),
        "rank": 0 if rank is None else rank,
        "world_size": 1 if world_size is None else world_size,
        "node_rank": node_rank,
        "local_rank": 0 if local_rank is None else local_rank,
        "local_world_size": 1 if local_world_size is None else local_world_size,
        "device": None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "worker": "main" if worker is None else worker.id,
        "worker_count": 1 if worker is None else worker.num_workers,
        "pid": os.getpid(),
    }


def _step_context() -> dict[str, object]:
    if get_worker_info() is not None:
        return {"step_hint": None}
    value = _audit_step
    if value is None:
        raw = os.environ.get(_AUDIT_STEP_ENV)
        try:
            value = None if raw is None else int(raw)
        except ValueError:
            value = None
    return {"step_hint": value}


def _env_int(name: str) -> int | None:
    try:
        return None if os.environ.get(name) is None else int(os.environ[name])
    except ValueError:
        return None


def _first_env(names: Sequence[str]) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value is not None and value.strip():
            return value.strip()
    return None


def _first_env_int(names: Sequence[str], default: int) -> int:
    value = _first_env(names)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _json_value(value: object) -> object:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_value(child) for key, child in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_value(child) for child in value]
    return str(value)


def _record_step(record: Mapping[str, object]) -> int | None:
    for name in ("global_step", "step_hint", "step"):
        value = record.get(name)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _read_records(path: Path) -> list[dict[str, object]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    records: list[dict[str, object]] = []
    for line in lines:
        try:
            value = json.loads(line)
        except (TypeError, ValueError):
            continue
        if isinstance(value, Mapping):
            records.append(dict(value))
    return records


def _bounded_records(
    records: Sequence[Mapping[str, object]], keep_steps: int, max_events: int
) -> list[dict[str, object]]:
    unique: dict[str, dict[str, object]] = {}
    for record in records:
        normalized = dict(record)
        key = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
        unique[key] = normalized
    ordered = sorted(
        unique.values(),
        key=lambda record: (
            record.get("time_ns") if isinstance(record.get("time_ns"), int) else 0,
            record.get("monotonic_ns")
            if isinstance(record.get("monotonic_ns"), int)
            else 0,
        ),
    )
    recent_steps = _recent_steps(ordered, keep_steps)
    if recent_steps:
        ordered = [
            record
            for record in ordered
            if (step := _record_step(record)) is None or step in recent_steps
        ]
    return ordered[-max_events:]


def _recent_steps(
    records: Reversible[Mapping[str, object]],
    keep_steps: int,
) -> set[int]:
    recent: set[int] = set()
    for record in reversed(records):
        step = _record_step(record)
        if step is None or step in recent:
            continue
        recent.add(step)
        if len(recent) >= keep_steps:
            break
    return recent


def _positive_int(value: int | None, env_name: str | None, default: int) -> int:
    if value is None:
        raw = None if env_name is None else os.environ.get(env_name)
        try:
            value = default if raw is None else int(raw)
        except (TypeError, ValueError):
            value = default
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{env_name} must be a positive integer.")
    return value


def _non_negative_float(value: float | None, env_name: str, default: float) -> float:
    if value is None:
        raw = os.environ.get(env_name)
        try:
            value = default if raw is None else float(raw)
        except (TypeError, ValueError):
            value = default
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{env_name} must be a non-negative number.")
    return float(value)


__all__ = [
    "AuditFields",
    "AuditSink",
    "AuditedCollate",
    "AuditedMapDataset",
    "BatchReporter",
    "JsonlAuditSink",
    "audit_close",
    "audit_collate",
    "audit_collective",
    "audit_dataset",
    "audit_directory",
    "audit_enabled",
    "audit_event",
    "audit_flush",
    "audit_flush_interval",
    "audit_keep_steps",
    "audit_worker_init",
    "set_audit_step",
]
