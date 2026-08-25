"""Opt-in sample and DataLoader access auditing.

This module records transport facts (rank, worker, index, sample identity,
latency, and exceptions) without depending on Lightning or task-specific
batch types. Applications may provide a compact batch reporter.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar

from torch.utils.data import DataLoader, Dataset, IterableDataset, Subset, get_worker_info

_AUDIT_DIR_ENV = "ANYDATASET_AUDIT_DIR"
_AUDIT_STEP_ENV = "ANYDATASET_AUDIT_STEP"
_T = TypeVar("_T")
AuditFields = Mapping[str, object]
BatchReporter = Callable[[object], AuditFields]


def audit_enabled() -> bool:
    return audit_directory() is not None


def audit_directory() -> Path | None:
    value = os.environ.get(_AUDIT_DIR_ENV)
    if value is None or not value.strip():
        return None
    return Path(value).expanduser()


def set_audit_step(step: int) -> None:
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("audit step must be a non-negative integer.")
    os.environ[_AUDIT_STEP_ENV] = str(step)


class AuditSink:
    """Structural sink used by dataset and loader wrappers."""

    def emit(self, event: str, **fields: object) -> None:
        raise NotImplementedError


class JsonlAuditSink(AuditSink):
    """Append flushed, rank/worker-sharded JSONL audit events."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory).expanduser()
        if not str(self.directory):
            raise ValueError("audit directory must not be empty.")

    def emit(self, event: str, **fields: object) -> None:
        if not isinstance(event, str) or not event:
            raise ValueError("audit event must be a non-empty string.")
        context = _process_context()
        rank = fields.get("rank", context["rank"])
        world_size = fields.get("world_size", context["world_size"])
        record: dict[str, object] = {
            "event": event,
            "time_ns": time.time_ns(),
            "monotonic_ns": time.monotonic_ns(),
            **{**context, "rank": rank, "world_size": world_size},
            **_step_context(),
        }
        record.update(
            {name: _json_value(value) for name, value in fields.items() if value is not None}
        )
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / f"rank-{rank}-worker-{context['worker']}.jsonl"
            payload = (
                json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
            ).encode("utf-8")
            descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            try:
                view = memoryview(payload)
                while view:
                    view = view[os.write(descriptor, view) :]
            finally:
                os.close(descriptor)
        except (OSError, TypeError, ValueError):
            return


def _env_sink() -> AuditSink | None:
    directory = audit_directory()
    return None if directory is None else JsonlAuditSink(directory)


def audit_event(event: str, *, sink: AuditSink | None = None, **fields: object) -> None:
    actual = sink if sink is not None else _env_sink()
    if actual is not None:
        actual.emit(event, **fields)


class AuditedMapDataset(Dataset[Any]):
    """Dataset wrapper observing item access and costs."""

    def __init__(self, dataset: Dataset[Any], *, name: str, sink: AuditSink | None = None) -> None:
        if not isinstance(dataset, Dataset):
            raise TypeError("audited datasets must wrap a torch Dataset.")
        if not isinstance(name, str) or not name:
            raise ValueError("audited dataset name must be a non-empty string.")
        self.dataset, self.name, self.sink = dataset, name, sink

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Any:
        return self._read("getitem", (index,), lambda: self.dataset[index])

    def __getitems__(self, indexes: Sequence[int]) -> list[Any]:
        values = tuple(indexes)
        method = getattr(self.dataset, "__getitems__", None)
        if callable(method):
            def reader() -> list[Any]:
                return list(method(list(values)))
        else:
            def reader() -> list[Any]:
                return [self.dataset[index] for index in values]
        return self._read("getitems", values, reader)

    def cost_row(self, index: int) -> Any:
        method = getattr(self.dataset, "cost_row", None)
        reader = (lambda: method(index)) if callable(method) else (lambda: self.dataset[index])
        return self._read("cost_row", (index,), reader)

    def sample_id(self, index: int) -> str:
        dataset, resolved = _unwrap_subset(self.dataset, index)
        method = getattr(dataset, "sample_id", None)
        if not callable(method):
            return f"index:{index}"
        value = method(resolved)
        if not isinstance(value, str) or not value:
            raise ValueError("audited dataset sample_id() must return a non-empty string.")
        return value

    def sample_ids(self, indexes: Sequence[int]) -> tuple[str, ...]:
        dataset, resolved = _unwrap_subset_many(self.dataset, indexes)
        method = getattr(dataset, "sample_ids", None)
        values = tuple(method(resolved)) if callable(method) else tuple(self.sample_id(index) for index in indexes)
        if any(not isinstance(value, str) or not value for value in values):
            raise ValueError("audited dataset sample_ids() must return non-empty strings.")
        return values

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

    def _read(self, operation: str, indexes: Sequence[int], reader: Callable[[], _T]) -> _T:
        values = tuple(int(index) for index in indexes)
        started = time.perf_counter_ns()
        self._emit("dataset_read_start", dataset=self.name, operation=operation, indexes=values)
        sample_ids = _sample_ids(self, values, self.sink)
        global_indexes = _global_indexes(self, values, self.sink)
        try:
            result = reader()
        except BaseException as error:
            self._emit("dataset_read_error", dataset=self.name, operation=operation, indexes=values, global_indexes=global_indexes, sample_ids=sample_ids, latency_ms=(time.perf_counter_ns() - started) / 1_000_000.0, error_type=type(error).__name__, error=str(error)[:500])
            raise
        self._emit("dataset_read_done", dataset=self.name, operation=operation, indexes=values, global_indexes=global_indexes, sample_ids=sample_ids, latency_ms=(time.perf_counter_ns() - started) / 1_000_000.0, result_count=_result_count(result))
        return result

    def _emit(self, event: str, **fields: object) -> None:
        audit_event(event, sink=self.sink, **fields)


class AuditedCollate:
    def __init__(self, collate: Callable[[Any], Any], *, name: str, sink: AuditSink | None = None, batch_report: BatchReporter | None = None) -> None:
        if not callable(collate):
            raise TypeError("audited collate must be callable.")
        if not isinstance(name, str) or not name:
            raise ValueError("audited collate name must be a non-empty string.")
        self.collate, self.name, self.sink, self.batch_report = collate, name, sink, batch_report

    def __call__(self, samples: Any) -> Any:
        started = time.perf_counter_ns()
        input_count = len(samples) if isinstance(samples, Sequence) else None
        audit_event("collate_start", sink=self.sink, dataloader=self.name, input_count=input_count)
        try:
            batch = self.collate(samples)
        except BaseException as error:
            audit_event("collate_error", sink=self.sink, dataloader=self.name, input_count=input_count, latency_ms=(time.perf_counter_ns() - started) / 1_000_000.0, error_type=type(error).__name__, error=str(error)[:500])
            raise
        fields = {} if self.batch_report is None else dict(self.batch_report(batch))
        audit_event("collate_done", sink=self.sink, dataloader=self.name, input_count=input_count, latency_ms=(time.perf_counter_ns() - started) / 1_000_000.0, **fields)
        return batch


class _TimedIterator:
    def __init__(self, iterator: Any, *, name: str | None, sink: AuditSink | None, batch_report: BatchReporter | None, wait_recorder: Callable[[object, float], None] | None) -> None:
        self.iterator, self.name, self.sink, self.batch_report, self.wait_recorder = (
            iterator, name, sink, batch_report, wait_recorder
        )

    def __iter__(self) -> _TimedIterator:
        return self

    def __next__(self) -> Any:
        started = time.perf_counter()
        audit_event("batch_fetch_start", sink=self.sink, dataloader=self.name)
        try:
            batch = next(self.iterator)
        except StopIteration:
            audit_event("batch_fetch_exhausted", sink=self.sink, dataloader=self.name, latency_ms=0.0)
            raise
        except BaseException as error:
            audit_event("batch_fetch_error", sink=self.sink, dataloader=self.name, latency_ms=(time.perf_counter() - started) * 1000.0, error_type=type(error).__name__, error=str(error)[:500])
            raise
        finished = time.perf_counter()
        elapsed = finished - started
        if self.wait_recorder is not None:
            self.wait_recorder(batch, elapsed)
        fields = {} if self.batch_report is None else dict(self.batch_report(batch))
        audit_event("batch_fetch_done", sink=self.sink, dataloader=self.name, latency_ms=elapsed * 1000.0, **fields)
        return batch


class AuditedDataLoader(DataLoader[Any]):
    """PyTorch DataLoader with consumer-side wait and worker markers."""

    def __init__(self, *args: Any, audit_name: str | None = None, audit_sink: AuditSink | None = None, batch_report: BatchReporter | None = None, wait_recorder: Callable[[object, float], None] | None = None, **kwargs: Any) -> None:
        if (audit_enabled() or audit_sink is not None) and kwargs.get("num_workers", 0) > 0 and kwargs.get("worker_init_fn") is None:
            kwargs["worker_init_fn"] = audit_worker_init
        self.audit_name, self.audit_sink, self.batch_report, self.wait_recorder = audit_name, audit_sink, batch_report, wait_recorder
        super().__init__(*args, **kwargs)

    def __iter__(self) -> Any:
        if (
            not audit_enabled()
            and self.audit_sink is None
            and self.batch_report is None
            and self.wait_recorder is None
        ):
            return super().__iter__()
        return _TimedIterator(super().__iter__(), name=self.audit_name, sink=self.audit_sink, batch_report=self.batch_report, wait_recorder=self.wait_recorder)


def audit_dataset(dataset: object, *, name: str, sink: AuditSink | None = None) -> object:
    if not audit_enabled() and sink is None:
        return dataset
    if isinstance(dataset, (AuditedMapDataset, IterableDataset)) or not isinstance(dataset, Dataset):
        return dataset
    return AuditedMapDataset(dataset, name=name, sink=sink)


def audit_collate(collate: Callable[[Any], Any], *, name: str, sink: AuditSink | None = None, batch_report: BatchReporter | None = None) -> Callable[[Any], Any]:
    if not audit_enabled() and sink is None:
        return collate
    if isinstance(collate, AuditedCollate):
        return collate
    return AuditedCollate(collate, name=name, sink=sink, batch_report=batch_report)


def audit_worker_init(worker_id: int) -> None:
    audit_event("worker_init", worker_id=worker_id)


def _sample_ids(dataset: AuditedMapDataset, indexes: Sequence[int], sink: AuditSink | None) -> tuple[str, ...] | None:
    if not indexes:
        return ()
    try:
        return dataset.sample_ids(indexes)
    except BaseException as error:
        audit_event("dataset_identity_error", sink=sink, dataset=dataset.name, indexes=tuple(indexes), error_type=type(error).__name__, error=str(error)[:500])
        return None


def _global_indexes(dataset: AuditedMapDataset, indexes: Sequence[int], sink: AuditSink | None) -> tuple[int, ...] | None:
    if not indexes:
        return ()
    try:
        return tuple(dataset.global_index(index) for index in indexes)
    except BaseException as error:
        audit_event("dataset_identity_error", sink=sink, dataset=dataset.name, indexes=tuple(indexes), error_type=type(error).__name__, error=str(error)[:500])
        return None


def _unwrap_subset(dataset: Dataset[Any], index: int) -> tuple[Dataset[Any], int]:
    current, resolved = dataset, index
    while isinstance(current, Subset):
        resolved, current = current.indices[resolved], current.dataset
    return current, int(resolved)


def _unwrap_subset_many(dataset: Dataset[Any], indexes: Sequence[int]) -> tuple[Dataset[Any], tuple[int, ...]]:
    current, resolved = dataset, tuple(indexes)
    while isinstance(current, Subset):
        resolved, current = tuple(current.indices[index] for index in resolved), current.dataset
    return current, tuple(int(index) for index in resolved)


def _result_count(result: object) -> int:
    return len(result) if isinstance(result, Sequence) and not isinstance(result, (str, bytes, bytearray)) else 1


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
    return {"rank": 0 if rank is None else rank, "world_size": 1 if world_size is None else world_size, "worker": "main" if worker is None else worker.id, "worker_count": 1 if worker is None else worker.num_workers, "pid": os.getpid()}


def _step_context() -> dict[str, object]:
    if get_worker_info() is not None:
        return {"step_hint": None}
    value = os.environ.get(_AUDIT_STEP_ENV)
    if value is None:
        value = os.environ.get("ANYTRAIN_AUDIT_STEP")
    try:
        return {"step_hint": None if value is None else int(value)}
    except ValueError:
        return {"step_hint": None}


def _env_int(name: str) -> int | None:
    try:
        return None if os.environ.get(name) is None else int(os.environ[name])
    except ValueError:
        return None


def _json_value(value: object) -> object:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_value(child) for key, child in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_value(child) for child in value]
    return str(value)


__all__ = ["AuditFields", "AuditSink", "AuditedCollate", "AuditedDataLoader", "AuditedMapDataset", "BatchReporter", "JsonlAuditSink", "audit_collate", "audit_dataset", "audit_directory", "audit_enabled", "audit_event", "audit_worker_init", "set_audit_step"]
