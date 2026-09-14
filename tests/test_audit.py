from __future__ import annotations

import json
import multiprocessing
import os
import stat
import time
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from unittest import mock

import pytest
from torch.utils.data import DataLoader, Dataset

import anydataset.dataset.audit as audit_module
from anydataset import AnyDataset, Source, Spec
from anydataset.dataset import AuditedMapDataset, JsonlAuditSink, MapStyleABC
from anydataset.dataset.audit import (
    AuditedCollate,
    AuditedDataLoader,
    _ChainedWorkerInit,
    _read_records,
)
from anydataset.dataset.batching import _BatchSampler


class _Rows(Dataset[int]):
    def __init__(self, rows: list[int]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> int:
        return self.rows[index]


class _BadIdentityRows(_Rows):
    def sample_id(self, index: int) -> str:
        del index
        raise RuntimeError("identity failed")


class _PlanDataset(MapStyleABC):
    def __init__(self, rows: list[int]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> int:
        return self.rows[index]


class _DirectRowsSource:
    def open(self, spec: Spec) -> Dataset[int]:
        del spec
        return _Rows([7])


class _RaisingAuditSink(audit_module.AuditSink):
    def __init__(self, *, fail_flush: bool = False) -> None:
        self.events: list[str] = []
        self.fail_flush = fail_flush

    def emit(self, event: str, **fields: object) -> None:
        del fields
        self.events.append(event)
        raise RuntimeError(f"audit sink failed at {event}")

    def flush(self) -> None:
        if self.fail_flush:
            raise RuntimeError("audit sink flush failed")


def _records(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="requires fork multiprocessing context",
)
def test_loader_rejects_fork_with_active_cost_producer_thread() -> None:
    release = Event()
    started = Event()

    def hold_producer_thread() -> None:
        started.set()
        release.wait(timeout=5.0)

    thread = Thread(
        target=hold_producer_thread,
        name="anydataset-cost-producer",
        daemon=True,
    )
    thread.start()
    try:
        assert started.wait(timeout=1.0)
        with pytest.raises(
            RuntimeError,
            match=r"forked worker processes.*active CostProducer.*spawn",
        ):
            AuditedDataLoader(
                _Rows([1]),
                batch_size=1,
                num_workers=1,
                multiprocessing_context="fork",
            )
    finally:
        release.set()
        thread.join(timeout=1.0)
    assert not thread.is_alive()


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="requires fork multiprocessing context",
)
def test_loader_rechecks_fork_safety_when_producer_starts_after_construction() -> None:
    loader = AuditedDataLoader(
        _Rows([1]),
        batch_size=1,
        num_workers=1,
        multiprocessing_context="fork",
    )
    release = Event()
    started = Event()

    def hold_producer_thread() -> None:
        started.set()
        release.wait(timeout=5.0)

    thread = Thread(
        target=hold_producer_thread,
        name="anydataset-cost-producer",
        daemon=True,
    )
    thread.start()
    try:
        assert started.wait(timeout=1.0)
        with pytest.raises(
            RuntimeError,
            match=r"forked worker processes.*active CostProducer.*spawn",
        ):
            iter(loader)
    finally:
        release.set()
        thread.join(timeout=1.0)
    assert not thread.is_alive()


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="requires fork multiprocessing context",
)
def test_loader_rejects_positional_num_workers_with_active_cost_producer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The guard also covers DataLoader's legacy positional signature."""

    monkeypatch.setattr(audit_module, "active_cost_producer_thread", lambda: True)
    with pytest.raises(
        RuntimeError,
        match=r"forked worker processes.*active CostProducer.*spawn",
    ):
        AuditedDataLoader(
            _Rows([1]),
            1,
            None,
            None,
            None,
            1,
            None,
            False,
            False,
            0,
            None,
            "fork",
        )


def test_fork_worker_creation_serializes_producer_startup() -> None:
    fork_entered = Event()
    release_fork = Event()
    producer_entered = Event()

    def hold_fork_window() -> None:
        with audit_module._dataloader_cost_producer_fork_guard(
            num_workers=1,
            multiprocessing_context="fork",
        ):
            fork_entered.set()
            release_fork.wait(timeout=5.0)

    def start_producer() -> None:
        with audit_module._cost_producer_start_guard():
            producer_entered.set()

    fork_thread = Thread(target=hold_fork_window)
    producer_thread = Thread(target=start_producer)
    with mock.patch.object(
        audit_module,
        "active_cost_producer_thread",
        return_value=False,
    ):
        fork_thread.start()
        assert fork_entered.wait(timeout=1.0)
        producer_thread.start()
        assert not producer_entered.wait(timeout=0.05)
        release_fork.set()
        fork_thread.join(timeout=1.0)
        producer_thread.join(timeout=1.0)

    assert not fork_thread.is_alive()
    assert not producer_thread.is_alive()
    assert producer_entered.is_set()


def test_fork_guard_does_not_treat_boolean_worker_count_as_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(audit_module, "active_cost_producer_thread", lambda: True)
    with pytest.raises(
        RuntimeError,
        match=r"forked worker processes.*active CostProducer.*spawn",
    ):
        audit_module.validate_dataloader_cost_producer_fork(
            num_workers=True,
            multiprocessing_context="fork",
        )


def test_jsonl_sink_schema_and_unique_step_pruning(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ANY_AUDIT_RUN_ID", "audit-test")
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("WORLD_SIZE", "4")
    sink = JsonlAuditSink(tmp_path, keep_steps=2, flush_interval=0)
    for step in (1, 2, 3):
        sink.emit("phase_start", global_step=step, operation_id=f"op-{step}")
        sink.emit("phase_done", global_step=step, operation_id=f"op-{step}")
    sink.close()

    path = tmp_path / "rank-2-worker-main.jsonl"
    records = _records(path)
    assert {record["global_step"] for record in records} == {2, 3}
    assert all(record["schema_version"] == 1 for record in records)
    assert all(record["component"] == "anydataset" for record in records)
    assert all(record["run_id"] == "audit-test" for record in records)
    assert all(record["rank"] == 2 and record["world_size"] == 4 for record in records)
    assert len(_read_records(path)) == len(records)


@pytest.mark.parametrize(
    ("umask", "expected_mode"),
    ((0o002, 0o664), (0o027, 0o640)),
)
def test_jsonl_sink_file_mode_respects_umask(
    tmp_path: Path,
    umask: int,
    expected_mode: int,
) -> None:
    audit_dir = tmp_path / "audit"
    previous_umask = os.umask(umask)
    try:
        sink = JsonlAuditSink(audit_dir, flush_interval=0)
        sink.emit("permission_probe")
        sink.close()
    finally:
        os.umask(previous_umask)

    path = audit_dir / "rank-0-worker-main.jsonl"
    assert stat.S_IMODE(path.stat().st_mode) == expected_mode


def test_jsonl_sink_memory_buffer_is_bounded(tmp_path: Path) -> None:
    sink = JsonlAuditSink(tmp_path, max_events=3, flush_interval=0)

    for index in range(5):
        sink.emit("buffered", sequence=index)

    assert sink._records.maxlen == 3
    assert len(sink._records) == 3
    assert [record["sequence"] for record in sink._records] == [2, 3, 4]
    sink.discard()


def test_jsonl_sink_preserves_structural_context_fields(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("ANY_AUDIT_RUN_ID", "context-run")
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("WORLD_SIZE", "4")
    sink = JsonlAuditSink(tmp_path, flush_interval=0)

    sink.emit(
        "phase_start",
        schema_version=99,
        component="caller",
        hostname="caller-host",
        run_id="caller-run",
        rank=99,
        world_size=99,
        node_rank=99,
        local_rank=99,
        local_world_size=99,
        device="caller-device",
        cuda_visible_devices="caller-cuda",
        worker="caller-worker",
        worker_count=99,
        pid=99,
        step_hint=99,
        custom_field="kept",
    )

    record = sink._records[-1]
    assert record["schema_version"] == 1
    assert record["component"] == "anydataset"
    assert record["event"] == "phase_start"
    assert record["hostname"] != "caller-host"
    assert record["run_id"] == "context-run"
    assert record["rank"] == 2
    assert record["world_size"] == 4
    assert record["node_rank"] == 0
    assert record["local_rank"] == 0
    assert record["local_world_size"] == 1
    assert record["device"] is None
    assert record["cuda_visible_devices"] != "caller-cuda"
    assert record["worker"] == "main"
    assert record["worker_count"] == 1
    assert record["pid"] != 99
    assert record["step_hint"] is None
    assert record["custom_field"] == "kept"
    sink.discard()


def test_loader_reporter_runs_once_and_cannot_break_fetch_span(tmp_path: Path) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)
    calls = 0

    def report(_batch: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        return {
            "event": "caller-event",
            "sink": "caller-sink",
            "dataloader": "caller-loader",
            "input_count": 999,
            "fetch_sequence": 999,
            "operation_id": "caller-operation",
            "execution_scope": "caller-scope",
            "blocks_train_loop": False,
            "latency_ms": -1.0,
            "custom_field": "kept",
        }

    loader = AuditedDataLoader(
        _Rows([1]),
        batch_size=1,
        num_workers=0,
        collate_fn=list,
        audit_name="reported-loader",
        audit_sink=sink,
        batch_report=report,
    )

    assert list(loader) == [[1]]
    sink.close()
    records = _records(tmp_path / "rank-0-worker-main.jsonl")
    collate_start = next(
        record for record in records if record["event"] == "collate_start"
    )
    collate_done = next(
        record for record in records if record["event"] == "collate_done"
    )
    fetch_start = next(
        record for record in records if record["event"] == "batch_fetch_start"
    )
    fetch_done = next(
        record for record in records if record["event"] == "batch_fetch_done"
    )
    assert collate_done["operation_id"] == collate_start["operation_id"]
    assert collate_done["dataloader"] == "reported-loader"
    assert collate_done["input_count"] == 1
    assert collate_done["execution_scope"] == "foreground"
    assert collate_done["blocks_train_loop"] is True
    assert "custom_field" not in collate_done
    assert fetch_done["operation_id"] == fetch_start["operation_id"]
    assert fetch_done["dataloader"] == "reported-loader"
    assert fetch_done["fetch_sequence"] == fetch_start["fetch_sequence"]
    assert fetch_done["execution_scope"] == "foreground"
    assert fetch_done["blocks_train_loop"] is True
    assert fetch_done["custom_field"] == "kept"
    assert calls == 1


def test_collate_reporter_fields_cannot_break_collate_span(tmp_path: Path) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)

    def report(_batch: object) -> dict[str, object]:
        return {
            "event": "caller-event",
            "sink": "caller-sink",
            "dataloader": "caller-loader",
            "input_count": 999,
            "operation_id": "caller-operation",
            "execution_scope": "caller-scope",
            "blocks_train_loop": False,
            "latency_ms": -1.0,
            "custom_field": "kept",
        }

    collate = AuditedCollate(
        list,
        name="reported-collate",
        sink=sink,
        batch_report=report,
    )

    assert collate([1]) == [1]
    start, done = sink._records
    assert start["event"] == "collate_start"
    assert done["event"] == "collate_done"
    assert done["operation_id"] == start["operation_id"]
    assert done["dataloader"] == "reported-collate"
    assert done["input_count"] == 1
    assert done["execution_scope"] == "foreground"
    assert done["blocks_train_loop"] is True
    assert done["custom_field"] == "kept"
    sink.discard()


def test_loader_keeps_batch_report_out_of_worker_collate(tmp_path: Path) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)

    def local_report(_batch: object) -> dict[str, object]:
        return {}

    loader = AuditedDataLoader(
        _Rows([1]),
        batch_size=1,
        num_workers=2,
        collate_fn=list,
        audit_sink=sink,
        batch_report=local_report,
    )

    assert isinstance(loader.collate_fn, AuditedCollate)
    assert loader.collate_fn.batch_report is None
    assert loader.batch_report is local_report
    sink.discard()


def test_jsonl_sink_after_fork_resets_bounded_buffer(tmp_path: Path) -> None:
    sink = JsonlAuditSink(tmp_path, max_events=3, flush_interval=0)
    sink.emit("before_fork", sequence=1)

    sink._after_fork()

    assert sink._records.maxlen == 3
    assert len(sink._records) == 0
    sink.discard()


def test_env_sink_initialization_is_thread_safe(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ANYDATASET_AUDIT_DIR", str(tmp_path))
    monkeypatch.setenv("ANYDATASET_AUDIT_FLUSH_INTERVAL", "0")
    audit_module.audit_close()
    ready = Event()
    release = Event()
    original = audit_module.JsonlAuditSink
    constructors = 0

    class PausingSink(original):
        def __init__(
            self,
            directory: str | Path,
            *args: object,
            **kwargs: object,
        ) -> None:
            nonlocal constructors
            constructors += 1
            if constructors == 1:
                ready.set()
                assert release.wait(timeout=5)
            super().__init__(directory, *args, **kwargs)

    monkeypatch.setattr(audit_module, "JsonlAuditSink", PausingSink)
    threads = [
        Thread(target=audit_module.audit_event, args=(f"thread_{index}",))
        for index in range(2)
    ]
    threads[0].start()
    assert ready.wait(timeout=5)
    threads[1].start()
    release.set()
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()
    audit_module.audit_close()

    records = _records(tmp_path / "rank-0-worker-main.jsonl")
    assert constructors == 1
    assert {record["event"] for record in records} == {"thread_0", "thread_1"}


def test_audited_loader_records_fetch_dataset_and_collate(tmp_path: Path) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)
    loader = AuditedDataLoader(
        _Rows([1, 2, 3]),
        batch_size=2,
        num_workers=0,
        collate_fn=list,
        audit_name="toy-loader",
        audit_sink=sink,
    )

    assert list(loader) == [[1, 2], [3]]
    sink.close()
    records = _records(tmp_path / "rank-0-worker-main.jsonl")
    events = [record["event"] for record in records]
    assert "batch_fetch_start" in events
    assert "batch_fetch_done" in events
    assert "dataset_read_start" in events
    assert "dataset_read_done" in events
    assert "collate_start" in events
    assert "collate_done" in events
    collate_start = next(
        record for record in records if record["event"] == "collate_start"
    )
    assert collate_start["execution_scope"] == "foreground"
    assert collate_start["blocks_train_loop"] is True
    starts = {
        record["operation_id"]
        for record in records
        if record["event"] == "batch_fetch_start"
    }
    terminal = {
        record["operation_id"]
        for record in records
        if record["event"] == "batch_fetch_done"
    }
    exhausted = {
        record["operation_id"]
        for record in records
        if record["event"] == "batch_fetch_exhausted"
    }
    assert starts == terminal | exhausted


def test_audited_loader_records_default_collate(tmp_path: Path) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)
    loader = AuditedDataLoader(
        _Rows([1, 2]),
        batch_size=2,
        num_workers=0,
        audit_name="default-collate-loader",
        audit_sink=sink,
    )

    batches = list(loader)
    assert len(batches) == 1
    assert batches[0].tolist() == [1, 2]
    sink.close()
    records = _records(tmp_path / "rank-0-worker-main.jsonl")
    assert [
        record["event"] for record in records if "collate" in str(record["event"])
    ] == [
        "collate_start",
        "collate_done",
    ]


def test_explicit_sink_records_raw_read_and_parse_as_distinct_spans(
    tmp_path: Path,
) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)
    dataset = AnyDataset(
        Spec(source=Source.HF, path="unused"),
        parse_fn=lambda row: row["value"],
    )
    dataset._dataset = [{"value": 7}]
    loader = AuditedDataLoader(
        dataset,
        batch_size=1,
        num_workers=0,
        collate_fn=list,
        audit_name="parsed-loader",
        audit_sink=sink,
    )

    assert list(loader) == [[7]]
    sink.close()

    records = _records(tmp_path / "rank-0-worker-main.jsonl")
    raw = [record for record in records if str(record["event"]).startswith("raw_read")]
    parsed = [record for record in records if str(record["event"]).startswith("parse")]
    assert [record["event"] for record in raw] == ["raw_read_start", "raw_read_done"]
    assert [record["event"] for record in parsed] == ["parse_start", "parse_done"]
    assert raw[0]["operation_id"] == raw[1]["operation_id"]
    assert parsed[0]["operation_id"] == parsed[1]["operation_id"]
    assert raw[0]["operation_id"] != parsed[0]["operation_id"]
    assert raw[0]["dataset_access_id"] == parsed[0]["dataset_access_id"]
    assert records.index(raw[1]) < records.index(parsed[0])
    assert all(record["execution_scope"] == "foreground" for record in (*raw, *parsed))
    assert all(record["blocks_train_loop"] is True for record in (*raw, *parsed))


def test_explicit_sink_captures_cold_prepare_during_identity_resolution(
    tmp_path: Path,
) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)
    dataset = AnyDataset(
        Spec(source=Source.HF, path="unused"),
        parse_fn=lambda row: row,
    )
    dataset._source = _DirectRowsSource()
    loader = AuditedDataLoader(
        dataset,
        batch_size=1,
        num_workers=0,
        collate_fn=list,
        audit_name="cold-loader",
        audit_sink=sink,
    )

    assert list(loader) == [[7]]
    sink.close()

    records = _records(tmp_path / "rank-0-worker-main.jsonl")
    prepare = [
        record
        for record in records
        if record["event"] in {"prepare_start", "prepare_done"}
    ]
    assert [record["event"] for record in prepare] == [
        "prepare_start",
        "prepare_done",
    ]
    assert prepare[0]["operation_id"] == prepare[1]["operation_id"]
    assert all(record["component"] == "anydataset" for record in prepare)


def test_prepare_source_resolution_failure_closes_span(
    tmp_path: Path,
    monkeypatch,
) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)
    dataset = AnyDataset(Spec(source=Source.HF, path="unused"))
    monkeypatch.setattr(
        "anydataset.dataset.source.registry.create_source",
        mock.Mock(side_effect=RuntimeError("source resolution failed")),
    )

    with (
        audit_module._use_audit_sink(sink),
        pytest.raises(RuntimeError, match="source resolution failed"),
    ):
        dataset.prepare()

    prepare = [
        record
        for record in sink._records
        if str(record["event"]).startswith("prepare_")
    ]
    assert [record["event"] for record in prepare] == [
        "prepare_start",
        "prepare_error",
    ]
    assert prepare[0]["operation_id"] == prepare[1]["operation_id"]
    assert prepare[1]["source"] == "hf"
    assert prepare[1]["error_type"] == "RuntimeError"
    assert prepare[1]["error"] == "source resolution failed"
    sink.discard()


@pytest.mark.parametrize("hook", ["collate", "batch_report", "wait_recorder"])
def test_explicit_sink_is_active_inside_loader_hooks(tmp_path: Path, hook: str) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)

    def report(_batch: object) -> dict[str, object]:
        audit_module.audit_event(f"{hook}_nested")
        return {}

    def wait(_batch: object, _elapsed: float) -> None:
        audit_module.audit_event(f"{hook}_nested")

    def collate(samples: object) -> object:
        audit_module.audit_event(f"{hook}_nested")
        return samples

    loader = AuditedDataLoader(
        _Rows([1]),
        batch_size=1,
        num_workers=0,
        collate_fn=collate if hook == "collate" else list,
        audit_name="hook-loader",
        audit_sink=sink,
        batch_report=report if hook == "batch_report" else None,
        wait_recorder=wait if hook == "wait_recorder" else None,
    )

    assert list(loader) == [[1]]
    nested = [record for record in sink._records if record["event"] == f"{hook}_nested"]
    assert len(nested) == 1
    sink.discard()


def test_collate_report_failure_closes_span(tmp_path: Path) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)
    reporter = mock.Mock(side_effect=RuntimeError("collate report failed"))
    collate = AuditedCollate(
        list,
        name="reported-collate",
        sink=sink,
        batch_report=reporter,
    )

    with pytest.raises(RuntimeError, match="collate report failed"):
        collate([1])

    records = list(sink._records)
    assert [record["event"] for record in records] == [
        "collate_start",
        "collate_error",
    ]
    assert records[0]["operation_id"] == records[1]["operation_id"]
    assert records[1]["stage"] == "batch_report"
    sink.discard()


@pytest.mark.parametrize("hook", ["batch_report", "wait_recorder"])
def test_fetch_hook_failure_closes_span(tmp_path: Path, hook: str) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)
    failing = mock.Mock(side_effect=RuntimeError(f"{hook} failed"))
    kwargs = {hook: failing}
    loader = AuditedDataLoader(
        _Rows([1]),
        batch_size=1,
        num_workers=0,
        collate_fn=list,
        audit_name="reported-loader",
        audit_sink=sink,
        **kwargs,
    )

    with pytest.raises(RuntimeError, match=f"{hook} failed"):
        next(iter(loader))

    records = [
        record
        for record in sink._records
        if str(record["event"]).startswith("batch_fetch")
    ]
    assert [record["event"] for record in records] == [
        "batch_fetch_start",
        "batch_fetch_error",
    ]
    assert records[0]["operation_id"] == records[1]["operation_id"]
    assert records[1]["stage"] == hook
    sink.discard()


def test_dataset_identity_failure_is_a_point_event(tmp_path: Path) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)
    dataset = AuditedMapDataset(_BadIdentityRows([1]), name="bad-id", sink=sink)

    assert dataset[0] == 1

    events = [record["event"] for record in sink._records]
    assert "dataset_identity_failure" in events
    assert "dataset_identity_error" not in events
    sink.discard()


def test_cost_row_falls_back_to_wrapped_row(tmp_path: Path) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)
    dataset = AuditedMapDataset(_Rows([7]), name="fallback", sink=sink)

    assert dataset.cost_row(0) == 7

    reads = [
        record
        for record in sink._records
        if record["event"] == "dataset_read_start" and record["operation"] == "cost_row"
    ]
    assert len(reads) == 1
    sink.discard()


def test_cost_row_prefers_wrapped_cost_row(tmp_path: Path) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)

    class _CheapRows(_Rows):
        def cost_row(self, index: int) -> int:
            return self.rows[index] + 100

    dataset = AuditedMapDataset(_CheapRows([7]), name="cheap", sink=sink)

    assert dataset.cost_row(0) == 107
    sink.discard()


def test_callable_cost_stages_are_audited(tmp_path: Path) -> None:
    class CostRows(_PlanDataset):
        def cost_row(self, index: int) -> int:
            return self.rows[index]

    def slow_cost(row: int) -> int:
        time.sleep(0.005)
        return row + 1

    sink = JsonlAuditSink(tmp_path, flush_interval=0)
    with pytest.warns(RuntimeWarning, match="execute synchronously"):
        sampler = _BatchSampler(
            CostRows([1, 2]),
            costs=slow_cost,
            max_batch_memory=5,
            sampler=None,
            shuffle=False,
            seed=0,
            epoch=0,
            audit_name="cost-stage-loader",
            audit_sink=sink,
        )
        assert list(sampler) == [[0, 1]]

    stage_events = [
        record
        for record in sink._records
        if record["event"] in {
            "cost_row_start",
            "cost_row_done",
            "cost_fn_start",
            "cost_fn_done",
        }
    ]
    assert [record["event"] for record in stage_events] == [
        "cost_row_start",
        "cost_row_done",
        "cost_fn_start",
        "cost_fn_done",
        "cost_row_start",
        "cost_row_done",
        "cost_fn_start",
        "cost_fn_done",
    ]
    assert all(record["timing_schema_version"] == 1 for record in stage_events)
    for start, done in zip(stage_events[::2], stage_events[1::2]):
        assert start["operation_id"] == done["operation_id"]
        assert done["latency_ms"] >= 0.0
    closed = next(
        record
        for record in sink._records
        if record["event"] == "planner_iterator_closed"
    )
    assert closed["planner_cost_row_ms"] > 0.0
    assert closed["planner_cost_fn_ms"] >= 0.01
    assert closed["dominant_stage"] == "cost_fn"
    sink.discard()


def test_dataset_read_error_reports_reader_latency(tmp_path: Path) -> None:
    class RaisingRows(_Rows):
        def __getitem__(self, index: int) -> int:
            del index
            raise RuntimeError("read failed")

    sink = JsonlAuditSink(tmp_path, flush_interval=0)
    dataset = AuditedMapDataset(RaisingRows([1]), name="error-timed", sink=sink)

    with pytest.raises(RuntimeError, match="read failed"):
        dataset[0]

    error = next(
        record
        for record in sink._records
        if record["event"] == "dataset_read_error"
    )
    assert error["reader_latency_ms"] > 0.0
    assert error["timing_schema_version"] == 1
    sink.discard()


def test_dataset_read_reports_identity_and_reader_timings(tmp_path: Path) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)
    dataset = AuditedMapDataset(_Rows([7]), name="timed", sink=sink)

    assert dataset[0] == 7

    done = next(
        record
        for record in sink._records
        if record["event"] == "dataset_read_done"
    )
    assert done["timing_schema_version"] == 1
    assert done["identity_latency_ms"] >= 0.0
    assert done["reader_latency_ms"] >= 0.0
    assert done["overhead_latency_ms"] >= 0.0
    assert done["latency_ms"] >= done["reader_latency_ms"]
    sink.discard()


def test_getitems_breakdown_emits_scalar_children(tmp_path: Path) -> None:
    class NativeRows(_Rows):
        def __getitems__(self, indexes: Sequence[int]) -> list[int]:
            raise AssertionError("debug breakdown should use scalar reads")

    sink = JsonlAuditSink(tmp_path, flush_interval=0)
    dataset = AuditedMapDataset(
        NativeRows([3, 4]),
        name="breakdown",
        sink=sink,
        getitems_breakdown=True,
    )

    assert dataset.__getitems__([0, 1]) == [3, 4]

    children = [
        record
        for record in sink._records
        if record["event"] == "dataset_read_done"
        and record["operation"] == "getitem"
    ]
    assert [record["indexes"] for record in children] == [[0], [1]]
    assert [record["item_position"] for record in children] == [0, 1]
    parent = next(
        record
        for record in sink._records
        if record["event"] == "dataset_read_done"
        and record["operation"] == "getitems"
    )
    assert all(record["parent_operation_id"] == parent["operation_id"] for record in children)
    sink.discard()


def test_audited_loader_records_worker_iterator_startup(tmp_path: Path) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)
    loader = AuditedDataLoader(
        _Rows([1]),
        batch_size=1,
        num_workers=2,
        persistent_workers=False,
        prefetch_factor=3,
        audit_name="worker-loader",
        audit_sink=sink,
    )

    with (
        mock.patch.object(DataLoader, "__iter__", return_value=iter(())),
        mock.patch(
            "anydataset.dataset.audit.time.perf_counter",
            side_effect=(1.0, 1.25),
        ),
    ):
        assert iter(loader) is not None

    records = list(sink._records)
    assert [record["event"] for record in records] == [
        "dataloader_iterator_start",
        "dataloader_iterator_done",
    ]
    start, done = records
    assert start["operation_id"] == done["operation_id"]
    assert done["latency_ms"] == 250.0
    assert done["num_workers"] == 2
    assert done["persistent_workers"] is False
    assert done["prefetch_factor"] == 3
    assert done["worker_start_method"] == (
        multiprocessing.get_context().get_start_method()
    )
    assert done["worker_restart_expected"] is True
    assert done["execution_scope"] == "foreground"
    assert done["blocks_train_loop"] is True
    sink.discard()


def test_audited_loader_records_iterator_startup_error(tmp_path: Path) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)
    loader = AuditedDataLoader(
        _Rows([1]),
        batch_size=1,
        num_workers=0,
        audit_name="worker-loader",
        audit_sink=sink,
    )

    with (
        mock.patch.object(
            DataLoader,
            "__iter__",
            side_effect=RuntimeError("worker startup failed"),
        ),
        mock.patch(
            "anydataset.dataset.audit.time.perf_counter",
            side_effect=(1.0, 1.1),
        ),
        pytest.raises(RuntimeError, match="worker startup failed"),
    ):
        iter(loader)

    records = list(sink._records)
    assert [record["event"] for record in records] == [
        "dataloader_iterator_start",
        "dataloader_iterator_error",
    ]
    assert records[0]["operation_id"] == records[1]["operation_id"]
    assert records[1]["error_type"] == "RuntimeError"
    assert records[1]["error"] == "worker startup failed"
    sink.discard()


def test_runtime_audit_sink_failure_does_not_change_loader_control_flow() -> None:
    """A rank-local diagnostic failure cannot skip sampler/loader work."""

    sink = _RaisingAuditSink()
    loader = AuditedDataLoader(
        _Rows([1]),
        batch_size=1,
        num_workers=0,
        audit_name="failing-audit-loader",
        audit_sink=sink,
    )

    batch = next(iter(loader))

    assert batch.tolist() == [1]
    assert "dataloader_iterator_start" in sink.events
    assert "batch_fetch_start" in sink.events
    assert "dataset_read_start" in sink.events
    assert "collate_start" in sink.events


def test_runtime_audit_failure_does_not_mask_batch_report_error() -> None:
    sink = _RaisingAuditSink(fail_flush=True)

    def fail_report(batch: object) -> dict[str, object]:
        del batch
        raise ValueError("batch report failed")

    loader = AuditedDataLoader(
        _Rows([1]),
        batch_size=1,
        num_workers=0,
        audit_name="failing-report-loader",
        audit_sink=sink,
        batch_report=fail_report,
    )

    with pytest.raises(ValueError, match="batch report failed"):
        next(iter(loader))


def test_dataset_read_operation_ids_are_unique_across_wrappers(tmp_path: Path) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)
    first = AuditedMapDataset(_Rows([1]), name="first", sink=sink)
    second = AuditedMapDataset(_Rows([2]), name="second", sink=sink)

    assert first[0] == 1
    assert second[0] == 2
    sink.close()

    records = _records(tmp_path / "rank-0-worker-main.jsonl")
    operation_ids = [
        record["operation_id"]
        for record in records
        if record["event"] == "dataset_read_start"
    ]
    assert len(operation_ids) == 2
    assert len(set(operation_ids)) == 2


def test_custom_worker_init_is_chained_to_explicit_sink(tmp_path: Path) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)
    called: list[int] = []

    def user_init(worker_id: int) -> None:
        called.append(worker_id)

    loader = AuditedDataLoader(
        _Rows([1]),
        batch_size=1,
        num_workers=1,
        collate_fn=list,
        audit_name="worker-loader",
        audit_sink=sink,
        worker_init_fn=user_init,
    )
    assert isinstance(loader.worker_init_fn, _ChainedWorkerInit)
    loader.worker_init_fn(7)  # type: ignore[union-attr]

    assert called == [7]
    assert list(sink._records)[-1]["event"] == "worker_init"
    assert list(sink._records)[-1]["worker_id"] == 7
    sink.discard()


def test_worker_init_registers_process_exit_flush(tmp_path: Path) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)
    worker = SimpleNamespace(id=3, num_workers=4)

    with mock.patch(
        "anydataset.dataset.audit.get_worker_info",
        return_value=worker,
    ):
        audit_module.audit_worker_init(3, sink=sink)

    key = (os.getpid(), id(sink))
    finalizer = audit_module._worker_sink_finalizers.pop(key)
    assert finalizer.still_active()
    finalizer()

    records = _records(tmp_path / "rank-0-worker-3.jsonl")
    assert [record["event"] for record in records] == ["worker_init"]


def test_collective_occurrence_tracker_has_bounded_retention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dynamic run/source names must not grow the process-global tracker."""

    occurrences: OrderedDict[tuple[str | None, str, str], tuple[object, int]] = (
        OrderedDict()
    )
    monkeypatch.setattr(audit_module, "_collective_occurrences", occurrences)
    monkeypatch.setattr(audit_module, "_collective_occurrence_evicted_count", 0)
    monkeypatch.setattr(
        audit_module,
        "_collective_occurrence_truncation_logged",
        False,
    )

    limit = audit_module._MAX_COLLECTIVE_OCCURRENCES
    for index in range(limit + 17):
        audit_module._next_collective_occurrence(
            f"name-{index}",
            "dynamic-source",
            0,
            f"run-{index}",
        )

    assert len(occurrences) == limit
    assert audit_module._collective_occurrence_evicted_count == 17
    assert ("run-0", "name-0", "dynamic-source") not in occurrences
    assert (f"run-{limit + 16}", f"name-{limit + 16}", "dynamic-source") in occurrences


def test_cost_planner_records_closed_batch_spans(tmp_path: Path) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)
    sampler = _BatchSampler(
        _PlanDataset([1, 2, 3]),
        costs=None,
        max_batch_memory=2,
        sampler=None,
        shuffle=False,
        seed=0,
        epoch=4,
        audit_name="planner-loader",
        audit_sink=sink,
    )

    assert list(sampler) == [[0, 1], [2]]
    sink.close()
    records = _records(tmp_path / "rank-0-worker-main.jsonl")
    planner_events = [
        record for record in records if str(record["event"]).startswith("planner_")
    ]
    assert [record["event"] for record in planner_events] == [
        "planner_iterator_opened",
        "planner_batch_start",
        "planner_batch_done",
        "planner_batch_start",
        "planner_batch_done",
        "planner_batch_start",
        "planner_batch_done",
        "planner_iterator_closed",
    ]
    starts = {
        record["operation_id"]
        for record in planner_events
        if record["event"] == "planner_batch_start"
    }
    terminals = {
        record["operation_id"]
        for record in planner_events
        if record["event"] in {"planner_batch_done", "planner_batch_error"}
    }
    assert starts == terminals
    closed = planner_events[-1]
    assert closed["status"] == "exhausted"
    assert closed["reason"] == "source_exhausted"
    assert closed["planned_batches"] == 2
    assert closed["planned_samples"] == 3
    assert closed["planner_summary_schema_version"] == 1
    assert closed["planner_ready_operations"] == 2
    assert closed["planner_total_ms"] >= closed["planner_compute_ms"]
    assert 0.0 <= closed["planner_wait_fraction"] <= 1.0
    assert 0.0 <= closed["planner_compute_fraction"] <= 1.0


def test_cost_planner_audits_unbounded_iterable_cost_retention() -> None:
    class Sink(audit_module.AuditSink):
        def __init__(self) -> None:
            self.records: list[dict[str, object]] = []

        def emit(self, event: str, **fields: object) -> None:
            self.records.append({"event": event, **fields})

    sink = Sink()
    sampler = _BatchSampler(
        _PlanDataset([1, 2]),
        costs=iter((1, 1)),
        max_batch_memory=1,
        sampler=None,
        shuffle=False,
        seed=0,
        epoch=0,
        audit_sink=sink,
    )

    assert list(sampler) == [[0], [1]]

    opened = next(
        record
        for record in sink.records
        if record["event"] == "planner_iterator_opened"
    )
    assert opened["cost_cache_kind"] == "one_pass_iterable"
    assert opened["cost_cache_retention_bounded"] is True
    assert opened["disk_retention_bounded"] is False
    assert opened["memory_retention_bounded"] is True
    assert opened["retained_cost_limit"] == 2


def test_cost_planner_iteration_ids_are_unique_for_same_epoch(tmp_path: Path) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)
    sampler = _BatchSampler(
        _PlanDataset([1]),
        costs=None,
        max_batch_memory=1,
        sampler=None,
        shuffle=False,
        seed=0,
        epoch=4,
        audit_name="planner-loader",
        audit_sink=sink,
    )

    assert list(sampler) == [[0]]
    assert list(sampler) == [[0]]
    sink.close()

    records = _records(tmp_path / "rank-0-worker-main.jsonl")
    opened = [
        record for record in records if record["event"] == "planner_iterator_opened"
    ]
    assert [record["iteration"] for record in opened] == [0, 1]
    assert len({record["operation_id"] for record in opened}) == 2


def test_cost_planner_closes_batch_span_before_consumer_runs(tmp_path: Path) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)
    sampler = _BatchSampler(
        _PlanDataset([1, 2]),
        costs=None,
        max_batch_memory=1,
        sampler=None,
        shuffle=False,
        seed=0,
        epoch=0,
        audit_name="planner-loader",
        audit_sink=sink,
    )
    iterator = iter(sampler)

    assert next(iterator) == [0]
    current = list(sink._records)
    assert [
        record["event"]
        for record in current
        if record["event"] in {"planner_batch_start", "planner_batch_done"}
    ] == ["planner_batch_start", "planner_batch_done"]

    iterator.close()
    closed = [
        record
        for record in sink._records
        if record["event"] == "planner_iterator_closed"
    ]
    assert len(closed) == 1
    assert closed[0]["status"] == "cancelled"
    assert closed[0]["reason"] == "consumer_closed"
    assert closed[0]["execution_scope"] == "metadata"
    assert closed[0]["blocks_train_loop"] is False
    starts = {
        record["operation_id"]
        for record in sink._records
        if record["event"] == "planner_batch_start"
    }
    terminals = {
        record["operation_id"]
        for record in sink._records
        if record["event"] in {"planner_batch_done", "planner_batch_error"}
    }
    assert starts == terminals
    sink.discard()


def test_cost_planner_reports_wait_and_compute_split(tmp_path: Path) -> None:
    class Reader:
        def wait_for(self, indexes, *, timeout=None):
            del timeout
            time.sleep(0.002)
            return {index: 1 for index in indexes}

        def get(self, index: int, *, timeout=None) -> int:
            del timeout
            return index + 1

    sink = JsonlAuditSink(tmp_path, flush_interval=0)
    sampler = _BatchSampler(
        _PlanDataset([1, 2]),
        costs=Reader(),
        max_batch_memory=2,
        sampler=None,
        shuffle=False,
        seed=0,
        epoch=0,
        audit_name="planner-wait-loader",
        audit_sink=sink,
    )

    assert list(sampler) == [[0, 1]]
    closed = next(
        record
        for record in sink._records
        if record["event"] == "planner_iterator_closed"
    )
    ready = next(
        record
        for record in sink._records
        if record["event"] == "planner_batch_done"
        and record["status"] == "ready"
    )
    assert ready["planner_wait_ms"] > 0.0
    assert ready["planner_sync_ms"] == 0.0
    assert ready["planner_compute_ms"] >= 0.0
    assert closed["planner_wait_ms"] > 0.0
    assert closed["planner_sync_ms"] == 0.0
    assert closed["planner_compute_ms"] >= 0.0
    assert closed["planner_wait_fraction"] > 0.0
    assert closed["planner_sync_fraction"] == 0.0
    assert closed["dominant_stage"] == "cost_wait"
    sink.discard()


def test_cost_planner_observer_failure_closes_error_span(tmp_path: Path) -> None:
    sink = JsonlAuditSink(tmp_path, flush_interval=0)

    def fail_observer(*_args: object) -> None:
        raise RuntimeError("observer failed")

    sampler = _BatchSampler(
        _PlanDataset([1]),
        costs=None,
        max_batch_memory=1,
        sampler=None,
        shuffle=False,
        seed=0,
        epoch=0,
        plan_observer=fail_observer,
        audit_name="planner-loader",
        audit_sink=sink,
    )

    with pytest.raises(RuntimeError, match="observer failed"):
        next(iter(sampler))

    records = [
        record
        for record in sink._records
        if str(record["event"]).startswith("planner_")
    ]
    assert [record["event"] for record in records] == [
        "planner_iterator_opened",
        "planner_batch_start",
        "planner_batch_error",
        "planner_iterator_closed",
    ]
    assert records[1]["operation_id"] == records[2]["operation_id"]
    assert records[2]["error_type"] == "RuntimeError"
    assert records[3]["status"] == "error"
    sink.discard()
