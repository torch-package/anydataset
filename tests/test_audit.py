from __future__ import annotations

import json
from pathlib import Path

from torch.utils.data import Dataset

from anydataset.dataset import (
    JsonlAuditSink,
    MapStyleABC,
)
from anydataset.dataset.audit import AuditedDataLoader, _ChainedWorkerInit, _read_records
from anydataset.dataset.batching import _BatchSampler


class _Rows(Dataset[int]):
    def __init__(self, rows: list[int]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> int:
        return self.rows[index]


class _PlanDataset(MapStyleABC):
    def __init__(self, rows: list[int]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> int:
        return self.rows[index]


def _records(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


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


def test_cost_planner_records_start_and_done(tmp_path: Path) -> None:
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
        record
        for record in records
        if record["event"] in {"planner_start", "planner_done"}
    ]
    assert [record["event"] for record in planner_events] == [
        "planner_start",
        "planner_done",
    ]
    assert planner_events[0]["operation_id"] == planner_events[1]["operation_id"]
    assert planner_events[1]["planned_batches"] == 2
    assert planner_events[1]["planned_samples"] == 3
