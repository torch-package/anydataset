from __future__ import annotations

import json
import threading

import pytest

from anydataset import (
    StreamingCostAdapter,
    StreamingCostFailure,
    StreamingQueueFull,
    StreamingSampleExpired,
)
from anydataset.dataset.cost.backend import DurableCostBackend
from anydataset.dataset.cost.types import CostIdentity, CostManifestMismatch
from anydataset._runtime.logging import use_run_logs_dir


def test_streaming_window_is_pseudo_map_style_and_pins_rows() -> None:
    adapter = StreamingCostAdapter(lambda row: len(row), max_entries=2)
    first = adapter.append("first", "aa")
    second = adapter.append("second", "bbb")

    with adapter.window() as window:
        assert len(window) == 2
        assert window[0] == "aa"
        assert window.sample_id(1) == "second"
        assert window.global_index(0) == first
        assert window.get(1) == 3
        assert window.cost_for(0, priority=3) == 2
        with pytest.raises(StreamingQueueFull):
            adapter.append("third", "cccc", timeout=0)

    assert adapter.get(second) == 3
    adapter.close()


def test_append_many_preserves_chunk_order_and_priority() -> None:
    adapter = StreamingCostAdapter(lambda row: row, max_entries=8)
    indexes = adapter.append_many(
        ((f"sample-{index}", index + 1) for index in range(3)),
        priority=2,
    )
    assert indexes == (0, 1, 2)
    assert adapter.wait_for(indexes, timeout=2) == {0: 1, 1: 2, 2: 3}
    assert adapter.demand_many(indexes, priority=3) == {0: 1, 1: 2, 2: 3}
    adapter.close()


def test_streaming_queue_explicitly_reports_expired_rows() -> None:
    adapter = StreamingCostAdapter(lambda row: row, max_entries=2)
    first = adapter.append("first", 1)
    adapter.append("second", 2)
    assert adapter.get(first) == 1
    adapter.append("third", 3, timeout=0)

    with pytest.raises(StreamingSampleExpired):
        adapter.get(first)
    with pytest.raises(StreamingSampleExpired, match="first"):
        adapter.get_by_id("first")
    assert adapter.status().evicted == 1
    adapter.close()


def test_priority_and_aging_schedule_pending_rows() -> None:
    started = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    def cost(row: str) -> int:
        calls.append(row)
        if row == "seed":
            started.set()
            assert release.wait(2)
        return len(row)

    adapter = StreamingCostAdapter(cost, aging_interval=0.01, max_entries=8)
    adapter.append("seed", "seed")
    assert started.wait(2)
    old = adapter.append("old", "old", priority=0)
    high = adapter.append("high", "high", priority=10)
    release.set()

    assert adapter.get(high, timeout=2) == 4
    assert adapter.get(old, timeout=2) == 3
    assert calls[:3] == ["seed", "high", "old"]
    adapter.close()


def test_cost_store_reuses_cost_after_a_row_was_evicted() -> None:
    class Store:
        def __init__(self) -> None:
            self.values: dict[str, int] = {}

        def get_cost(self, sample_id: str) -> int | None:
            return self.values.get(sample_id)

        def put_cost(self, sample_id: str, cost: int) -> None:
            self.values[sample_id] = cost

    store = Store()
    adapter = StreamingCostAdapter(lambda row: row, max_entries=1, cost_store=store)
    first = adapter.append("stable", 7)
    assert adapter.get(first) == 7
    adapter.append("other", 8, timeout=0)
    with pytest.raises(StreamingSampleExpired):
        adapter.get(first)
    assert adapter.get_by_id("stable") == 7

    restored = adapter.append("stable", 7)
    assert adapter.get(restored) == 7
    assert adapter.status().pending == 0
    adapter.close()


def test_streaming_backend_records_reload_history_and_runtime_telemetry(
    tmp_path,
) -> None:
    identity = CostIdentity(signature="fixture", dataset_revision="v1")
    backend = DurableCostBackend(tmp_path / "costs", identity)
    logs = tmp_path / "logs"
    with use_run_logs_dir(logs):
        adapter = StreamingCostAdapter(
            lambda row: row,
            max_entries=1,
            cost_backend=backend,
            telemetry_interval=0,
        )
        first = adapter.append("stable", 7)
        assert adapter.get(first, timeout=2) == 7
        other = adapter.append("other", 8)
        assert adapter.get(other, timeout=2) == 8
        restored = adapter.append("stable", 7)
        assert adapter.get(restored, timeout=2) == 7
        adapter.close()

    backend.close()
    reopened = DurableCostBackend(tmp_path / "costs", identity)
    history = reopened.get_access_history("stable")
    assert history is not None
    assert history.access_count == 2
    assert history.reload_count == 1
    assert history.cache_hits == 1
    assert history.cache_misses == 1
    assert history.last_source_index == restored

    events = [
        json.loads(line) for line in (logs / "events.jsonl").read_text().splitlines()
    ]
    summaries = [
        event for event in events if event["event"] == "streaming_cost_summary"
    ]
    assert summaries
    fields = summaries[-1]["fields"]
    assert fields["final"] is True
    assert fields["cache_enabled"] is True
    assert fields["cache_hit"] is False  # final event has no new append
    assert fields["cache_hits"] == 1
    assert fields["cache_misses"] == 2
    assert fields["reloads"] == 1
    assert fields["reload_sample_ids"] == []
    assert fields["append_samples_per_second"] > 0
    assert fields["compute_samples_per_second"] > 0
    assert fields["wait_seconds"] >= 0
    reopened.close()


def test_access_history_quota_failure_does_not_break_cost_truth(tmp_path) -> None:
    identity = CostIdentity(signature="fixture", dataset_revision="v1")
    backend = DurableCostBackend(tmp_path / "costs", identity, max_bytes=21_560)
    adapter = StreamingCostAdapter(
        lambda row: row,
        max_entries=1,
        cost_backend=backend,
        telemetry_interval=0,
    )
    index = adapter.append("stable", 7)
    assert adapter.get(index, timeout=2) == 7
    assert backend.get_cost("stable") == 7
    assert backend.get_access_history("stable") is None
    adapter.close()
    backend.close()


def test_manifest_backend_batches_and_reopens_by_stable_id(tmp_path) -> None:
    identity = CostIdentity(
        signature="emilia-length",
        dataset_revision="fixture-v1",
        cost_fn_version="length-v2",
    )
    root = tmp_path / "costs"
    backend = DurableCostBackend(root, identity)
    adapter = StreamingCostAdapter(
        lambda row: row,
        max_entries=2,
        cost_backend=backend,
        publish_batch_size=2,
    )
    indexes = adapter.append_many((("stable-a", 5), ("stable-b", 6)))
    assert adapter.wait_for(indexes, timeout=2) == {0: 5, 1: 6}
    adapter.close()
    backend.close()

    reopened = DurableCostBackend(root, identity)
    assert reopened.get_costs(("stable-a", "stable-b")) == {
        "stable-a": 5,
        "stable-b": 6,
    }
    reopened.close()


def test_manifest_backend_rejects_finite_scope_and_provisional_ids(tmp_path) -> None:
    finite = CostIdentity(
        signature="fixture",
        rank_id=0,
        world_size=1,
        scope_digest="finite-scope",
    )
    with pytest.raises(CostManifestMismatch):
        DurableCostBackend(tmp_path / "finite", finite)

    identity = CostIdentity(signature="fixture", dataset_revision="v1")
    backend = DurableCostBackend(tmp_path / "stream", identity)
    with pytest.raises(ValueError, match="stable ID"):
        backend.put_cost("pos:7", 3)
    backend.close()


def test_streaming_backend_persists_sticky_failure_and_rejects_identity_reuse(
    tmp_path,
) -> None:
    identity = CostIdentity(
        signature="fixture",
        dataset_revision="v1",
        cost_fn_version="length-v1",
    )
    root = tmp_path / "costs"
    backend = DurableCostBackend(root, identity)

    def failing(_row: object) -> int:
        raise RuntimeError("decode failed")

    adapter = StreamingCostAdapter(failing, max_entries=1, cost_backend=backend)
    index = adapter.append("stable-failure", object())
    with pytest.raises(StreamingCostFailure, match="decode failed"):
        adapter.get(index, timeout=2)
    failure = backend.get_failure("stable-failure")
    assert failure is not None
    assert failure.stage == "cost_fn"
    adapter.close()
    backend.close()

    changed = CostIdentity(
        signature="fixture",
        dataset_revision="v1",
        cost_fn_version="length-v2",
    )
    with pytest.raises(CostManifestMismatch):
        DurableCostBackend(root, changed)


def test_durable_backend_replays_unindexed_log_suffix_after_crash(tmp_path) -> None:
    identity = CostIdentity(
        signature="fixture",
        dataset_revision="v1",
        cost_fn_version="v1",
    )
    root = tmp_path / "costs"
    backend = DurableCostBackend(root, identity)
    backend.close()
    with (root / "costs.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"sample_id": "crash-row", "cost": 11}) + "\n")
    reopened = DurableCostBackend(root, identity)
    assert reopened.get_cost("crash-row") == 11
    reopened.close()


def test_durable_backend_recovers_from_torn_pointer_using_previous_generation(
    tmp_path,
) -> None:
    identity = CostIdentity(
        signature="fixture",
        dataset_revision="v1",
        cost_fn_version="v1",
    )
    root = tmp_path / "costs"
    backend = DurableCostBackend(root, identity)
    backend.put_cost("stable", 7)
    backend.close()
    pointer = root / "header.pointer"
    pointer.write_text('{"slot":"b","generation":999,"checksum":"bad"}\n')
    reopened = DurableCostBackend(root, identity)
    assert reopened.get_cost("stable") == 7
    reopened.close()


def test_durable_backend_republishes_pointer_when_pointer_was_not_committed(
    tmp_path,
) -> None:
    identity = CostIdentity(signature="fixture", dataset_revision="v1")
    root = tmp_path / "costs"
    backend = DurableCostBackend(root, identity)
    backend.put_cost("stable", 7)
    backend.close()
    (root / "header.pointer").unlink()
    reopened = DurableCostBackend(root, identity)
    assert reopened.get_cost("stable") == 7
    assert (root / "header.pointer").exists()
    reopened.close()


def test_durable_backend_migrates_single_header_layout(tmp_path) -> None:
    identity = CostIdentity(signature="fixture", dataset_revision="v1")
    root = tmp_path / "costs"
    backend = DurableCostBackend(root, identity)
    backend.put_cost("stable", 7)
    backend.close()
    header = json.loads((root / "header.a.json").read_text())
    for name in ("header.pointer", "header.a.json", "header.b.json"):
        (root / name).unlink()
    header.pop("checksum", None)
    (root / "header.json").write_text(json.dumps(header) + "\n")
    reopened = DurableCostBackend(root, identity)
    assert reopened.get_cost("stable") == 7
    assert (root / "header.pointer").exists()
    reopened.close()


def test_durable_backend_enforces_metadata_quota(tmp_path) -> None:
    identity = CostIdentity(signature="fixture", dataset_revision="v1")
    root = tmp_path / "costs"
    backend = DurableCostBackend(root, identity, max_bytes=21_420)
    with pytest.raises(OSError):
        backend.put_costs((("stable", 7),))
    backend.close()


def test_quota_rejection_does_not_drop_existing_failure(tmp_path) -> None:
    identity = CostIdentity(signature="fixture", dataset_revision="v1")
    root = tmp_path / "costs"
    backend = DurableCostBackend(root, identity, max_bytes=21_560)
    backend.record_failure("stable", stage="decode", error="bad row")
    with pytest.raises(OSError):
        backend.put_costs((("stable", 7),))
    failure = backend.get_failure("stable")
    assert failure is not None
    assert failure.message == "bad row"
    assert backend.get_cost("stable") is None
    backend.close()


def test_durable_backend_compaction_preserves_costs_and_failures(tmp_path) -> None:
    identity = CostIdentity(signature="fixture", dataset_revision="v1")
    root = tmp_path / "costs"
    backend = DurableCostBackend(root, identity)
    backend.put_costs(((f"stable-{index}", index + 1) for index in range(4)))
    backend.record_failure("failed", stage="decode", error="bad row")
    before = (root / "costs.jsonl").stat().st_size
    backend.compact()
    after = (root / "costs.jsonl").stat().st_size
    assert after == before
    assert backend.get_cost("stable-3") == 4
    assert backend.get_failure("failed") is not None
    backend.close()
