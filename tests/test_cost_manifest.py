from __future__ import annotations

import json
import os
import threading
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import pytest
import anydataset.dataset.cost as cost_module

from anydataset._io.files import StatFingerprint
from anydataset._io.locking import FileLock
from anydataset.dataset import (
    CostContext,
    CostManifest,
    CostManifestMismatch,
    ManifestCostSource,
)


def _single_flight_cost_worker(
    path: str,
    role: str,
    started: Any,
    release: Any,
    output: Any,
) -> None:
    manifest = CostManifest(path, CostContext("v1"), rank=0)

    def cost_fn(row: int) -> int:
        started.set()
        if role == "owner":
            release.wait(timeout=10.0)
        return row

    source = ManifestCostSource(
        manifest,
        cost_fn,
        lambda _index: "shared-sample",
        claim_timeout=5.0,
        wait_timeout=10.0,
        poll_interval=0.01,
        busy_policy="wait",
    )
    try:
        result = source.cost_for(0, 23)
    except BaseException as error:
        output.put(("error", type(error).__name__, str(error)))
    else:
        output.put(("ok", result))


def test_manifest_round_trip_and_rank_refresh(tmp_path: Path) -> None:
    context = CostContext(
        signature="speech-v1",
        universe_id="dataset-revision",
        metadata={"task": "asr"},
    )
    rank_zero = CostManifest(tmp_path / "costs", context, rank=0)
    rank_one = CostManifest(tmp_path / "costs", context, rank=1)
    rank_zero.put("sample-a", 11)
    rank_one.put("sample-b", 13)

    assert rank_zero.lookup("sample-b") == 13
    assert len(rank_zero) == 2
    assert (tmp_path / "costs" / "costs.rank-0.jsonl").exists()
    assert (tmp_path / "costs" / "costs.rank-1.jsonl").exists()


def test_manifest_uses_distributed_rank_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setattr(cost_module.dist, "is_available", lambda: False)

    manifest = CostManifest(tmp_path / "costs", CostContext("v1"))
    manifest.put("sample", 11)

    assert manifest.rank == 3
    assert manifest.shard_path.name == "costs.rank-3.jsonl"


def test_manifest_prefers_initialized_ddp_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(cost_module.dist, "is_available", lambda: True)
    monkeypatch.setattr(cost_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(cost_module.dist, "get_rank", lambda: 2)

    manifest = CostManifest(tmp_path / "costs", CostContext("v1"))

    assert manifest.rank == 2
    assert manifest.shard_path.name == "costs.rank-2.jsonl"


def test_manifest_refresh_reads_only_appended_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    manifest.put("sample-a", 11)
    assert manifest.lookup("sample-a") == 11

    offsets: list[int] = []
    original = manifest._read_shard

    def record_offset(
        shard: Path,
        *,
        fingerprint: StatFingerprint,
        offset: int,
        line_number: int,
    ) -> None:
        offsets.append(offset)
        original(
            shard,
            fingerprint=fingerprint,
            offset=offset,
            line_number=line_number,
        )

    monkeypatch.setattr(manifest, "_read_shard", record_offset)
    shard = manifest.shard_path
    end_of_first_row = shard.stat().st_size
    with shard.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"sample_id": "sample-b", "cost": 13}))
        handle.write("\n")

    assert manifest.lookup("sample-b") == 13
    assert offsets == [end_of_first_row]


def test_manifest_reopen_uses_persistent_index_without_scanning_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "costs"
    with CostManifest(path, CostContext("v1"), rank=0) as manifest:
        manifest.put("sample-a", 11)
        manifest.put("sample-b", 13)

    def fail_scan(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("a stable manifest must not rescan historical rows")

    monkeypatch.setattr(CostManifest, "_read_shard", fail_scan)
    with CostManifest(path, CostContext("v1"), rank=1) as reopened:
        assert (path / "costs.index.sqlite3").is_file()
        assert reopened.lookup("sample-a") == 11
        assert reopened.lookup("sample-b") == 13
        assert len(reopened) == 2


def test_manifest_live_reader_reuses_cursor_advanced_by_another_instance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "costs"
    reader = CostManifest(path, CostContext("v1"), rank=1)
    writer = CostManifest(path, CostContext("v1"), rank=0)
    writer.put("sample", 11)

    def fail_scan(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("a live reader must reuse the shared durable cursor")

    monkeypatch.setattr(reader, "_read_shard", fail_scan)
    assert reader.lookup("sample") == 11


def test_manifest_reopen_does_not_replay_claim_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "costs"
    live_reader = CostManifest(path, CostContext("v1"), rank=1)
    owner = CostManifest(path, CostContext("v1"), rank=0)
    claim = owner._try_claim("sample", lease_seconds=5.0)
    assert claim is not None

    def fail_scan(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("indexed claim history must not be replayed")

    monkeypatch.setattr(live_reader, "_read_claims", fail_scan)
    assert live_reader._has_active_claim("sample")

    owner._release_claim(claim)
    monkeypatch.setattr(CostManifest, "_read_claims", fail_scan)
    with CostManifest(path, CostContext("v1"), rank=2) as reopened:
        assert not reopened._has_active_claim("sample")


def test_manifest_imports_legacy_logs_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "costs"
    with CostManifest(path, CostContext("v1"), rank=0):
        pass
    (path / "costs.index.sqlite3").unlink()
    (path / "costs.rank-0.jsonl").write_text(
        json.dumps({"sample_id": "sample", "cost": 11}) + "\n",
        encoding="utf-8",
    )
    (path / "claims.jsonl").write_text(
        json.dumps(
            {
                "op": "claim",
                "sample_id": "pending",
                "token": "legacy-token",
                "expires_at": time.time() + 60.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with CostManifest(path, CostContext("v1"), rank=1, allow_scan=True) as migrated:
        assert migrated.lookup("sample") == 11
        assert migrated._has_active_claim("pending")

    def fail_scan(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("legacy logs must only be imported once")

    monkeypatch.setattr(CostManifest, "_read_shard", fail_scan)
    monkeypatch.setattr(CostManifest, "_read_claims", fail_scan)
    with CostManifest(path, CostContext("v1"), rank=2) as reopened:
        assert reopened.lookup("sample") == 11
        assert reopened._has_active_claim("pending")


def test_manifest_rejects_legacy_log_scan_without_opt_in(tmp_path: Path) -> None:
    path = tmp_path / "costs"
    (path).mkdir()
    (path / "costs.rank-0.jsonl").write_text(
        json.dumps({"sample_id": "sample", "cost": 11}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="allow_scan=True"):
        CostManifest(path, CostContext("v1"), rank=0)


def test_manifest_complete_malformed_row_is_explicit_error(tmp_path: Path) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    manifest.shard_path.write_text('{"sample_id":"broken"} nope\n', encoding="utf-8")

    with pytest.raises(ValueError, match="invalid cost manifest row"):
        manifest.refresh()


def test_manifest_refresh_retries_an_incomplete_tail_row(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    shard = manifest.shard_path
    first = json.dumps({"sample_id": "sample-a", "cost": 11})
    second = json.dumps({"sample_id": "sample-b", "cost": 13})
    shard.write_text(first + "\n" + second, encoding="utf-8")

    assert manifest.lookup("sample-a") == 11
    assert manifest.lookup("sample-b") is None

    with shard.open("a", encoding="utf-8") as handle:
        handle.write("\n")
    assert manifest.lookup("sample-b") == 13


def test_manifest_put_repairs_an_incomplete_cost_tail(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    shard = manifest.shard_path
    first = json.dumps({"sample_id": "sample-a", "cost": 11})
    shard.write_text(first + '\n{"sample_id":"partial', encoding="utf-8")

    assert manifest.lookup("sample-a") == 11
    assert manifest.lookup("partial") is None

    manifest.put("sample-b", 13)

    assert manifest.lookup("sample-b") == 13
    assert shard.read_text(encoding="utf-8") == (
        first
        + "\n"
        + json.dumps(
            {"sample_id": "sample-b", "cost": 13},
            separators=(",", ":"),
        )
        + "\n"
    )


def test_manifest_claim_recovers_after_incomplete_tail(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    claim_path = manifest.path / "claims.jsonl"
    claim_path.write_text(
        json.dumps(
            {
                "op": "claim",
                "sample_id": "sample-a",
                "token": "token-a",
                "expires_at": time.time() + 60.0,
            }
        )
        + '\n{"op":"claim","sample_id":"partial',
        encoding="utf-8",
    )

    claim = manifest._try_claim("sample-b", lease_seconds=1.0)

    assert claim is not None
    assert manifest._has_active_claim("sample-a")
    manifest._release_claim(claim)
    assert "partial" not in claim_path.read_text(encoding="utf-8")


def test_manifest_reads_do_not_wait_for_process_writer_lock(tmp_path: Path) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    manifest.put("sample", 11)

    with FileLock(path / ".costs.lock"):
        assert manifest.lookup("sample") == 11
        manifest.refresh()
        assert len(manifest) == 1


def test_manifest_reader_waits_for_a_complete_cost_append(tmp_path: Path) -> None:
    path = tmp_path / "costs"
    reader = CostManifest(path, CostContext("v1"), rank=1)
    writer = CostManifest(path, CostContext("v1"), rank=0)
    started = threading.Event()
    release = threading.Event()
    read_started = threading.Event()
    read_done = threading.Event()
    result: list[object] = []

    def append_in_two_parts() -> None:
        payload = json.dumps(
            {"sample_id": "sample", "cost": 17},
            separators=(",", ":"),
        ).encode("utf-8")
        with FileLock(path / ".costs.lock"):
            with writer.shard_path.open("wb") as handle:
                split = len(payload) // 2
                handle.write(payload[:split])
                handle.flush()
                started.set()
                assert release.wait(timeout=5.0)
                handle.write(payload[split:] + b"\n")
                handle.flush()

    def read_during_append() -> None:
        read_started.set()
        try:
            result.append(reader.lookup("sample"))
        except BaseException as error:
            result.append(error)
        finally:
            read_done.set()

    writer_thread = threading.Thread(target=append_in_two_parts)
    reader_thread = threading.Thread(target=read_during_append)
    writer_thread.start()
    assert started.wait(timeout=5.0)
    reader_thread.start()
    assert read_started.wait(timeout=5.0)
    try:
        assert not read_done.wait(timeout=0.05)
    finally:
        release.set()
        writer_thread.join(timeout=5.0)
        reader_thread.join(timeout=5.0)

    assert not writer_thread.is_alive()
    assert not reader_thread.is_alive()
    assert result == [17]


def test_manifest_reader_waits_for_a_complete_claim_append(tmp_path: Path) -> None:
    path = tmp_path / "costs"
    reader = CostManifest(path, CostContext("v1"), rank=1)
    started = threading.Event()
    release = threading.Event()
    read_started = threading.Event()
    read_done = threading.Event()
    result: list[object] = []

    def append_in_two_parts() -> None:
        payload = json.dumps(
            {
                "op": "claim",
                "sample_id": "sample",
                "token": "token",
                "expires_at": time.time() + 60.0,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        with FileLock(path / ".costs.lock"):
            with (path / "claims.jsonl").open("wb") as handle:
                split = len(payload) // 2
                handle.write(payload[:split])
                handle.flush()
                started.set()
                assert release.wait(timeout=5.0)
                handle.write(payload[split:] + b"\n")
                handle.flush()

    def read_during_append() -> None:
        read_started.set()
        try:
            result.append(reader._has_active_claim("sample"))
        except BaseException as error:
            result.append(error)
        finally:
            read_done.set()

    writer_thread = threading.Thread(target=append_in_two_parts)
    reader_thread = threading.Thread(target=read_during_append)
    writer_thread.start()
    assert started.wait(timeout=5.0)
    reader_thread.start()
    assert read_started.wait(timeout=5.0)
    try:
        assert not read_done.wait(timeout=0.05)
    finally:
        release.set()
        writer_thread.join(timeout=5.0)
        reader_thread.join(timeout=5.0)

    assert not writer_thread.is_alive()
    assert not reader_thread.is_alive()
    assert result == [True]


def test_manifest_refresh_rebuilds_after_shard_replacement(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    manifest.put("sample-a", 11)
    assert manifest.lookup("sample-a") == 11

    replacement = tmp_path / "replacement.jsonl"
    replacement.write_text(
        json.dumps({"sample_id": "sample-b", "cost": 13}) + "\n",
        encoding="utf-8",
    )
    os.replace(replacement, manifest.shard_path)

    assert manifest.lookup("sample-a") is None
    assert manifest.lookup("sample-b") == 13


def test_manifest_refresh_rebuilds_after_shard_truncation(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    manifest.put("sample-a", 11)
    manifest.put("sample-b", 13)
    assert len(manifest) == 2

    with manifest.shard_path.open("r+b") as handle:
        handle.truncate(0)
        handle.write(
            (json.dumps({"sample_id": "sample-c", "cost": 17}) + "\n").encode("utf-8")
        )

    assert manifest.lookup("sample-a") is None
    assert manifest.lookup("sample-c") == 17


def test_manifest_context_is_a_cache_namespace(tmp_path: Path) -> None:
    path = tmp_path / "costs"
    CostManifest(path, CostContext("v1"), rank=0).put("sample", 3)
    with pytest.raises(CostManifestMismatch):
        CostManifest(path, CostContext("v2"), rank=0)


def test_manifest_cost_source_computes_once_and_planner_can_use_index(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    calls: list[int] = []
    source = ManifestCostSource(
        manifest,
        lambda row: calls.append(row) or row * 2,
        lambda index: f"sample-{index}",
    )

    assert source.cost_for(2, 5) == 10
    assert source.cost_for(2, 999) == 10
    assert calls == [5]

    # Background producers use the explicit boundary, while the manifest
    # lookup and persistence remain owned by the canonical indexed operation.
    assert source.compute_if_missing(3, 7) == 14
    assert calls == [5, 7]


def test_manifest_cost_source_try_skips_busy_sample_and_computes_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    claim = manifest._try_claim("sample-0", lease_seconds=5.0)
    assert claim is not None
    calls: list[int] = []

    source = ManifestCostSource(
        manifest,
        lambda row: calls.append(row) or row * 2,
        lambda index: f"sample-{index}",
    )

    def fail_wait(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("try_compute_if_missing must not wait for an active claim")

    monkeypatch.setattr(source, "_wait_for_claim", fail_wait)
    assert source.try_compute_if_missing(0, 5) is None
    assert calls == []
    assert source.try_compute_if_missing(1, 7) == 14
    assert calls == [7]
    manifest._release_claim(claim)


def test_manifest_cost_source_compute_policy_does_not_wait_for_busy_claim(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    claim = manifest._try_claim("sample", lease_seconds=30.0)
    assert claim is not None
    started = time.monotonic()
    source = ManifestCostSource(
        manifest,
        lambda row: int(row) * 2,
        lambda _index: "sample",
        busy_policy="compute",
    )

    assert source.cost_for(0, 7) == 14
    assert time.monotonic() - started < 1.0
    manifest._release_claim(claim)


def test_manifest_cost_source_compute_policy_falls_back_on_lock_timeout(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(
        path,
        CostContext("v1"),
        rank=0,
        lock_wait_timeout=0.01,
    )
    source = ManifestCostSource(
        manifest,
        lambda row: int(row) + 1,
        lambda _index: "sample",
        busy_policy="compute",
    )
    with FileLock(path / ".costs.lock"):
        assert source.cost_for(0, 8) == 9


def test_manifest_cost_source_rejects_unknown_busy_policy(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    with pytest.raises(ValueError, match="busy_policy"):
        ManifestCostSource(
            manifest,
            lambda row: int(row),
            lambda _index: "sample",
            busy_policy="retry",
        )


def test_manifest_cost_source_try_returns_cached_cost_without_computing(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    manifest.put("sample", 11)

    def unexpected(_row: object) -> int:
        raise AssertionError("cached cost must not be recomputed")

    source = ManifestCostSource(manifest, unexpected, lambda _index: "sample")

    assert source.try_compute_if_missing(0, object()) == 11


def test_manifest_cost_source_try_returns_concurrent_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    publisher = CostManifest(path, CostContext("v1"), rank=1)

    def unexpected(_row: object) -> int:
        raise AssertionError("concurrently published cost must not be recomputed")

    source = ManifestCostSource(manifest, unexpected, lambda _index: "sample")

    def publish_then_decline(_sample_id: str, *, lease_seconds: float) -> None:
        del lease_seconds
        publisher.put("sample", 13)

    monkeypatch.setattr(manifest, "_try_claim", publish_then_decline)

    assert source.try_compute_if_missing(0, object()) == 13


def test_manifest_cost_source_single_flight_across_processes(tmp_path: Path) -> None:
    context = get_context("spawn")
    owner_started = context.Event()
    waiter_started = context.Event()
    release_owner = context.Event()
    output = context.Queue()
    owner = context.Process(
        target=_single_flight_cost_worker,
        args=(
            str(tmp_path / "costs"),
            "owner",
            owner_started,
            release_owner,
            output,
        ),
    )
    waiter = context.Process(
        target=_single_flight_cost_worker,
        args=(
            str(tmp_path / "costs"),
            "waiter",
            waiter_started,
            release_owner,
            output,
        ),
    )
    owner.start()
    waiter_started.clear()
    try:
        assert owner_started.wait(timeout=5.0)
        waiter.start()
        assert not waiter_started.wait(timeout=0.25)
        release_owner.set()
        owner.join(timeout=10.0)
        waiter.join(timeout=10.0)
    finally:
        release_owner.set()
        if owner.is_alive():
            owner.terminate()
        if waiter.is_alive():
            waiter.terminate()
        owner.join(timeout=5.0)
        waiter.join(timeout=5.0)

    assert owner.exitcode == 0
    assert waiter.exitcode == 0
    results = [output.get(timeout=5.0), output.get(timeout=5.0)]
    assert results.count(("ok", 23)) == 2


def test_manifest_claim_takeover_rejects_stale_owner(tmp_path: Path) -> None:
    path = tmp_path / "costs"
    first = CostManifest(path, CostContext("v1"), rank=0)
    second = CostManifest(path, CostContext("v1"), rank=1)

    first_claim = first._try_claim("sample", lease_seconds=0.01)
    assert first_claim is not None
    time.sleep(0.03)
    second_claim = second._try_claim("sample", lease_seconds=1.0)
    assert second_claim is not None
    assert first._publish_claim(first_claim, 3) is None
    assert second._publish_claim(second_claim, 5) == 5
    assert first.lookup("sample") == 5


def test_manifest_cost_source_releases_failed_claim(tmp_path: Path) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)

    def fail(_row: object) -> int:
        raise RuntimeError("cost failed")

    failing = ManifestCostSource(manifest, fail, lambda _index: "sample")
    with pytest.raises(RuntimeError, match="cost failed"):
        failing.cost_for(0, object())
    assert not manifest._has_active_claim("sample")

    succeeding = ManifestCostSource(
        manifest,
        lambda _row: 7,
        lambda _index: "sample",
    )
    assert succeeding.cost_for(0, object()) == 7


def test_manifest_cost_source_try_releases_failed_claim(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)

    def fail(_row: object) -> int:
        raise RuntimeError("cost failed")

    source = ManifestCostSource(manifest, fail, lambda _index: "sample")

    with pytest.raises(RuntimeError, match="cost failed"):
        source.try_compute_if_missing(0, object())
    assert not manifest._has_active_claim("sample")


def test_manifest_cost_source_try_returns_none_after_losing_lease(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    owner = CostManifest(path, CostContext("v1"), rank=0)
    replacement = CostManifest(path, CostContext("v1"), rank=1)
    replacement_claims: list[Any] = []

    def slow_cost(_row: object) -> int:
        time.sleep(0.03)
        claim = replacement._try_claim("sample", lease_seconds=1.0)
        assert claim is not None
        replacement_claims.append(claim)
        return 3

    source = ManifestCostSource(
        owner,
        slow_cost,
        lambda _index: "sample",
        claim_timeout=0.01,
    )

    assert source.try_compute_if_missing(0, object()) is None
    assert owner.lookup("sample") is None
    replacement._release_claim(replacement_claims[0])


def test_manifest_prefetch_uses_actual_planner_indexes(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    submitted: list[int] = []
    source = ManifestCostSource(
        manifest,
        lambda row: row,
        lambda index: f"sample-{index}",
        prefetch=lambda index: submitted.append(index) or True,
        prefetch_window=2,
    )

    assert source.prefetch_indexes(iter([8, 3, 5, 1])) == 2
    assert submitted == [8, 3]


def test_manifest_prefetch_skips_an_active_claim(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    submitted: list[int] = []
    source = ManifestCostSource(
        manifest,
        lambda row: row,
        lambda index: f"sample-{index}",
        prefetch=lambda index: submitted.append(index) or True,
        prefetch_window=2,
    )
    claim = manifest._try_claim("sample-8", lease_seconds=5.0)
    assert claim is not None

    assert source.prefetch_indexes(iter([8, 3, 5])) == 2
    assert submitted == [3, 5]
    manifest._release_claim(claim)
