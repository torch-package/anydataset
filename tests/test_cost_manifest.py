from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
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


def _open_manifest_worker(
    path: str,
    rank: int,
    started: Any,
    output: Any,
) -> None:
    started.set()
    try:
        with CostManifest(
            path,
            CostContext("v1"),
            rank=rank,
            lock_wait_timeout=0.01,
        ) as manifest:
            output.put(("ok", manifest.rank))
    except BaseException as error:
        output.put(("error", rank, type(error).__name__, str(error)))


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


def test_manifest_concurrent_open_skips_ready_setup_lock(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    CostManifest(path, CostContext("v1"), rank=0).close()
    setup_lock = path / ".manifest.lock"
    context = get_context("spawn")
    started = [context.Event() for _ in range(8)]
    output = context.Queue()
    processes = []
    try:
        with FileLock(setup_lock):
            for rank, event in enumerate(started):
                process = context.Process(
                    target=_open_manifest_worker,
                    args=(str(path), rank, event, output),
                )
                process.start()
                processes.append(process)
            assert all(event.wait(timeout=10.0) for event in started)
            results = [output.get(timeout=10.0) for _ in processes]
        for process in processes:
            process.join(timeout=10.0)
            assert not process.is_alive()
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5.0)
        output.close()
        output.join_thread()

    assert sorted(result[1] for result in results if result[0] == "ok") == list(
        range(8)
    )
    assert all(result[0] == "ok" for result in results)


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


def test_manifest_reopen_does_not_scan_unindexed_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "costs"
    with CostManifest(path, CostContext("v1"), rank=0) as manifest:
        manifest.put("indexed", 11)

    with (path / "costs.rank-0.jsonl").open("a", encoding="utf-8") as handle:
        for index in range(2_048):
            handle.write(
                json.dumps({"sample_id": f"suffix-{index}", "cost": index + 1})
            )
            handle.write("\n")

    def fail_scan(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("foreground construction must not scan a stale suffix")

    monkeypatch.setattr(CostManifest, "_read_shard", fail_scan)
    with CostManifest(path, CostContext("v1"), rank=1) as reopened:
        assert reopened._lookup("indexed", blocking=False) == 11
        assert reopened._lookup("suffix-0", blocking=False) is None


def test_manifest_constructor_and_probe_do_not_scan_active_claim_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "costs"
    owner = CostManifest(path, CostContext("v1"), rank=0)
    claim = owner._try_claim("pending", lease_seconds=30.0)
    assert claim is not None

    def fail_scan(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("foreground claim probes must use a point lookup")

    monkeypatch.setattr(CostManifest, "_load_active_claims", fail_scan)
    with CostManifest(path, CostContext("v1"), rank=1) as reopened:
        assert reopened._has_active_claim("pending", blocking=False)
        source = ManifestCostSource(
            reopened,
            lambda row: int(row),
            lambda _index: "pending",
            busy_policy="compute",
        )
        assert source.cost_for(0, 17) == 17

    owner._release_claim(claim)


def test_manifest_accepts_new_rank_log_during_cursor_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "costs"
    with CostManifest(path, CostContext("v1"), rank=0) as manifest:
        manifest.put("indexed", 11)
        new_shard = path / "costs.rank-7.jsonl"
        new_shard.write_text(
            json.dumps({"sample_id": "racing", "cost": 13}) + "\n",
            encoding="utf-8",
        )

    def fail_scan(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("a racing constructor must not replay a new shard")

    monkeypatch.setattr(CostManifest, "_read_shard", fail_scan)
    with CostManifest(path, CostContext("v1"), rank=1) as reopened:
        assert reopened._lookup("indexed", blocking=False) == 11
        assert reopened._lookup("racing", blocking=False) is None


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


def test_manifest_same_rank_writer_preserves_an_external_unindexed_append(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    stale = CostManifest(path, CostContext("v1"), rank=0)
    current = CostManifest(path, CostContext("v1"), rank=0)
    current.put("external", 11)

    # Simulate the durable index update failing after a supported append.  A
    # stale same-rank writer must import this suffix before advancing the
    # cursor over its own row.
    with stale.shard_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"sample_id": "orphan", "cost": 13}) + "\n")

    stale.put("local", 17)

    with CostManifest(path, CostContext("v1"), rank=1) as reopened:
        assert reopened.lookup("external") == 11
        assert reopened.lookup("orphan") == 13
        assert reopened.lookup("local") == 17


def test_manifest_same_rank_nonblocking_writer_declines_unindexed_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    manifest.put("indexed", 11)
    with manifest.shard_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"sample_id": "orphan", "cost": 13}) + "\n")

    def fail_scan(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("a nonblocking writer must not replay a stale suffix")

    monkeypatch.setattr(manifest, "_read_shard", fail_scan)
    source = ManifestCostSource(
        manifest,
        lambda row: int(row),
        lambda _index: "new",
        busy_policy="compute",
    )

    assert source.cost_for(0, 17) == 17
    assert source.fallback_stats.lock_contention == 1
    assert manifest._lookup("orphan", blocking=False) is None


def test_manifest_nonblocking_claim_declines_other_rank_unindexed_shard(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    # Rank 1 has published a complete JSONL row, but its SQLite cursor has not
    # observed the shard yet from rank 0's point of view. A nonblocking claim
    # must quarantine itself before appending to the shared claim log; mixing a
    # new claim with an unindexed rank shard could otherwise make the next
    # planner lookup race a suffix replay.
    (path / "costs.rank-1.jsonl").write_text(
        json.dumps({"sample_id": "other-rank", "cost": 13}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(TimeoutError, match="unindexed shard"):
        manifest._try_claim(
            "direct-claim",
            lease_seconds=30.0,
            blocking=False,
        )

    source = ManifestCostSource(
        manifest,
        lambda row: int(row) + 1,
        lambda _index: "fallback-claim",
        busy_policy="compute",
    )
    assert source.cost_for(0, 16) == 17
    assert source.fallback_stats.lock_contention == 1

    claims_path = path / "claims.jsonl"
    assert not claims_path.exists()
    with sqlite3.connect(path / "costs.index.sqlite3") as index:
        assert (
            index.execute(
                "SELECT 1 FROM active_claims WHERE sample_id IN (?, ?)",
                ("direct-claim", "fallback-claim"),
            ).fetchone()
            is None
        )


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


def test_manifest_stale_claim_writer_preserves_an_external_unindexed_event(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    stale = CostManifest(path, CostContext("v1"), rank=0)
    current = CostManifest(path, CostContext("v1"), rank=1)
    claim = current._try_claim("external", lease_seconds=30.0)
    assert claim is not None

    # Simulate a durable-index failure after a supported claim append.  The
    # stale writer must replay the suffix instead of advancing the cursor over
    # the external event with its own claim.
    with (path / "claims.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "op": "claim",
                    "sample_id": "orphan",
                    "token": "orphan-token",
                    "expires_at": time.time() + 30.0,
                }
            )
            + "\n"
        )

    local = stale._try_claim("local", lease_seconds=30.0)
    assert local is not None

    with CostManifest(path, CostContext("v1"), rank=2) as reopened:
        assert reopened._has_active_claim("external")
        assert reopened._has_active_claim("orphan")
        assert reopened._has_active_claim("local")


def test_manifest_nonblocking_claim_writer_declines_unindexed_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    claim = manifest._try_claim("indexed", lease_seconds=30.0)
    assert claim is not None
    with (path / "claims.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "op": "claim",
                    "sample_id": "orphan",
                    "token": "orphan-token",
                    "expires_at": time.time() + 30.0,
                }
            )
            + "\n"
        )

    def fail_scan(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("a nonblocking writer must not replay claim history")

    monkeypatch.setattr(manifest, "_read_claims", fail_scan)
    source = ManifestCostSource(manifest, lambda row: int(row), lambda _index: "new")

    assert source.try_compute_if_missing(0, 17) is None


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


def test_manifest_put_bounds_large_incomplete_tail_repair(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    manifest.put("seed", 11)
    with manifest.shard_path.open("ab") as handle:
        handle.write(b"x" * (128 * 1024))

    started = time.monotonic()
    with pytest.raises(TimeoutError, match="bounded repair window"):
        manifest.put("sample", 13)

    assert time.monotonic() - started < 0.2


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

    with FileLock(manifest.shard_lock_path):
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
        with FileLock(writer.shard_lock_path):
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
        with FileLock(reader.claims_lock_path):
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
    stats = source.fallback_stats
    assert stats.count == 1
    assert stats.active_claims == 1
    assert stats.lock_contention == 0
    assert stats.lost_claims == 0
    assert stats.total_seconds >= 0.0
    assert stats.average_seconds == stats.total_seconds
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
    with FileLock(manifest.shard_lock_path):
        assert source.cost_for(0, 8) == 9
    stats = source.fallback_stats
    assert stats.count == 1
    assert stats.active_claims == 0
    assert stats.lock_contention == 1
    assert stats.lost_claims == 0


def test_manifest_cost_source_compute_policy_does_not_wait_for_sqlite_writer(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(
        path,
        CostContext("v1"),
        rank=0,
        lock_wait_timeout=1.0,
    )
    source = ManifestCostSource(
        manifest,
        lambda row: int(row) + 1,
        lambda _index: "sample",
        busy_policy="compute",
    )
    blocker = sqlite3.connect(path / "costs.index.sqlite3")
    blocker.execute("BEGIN EXCLUSIVE")
    blocker.execute(
        "UPDATE manifest_stats SET cost_count = cost_count WHERE singleton = 1"
    )
    started = time.monotonic()
    try:
        assert source.cost_for(0, 8) == 9
    finally:
        blocker.rollback()
        blocker.close()

    assert time.monotonic() - started < 0.2
    assert source.fallback_stats.lock_contention == 1


def test_manifest_cost_source_fallback_stats_classify_lost_claim(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    owner = CostManifest(path, CostContext("v1"), rank=0)
    replacement = CostManifest(path, CostContext("v1"), rank=1)
    replacement_claims: list[Any] = []
    calls = 0

    def cost_fn(row: object) -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            # Let the first lease expire, then replace it before publication.
            time.sleep(0.03)
            claim = replacement._try_claim("sample", lease_seconds=1.0)
            assert claim is not None
            replacement_claims.append(claim)
        return int(row) + 1

    source = ManifestCostSource(
        owner,
        cost_fn,
        lambda _index: "sample",
        claim_timeout=0.01,
        busy_policy="compute",
    )

    try:
        assert source.cost_for(0, 7) == 8
        assert calls == 2, "lost publication should trigger one direct retry"
        stats = source.fallback_stats
        assert stats.count == 1
        assert stats.active_claims == 0
        assert stats.lock_contention == 0
        assert stats.lost_claims == 1
    finally:
        if replacement_claims:
            replacement._release_claim(replacement_claims[0])


def test_manifest_cost_source_fallback_log_is_rate_limited(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    claims: list[Any] = []
    for index in range(33):
        claim = manifest._try_claim(f"sample-{index}", lease_seconds=30.0)
        assert claim is not None
        claims.append(claim)

    source = ManifestCostSource(
        manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
        busy_policy="compute",
    )
    caplog.set_level(logging.INFO, logger=cost_module.__name__)
    try:
        assert [source.cost_for(index, index + 1) for index in range(33)] == list(
            range(1, 34)
        )
        records = [
            record
            for record in caplog.records
            if record.name == cost_module.__name__
            and record.getMessage().startswith("cost.direct_fallback")
        ]
        assert len(records) == 2
        assert "count=1" in records[0].getMessage()
        assert "count=32" in records[1].getMessage()
        assert "active_claims=1" in records[0].getMessage()
        assert "active_claims=32" in records[1].getMessage()
        assert source.fallback_stats.count == 33
    finally:
        for claim in claims:
            manifest._release_claim(claim)


def test_manifest_cost_source_fallback_stats_are_thread_safe(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    claims: list[Any] = []
    count = 40
    for index in range(count):
        claim = manifest._try_claim(f"sample-{index}", lease_seconds=30.0)
        assert claim is not None
        claims.append(claim)

    source = ManifestCostSource(
        manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
        busy_policy="compute",
    )
    try:
        with ThreadPoolExecutor(max_workers=8) as executor:
            values = list(
                executor.map(
                    lambda index: source.cost_for(index, index + 1),
                    range(count),
                )
            )
        assert values == list(range(1, count + 1))
        stats = source.fallback_stats
        assert stats.count == count
        # Nonblocking calls may observe either the active claim or a local/
        # manifest lock held by a sibling thread. Every fallback must land in
        # exactly one diagnosed category.
        assert stats.active_claims + stats.lock_contention + stats.lost_claims == count
        assert stats.lost_claims == 0
        assert stats.total_seconds >= 0.0
    finally:
        for claim in claims:
            manifest._release_claim(claim)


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

    def publish_then_decline(
        _sample_id: str, *, lease_seconds: float, **_kwargs: object
    ) -> None:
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
