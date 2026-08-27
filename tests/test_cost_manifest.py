from __future__ import annotations

import json
import os
from pathlib import Path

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


def test_manifest_reads_do_not_wait_for_process_writer_lock(tmp_path: Path) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    manifest.put("sample", 11)

    with FileLock(path / ".costs.lock"):
        assert manifest.lookup("sample") == 11
        manifest.refresh()
        assert len(manifest) == 1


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
