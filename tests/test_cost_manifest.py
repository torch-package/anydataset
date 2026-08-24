from __future__ import annotations

from pathlib import Path

import pytest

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
