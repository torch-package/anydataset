"""Opt-in sample-identity cost reuse (``CostReuse.SAMPLE_IDENTITY``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from anydataset.dataset import (
    CostContext,
    CostIdentity,
    CostManifest,
    CostManifestMismatch,
    CostReuse,
    LocalShardScope,
    ManifestCostSource,
)


def _identity(
    cost_fn_version: str,
    *,
    revision: str = "rev-1",
    scope_digest: str = "scope-1",
) -> CostIdentity:
    return CostIdentity(
        signature="sig",
        universe_id="uni",
        rank_id=0,
        world_size=1,
        dataset_revision=revision,
        sharding_version="v1",
        scope_digest=scope_digest,
        cost_fn_version=cost_fn_version,
    )


def _seeded_manifest(tmp_path: Path, identity: CostIdentity) -> Path:
    path = tmp_path / "manifest"
    with CostManifest(path, identity, rank=0) as manifest:
        manifest.put("sample-0", 11)
        manifest.put("sample-1", 13)
    return path


def test_strict_reuse_rejects_cost_fn_drift(tmp_path: Path) -> None:
    path = _seeded_manifest(tmp_path, _identity("v1"))
    with pytest.raises(CostManifestMismatch):
        CostManifest(path, _identity("v2"), rank=0)


def test_sample_identity_reuse_accepts_cost_fn_drift(tmp_path: Path) -> None:
    path = _seeded_manifest(tmp_path, _identity("v1"))
    with CostManifest(
        path,
        _identity("v2"),
        rank=0,
        reuse=CostReuse.SAMPLE_IDENTITY,
    ) as manifest:
        # The newer provenance is recorded, rows are reused.
        assert manifest.identity is not None
        assert manifest.identity.cost_fn_version == "v2"
        assert manifest.lookup("sample-0") == 11
        assert manifest.lookup("sample-1") == 13


def test_sample_identity_reuse_accepts_revision_and_scope_drift(tmp_path: Path) -> None:
    path = _seeded_manifest(tmp_path, _identity("v1"))
    drifted = _identity("v1", revision="rev-2", scope_digest="scope-2")
    with CostManifest(
        path,
        drifted,
        rank=0,
        reuse=CostReuse.SAMPLE_IDENTITY,
    ) as manifest:
        assert manifest.identity is not None
        assert manifest.identity.dataset_revision == "rev-2"
        assert manifest.identity.scope_digest == "scope-2"
        assert manifest.lookup("sample-0") == 11


def test_sample_identity_reuse_still_rejects_signature_drift(tmp_path: Path) -> None:
    path = _seeded_manifest(tmp_path, _identity("v1"))
    other_signature = CostIdentity(
        signature="other",
        universe_id="uni",
        rank_id=0,
        world_size=1,
        dataset_revision="rev-1",
        sharding_version="v1",
        scope_digest="scope-1",
        cost_fn_version="v1",
    )
    with pytest.raises(CostManifestMismatch):
        CostManifest(
            path,
            other_signature,
            rank=0,
            reuse=CostReuse.SAMPLE_IDENTITY,
        )


def test_sample_identity_reader_reuses_across_scope_extension(tmp_path: Path) -> None:
    """A wider reader scope reuses the already published sample-id rows."""

    two = LocalShardScope.contiguous(2, rank_id=0, world_size=1)
    identity = _identity("v1", scope_digest=two.digest)
    path = _seeded_manifest(tmp_path, identity)

    wider = LocalShardScope.contiguous(4, rank_id=0, world_size=1)
    with CostManifest(
        path,
        CostContext("sig", universe_id="uni"),
        rank=0,
        reuse=CostReuse.SAMPLE_IDENTITY,
    ) as manifest:
        source = ManifestCostSource(
            manifest,
            lambda index: f"sample-{index}",
            wait_timeout=1.0,
        )
        try:
            source.declare_scope(wider)
            assert source.get(0, timeout=1.0) == 11
            assert source.get(1, timeout=1.0) == 13
        finally:
            source.close()


def test_sample_identity_reader_can_extend_declared_scope(tmp_path: Path) -> None:
    """A live reader widens its declared prefix after more rows are published."""

    two = LocalShardScope.contiguous(2, rank_id=0, world_size=1)
    identity = _identity("v1", scope_digest=two.digest)
    path = _seeded_manifest(tmp_path, identity)

    with CostManifest(
        path,
        CostContext("sig", universe_id="uni"),
        rank=0,
        reuse=CostReuse.SAMPLE_IDENTITY,
    ) as manifest:
        manifest.put("sample-2", 17)
        manifest.put("sample-3", 19)
        source = ManifestCostSource(
            manifest,
            lambda index: f"sample-{index}",
            wait_timeout=1.0,
        )
        try:
            source.declare_scope(two)
            assert source.get(1, timeout=1.0) == 13
            wider = LocalShardScope.contiguous(4, rank_id=0, world_size=1)
            source.declare_scope(wider)
            assert source.get(3, timeout=1.0) == 19
        finally:
            source.close()
