from __future__ import annotations

import json
import os
import pickle
import sqlite3
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from itertools import count
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Sequence

import pytest
import anydataset.dataset.cost as cost_module

from anydataset._io.files import StatFingerprint
from anydataset._io.locking import FileLock
from anydataset.dataset import (
    CostBucketError,
    CostContext,
    CostFailure,
    CostIdentity,
    CostManifest,
    CostManifestMismatch,
    CostProducer,
    CostProducerCancelled,
    CostProducerError,
    CostProducerPhase,
    CostProducerStatus,
    CostProductionError,
    CostReader,
    CostScopeError,
    CostSpec,
    LocalShardScope,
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
        prefetch=(lambda _index: True) if role == "waiter" else None,
        claim_timeout=5.0,
        wait_timeout=10.0,
        poll_interval=0.01,
    )
    try:
        result = (
            source.compute_if_missing(0, 23)
            if role == "owner"
            else source.cost_for(0, 23)
        )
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


def test_metadata_and_cost_scalar_limits_are_enforced_before_retention(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, dict[str, object]]] = []

    def capture(_writer: Any, _message: str, *, event: str, fields: Any) -> None:
        events.append((event, dict(fields)))

    monkeypatch.setattr(cost_module, "_write_cost_diagnostic", capture)

    class InfiniteMetadata(Sequence[str]):
        def __getitem__(self, index: int) -> str:
            return f"key-{index}"

        def __len__(self) -> int:
            return cost_module._MAX_METADATA_ENTRIES + 1

    class MetadataMapping(dict[str, str]):
        def __iter__(self):
            return iter(InfiniteMetadata())

        def __getitem__(self, key: object) -> str:
            return str(key)

    with pytest.raises(ValueError, match="bounded entry limit"):
        CostContext("bounded", metadata=MetadataMapping())
    with pytest.raises(ValueError, match="bounded string limit"):
        CostContext(
            "bounded",
            metadata={"oversized": "x" * (cost_module._MAX_METADATA_STRING_BYTES + 1)},
        )

    manifest = CostManifest(tmp_path / "scalar-limits", CostContext("v1"), rank=0)
    try:
        with pytest.raises(ValueError, match="bounded string limit"):
            manifest.put("x" * (cost_module._MAX_COST_STRING_BYTES + 1), 1)
        with pytest.raises(ValueError, match="integer representation limit"):
            manifest.put("sample", 1 << (cost_module._MAX_COST_VALUE_BYTES * 8))
        assert not manifest.shard_path.exists() or manifest.shard_path.stat().st_size == 0
    finally:
        manifest.close()

    assert any(event == "cost_metadata_limit_rejected" for event, _ in events)
    assert any(event == "cost_value_limit_rejected" for event, _ in events)


def test_cost_jsonl_reader_rejects_oversized_rows_before_json_parse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, dict[str, object]]] = []

    def capture(_writer: Any, _message: str, *, event: str, fields: Any) -> None:
        events.append((event, dict(fields)))

    monkeypatch.setattr(cost_module, "_write_cost_diagnostic", capture)
    manifest = CostManifest(tmp_path / "oversized-row", CostContext("v1"), rank=0)
    try:
        manifest.shard_path.write_bytes(
            b'{"sample_id":"sample","cost":1,"padding":"'
            + b"x" * cost_module._MAX_COST_JSONL_LINE_BYTES
            + b'"}\n'
        )
        with pytest.raises(ValueError, match="bounded line limit"):
            manifest._refresh_unlocked(blocking=True)
    finally:
        manifest.close()

    rows = [fields for event, fields in events if event == "cost_jsonl_line_limit_rejected"]
    assert len(rows) == 1
    assert rows[0]["line_byte_limit"] == cost_module._MAX_COST_JSONL_LINE_BYTES


def test_cost_control_file_reader_rejects_oversized_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, dict[str, object]]] = []

    def capture(_writer: Any, _message: str, *, event: str, fields: Any) -> None:
        events.append((event, dict(fields)))

    monkeypatch.setattr(cost_module, "_write_cost_diagnostic", capture)
    path = tmp_path / "oversized-control"
    path.mkdir()
    (path / "group-identity.json").write_bytes(
        b"{" + b"x" * cost_module._MAX_COST_CONTROL_FILE_BYTES + b"}"
    )
    with pytest.raises(CostManifestMismatch, match="group identity"):
        CostManifest(path, CostContext("v1"), rank=0)

    rows = [
        fields
        for event, fields in events
        if event == "cost_control_file_limit_rejected"
    ]
    assert len(rows) == 1
    assert rows[0]["file_byte_limit"] == cost_module._MAX_COST_CONTROL_FILE_BYTES


def _multi_rank_cost_worker(
    path: str,
    rank: int,
    counts: Any,
    start: Any,
    output: Any,
) -> None:
    """Exercise rank-local shards and shared claims in one DDP-like process."""

    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = "2"
    try:
        with CostManifest(
            path,
            CostContext("v1"),
            lock_wait_timeout=5.0,
        ) as manifest:
            source = ManifestCostSource(
                manifest,
                lambda index: _count_and_cost(index, counts),
                lambda index: f"sample-{index}",
                claim_timeout=5.0,
                wait_timeout=15.0,
                poll_interval=0.01,
            )
            start.wait(timeout=20.0)
            indexes = [0, 1, 2, 3, 4, 5] if rank == 0 else [0, 1, 2, 3, 6, 7]
            try:
                with ThreadPoolExecutor(max_workers=len(indexes)) as executor:
                    values = list(
                        executor.map(source.compute_if_missing, indexes, indexes)
                    )
            finally:
                source.close()
            output.put(("ok", rank, manifest.rank, indexes, values))
    except BaseException as error:
        output.put(("error", rank, type(error).__name__, str(error)))


def _count_and_cost(index: int, counts: Any) -> int:
    with counts.get_lock():
        counts[index] += 1
    time.sleep(0.02)
    return index * 10 + 1


def _pickle_cost_provider(value: int) -> int:
    return abs(value)


def _identity_for_scope(
    scope: LocalShardScope,
    *,
    signature: str = "v1",
    cost_row_version: str | None = None,
    cost_fn_version: str | None = None,
) -> CostIdentity:
    return CostIdentity(
        signature,
        rank_id=scope.rank_id,
        world_size=scope.world_size,
        dataset_revision=scope.dataset_revision,
        sharding_version=scope.sharding_version,
        scope_digest=scope.digest,
        cost_row_version=cost_row_version,
        cost_fn_version=cost_fn_version,
    )


def _write_rank_identity(path: Path, identity: CostIdentity) -> None:
    (path / f"identity.rank-{identity.rank_id}.json").write_text(
        json.dumps(identity.to_dict(), sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("value", "field"),
    (
        (CostContext("v1", "dataset", {"task": "speech"}), "signature"),
        (
            CostIdentity(
                "v1",
                "dataset",
                rank_id=1,
                world_size=2,
                dataset_revision="revision-1",
                scope_digest="scope-1",
                cost_row_version="rows-v1",
                cost_fn_version="cost-v1",
                metadata={"task": "speech"},
            ),
            "rank_id",
        ),
        (
            LocalShardScope(
                (1, 3),
                dataset_revision="revision-1",
                rank_id=1,
                world_size=2,
                metadata={"task": "speech"},
            ),
            "indexes",
        ),
        (
            CostSpec.from_row(
                _pickle_cost_provider,
                version="cost-v1",
                metadata={"task": "speech"},
                dependencies=("duration",),
            ),
            "version",
        ),
    ),
)
def test_cost_declarations_pickle_and_remain_immutable(
    value: object,
    field: str,
) -> None:
    restored = pickle.loads(pickle.dumps(value))

    assert restored == value
    assert restored.to_dict() == value.to_dict()
    with pytest.raises(FrozenInstanceError):
        setattr(restored, field, getattr(restored, field))
    with pytest.raises(FrozenInstanceError):
        delattr(restored, field)
    with pytest.raises(TypeError):
        restored.metadata["task"] = "changed"


def test_contiguous_scope_range_preserves_tuple_digest() -> None:
    scope = LocalShardScope.contiguous(
        11,
        rank_id=1,
        world_size=3,
        dataset_revision="revision-1",
        metadata={"task": "speech"},
    )
    tuple_scope = LocalShardScope(
        tuple(scope.indexes),
        rank_id=scope.rank_id,
        world_size=scope.world_size,
        dataset_revision=scope.dataset_revision,
        sharding_version=scope.sharding_version,
        metadata=scope.metadata,
    )

    assert isinstance(scope.indexes, range)
    assert scope.to_dict(include_digest=False) == tuple_scope.to_dict(
        include_digest=False
    )
    assert scope.digest == tuple_scope.digest


def test_scope_one_pass_iterable_materialization_is_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diagnostics: list[dict[str, object]] = []

    def capture(_writer, _message, *, event, fields) -> None:
        diagnostics.append({"event": event, **dict(fields)})

    monkeypatch.setattr(cost_module, "_write_cost_diagnostic", capture)
    limit = cost_module._MAX_COST_CONFIG_ENTRIES

    with pytest.raises(ValueError, match="maximum batch size"):
        LocalShardScope((index for index in range(limit + 1)))

    truncations = [
        record
        for record in diagnostics
        if record["event"] == "cost_scope_materialization_truncated"
    ]
    assert len(truncations) == 1
    assert truncations[0]["scope_index_limit"] == limit
    assert truncations[0]["retention_bounded"] is True
    assert truncations[0]["memory_retention_bounded"] is True


def test_bucket_error_index_materialization_is_bounded() -> None:
    limit = cost_module._MAX_COST_CONFIG_ENTRIES

    with pytest.raises(ValueError, match="maximum batch size"):
        CostBucketError(
            pool_id="oversized-pool",
            epoch=0,
            indexes=(index for index in range(limit + 1)),
            stage="join",
            cause=RuntimeError("pool failed"),
        )


def test_process_local_cost_runtime_handles_reject_pickling(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    producer = CostProducer(
        manifest,
        lambda _row: 1,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
    )
    reader = producer.reader()
    try:
        for value, label in (
            (manifest, "CostManifest"),
            (reader, "CostReader"),
            (producer, "CostProducer"),
        ):
            with pytest.raises(TypeError, match=rf"{label} is process-local"):
                pickle.dumps(value)
    finally:
        producer.close(drain=False)
        manifest.close()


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
        )
        assert source.try_compute_if_missing(0, 17) is None

    owner._release_claim(claim)


def test_active_claim_point_cache_is_bounded_and_eviction_falls_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Distinct active claims must not grow the manifest's Python cache."""

    monkeypatch.setattr(cost_module, "_MAX_ACTIVE_CLAIM_CACHE_ENTRIES", 4)
    manifest = CostManifest(tmp_path / "bounded-claims", CostContext("v1"), rank=0)
    claims = []
    local_claims = []
    try:
        for index in range(12):
            claim = manifest._try_claim(
                f"sample-{index}",
                lease_seconds=30.0,
            )
            assert claim is not None
            claims.append(claim)
            local_claim = manifest._try_claim(
                f"local-sample-{index}",
                lease_seconds=30.0,
                local=True,
            )
            assert local_claim is not None
            local_claims.append(local_claim)

        assert len(manifest._claims) <= 4
        assert len(manifest._local_claims) <= 4
        active_rows = manifest._index.execute(
            "SELECT COUNT(*) FROM active_claims"
        ).fetchone()
        assert active_rows is not None and int(active_rows[0]) == len(claims)
        local_rows = manifest._index.execute(
            "SELECT COUNT(*) FROM local_active_claims"
        ).fetchone()
        assert local_rows is not None and int(local_rows[0]) == len(local_claims)

        # The first claim was evicted from the process cache.  Release must
        # still consult the indexed primary key and remove its ownership.
        manifest._release_claim(claims[0])
        manifest._release_claim(local_claims[0])
        assert not manifest._has_active_claim("sample-0")
        assert not manifest._has_active_claim("local-sample-0", local=True)
    finally:
        for claim in claims[1:]:
            manifest._release_claim(claim)
        for claim in local_claims[1:]:
            manifest._release_claim(claim)
        manifest.close()


def test_expired_active_claim_is_filtered_and_purged_after_reopen(
    tmp_path: Path,
) -> None:
    path = tmp_path / "expired-claims"
    with CostManifest(path, CostContext("v1"), rank=0) as owner:
        claim = owner._try_claim("expired", lease_seconds=0.01)
        assert claim is not None

    time.sleep(0.03)
    with CostManifest(path, CostContext("v1"), rank=1) as reopened:
        assert not reopened._has_active_claim("expired")
        row = reopened._index.execute(
            "SELECT 1 FROM active_claims WHERE sample_id = ?",
            ("expired",),
        ).fetchone()
        assert row is None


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
    calls: list[int] = []
    source = ManifestCostSource(
        manifest,
        lambda row: calls.append(int(row)) or int(row),
        lambda _index: "new",
    )

    assert source.try_compute_if_missing(0, 17) is None
    assert calls == []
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
        lambda _index: "pending-claim",
    )
    assert source.try_compute_if_missing(0, 16) is None

    claims_path = path / "claims.jsonl"
    assert not claims_path.exists()
    with sqlite3.connect(path / "costs.index.sqlite3") as index:
        assert (
            index.execute(
                "SELECT 1 FROM active_claims WHERE sample_id IN (?, ?)",
                ("direct-claim", "pending-claim"),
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


def test_manifest_adds_legacy_failure_ledger_to_existing_v1_sidecar(
    tmp_path: Path,
) -> None:
    path = tmp_path / "additive-ledger"
    with CostManifest(path, CostContext("v1"), rank=0) as manifest:
        with manifest._local_lock(blocking=True):
            manifest._index.execute("DROP TABLE legacy_failure_rows")
            manifest._index.commit()

    # The schema version is deliberately unchanged for this additive internal
    # table. A new opener must still detect and create the missing ledger.
    with CostManifest(path, CostContext("v1"), rank=0) as reopened:
        reopened._record_legacy_failure(
            "sample",
            error=ValueError("retryable"),
            index=0,
        )
        detail = reopened._lookup_legacy_failure("sample")
        assert detail is not None
        assert detail.error_type == "ValueError"
        assert detail.message == "retryable"


def test_manifest_bounds_dynamic_error_type_names(tmp_path: Path) -> None:
    long_name = "OversizedCallbackError" * 32
    error = type(long_name, (RuntimeError,), {})("failed")
    expected = long_name[:128]
    manifest = CostManifest(tmp_path / "bounded-error-type", CostContext("v1"), rank=0)
    try:
        failure = manifest.record_failure(
            "sticky",
            stage="cost_fn",
            error=error,
        )
        manifest._record_legacy_failure("retryable", error=error)
        detail = manifest._lookup_legacy_failure("retryable")

        assert failure.error_type == expected
        assert detail is not None
        assert detail.error_type == expected
        assert cost_module._LegacyFailureCause.from_error(error).error_type == expected
    finally:
        manifest.close()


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


def test_manifest_refresh_rebuilds_after_in_place_growing_rewrite(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    manifest.put("sample-a", 11)
    manifest.put("sample-b", 13)
    assert len(manifest) == 2

    # Keep the same inode but move the old cursor into the middle of the new
    # first row. A stat-only append check would parse the rewrite suffix as a
    # third row and leave the stale sample-b index behind.
    rewritten = (
        json.dumps({"sample_id": "rewritten-sample-a", "cost": 17})
        + "\n"
        + json.dumps({"sample_id": "rewritten-sample-b", "cost": 19})
        + "\n"
    )
    assert len(rewritten.encode("utf-8")) > manifest.shard_path.stat().st_size
    manifest.shard_path.write_text(rewritten, encoding="utf-8")

    assert manifest.lookup("sample-a") is None
    assert manifest.lookup("sample-b") is None
    assert manifest.lookup("rewritten-sample-a") == 17
    assert manifest.lookup("rewritten-sample-b") == 19


def test_manifest_context_is_a_cache_namespace(tmp_path: Path) -> None:
    path = tmp_path / "costs"
    CostManifest(path, CostContext("v1"), rank=0).put("sample", 3)
    with pytest.raises(CostManifestMismatch):
        CostManifest(path, CostContext("v2"), rank=0)


def test_manifest_cost_source_producer_computes_once_and_consumer_uses_index(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    calls: list[int] = []
    source = ManifestCostSource(
        manifest,
        lambda row: calls.append(row) or row * 2,
        lambda index: f"sample-{index}",
    )

    assert source.compute_if_missing(2, 5) == 10
    assert source.cost_for(2, 999) == 10
    assert calls == [5]

    # The legacy producer-side API keeps computation separate from read-only
    # lookup; the whole-shard CostProducer does not call this demand method.
    assert source.compute_if_missing(3, 7) == 14
    assert calls == [5, 7]


def test_manifest_cost_source_batches_fifo_publication_and_reopens(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    source = ManifestCostSource(
        manifest,
        lambda row: int(row) + 1,
        lambda index: f"sample-{index}",
        prefetch_window=4,
    )
    source.bind(lambda index: index)

    try:
        assert source._produce_batch([0, 1, 2, 3]) == {}
        assert len(manifest) == 4
        assert [manifest.lookup(f"sample-{index}") for index in range(4)] == [
            1,
            2,
            3,
            4,
        ]
        assert not any(
            manifest._has_active_claim(f"sample-{index}") for index in range(4)
        )
    finally:
        source.close()
        manifest.close()

    with CostManifest(path, CostContext("v1"), rank=1) as reopened:
        assert [reopened.lookup(f"sample-{index}") for index in range(4)] == [
            1,
            2,
            3,
            4,
        ]


def test_manifest_cost_source_batch_failure_keeps_successful_rows(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)

    def cost(row: int) -> int:
        if row == 2:
            raise ValueError("bad cost")
        return row + 1

    source = ManifestCostSource(
        manifest,
        cost,
        lambda index: f"sample-{index}",
        prefetch_window=4,
    )
    source.bind(lambda index: index)

    try:
        errors = source._produce_batch([0, 1, 2, 3])
        assert list(errors) == [2]
        assert isinstance(errors[2], ValueError)
        assert [manifest.lookup(f"sample-{index}") for index in (0, 1, 3)] == [
            1,
            2,
            4,
        ]
        assert manifest.lookup("sample-2") is None
        assert not manifest._has_active_claim("sample-2")
    finally:
        source.close()
        manifest.close()


def test_manifest_cost_source_parallel_compute_serializes_durable_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    source = ManifestCostSource(
        manifest,
        lambda row: row,
        lambda index: f"sample-{index}",
        wait_timeout=5.0,
        poll_interval=0.001,
    )
    write_lock = threading.Lock()
    cost_lock = threading.Lock()
    writes_active = 0
    max_writes_active = 0
    costs_active = 0
    max_costs_active = 0
    all_costs_started = threading.Barrier(4)
    original_claim = manifest._try_claim
    original_publish = manifest._publish_claim

    def observe_write(
        operation: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        nonlocal writes_active, max_writes_active
        with write_lock:
            writes_active += 1
            max_writes_active = max(max_writes_active, writes_active)
        try:
            # Make overlapping callers visible if they are not serialized by
            # the process-local durable write gate.
            time.sleep(0.005)
            return operation(*args, **kwargs)
        finally:
            with write_lock:
                writes_active -= 1

    def observed_claim(*args: Any, **kwargs: Any) -> Any:
        return observe_write(original_claim, *args, **kwargs)

    def observed_publish(*args: Any, **kwargs: Any) -> Any:
        return observe_write(original_publish, *args, **kwargs)

    monkeypatch.setattr(manifest, "_try_claim", observed_claim)
    monkeypatch.setattr(manifest, "_publish_claim", observed_publish)

    def cost(row: int) -> int:
        nonlocal costs_active, max_costs_active
        with cost_lock:
            costs_active += 1
            max_costs_active = max(max_costs_active, costs_active)
        try:
            all_costs_started.wait(timeout=5.0)
            return row + 1
        finally:
            with cost_lock:
                costs_active -= 1

    source.cost_fn = cost
    try:
        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(
                executor.map(
                    lambda index: source.compute_if_missing(index, index),
                    range(4),
                )
            )
    finally:
        source.close()

    assert results == [1, 2, 3, 4]
    assert max_writes_active == 1
    assert max_costs_active >= 2
    assert len(manifest) == 4


def test_manifest_cost_source_retries_publish_without_recomputing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    calls: list[int] = []
    source = ManifestCostSource(
        manifest,
        lambda row: calls.append(row) or row,
        lambda _index: "sample",
        wait_timeout=1.0,
        poll_interval=0.001,
    )
    original_publish = manifest._publish_claim
    attempts = 0

    def fail_once(*args: Any, **kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise cost_module._CostManifestBusy("simulated publication contention")
        return original_publish(*args, **kwargs)

    monkeypatch.setattr(manifest, "_publish_claim", fail_once)
    try:
        assert source.compute_if_missing(0, 23) == 23
    finally:
        source.close()

    assert attempts == 2
    assert calls == [23]
    assert manifest.lookup("sample") == 23


def test_manifest_cost_source_try_skips_busy_sample_and_computes_next(
    tmp_path: Path,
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

    assert source.try_compute_if_missing(0, 5) is None
    assert calls == []
    assert source.try_compute_if_missing(1, 7) == 14
    assert calls == [7]
    manifest._release_claim(claim)


def test_manifest_cost_source_ready_rejects_stale_row_with_matching_count(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    manifest.put("sample-0", 11)
    manifest.put("stale", 13)
    source = ManifestCostSource(
        manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
    )

    assert not source.ready(2)
    manifest.put("sample-1", 17)
    assert source.ready(2)


def test_manifest_cost_source_ready_requires_dense_prefix_and_reopens(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    manifest.put("sample-1", 13)
    source = ManifestCostSource(
        manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
    )

    assert not source.ready(2)
    manifest.put("sample-0", 11)
    assert source.ready(2)

    reopened_manifest = CostManifest(path, CostContext("v1"), rank=1)
    reopened = ManifestCostSource(
        reopened_manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
    )
    assert reopened.ready(2)


def test_manifest_covered_prefix_spills_duplicate_tracking_to_sqlite(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "covered-prefix", CostContext("v1"), rank=0)
    try:
        sample_ids = [f"sample-{index}" for index in range(600)]
        for sample_id in sample_ids:
            manifest.put(sample_id, 1)

        # The duplicate crosses the 256-ID query chunk boundary. The check
        # must remain exact without retaining a Python set for all IDs.
        duplicate_ids = [*sample_ids]
        duplicate_ids[-1] = sample_ids[0]
        with pytest.raises(ValueError, match="unique sample IDs"):
            manifest._covered_prefix(duplicate_ids)
    finally:
        manifest.close()


def test_manifest_covered_prefix_logs_bounded_tracking_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, dict[str, object]]] = []

    def capture(
        _writer: Any,
        _message: str,
        *,
        event: str,
        fields: Any,
    ) -> None:
        events.append((event, dict(fields)))

    monkeypatch.setattr(cost_module, "_write_cost_diagnostic", capture)
    manifest = CostManifest(tmp_path / "covered-prefix-log", CostContext("v1"), rank=0)
    try:
        manifest.put("sample-0", 1)
        assert manifest._covered_prefix(("sample-0",)) == 1
        assert manifest._covered_prefix(("sample-0",)) == 1
        assert manifest._covered_prefix(f"missing-{index}" for index in range(300)) == 0

        tracking = [
            fields
            for event, fields in events
            if event == "cost_readiness_tracking_enabled"
        ]
        assert len(tracking) == 1
        assert tracking[0]["consumer_tracking_backend"] == "sqlite_temp_table"
        assert tracking[0]["python_chunk_id_limit"] == 256
        assert tracking[0]["retention_bounded"] is True
        assert tracking[0]["disk_retention_bounded"] is False
        assert tracking[0]["memory_retention_bounded"] is True
        growth = [
            fields
            for event, fields in events
            if event == "cost_readiness_tracking_growth"
        ]
        assert len(growth) == 1
        assert growth[0]["tracked_id_count"] == 256
        assert growth[0]["python_chunk_id_limit"] == 256
        assert growth[0]["process_max_rss_bytes"] is None or isinstance(
            growth[0]["process_max_rss_bytes"],
            int,
        )
    finally:
        manifest.close()


def test_manifest_batch_inputs_reject_oversized_iterables(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "bounded-batches", CostContext("v1"), rank=0)
    limit = cost_module._MAX_COST_BATCH_ENTRIES
    try:
        with pytest.raises(ValueError, match="maximum batch size"):
            manifest._publish_local_many(
                ((f"sample-{index}", 1) for index in range(limit + 1))
            )
        with pytest.raises(ValueError, match="maximum batch size"):
            manifest._try_claim_many(
                (f"sample-{index}" for index in range(limit + 1)),
                lease_seconds=1.0,
            )
        with pytest.raises(ValueError, match="maximum batch size"):
            manifest._publish_claims(
                ((None, 1) for _ in range(limit + 1)),  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="maximum batch size"):
            manifest._append_claim_events_unlocked(
                ({"op": "release"} for _ in range(limit + 1))
            )
    finally:
        manifest.close()


def test_reader_wait_for_rejects_oversized_and_infinite_iterables(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "bounded-reader-wait", CostContext("v1"))
    sample_id_calls: list[int] = []
    reader = CostReader(
        manifest,
        lambda index: sample_id_calls.append(index) or f"sample-{index}",
    )
    limit = cost_module._MAX_COST_BATCH_ENTRIES
    try:
        for indexes in (range(limit + 1), count()):
            with pytest.raises(ValueError, match="maximum batch size"):
                reader.wait_for(indexes)
        # Materialization is rejected before per-index validation and before
        # any manifest lookup, so a rejected stream cannot retain caller data
        # through sample-id conversion or a wait state machine.
        assert sample_id_calls == []
    finally:
        reader.close()
        manifest.close()


def test_manifest_cost_source_ready_invalidates_frontier_after_shard_replacement(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    manifest.put("sample-0", 11)
    manifest.put("sample-1", 13)
    source = ManifestCostSource(
        manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
    )
    assert source.ready(2)

    replacement = path / "replacement.jsonl"
    replacement.write_text(
        json.dumps({"sample_id": "sample-0", "cost": 11})
        + "\n"
        + json.dumps({"sample_id": "stale", "cost": 13})
        + "\n",
        encoding="utf-8",
    )
    os.replace(replacement, manifest.shard_path)
    assert not source.ready(2)


def test_scoped_manifest_cost_source_ready_checks_sparse_local_scope(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=1)
    scope = LocalShardScope((1, 3), rank_id=1, world_size=2)
    producer = CostProducer(
        manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
        lambda index: index + 10,
        scope=scope,
        poll_interval=0.001,
    ).start()
    source = ManifestCostSource(
        manifest,
        None,
        lambda index: f"sample-{index}",
        producer=producer,
        scope=scope,
    )

    # ``sample_count`` may be the global dataset length (4); readiness still
    # checks only the two indexes declared in this rank-local scope.
    try:
        producer.wait(timeout=2.0)
        assert source.ready(4)
    finally:
        source.close()


def test_reader_rejects_scope_different_from_persisted_identity(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    other_scope = LocalShardScope((1,), rank_id=0, world_size=1)
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    producer = CostProducer(
        manifest,
        lambda _row: 1,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
    ).start()
    producer.wait()

    reopened = CostManifest(path, CostContext("v1"), rank=0)
    with pytest.raises(CostScopeError, match="scope_digest"):
        CostReader(reopened, lambda index: f"sample-{index}", scope=other_scope)


def test_scoped_reader_does_not_serve_rows_without_persisted_identity(
    tmp_path: Path,
) -> None:
    """A context-only/legacy row cannot satisfy a rank-local reader."""

    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    # ``put`` intentionally writes a row without creating the producer's
    # rank-local identity file, mirroring a legacy cache left on disk.
    manifest.put("sample-0", 11)
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    reader = CostReader(
        manifest,
        lambda index: f"sample-{index}",
        scope=scope,
    )

    # A detached reader may be opened before the producer process starts.  It
    # must report a non-blocking miss and wait for the identity handshake,
    # rather than serving the legacy row.
    assert reader.try_get(0) is None
    with pytest.raises(TimeoutError, match="producer-published cost"):
        reader.get(0, timeout=0.01)


def test_identity_match_accepts_root_cost_context_without_to_context_call(
    tmp_path: Path,
) -> None:
    """Legacy ``CostContext`` values remain valid identity declarations."""

    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    scope = LocalShardScope((), rank_id=0, world_size=1)
    reader = CostReader(
        manifest,
        lambda index: f"sample-{index}",
        scope=scope,
        identity=CostContext("v1"),
    )
    assert reader.scope == scope


def test_empty_local_scope_has_zero_consumer_coverage(
    tmp_path: Path,
) -> None:
    """An empty rank shard must not interpret a raw watermark as coverage."""

    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    scope = LocalShardScope((), rank_id=0, world_size=1)
    producer = CostProducer(
        manifest,
        lambda _row: 1,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
        poll_interval=0.001,
    ).start()
    producer.reader().report_consumed(100)
    status = producer.wait()

    assert status.phase is CostProducerPhase.COMPLETED
    assert status.consumer_coverage == 0
    assert status.frontier_lag == 0


def test_shuffled_consumption_does_not_inflate_consumer_coverage(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    entered = threading.Event()
    release = threading.Event()
    scope = LocalShardScope((0, 1, 2), rank_id=0, world_size=1)

    def cost_row(_index: int) -> object:
        entered.set()
        assert release.wait(timeout=2.0)
        return object()

    producer = CostProducer(
        manifest,
        lambda _row: 1,
        lambda index: f"sample-{index}",
        cost_row,
        scope=scope,
        poll_interval=0.001,
    ).start()
    try:
        assert entered.wait(timeout=1.0)
        producer.reader().report_consumed_indexes((2,))
        status = producer.status()

        assert status.consumer_watermark == -1
        assert status.consumer_coverage == 1
        assert status.frontier_lag == 1
    finally:
        release.set()
        producer.close(drain=False)
        manifest.close()


def test_exact_consumption_stops_and_closes_infinite_source_at_scope_completion(
    tmp_path: Path,
) -> None:
    """A complete rank scope must not drain an infinite duplicate stream."""

    manifest = CostManifest(tmp_path / "complete-report", CostContext("v1"), rank=0)
    scope = LocalShardScope((7,), rank_id=0, world_size=1)
    closed = False

    def indexes():
        nonlocal closed
        try:
            while True:
                yield 7
        finally:
            closed = True

    producer = CostProducer(
        manifest,
        lambda _row: 1,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
    )
    try:
        producer.reader().report_consumed_indexes(indexes())
        assert producer.status().consumer_coverage == 1
        assert closed is True
    finally:
        producer.close(drain=False)
        manifest.close()


def test_exact_consumption_rejects_infinite_duplicate_source_without_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diagnostics: list[dict[str, object]] = []

    def capture(_writer: Any, _message: str, *, event: str, fields: Any) -> None:
        diagnostics.append({"event": event, **dict(fields)})

    monkeypatch.setattr(cost_module, "_write_cost_diagnostic", capture)
    monkeypatch.setattr(cost_module, "_CONSUMER_REPORT_BATCH_SIZE", 8)
    monkeypatch.setattr(cost_module, "_MAX_CONSUMER_REPORT_NO_PROGRESS_CHUNKS", 2)
    manifest = CostManifest(tmp_path / "duplicate-report", CostContext("v1"), rank=0)
    closed = False

    def indexes():
        nonlocal closed
        try:
            while True:
                yield 3
        finally:
            closed = True

    producer = CostProducer(
        manifest,
        lambda _row: 1,
        lambda index: f"sample-{index}",
        lambda _index: object(),
    )
    try:
        with pytest.raises(CostScopeError, match="no coverage progress"):
            producer.reader().report_consumed_indexes(indexes())
        assert closed is True
        assert producer.status().consumer_coverage == 1
        assert any(
            record["event"] == "cost_producer_consumer_tracking_no_progress"
            for record in diagnostics
        )
    finally:
        producer.close(drain=False)
        manifest.close()


def test_detached_reader_stops_at_complete_scope_for_infinite_source(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "detached-report", CostContext("v1"), rank=0)
    scope = LocalShardScope((11,), rank_id=0, world_size=1)
    closed = False

    def indexes():
        nonlocal closed
        try:
            while True:
                yield 11
        finally:
            closed = True

    reader = CostReader(
        manifest,
        lambda index: f"sample-{index}",
        scope=scope,
    )
    try:
        reader.report_consumed_indexes(indexes())
        assert closed is True
    finally:
        reader.close()
        manifest.close()


def test_shuffled_consumption_uses_scope_bounded_bitset(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    entered = threading.Event()
    release = threading.Event()
    scope = LocalShardScope(range(1_000_000), rank_id=0, world_size=1)

    def cost_row(_index: int) -> object:
        entered.set()
        assert release.wait(timeout=2.0)
        return object()

    producer = CostProducer(
        manifest,
        lambda _row: 1,
        lambda index: f"sample-{index}",
        cost_row,
        scope=scope,
        poll_interval=0.001,
    ).start()
    try:
        assert entered.wait(timeout=1.0)
        reader = producer.reader()
        reader.report_consumed_indexes((999_999, 17, 500_000, 17))

        assert producer.status().consumer_coverage == 3
        assert producer._consumed_indexes == set()
        assert producer._consumed_bits is not None
        assert len(producer._consumed_bits) == 125_000

        reader.report_consumed(18)
        assert producer.status().consumer_coverage == 20
    finally:
        release.set()
        producer.close(drain=False)
        manifest.close()


def test_arbitrary_scope_consumption_uses_bounded_bitset_without_sorted_copy(
    tmp_path: Path,
) -> None:
    """Exact reports must not grow a second set for a shuffled whole shard."""

    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    entered = threading.Event()
    release = threading.Event()
    sample_count = 10_000
    scope = LocalShardScope(
        tuple(reversed(range(sample_count))),
        rank_id=0,
        world_size=1,
    )

    def cost_row(_index: int) -> object:
        entered.set()
        assert release.wait(timeout=2.0)
        return object()

    producer = CostProducer(
        manifest,
        lambda _row: 1,
        lambda index: f"sample-{index}",
        cost_row,
        scope=scope,
        poll_interval=0.001,
    ).start()
    try:
        assert entered.wait(timeout=1.0)
        producer.reader().report_consumed_indexes(
            (index for index in range(sample_count))
        )
        status = producer.status()

        assert status.consumer_coverage == sample_count
        assert producer._consumed_indexes == set()
        assert producer._consumed_bits is not None
        assert len(producer._consumed_bits) == (sample_count + 7) // 8
        assert producer._scope_index_order is None
    finally:
        release.set()
        producer.close(drain=False)
        manifest.close()


def test_exact_and_legacy_consumption_reports_form_a_monotonic_union(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    entered = threading.Event()
    release = threading.Event()
    scope = LocalShardScope((10, 20, 30, 40), rank_id=0, world_size=1)

    def cost_row(_index: int) -> object:
        entered.set()
        assert release.wait(timeout=2.0)
        return object()

    producer = CostProducer(
        manifest,
        lambda _row: 1,
        lambda index: f"sample-{index}",
        cost_row,
        scope=scope,
        poll_interval=0.001,
    ).start()
    try:
        assert entered.wait(timeout=1.0)
        reader = producer.reader()
        reader.report_consumed_indexes((40,))
        assert producer.status().consumer_coverage == 1

        # The legacy raw-index watermark covers 10/20/30. Index 40 remains an
        # exact sparse report, so the union covers all four without overlap.
        reader.report_consumed(31)
        assert producer.status().consumer_coverage == 4

        # Exact reports already covered by the prefix do not double count.
        reader.report_consumed_indexes((20, 40))
        status = producer.status()
        assert status.consumer_watermark == 31
        assert status.consumer_coverage == 4
    finally:
        release.set()
        producer.close(drain=False)
        manifest.close()


def test_exact_consumption_rejects_indexes_outside_deferred_scope(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    scope = LocalShardScope((2, 4), rank_id=0, world_size=1)
    producer = CostProducer(
        manifest,
        lambda _row: 1,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
    )
    reader = producer.reader()

    with pytest.raises(CostScopeError, match="outside the declared"):
        reader.report_consumed_indexes((3,))

    assert producer.status().consumer_coverage == 0
    reader.close()
    producer.close(drain=False)
    manifest.close()


def test_exact_consumption_uses_compact_scope_membership_without_sorting(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    entered = threading.Event()
    release = threading.Event()
    scope = LocalShardScope((9, 1, 7, 3), rank_id=0, world_size=1)

    def cost_row(_index: int) -> object:
        entered.set()
        assert release.wait(timeout=2.0)
        return object()

    producer = CostProducer(
        manifest,
        lambda _row: 1,
        lambda index: f"sample-{index}",
        cost_row,
        scope=scope,
        poll_interval=0.001,
    ).start()
    try:
        assert entered.wait(timeout=1.0)
        assert scope._index_lookup == frozenset(scope.indexes)
        assert producer._scope_index_order is None

        producer.reader().report_consumed_indexes((7, 1))

        assert producer.status().consumer_coverage == 2
        assert producer._scope_index_order is None
    finally:
        release.set()
        producer.close(drain=False)
        manifest.close()


def test_manifest_cost_source_unbound_miss_requires_a_producer(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    calls: list[object] = []
    source = ManifestCostSource(
        manifest,
        lambda row: calls.append(row) or 7,
        lambda _index: "sample",
    )

    with pytest.raises(RuntimeError, match="miss has no producer"):
        source.cost_for(0, object())

    assert calls == []
    assert manifest.lookup("sample") is None


def test_reader_wait_for_uses_one_batch_lookup_when_manifest_is_warm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    scope = LocalShardScope(range(3), rank_id=0, world_size=1)
    producer = CostProducer(
        manifest,
        lambda row: int(row) + 1,
        lambda index: f"sample-{index}",
        lambda index: index,
        scope=scope,
        poll_interval=0.001,
    ).start()
    try:
        assert producer.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
        reader = producer.reader()
        point_lookups = 0
        original_lookup = manifest._lookup_local

        def count_point_lookup(sample_id: str, *, blocking: bool) -> int | None:
            nonlocal point_lookups
            point_lookups += 1
            return original_lookup(sample_id, blocking=blocking)

        monkeypatch.setattr(manifest, "_lookup_local", count_point_lookup)

        assert reader.wait_for((2, 0, 1)) == {2: 3, 0: 1, 1: 2}
        assert point_lookups == 0
    finally:
        producer.close(drain=False)
        manifest.close()


def test_reader_wait_for_discards_batch_result_when_scope_binds_during_lookup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deferred producer bind cannot turn a manifest-wide hit into a local one."""

    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    callback_started = threading.Event()
    release_callback = threading.Event()

    def cost_row(index: int) -> int:
        callback_started.set()
        assert release_callback.wait(timeout=2.0)
        return index + 7

    producer = CostProducer(
        manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
        cost_row,
        scope=scope,
        poll_interval=0.001,
    ).start()
    reader = CostReader(manifest, lambda index: f"sample-{index}")
    lookup_entered = threading.Event()
    binding_done = threading.Event()
    lookup_namespaces: list[bool] = []

    def lookup(
        sample_ids: Sequence[str],
        *,
        blocking: bool,
        local: bool,
    ) -> dict[str, int]:
        del sample_ids, blocking
        lookup_namespaces.append(local)
        if len(lookup_namespaces) == 1:
            lookup_entered.set()
            assert binding_done.wait(timeout=1.0)
            # This value represents a row visible in the pre-bind,
            # manifest-wide namespace. It must never escape after binding.
            return {"sample-0": 99}
        return {"sample-0": 7} if local else {"sample-0": 99}

    monkeypatch.setattr(manifest, "_lookup_many", lookup)
    result: list[object] = []

    def wait_for_cost() -> None:
        try:
            result.append(reader.wait_for((0,), timeout=1.0))
        except BaseException as error:  # pragma: no cover - assertion context
            result.append(error)

    waiter = threading.Thread(target=wait_for_cost)
    waiter.start()
    try:
        assert callback_started.wait(timeout=1.0)
        assert lookup_entered.wait(timeout=1.0)
        reader._bind_producer(producer, scope=scope, identity=None)
        binding_done.set()
        waiter.join(timeout=1.0)
        assert not waiter.is_alive()
        assert result == [{0: 7}]
        assert lookup_namespaces == [False, True]
    finally:
        binding_done.set()
        release_callback.set()
        waiter.join(timeout=1.0)
        reader.close()
        producer.close(drain=False)
        manifest.close()


def test_reader_wait_for_preset_cancel_skips_sample_ids_and_lookup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    sample_id_calls: list[int] = []
    lookup_calls = 0
    reader = CostReader(
        manifest,
        lambda index: sample_id_calls.append(index) or f"sample-{index}",
    )

    def count_lookup(*_args: Any, **_kwargs: Any) -> dict[str, int]:
        nonlocal lookup_calls
        lookup_calls += 1
        return {}

    monkeypatch.setattr(manifest, "_lookup_many", count_lookup)
    cancel_event = threading.Event()
    cancel_event.set()
    try:
        with pytest.raises(CostProducerCancelled, match="wait was cancelled"):
            reader.wait_for((0,), cancel_event=cancel_event)
        assert sample_id_calls == []
        assert lookup_calls == 0
    finally:
        reader.close()
        manifest.close()


@pytest.mark.parametrize("interruption", ["cancel", "close"])
def test_reader_wait_for_rechecks_interruption_after_batch_lookup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interruption: str,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    reader = CostReader(manifest, lambda index: f"sample-{index}")
    cancel_event = threading.Event()

    def interrupt_lookup(
        _sample_ids: Sequence[str],
        *,
        blocking: bool,
        local: bool,
    ) -> dict[str, int]:
        assert not blocking
        assert not local
        if interruption == "cancel":
            cancel_event.set()
        else:
            reader.close()
        return {"sample-0": 1}

    monkeypatch.setattr(manifest, "_lookup_many", interrupt_lookup)
    try:
        error = (
            pytest.raises(CostProducerCancelled, match="wait was cancelled")
            if interruption == "cancel"
            else pytest.raises(RuntimeError, match="CostReader is closed")
        )
        with error:
            reader.wait_for((0,), cancel_event=cancel_event)
        assert reader.status().request_count == 0
    finally:
        reader.close()
        manifest.close()


@pytest.mark.parametrize("interruption", ["cancel", "close"])
def test_reader_wait_for_rechecks_interruption_after_warm_hit_accounting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interruption: str,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    manifest.put("sample-0", 1)
    reader = CostReader(manifest, lambda index: f"sample-{index}")
    cancel_event = threading.Event()
    original_record = reader._record_request_batch

    def interrupt_after_accounting(count: int) -> None:
        original_record(count)
        if interruption == "cancel":
            cancel_event.set()
        else:
            reader.close()

    monkeypatch.setattr(reader, "_record_request_batch", interrupt_after_accounting)
    try:
        error = (
            pytest.raises(CostProducerCancelled, match="wait was cancelled")
            if interruption == "cancel"
            else pytest.raises(RuntimeError, match="CostReader is closed")
        )
        with error:
            reader.wait_for((0,), cancel_event=cancel_event)
        assert reader.status().request_count == 1
    finally:
        reader.close()
        manifest.close()


def test_reader_wait_for_batch_lookup_uses_remaining_group_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    reader = CostReader(manifest, lambda index: f"sample-{index}")
    fallback_timeouts: list[float | None] = []

    def slow_miss(
        _sample_ids: Sequence[str],
        *,
        blocking: bool,
        local: bool,
    ) -> dict[str, int]:
        assert not blocking
        assert not local
        time.sleep(0.02)
        return {}

    def capture_timeout(
        _index: int,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> int:
        del cancel_event
        fallback_timeouts.append(timeout)
        raise TimeoutError("expected fallback timeout")

    monkeypatch.setattr(manifest, "_lookup_many", slow_miss)
    monkeypatch.setattr(reader, "get", capture_timeout)
    try:
        with pytest.raises(TimeoutError, match="expected fallback timeout"):
            reader.wait_for((0,), timeout=0.01)
        assert fallback_timeouts == [0.0]
    finally:
        reader.close()
        manifest.close()


def test_manifest_batch_lookup_keeps_rank_local_shards_isolated(tmp_path: Path) -> None:
    path = tmp_path / "costs"
    rank_zero = CostManifest(path, CostContext("v1"), rank=0)
    rank_one = CostManifest(path, CostContext("v1"), rank=1)
    try:
        assert rank_zero._publish_local_many((("shared", 3),), blocking=True) == {
            "shared": 3
        }
        assert rank_one._publish_local_many((("shared", 5),), blocking=True) == {
            "shared": 5
        }

        assert rank_zero._lookup_many(("shared",), blocking=True, local=True) == {
            "shared": 3
        }
        assert rank_one._lookup_many(("shared",), blocking=True, local=True) == {
            "shared": 5
        }
        with pytest.raises(ValueError, match="conflicting costs"):
            rank_zero._lookup_many(("shared",), blocking=True, local=False)
    finally:
        rank_one.close()
        rank_zero.close()


def test_manifest_lookup_index_streams_many_duplicate_shards(
    tmp_path: Path,
) -> None:
    """A duplicate-sample lookup must not materialize every matching row."""

    manifest = CostManifest(tmp_path / "streaming-lookup", CostContext("v1"), rank=0)
    original_index = manifest._index
    try:
        # ``cost_rows`` is normally populated from rank shard files.  Insert a
        # large duplicate fan-out directly to exercise the point-lookup path
        # without creating thousands of files or invoking append bookkeeping.
        with manifest._local_lock(blocking=True):
            manifest._index.executemany(
                "INSERT INTO cost_rows(sample_id, shard, cost) VALUES (?, ?, ?)",
                (("duplicate", f"costs.rank-{shard}", 7) for shard in range(10_000)),
            )
            manifest._index.commit()

        class CursorWithoutFetchall:
            def __init__(self, cursor: Any) -> None:
                self._cursor = cursor

            def fetchone(self) -> Any:
                return self._cursor.fetchone()

            def __iter__(self):
                return iter(self._cursor)

            def fetchall(self) -> Any:
                raise AssertionError("point lookup must stream the result cursor")

        class ConnectionWithoutFetchall:
            def __init__(self, connection: Any) -> None:
                self._connection = connection

            def execute(self, sql: str, parameters: Any = ()) -> Any:
                return CursorWithoutFetchall(self._connection.execute(sql, parameters))

        # The private helper only needs ``execute``; wrapping the connection
        # makes accidental regression to ``cursor.fetchall()`` fail loudly.
        manifest._index = ConnectionWithoutFetchall(original_index)  # type: ignore[assignment]
        assert manifest._lookup_index("duplicate") == 7
    finally:
        manifest._index = original_index
        manifest.close()


def test_producer_batches_rank_local_terminal_state_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    scope = LocalShardScope(range(5), rank_id=0, world_size=1)
    lookup_batches: list[tuple[str, ...]] = []
    original_lookup = manifest._lookup_local_result_many

    def count_batches(
        sample_ids: Sequence[str], *, blocking: bool
    ) -> dict[str, tuple[int | None, CostFailure | None]]:
        lookup_batches.append(tuple(sample_ids))
        return original_lookup(sample_ids, blocking=blocking)

    monkeypatch.setattr(manifest, "_lookup_local_result_many", count_batches)
    producer = CostProducer(
        manifest,
        lambda row: int(row) + 1,
        lambda index: f"sample-{index}",
        lambda index: index,
        scope=scope,
        publish_batch_size=3,
        poll_interval=0.001,
    ).start()
    try:
        assert producer.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
        assert lookup_batches == [
            ("sample-0", "sample-1", "sample-2"),
            ("sample-3", "sample-4"),
        ]
    finally:
        producer.close(drain=False)
        manifest.close()


def test_producer_batch_terminal_reads_preserve_sticky_local_failure(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    scope = LocalShardScope(range(3), rank_id=0, world_size=1)
    identity = manifest._ensure_identity(_identity_for_scope(scope))
    manifest.record_failure(
        "sample-1",
        stage="cost_fn",
        error="known failure",
        index=1,
        local=True,
    )
    calls: list[int] = []
    producer = CostProducer(
        manifest,
        lambda row: int(row) + 1,
        lambda index: f"sample-{index}",
        lambda index: calls.append(index) or index,
        scope=scope,
        identity=identity,
        publish_batch_size=3,
        poll_interval=0.001,
    ).start()
    try:
        with pytest.raises(CostProducerError, match="durable per-index failures"):
            producer.wait(timeout=2.0)
        assert calls == [0, 2]
        assert producer.status().failed_count == 1
    finally:
        producer.close(drain=False)
        manifest.close()


def test_manifest_batch_terminal_lookup_keeps_cost_authoritative_and_local(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    rank_zero = CostManifest(path, CostContext("v1"), rank=0)
    rank_one = CostManifest(path, CostContext("v1"), rank=1)
    try:
        rank_zero.record_failure(
            "failed",
            stage="cost_fn",
            error="rank-zero failure",
            local=True,
        )
        rank_one._publish_local_many(
            (("failed", 9), ("published", 11)),
            blocking=True,
        )
        assert rank_zero._lookup_local_result_many(
            ("failed", "published"), blocking=True
        ) == {
            "failed": (
                None,
                rank_zero._lookup_failure_local("failed", blocking=True),
            ),
            "published": (None, None),
        }
        assert rank_one._lookup_local_result_many(
            ("failed", "published"), blocking=True
        ) == {
            "failed": (9, None),
            "published": (11, None),
        }
    finally:
        rank_one.close()
        rank_zero.close()


def test_manifest_cost_source_waits_for_concurrent_publication_without_computing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    started = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    def cost_row(_index: int) -> int:
        started.set()
        assert release.wait(timeout=2.0)
        return 17

    producer = CostProducer(
        manifest,
        lambda row: calls.append(threading.current_thread().name) or row,
        lambda _index: "sample",
        cost_row,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        wait_timeout=1.0,
        poll_interval=0.001,
    ).start()
    reader = producer.reader()
    wait_entered = threading.Event()
    original_wait_once = reader._wait_once

    def observe_wait(*args: Any, **kwargs: Any) -> None:
        wait_entered.set()
        original_wait_once(*args, **kwargs)

    monkeypatch.setattr(reader, "_wait_once", observe_wait)
    assert started.wait(timeout=1.0)
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(reader.get, 0, timeout=1.0)
        assert wait_entered.wait(timeout=1.0)
        release.set()
        assert result.result(timeout=1.0) == 17
    reader_status = reader.status()
    assert reader_status.request_count == 1
    assert reader_status.immediate_hit_count == 0
    assert reader_status.waited_miss_count == 1
    assert reader_status.max_wait_seconds > 0.0
    assert reader_status.first_wait_request == 1
    assert reader_status.first_immediate_hit_request is None
    assert len(reader_status.wait_events) == 1
    wait_event = reader_status.wait_events[0]
    assert wait_event.index == 0
    assert wait_event.scope_position == 0
    assert wait_event.request_number == 1
    assert wait_event.elapsed_seconds > 0.0
    assert wait_event.published_count_at_miss == 0
    assert wait_event.published_count_at_resolve == 1
    assert wait_event.published_count_delta == 1
    assert wait_event.producer_position_at_miss == 0
    assert wait_event.producer_position_at_resolve == 1
    assert wait_event.position_gap_at_miss == 1
    assert wait_event.position_gap_at_resolve == 0
    assert wait_event.publication_buffer_count_at_miss == 0
    assert wait_event.producer_stage_at_miss in {"cost_row", "cost_fn"}
    assert reader_status.wait_events_dropped == 0
    producer.close(drain=False)
    assert calls == ["anydataset-cost-producer"]


def test_reader_counts_batched_warm_requests_as_immediate_hits(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    scope = LocalShardScope(range(3), rank_id=0, world_size=1)
    producer = CostProducer(
        manifest,
        lambda row: int(row) + 1,
        lambda index: f"sample-{index}",
        lambda index: index,
        scope=scope,
        poll_interval=0.001,
    ).start()
    reader = producer.reader()
    try:
        producer.wait(timeout=2.0)
        assert reader.wait_for(range(3)) == {0: 1, 1: 2, 2: 3}
        assert reader.try_get(0) == 1
        status = reader.status()
        assert status.request_count == 4
        assert status.immediate_hit_count == 4
        assert status.waited_miss_count == 0
        assert status.max_wait_seconds == 0.0
        assert status.first_wait_request is None
        assert status.first_immediate_hit_request == 1
    finally:
        producer.close(drain=False)
        manifest.close()


def test_reader_wait_event_history_is_bounded(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    reader = CostReader(manifest, lambda index: f"sample-{index}")
    try:
        for index in range(257):
            reader._record_request(waited=True, elapsed=0.01, index=index)

        status = reader.status()
        assert status.waited_miss_count == 257
        assert len(status.wait_events) == 256
        assert status.wait_events[0].request_number == 2
        assert status.wait_events[-1].request_number == 257
        assert status.wait_events_dropped == 1
    finally:
        reader.close()
        manifest.close()


def test_reader_wait_event_uses_scope_position_for_shuffled_demand(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    reader = CostReader(
        manifest,
        lambda index: f"sample-{index}",
        scope=LocalShardScope(range(8)),
    )
    miss = CostProducerStatus(
        phase=CostProducerPhase.RUNNING,
        published_count=0,
        next_position=0,
        queue_depth=3,
        current_stage="cost_row",
    )
    resolved = CostProducerStatus(
        phase=CostProducerPhase.RUNNING,
        published_count=8,
        next_position=8,
    )
    try:
        reader._record_request(
            waited=True,
            elapsed=0.1,
            index=7,
            scope_position=7,
            producer_status_at_miss=miss,
            producer_status_at_resolve=resolved,
        )

        event = reader.status().wait_events[0]
        assert event.request_number == 1
        assert event.position_gap_at_miss == 8
        assert event.position_gap_at_resolve == 0
        assert event.published_count_delta == 8
        assert event.publication_buffer_count_at_miss == 3
        assert event.producer_stage_at_miss == "cost_row"
    finally:
        reader.close()
        manifest.close()


def test_reader_wait_for_reuses_partial_batch_hits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, dict[str, object]]] = []

    def capture(
        _writer: Any,
        message: str,
        *,
        event: str,
        fields: Any,
    ) -> None:
        events.append((event, {"message": message, **dict(fields)}))

    monkeypatch.setattr(cost_module, "_write_cost_diagnostic", capture)
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    scope = LocalShardScope(range(2), rank_id=0, world_size=1)
    identity = manifest._ensure_identity(_identity_for_scope(scope))
    manifest._publish_local_many((("sample-0", 1),), blocking=True)
    started = threading.Event()
    release = threading.Event()

    def cost_row(index: int) -> int:
        assert index == 1
        started.set()
        assert release.wait(timeout=2.0)
        return index

    producer = CostProducer(
        manifest,
        lambda row: int(row) + 1,
        lambda index: f"sample-{index}",
        cost_row,
        scope=scope,
        identity=identity,
        publish_batch_size=1,
        poll_interval=0.001,
        warn_after=10.0,
    ).start()
    reader = producer.reader()
    point_lookups: list[tuple[str, str]] = []
    original_lookup = manifest._lookup_local

    def count_point_lookup(sample_id: str, *, blocking: bool) -> int | None:
        point_lookups.append((threading.current_thread().name, sample_id))
        return original_lookup(sample_id, blocking=blocking)

    monkeypatch.setattr(manifest, "_lookup_local", count_point_lookup)
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(reader.wait_for, range(2), timeout=1.0)
        assert started.wait(timeout=1.0)
        assert not result.done()
        release.set()
        assert result.result(timeout=1.0) == {0: 1, 1: 2}
    status = reader.status()
    reader_lookups = [
        sample_id
        for thread_name, sample_id in point_lookups
        if thread_name.startswith("ThreadPoolExecutor")
    ]
    assert "sample-0" not in reader_lookups
    assert "sample-1" in reader_lookups
    assert status.request_count == 2
    assert status.immediate_hit_count == 1
    assert status.waited_miss_count == 1
    assert status.first_immediate_hit_request == 1
    assert status.first_wait_request == 2
    warnings = [
        fields for event, fields in events if event == "cost_producer_steady_state_wait"
    ]
    assert len(warnings) == 1
    assert warnings[0]["reason"] == "steady_state_wait"
    assert warnings[0]["request_number"] == 2
    assert warnings[0]["rank_id"] == 0
    assert warnings[0]["scope_digest"] == scope.digest
    assert warnings[0]["dominant_stage"] in {"cost_row", "publish"}
    assert warnings[0]["wait_seconds"] > 0.0
    assert warnings[0]["execution_scope"] == "background_or_foreground_reader"
    assert warnings[0]["blocks_train_loop"] is None
    producer.close(drain=False)
    manifest.close()


def test_reader_wait_for_preserves_batch_miss_when_publish_races_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A row published after the batch probe is still a waited miss."""

    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    manifest.put("sample-0", 1)
    original_lookup_many = manifest._lookup_many

    def publish_after_probe(
        sample_ids: Sequence[str],
        *,
        blocking: bool,
        local: bool,
    ) -> dict[str, int]:
        result = original_lookup_many(
            sample_ids,
            blocking=blocking,
            local=local,
        )
        if "sample-1" in sample_ids and "sample-1" not in result:
            # This publication is deliberately between the successful batch
            # lookup and ``wait_for``'s fallback ``get`` call.
            manifest.put("sample-1", 2)
        return result

    monkeypatch.setattr(manifest, "_lookup_many", publish_after_probe)
    reader = CostReader(manifest, lambda index: f"sample-{index}")
    try:
        assert reader.wait_for((0, 1), timeout=1.0) == {0: 1, 1: 2}
        status = reader.status()
        assert status.request_count == 2
        assert status.immediate_hit_count == 1
        assert status.waited_miss_count == 1
    finally:
        reader.close()
        manifest.close()


def test_manifest_cost_source_persists_cost_wait_timing(tmp_path: Path) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)

    def cost_row(_index: int) -> int:
        time.sleep(0.03)
        return 23

    producer = CostProducer(
        manifest,
        lambda row: row,
        lambda _index: "sample",
        cost_row,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        wait_timeout=1.0,
        poll_interval=0.001,
    ).start()

    assert producer.reader().get(0, timeout=1.0) == 23
    producer.close(drain=False)

    event_paths = list((tmp_path / "anydataset-home" / "logs").glob("*/events.jsonl"))
    assert len(event_paths) == 1
    events = [
        json.loads(line)
        for line in event_paths[0].read_text(encoding="utf-8").splitlines()
    ]
    waits = [event for event in events if event["event"] == "cost_wait"]
    assert len(waits) == 1
    fields = waits[0]["fields"]
    assert fields["index"] == 0
    assert fields["last_wait_seconds"] > 0.0
    assert fields["total_wait_seconds"] == fields["last_wait_seconds"]
    assert fields["average_wait_seconds"] == fields["last_wait_seconds"]
    assert fields["wait_count"] == 1
    assert fields["manifest_path"] == str(path)
    assert fields["rank"] == 0
    assert fields["execution_scope"] == "background_or_foreground_reader"
    assert fields["blocks_train_loop"] is None
    assert not (path / "events.jsonl").exists()


def test_manifest_cost_source_wait_log_failure_does_not_mask_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)

    def cost_row(_index: int) -> int:
        time.sleep(0.03)
        return 23

    producer = CostProducer(
        manifest,
        lambda row: row,
        lambda _index: "sample",
        cost_row,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        wait_timeout=1.0,
        poll_interval=0.001,
    ).start()

    def fail_log(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("run log is not writable")

    monkeypatch.setattr(cost_module, "write_info", fail_log)
    try:
        assert producer.reader().get(0, timeout=1.0) == 23
    finally:
        producer.close(drain=False)


def test_manifest_cost_source_times_out_without_a_publication(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    calls: list[object] = []
    started = threading.Event()
    release = threading.Event()

    def cost_row(_index: int) -> object:
        started.set()
        release.wait(timeout=2.0)
        return object()

    producer = CostProducer(
        manifest,
        lambda row: calls.append(row) or 7,
        lambda _index: "sample",
        cost_row,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        wait_timeout=1.0,
        poll_interval=0.001,
    ).start()

    try:
        assert started.wait(timeout=1.0)
        with pytest.raises(TimeoutError, match="producer-published cost"):
            producer.reader().get(0, timeout=0.01)
        assert calls == []
        assert manifest.lookup("sample") is None
    finally:
        release.set()
        producer.wait(timeout=2.0)
        producer.close(drain=False)


def test_manifest_cost_source_timeout_log_failure_preserves_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    started = threading.Event()
    release = threading.Event()

    def cost_row(_index: int) -> object:
        started.set()
        release.wait(timeout=2.0)
        return object()

    producer = CostProducer(
        manifest,
        lambda _row: 7,
        lambda _index: "sample",
        cost_row,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        wait_timeout=1.0,
        poll_interval=0.001,
    ).start()

    def fail_log(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("run log is not writable")

    monkeypatch.setattr(cost_module, "write_warning", fail_log)
    try:
        assert started.wait(timeout=1.0)
        with pytest.raises(TimeoutError, match="producer-published cost"):
            producer.reader().get(0, timeout=0.01)
    finally:
        release.set()
        producer.wait(timeout=2.0)
        producer.close(drain=False)


def test_manifest_cost_source_surfaces_background_producer_error(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    producer_threads: list[str] = []

    def fail(_row: object) -> int:
        producer_threads.append(threading.current_thread().name)
        raise ValueError("cost failed")

    producer = CostProducer(
        manifest,
        fail,
        lambda _index: "sample",
        lambda _index: object(),
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        retries=0,
        wait_timeout=1.0,
        poll_interval=0.001,
    ).start()

    try:
        with pytest.raises(CostProductionError, match="cost production failed") as exc:
            producer.reader().get(0, timeout=1.0)
    finally:
        producer.close(drain=False)

    assert exc.value.failure.error_type == "ValueError"
    assert producer_threads == ["anydataset-cost-producer"]
    assert manifest.lookup("sample") is None


def test_legacy_cost_source_failure_retention_growth_is_diagnosed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, dict[str, object]]] = []

    def capture(
        _writer: Any,
        message: str,
        *,
        event: str,
        fields: Any,
    ) -> None:
        events.append((event, {"message": message, **dict(fields)}))

    monkeypatch.setattr(cost_module, "_write_cost_diagnostic", capture)
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    source = ManifestCostSource(
        manifest,
        lambda _row: (_ for _ in ()).throw(ValueError("bad cost")),
        lambda index: f"sample-{index}",
        prefetch_window=3,
    )
    source.bind(lambda _index: object())
    source._prefetch_submit = source._submit_internal
    try:
        assert source.prefetch_indexes(range(3)) == 3
        deadline = time.monotonic() + 2.0
        while len(source._producer_errors) < 3 and time.monotonic() < deadline:
            time.sleep(0.001)
        assert len(source._producer_errors) == 3
        growth = [
            fields
            for event, fields in events
            if event == "cost_source_failure_retention_growth"
        ]
        assert len(growth) == 1
        assert growth[0]["retained_error_count"] == 1
        assert growth[0]["error_retention_bounded"] is True
        assert growth[0]["error_detail_limit"] == 128
    finally:
        source.close()
        manifest.close()


def test_legacy_prefetch_rechecks_durable_failure_after_preview_eviction(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "durable-recheck", CostContext("v1"), rank=0)
    source = ManifestCostSource(
        manifest,
        lambda _row: 7,
        lambda index: f"sample-{index}",
        prefetch_window=2,
        failure_detail_limit=1,
    )
    source.bind(lambda _index: object())
    source._prefetch_submit = source._submit_internal
    manifest.record_failure(
        "sample-0",
        stage="cost_fn",
        error="durable failure",
        index=0,
    )
    try:
        assert source._submit_internal(0) is False
        assert source._producer_queue.empty()
    finally:
        source.close()
        manifest.close()


def test_legacy_failure_preview_eviction_recovers_from_durable_ledger(
    tmp_path: Path,
) -> None:
    path = tmp_path / "legacy-ledger"
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    source = ManifestCostSource(
        manifest,
        lambda _row: (_ for _ in ()).throw(ValueError("background bad")),
        lambda index: f"sample-{index}",
        prefetch_window=2,
        failure_detail_limit=1,
    )
    source.bind(lambda _index: object())
    source._prefetch_submit = source._submit_internal
    try:
        assert source.prefetch_indexes((0, 1)) == 2
        deadline = time.monotonic() + 2.0
        while source._producer_error_seen_count < 2 and time.monotonic() < deadline:
            time.sleep(0.001)
        assert source._producer_error_seen_count == 2
        assert tuple(source._producer_errors) == (1,)
        with sqlite3.connect(path / "costs.index.sqlite3") as index:
            rows = index.execute(
                "SELECT sample_id, local_index, error_type, message "
                "FROM legacy_failure_rows ORDER BY local_index"
            ).fetchall()
        assert rows == [
            ("sample-0", 0, "ValueError", "background bad"),
            ("sample-1", 1, "ValueError", "background bad"),
        ]
        with pytest.raises(
            RuntimeError, match="background cost producer failed"
        ) as exc:
            source._raise_producer_error(0)
        assert isinstance(exc.value.__cause__, RuntimeError)
        assert "ValueError: background bad" in str(exc.value.__cause__)
    finally:
        source.close()
        manifest.close()

    # The marker is manifest-backed, so a fresh source can still report an
    # evicted detail after the original process-local preview is gone.
    reopened_manifest = CostManifest(path, CostContext("v1"), rank=0)
    reopened = ManifestCostSource(
        reopened_manifest,
        lambda _row: 7,
        lambda index: f"sample-{index}",
        failure_detail_limit=1,
    )
    try:
        with pytest.raises(RuntimeError, match="background cost producer failed"):
            reopened._raise_producer_error(0)
    finally:
        reopened.close()
        reopened_manifest.close()


def test_legacy_failure_preview_does_not_retain_callback_traceback_locals(
    tmp_path: Path,
) -> None:
    class CallbackPayload:
        pass

    payload_holder = [CallbackPayload()]
    payload_ref = weakref.ref(payload_holder[0])
    manifest = CostManifest(tmp_path / "lightweight-error", CostContext("v1"), rank=0)
    source = ManifestCostSource(
        manifest,
        lambda _row: 1,
        lambda _index: "sample",
        failure_detail_limit=1,
    )

    def fail_with_large_local() -> None:
        retained_by_traceback = payload_holder[0]
        assert retained_by_traceback is not None
        raise ValueError("bounded failure")

    try:
        try:
            fail_with_large_local()
        except ValueError as error:
            source._remember_producer_error(0, error)
        payload_holder.clear()

        # The preview stores only type/message text, so the callback frame and
        # its potentially large locals are reclaimable immediately under CPython.
        assert payload_ref() is None
        with pytest.raises(
            RuntimeError, match="background cost producer failed"
        ) as raised:
            source._raise_producer_error(0)
        assert isinstance(raised.value.__cause__, RuntimeError)
        assert str(raised.value.__cause__) == "ValueError: bounded failure"
    finally:
        source.close()
        manifest.close()


def test_legacy_failure_marker_is_retryable_but_sticky_failure_is_not(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "legacy-retry", CostContext("v1"), rank=0)
    should_fail = True

    def cost_fn(_row: object) -> int:
        if should_fail:
            raise ValueError("retry me")
        return 11

    source = ManifestCostSource(
        manifest,
        cost_fn,
        lambda _index: "sample",
        prefetch_window=1,
        failure_detail_limit=1,
    )
    source.bind(lambda _index: object())
    source._prefetch_submit = source._submit_internal
    try:
        assert source.prefetch_indexes((0,)) == 1
        deadline = time.monotonic() + 2.0
        while source._producer_error_seen_count < 1 and time.monotonic() < deadline:
            time.sleep(0.001)
        with pytest.raises(ValueError, match="retry me"):
            source.compute_if_missing(0, object())
        assert source._legacy_failure_for_index(0) is None
        should_fail = False
        assert source.compute_if_missing(0, object()) == 11
        manifest.record_failure(
            "sticky",
            stage="cost_fn",
            error="do not retry",
            index=1,
        )
        sticky = ManifestCostSource(
            manifest,
            lambda _row: 13,
            lambda index: "sticky" if index == 1 else "other",
        )
        try:
            with pytest.raises(CostProductionError, match="do not retry"):
                sticky.compute_if_missing(1, object())
        finally:
            sticky.close()
    finally:
        source.close()
        manifest.close()


def test_clear_failure_removes_legacy_retry_marker(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "clear-legacy-marker", CostContext("v1"), rank=0)
    try:
        manifest._record_legacy_failure(
            "sample",
            error=ValueError("retryable"),
            index=0,
        )
        assert manifest._lookup_legacy_failure("sample") is not None
        manifest.clear_failure("sample")
        assert manifest._lookup_legacy_failure("sample") is None
    finally:
        manifest.close()


def test_missing_local_coverage_returns_bounded_preview_and_count(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "coverage-gap", CostContext("v1"), rank=0)
    try:
        gap = manifest._missing_local_coverage(
            (f"sample-{index}" for index in range(1_000)),
            preview_limit=3,
        )
        assert gap.count == 1_000
        assert gap.preview == ("sample-0", "sample-1", "sample-2")
    finally:
        manifest.close()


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


def test_manifest_cost_source_multi_rank_warm_with_multiple_claims(
    tmp_path: Path,
) -> None:
    """Simulate two torchrun ranks warming shared and rank-local samples."""

    context = get_context("spawn")
    counts = context.Array("i", [0] * 8)
    start = context.Barrier(2)
    output = context.Queue()
    path = str(tmp_path / "costs")
    processes = [
        context.Process(
            target=_multi_rank_cost_worker,
            args=(path, rank, counts, start, output),
        )
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    try:
        results = [output.get(timeout=20.0) for _ in processes]
        for process in processes:
            process.join(timeout=20.0)
            assert not process.is_alive()
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5.0)
        output.close()
        output.join_thread()

    assert all(result[0] == "ok" for result in results), results
    assert sorted(result[1] for result in results) == [0, 1]
    assert sorted(result[2] for result in results) == [0, 1]
    by_rank = {result[1]: result for result in results}
    assert by_rank[0][4] == [index * 10 + 1 for index in [0, 1, 2, 3, 4, 5]]
    assert by_rank[1][4] == [index * 10 + 1 for index in [0, 1, 2, 3, 6, 7]]
    assert list(counts) == [1] * 8
    with CostManifest(path, CostContext("v1"), rank=0) as reader:
        assert [reader.lookup(f"sample-{index}") for index in range(8)] == [
            index * 10 + 1 for index in range(8)
        ]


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


def test_manifest_cost_source_compute_releases_failed_claim(tmp_path: Path) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)

    def fail(_row: object) -> int:
        raise RuntimeError("cost failed")

    failing = ManifestCostSource(manifest, fail, lambda _index: "sample")
    with pytest.raises(RuntimeError, match="cost failed"):
        failing.compute_if_missing(0, object())
    assert not manifest._has_active_claim("sample")

    succeeding = ManifestCostSource(
        manifest,
        lambda _row: 7,
        lambda _index: "sample",
    )
    assert succeeding.compute_if_missing(0, object()) == 7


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


def test_legacy_prefetch_uses_explicit_caller_indexes(tmp_path: Path) -> None:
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


def test_legacy_prefetch_skips_an_active_claim(tmp_path: Path) -> None:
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


def test_legacy_prefetch_rejects_unbounded_index_iterable(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    source = ManifestCostSource(
        manifest,
        lambda row: row,
        lambda index: f"sample-{index}",
        prefetch=lambda _index: False,
        prefetch_window=1,
    )

    with pytest.raises(ValueError, match="maximum batch size"):
        source.prefetch_indexes(
            range(cost_module._MAX_COST_BATCH_ENTRIES + 1)
        )


def test_manifest_identity_rank_must_match_selected_shard(tmp_path: Path) -> None:
    identity = CostIdentity("v1", rank_id=1, world_size=2)
    with pytest.raises(CostScopeError, match="identity rank"):
        CostManifest(tmp_path / "costs", identity, rank=0)


def test_attach_producer_rejects_scope_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    producer_scope = LocalShardScope((0, 1), rank_id=0, world_size=1)
    other_scope = LocalShardScope((0, 2), rank_id=0, world_size=1)
    producer = CostProducer(
        manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
        lambda index: index,
        scope=producer_scope,
    )
    source = ManifestCostSource(
        manifest,
        None,
        lambda index: f"sample-{index}",
    )
    with pytest.raises(CostScopeError, match="scope_digest"):
        source.attach_producer(producer, scope=other_scope)


def test_attach_producer_reuses_reader_created_before_attachment(
    tmp_path: Path,
) -> None:
    """Attaching a producer binds the source's existing reader in place."""

    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    source = ManifestCostSource(
        manifest,
        None,
        lambda index: f"sample-{index}",
    )
    early = source.reader()
    producer = CostProducer(
        manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
        lambda index: index + 7,
        scope=scope,
    )

    attached = source.attach_producer(producer, scope=scope)

    assert attached is early
    assert early.producer is producer
    assert early.scope == scope
    source.close()
    # Closing the source only closes its consumer view; the explicitly-owned
    # whole-shard producer remains independent and can still be started.
    producer.start()
    assert producer.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED


def test_producer_retries_publication_without_recomputing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Manifest contention retries the computed value, not user callbacks."""

    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    original_publish = manifest._publish_local_many
    publish_attempts = 0

    def busy_once(
        costs: Any,
        **kwargs: Any,
    ) -> dict[str, int]:
        nonlocal publish_attempts
        publish_attempts += 1
        if publish_attempts == 1:
            raise cost_module._CostManifestBusy("simulated publication contention")
        return original_publish(costs, **kwargs)

    monkeypatch.setattr(manifest, "_publish_local_many", busy_once)
    rows: list[int] = []
    producer = CostProducer(
        manifest,
        lambda row: int(row) + 1,
        lambda index: f"sample-{index}",
        lambda index: rows.append(index) or 10,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        wait_timeout=1.0,
        poll_interval=0.001,
        retry_delay=0.0,
    ).start()

    try:
        status = producer.wait(timeout=2.0)
        assert status.phase is CostProducerPhase.COMPLETED
        assert status.published_count == 1
        assert manifest.lookup("sample-0") == 11
    finally:
        producer.close(drain=False)
        manifest.close()

    assert publish_attempts == 2
    assert rows == [0]


def test_producer_publication_retry_budget_is_not_a_silent_failure_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cross-rank-style busy publication keeps retrying past the hint budget."""

    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    original_publish = manifest._publish_local_many
    publish_attempts = 0
    row_calls: list[int] = []
    fn_calls: list[int] = []

    def busy_three_times(
        costs: Any,
        **kwargs: Any,
    ) -> dict[str, int]:
        nonlocal publish_attempts
        publish_attempts += 1
        if publish_attempts <= 3:
            raise cost_module._CostManifestBusy("simulated cross-rank contention")
        return original_publish(costs, **kwargs)

    monkeypatch.setattr(manifest, "_publish_local_many", busy_three_times)
    producer = CostProducer(
        manifest,
        lambda row: fn_calls.append(int(row)) or int(row) + 1,
        lambda index: f"sample-{index}",
        lambda index: row_calls.append(index) or 10,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        # The default publish_retries=2 is intentionally exceeded.
        wait_timeout=1.0,
        poll_interval=0.001,
        retry_delay=0.0,
    ).start()

    try:
        status = producer.wait(timeout=2.0)
        assert status.phase is CostProducerPhase.COMPLETED
        assert status.published_count == 1
        assert manifest.lookup("sample-0") == 11
    finally:
        producer.close(drain=False)
        manifest.close()

    assert publish_attempts == 4
    assert row_calls == [0]
    assert fn_calls == [10]


def test_producer_lookup_contention_retries_until_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cross-rank SQLite read contention must not become a false failure."""

    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    original_lookup = manifest._lookup_local_result
    lookup_attempts = 0

    def busy_three_times(
        sample_id: str,
        *,
        blocking: bool,
    ) -> tuple[int | None, cost_module.CostFailure | None]:
        nonlocal lookup_attempts
        lookup_attempts += 1
        if lookup_attempts <= 3:
            raise cost_module._CostManifestBusy("simulated DDP sidecar contention")
        return original_lookup(sample_id, blocking=blocking)

    monkeypatch.setattr(manifest, "_lookup_local_result", busy_three_times)
    producer = CostProducer(
        manifest,
        lambda row: int(row) + 1,
        lambda index: f"sample-{index}",
        lambda _index: 10,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        # The default publish_retries=2 is only a warning threshold for
        # manifest operations; the third busy probe must still be retried.
        wait_timeout=1.0,
        poll_interval=0.001,
        retry_delay=0.0,
    ).start()

    try:
        status = producer.wait(timeout=2.0)
        assert status.phase is CostProducerPhase.COMPLETED
        assert status.published_count == 1
        assert manifest._lookup_local("sample-0", blocking=True) == 11
    finally:
        producer.close(drain=False)
        manifest.close()

    assert lookup_attempts >= 4


def test_producer_combined_lookup_preserves_legacy_lookup_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The combined fast path must not bypass an overridden old lookup hook."""

    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    original_lookup = manifest._lookup_local
    lookup_attempts = 0

    def busy_once(sample_id: str, *, blocking: bool) -> int | None:
        nonlocal lookup_attempts
        lookup_attempts += 1
        if lookup_attempts == 1:
            raise cost_module._CostManifestBusy("simulated legacy hook contention")
        return original_lookup(sample_id, blocking=blocking)

    monkeypatch.setattr(manifest, "_lookup_local", busy_once)
    producer = CostProducer(
        manifest,
        lambda row: int(row) + 1,
        lambda index: f"sample-{index}",
        lambda _index: 10,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        wait_timeout=1.0,
        poll_interval=0.001,
        retry_delay=0.0,
    ).start()

    try:
        assert producer.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
    finally:
        producer.close(drain=False)
        manifest.close()

    assert lookup_attempts >= 2


def test_producer_publishes_configured_batches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    original_publish = manifest._publish_local_many
    batches: list[tuple[tuple[str, int], ...]] = []

    def capture_batch(
        costs: Any,
        **kwargs: Any,
    ) -> dict[str, int]:
        batch = tuple(costs)
        batches.append(batch)
        return original_publish(batch, **kwargs)

    monkeypatch.setattr(manifest, "_publish_local_many", capture_batch)
    producer = CostProducer(
        manifest,
        lambda row: int(row) + 1,
        lambda index: f"sample-{index}",
        lambda index: index,
        scope=LocalShardScope(range(7), rank_id=0, world_size=1),
        publish_batch_size=3,
        poll_interval=0.001,
    ).start()

    try:
        status = producer.wait(timeout=2.0)
        assert status.phase is CostProducerPhase.COMPLETED
        assert status.published_count == 7
        assert status.queue_depth == 0
        assert [len(batch) for batch in batches] == [3, 3, 1]
        assert len(manifest) == 7
        assert [manifest.lookup(f"sample-{index}") for index in range(7)] == [
            index + 1 for index in range(7)
        ]
    finally:
        producer.close(drain=False)
        manifest.close()


def test_rank_local_batch_conflict_does_not_partially_append(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    manifest._publish_local("sample-1", 7)

    try:
        with pytest.raises(ValueError, match="manifest cost conflict"):
            manifest._publish_local_many(
                (("sample-0", 3), ("sample-1", 9)),
            )
        assert manifest._lookup_local("sample-0", blocking=True) is None
        assert manifest._lookup_local("sample-1", blocking=True) == 7
        assert (
            len((tmp_path / "costs" / "costs.rank-0.jsonl").read_text().splitlines())
            == 1
        )
    finally:
        manifest.close()


def test_rank_local_batch_replays_jsonl_suffix_after_index_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    original_index_rows = manifest._index_rows
    attempts = 0

    def fail_first_index(costs: Any, shard: Path) -> None:
        nonlocal attempts
        attempts += 1
        original_index_rows(costs, shard)
        if attempts == 1:
            raise RuntimeError("simulated index commit failure")

    monkeypatch.setattr(manifest, "_index_rows", fail_first_index)
    batch = (("sample-0", 3), ("sample-1", 5), ("sample-2", 7))
    shard = tmp_path / "costs" / "costs.rank-0.jsonl"

    try:
        with pytest.raises(RuntimeError, match="simulated index commit failure"):
            manifest._publish_local_many(batch)
        assert len(shard.read_text().splitlines()) == 3
        assert manifest._lookup_local("sample-0", blocking=False) is None
    finally:
        manifest.close()

    with CostManifest(tmp_path / "costs", CostContext("v1"), rank=0) as reopened:
        assert reopened._publish_local_many(batch) == dict(batch)
        assert len(shard.read_text().splitlines()) == 3
        assert [
            reopened._lookup_local(sample_id, blocking=True) for sample_id, _ in batch
        ] == [
            3,
            5,
            7,
        ]
        assert len(reopened) == 3


def test_concurrent_rank_local_batches_count_overlapping_ids_once(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    manifests = (
        CostManifest(path, CostContext("v1"), rank=0),
        CostManifest(path, CostContext("v1"), rank=1),
    )
    batches = (
        (("shared", 3), ("rank-0", 5)),
        (("shared", 3), ("rank-1", 7)),
    )
    barrier = threading.Barrier(2)

    def publish(rank: int) -> dict[str, int]:
        barrier.wait(timeout=2.0)
        return manifests[rank]._publish_local_many(batches[rank])

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = tuple(executor.map(publish, range(2)))
        assert results == tuple(dict(batch) for batch in batches)
        assert len(manifests[0]) == 3
        assert manifests[0].lookup("shared") == 3
        assert manifests[0].lookup("rank-0") == 5
        assert manifests[0].lookup("rank-1") == 7
    finally:
        for manifest in manifests:
            manifest.close()


def test_producer_reports_pending_batch_depth_and_cancellation_discards_it(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    second_started = threading.Event()
    release_second = threading.Event()

    def cost_row(index: int) -> int:
        if index == 1:
            second_started.set()
            assert release_second.wait(timeout=2.0)
        return index

    producer = CostProducer(
        manifest,
        lambda row: int(row) + 1,
        lambda index: f"sample-{index}",
        cost_row,
        scope=LocalShardScope(range(3), rank_id=0, world_size=1),
        publish_batch_size=3,
        poll_interval=0.001,
    ).start()

    try:
        assert second_started.wait(timeout=1.0)
        status = producer.status()
        assert status.queue_depth == 1
        assert status.processed_count == 0
        assert status.next_position == 0
        assert status.published_count == 0
        producer.cancel()
        release_second.set()
        with pytest.raises(CostProducerCancelled):
            producer.wait(timeout=2.0)
        status = producer.status()
        assert status.queue_depth == 0
        assert status.processed_count == 0
        assert status.next_position == 0
        assert manifest._lookup_local("sample-0", blocking=True) is None
        session = manifest._read_producer_session()
        assert session is not None
        assert session[0]["phase"] == CostProducerPhase.CANCELLED.value
    finally:
        release_second.set()
        producer.close(drain=False)
        manifest.close()


def test_producer_batch_failure_keeps_terminal_session_counters_consistent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)

    def fail_publish(*_args: Any, **_kwargs: Any) -> dict[str, int]:
        raise RuntimeError("simulated batch publication failure")

    monkeypatch.setattr(manifest, "_publish_local_many", fail_publish)
    producer = CostProducer(
        manifest,
        lambda row: int(row) + 1,
        lambda index: f"sample-{index}",
        lambda index: index,
        scope=LocalShardScope(range(2), rank_id=0, world_size=1),
        publish_batch_size=2,
        poll_interval=0.001,
    ).start()

    try:
        with pytest.raises(CostProducerError, match="batch publication failed"):
            producer.wait(timeout=2.0)
        status = producer.status()
        assert status.phase is CostProducerPhase.FAILED
        assert status.processed_count == 0
        assert status.published_count == 0
        assert status.next_position == 0
        session = manifest._read_producer_session()
        assert session is not None
        assert session[0]["phase"] == CostProducerPhase.FAILED.value
    finally:
        producer.close(drain=False)
        manifest.close()


@pytest.mark.parametrize(
    "publish_batch_size",
    [0, -1, True, 1.5, cost_module._MAX_COST_BATCH_ENTRIES + 1],
)
def test_producer_rejects_invalid_publish_batch_size(
    tmp_path: Path,
    publish_batch_size: Any,
) -> None:
    manifest = CostManifest(tmp_path / str(publish_batch_size), CostContext("v1"))
    try:
        with pytest.raises((TypeError, ValueError), match="publish_batch_size"):
            CostProducer(
                manifest,
                lambda _row: 1,
                lambda index: f"sample-{index}",
                lambda index: index,
                publish_batch_size=publish_batch_size,
            )
    finally:
        manifest.close()


@pytest.mark.parametrize(
    "compute_workers",
    [0, -1, True, 1.5, cost_module._MAX_COST_COMPUTE_WORKERS + 1],
)
def test_producer_rejects_invalid_compute_workers(
    tmp_path: Path,
    compute_workers: Any,
) -> None:
    manifest = CostManifest(tmp_path / str(compute_workers), CostContext("v1"))
    try:
        with pytest.raises((TypeError, ValueError), match="compute_workers"):
            CostProducer(
                manifest,
                lambda _row: 1,
                lambda index: f"sample-{index}",
                lambda index: index,
                compute_workers=compute_workers,
            )
    finally:
        manifest.close()


def test_producer_reader_is_singleton_under_concurrency(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    producer = CostProducer(
        manifest,
        lambda _row: 1,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
    )

    def get_reader(_index: int) -> CostReader:
        return producer.reader()

    try:
        with ThreadPoolExecutor(max_workers=16) as executor:
            readers = list(executor.map(get_reader, range(100)))
        assert len({id(reader) for reader in readers}) == 1
        assert len(producer._readers) == 1
    finally:
        producer.close(drain=False)


def test_reader_created_before_start_adopts_started_scope(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    producer = CostProducer(
        manifest,
        lambda row: row,
        lambda index: f"sample-{index}",
        lambda _index: 7,
    )
    reader = producer.reader()
    scope = LocalShardScope((0,), rank_id=0, world_size=1)

    producer.start(scope)
    try:
        assert reader.scope == scope
        assert reader.get(0, timeout=2.0) == 7
    finally:
        producer.close(drain=False)


def test_source_attach_then_deferred_start_synchronizes_local_scope(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    source = ManifestCostSource(manifest, None, lambda index: f"sample-{index}")
    early = source.reader()
    producer = CostProducer(
        manifest,
        lambda row: row,
        lambda index: f"sample-{index}",
        lambda _index: 5,
    )
    scope = LocalShardScope((0,), rank_id=0, world_size=1)

    attached = source.attach_producer(producer)
    assert attached is early
    assert attached.scope is None

    producer.start(scope)
    try:
        assert source.scope == scope
        assert source.reader() is early
        assert source.get(0, timeout=2.0) == 5
    finally:
        producer.close(drain=False)


def test_producer_start_rejects_identity_mismatch_with_early_reader(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    first_identity = CostIdentity("v1", rank_id=0, world_size=1)
    second_identity = CostIdentity("different-signature", rank_id=0, world_size=1)
    producer = CostProducer(
        manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
        lambda index: index,
        scope=scope,
        identity=first_identity,
    )
    early = producer.reader()

    with pytest.raises(CostManifestMismatch, match="signature|context"):
        producer.start(identity=second_identity)

    assert producer.phase is CostProducerPhase.IDLE
    assert early.producer is producer


def test_producer_start_rejects_scope_change_with_early_reader(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    initial_scope = LocalShardScope((0,), rank_id=0, world_size=1)
    replacement_scope = LocalShardScope((1,), rank_id=0, world_size=1)
    producer = CostProducer(
        manifest,
        lambda _row: 1,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=initial_scope,
    )
    reader = producer.reader()

    with pytest.raises(CostScopeError, match="scope_digest"):
        producer.start(replacement_scope)

    assert producer.phase is CostProducerPhase.IDLE
    assert producer.scope is None
    assert producer.identity is None
    assert reader.scope == initial_scope
    assert reader.producer is producer
    assert not (manifest.path / "identity.rank-0.json").exists()


def test_producer_start_identity_failure_does_not_commit_deferred_reader(
    tmp_path: Path,
) -> None:
    """A rejected start leaves producer and pre-start readers unchanged."""

    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    persisted_scope = LocalShardScope((1,), rank_id=0, world_size=1)
    persisted = CostIdentity(
        "v1",
        rank_id=0,
        world_size=1,
        dataset_revision=persisted_scope.dataset_revision,
        sharding_version=persisted_scope.sharding_version,
        scope_digest=persisted_scope.digest,
    )
    (path / "identity.rank-0.json").write_text(
        json.dumps(persisted.to_dict()),
        encoding="utf-8",
    )
    (path / "group-identity.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "signature": "v1",
                "universe_id": None,
                "world_size": 1,
                "dataset_revision": persisted_scope.dataset_revision,
                "sharding_version": persisted_scope.sharding_version,
                "cost_row_version": None,
                "cost_fn_version": None,
                "metadata": {},
            },
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    producer = CostProducer(
        manifest,
        lambda _row: 1,
        lambda index: f"sample-{index}",
        lambda index: index,
    )
    reader = producer.reader()
    selected_scope = LocalShardScope((0,), rank_id=0, world_size=1)

    with pytest.raises(CostManifestMismatch, match="rank-local identity"):
        producer.start(selected_scope)

    assert producer.phase is CostProducerPhase.IDLE
    assert producer.scope is None
    assert producer.identity is None
    assert reader.scope is None
    assert reader.identity is None


def test_unscoped_producer_reader_refuses_manifest_wide_lookup(
    tmp_path: Path,
) -> None:
    """An idle producer reader must not consume another rank's same ID."""

    path = tmp_path / "costs"
    rank_one = CostManifest(path, CostContext("v1"), rank=1)
    rank_one_producer = CostProducer(
        rank_one,
        lambda _row: 999,
        lambda _index: "sample-0",
        lambda _index: object(),
        scope=LocalShardScope((1,), rank_id=1, world_size=2),
    ).start()
    try:
        assert rank_one_producer.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
    finally:
        rank_one_producer.close(drain=False)
        rank_one.close()

    rank_zero = CostManifest(path, CostContext("v1"), rank=0)
    producer = CostProducer(
        rank_zero,
        lambda row: int(row),
        lambda index: f"sample-{index}",
        lambda index: index + 1,
    )
    reader = producer.reader()

    with pytest.raises(CostScopeError, match="no declared rank-local scope"):
        reader.try_get(0)

    # Deferred startup remains supported: once the producer receives its
    # scope, the same reader is rebound to rank zero's shard and can read it.
    producer.start(LocalShardScope((0,), rank_id=0, world_size=2))
    try:
        assert producer.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
        assert reader.scope is not None
        assert reader.try_get(0) == 1
    finally:
        producer.close()
        rank_zero.close()


def test_attach_producer_failure_does_not_half_update_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    source = ManifestCostSource(
        manifest,
        None,
        lambda index: f"sample-{index}",
    )
    reader = source.reader()
    producer = CostProducer(
        manifest,
        lambda _row: 1,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
    )

    def fail_bind(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("simulated reader bind conflict")

    monkeypatch.setattr(reader, "_bind_producer", fail_bind)
    with pytest.raises(RuntimeError, match="simulated reader bind conflict"):
        source.attach_producer(producer, scope=scope)

    assert source.producer is None
    assert source._scope is None
    assert source._identity is None
    assert source.reader() is reader
    assert reader.producer is None
    assert reader.scope is None


def test_idle_producer_close_closes_early_reader_without_starting_work(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    producer = CostProducer(
        manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
        lambda index: index + 1,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
    )
    reader = producer.reader()

    producer.close(drain=True)

    assert producer.phase is CostProducerPhase.IDLE
    with pytest.raises(RuntimeError, match="closed"):
        reader.try_get(0)


def test_producer_close_closes_all_attached_readers(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    producer = CostProducer(
        manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
        lambda index: index,
        scope=scope,
    )
    canonical = producer.reader()
    sibling = CostReader(
        manifest,
        lambda index: f"sample-{index}",
        producer=producer,
        scope=scope,
    )

    producer.close(drain=True)

    for reader in (canonical, sibling):
        with pytest.raises(RuntimeError, match="closed"):
            reader.try_get(0)
    assert not producer._readers


def test_producer_cancel_interrupts_publication_contention(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)

    def busy(*_args: Any, **_kwargs: Any) -> None:
        raise cost_module._CostManifestBusy("simulated publication contention")

    monkeypatch.setattr(manifest, "_publish_local_many", busy)
    producer = CostProducer(
        manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
        lambda index: index + 1,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        publish_retries=1000,
        retry_delay=1.0,
        wait_timeout=5.0,
        poll_interval=0.01,
    ).start()

    try:
        deadline = time.monotonic() + 1.0
        while producer.status().current_stage != "publish":
            if time.monotonic() >= deadline:
                raise AssertionError("producer did not reach publication")
            time.sleep(0.005)
        producer.cancel()
        with pytest.raises(CostProducerCancelled):
            producer.wait(timeout=1.0)
        assert producer.status().phase is CostProducerPhase.CANCELLED
    finally:
        producer.close(drain=False)


@pytest.mark.parametrize(
    "callback_result",
    ("cost_row_error", "cost_fn_error", "invalid_cost"),
)
def test_cancelled_callback_does_not_publish_a_sticky_failure(
    tmp_path: Path,
    callback_result: str,
) -> None:
    manifest = CostManifest(tmp_path / callback_result, CostContext("v1"), rank=0)
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    started = threading.Event()
    release = threading.Event()

    def cost_row(_index: int) -> object:
        if callback_result == "cost_row_error":
            started.set()
            assert release.wait(timeout=2.0)
            raise RuntimeError("cost row failed during cancellation")
        return object()

    def cost_fn(_row: object) -> int:
        started.set()
        assert release.wait(timeout=2.0)
        if callback_result == "cost_fn_error":
            raise RuntimeError("cost function failed during cancellation")
        return 0

    producer = CostProducer(
        manifest,
        cost_fn,
        lambda index: f"sample-{index}",
        cost_row,
        scope=scope,
        retries=2,
        retry_delay=5.0,
        poll_interval=0.005,
    ).start()
    try:
        assert started.wait(timeout=1.0)
        producer.cancel()
        release.set()
        with pytest.raises(CostProducerCancelled):
            producer.wait(timeout=2.0)

        assert producer.phase is CostProducerPhase.CANCELLED
        assert manifest._lookup_local("sample-0", blocking=True) is None
        assert manifest._lookup_failure_local("sample-0", blocking=True) is None
    finally:
        release.set()
        producer.close(drain=False)
        manifest.close()


def test_source_close_rejects_late_producer_attachment(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    source = ManifestCostSource(manifest, None, lambda index: f"sample-{index}")
    producer = CostProducer(
        manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
        lambda index: index,
        scope=scope,
    )

    source.close()

    with pytest.raises(RuntimeError, match="closed"):
        source.attach_producer(producer, scope=scope)


def test_source_reader_rejects_reopen_after_close(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    source = ManifestCostSource(manifest, None, lambda index: f"sample-{index}")

    source.reader().close()
    source.close()

    with pytest.raises(RuntimeError, match="closed"):
        source.reader()


def test_attach_producer_replaces_closed_reader_with_scoped_view(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    scope = LocalShardScope((4,), rank_id=0, world_size=1)
    source = ManifestCostSource(manifest, None, lambda index: f"sample-{index}")
    closed = source.reader()
    closed.close()
    producer = CostProducer(
        manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
        lambda index: index + 1,
        scope=scope,
    )

    attached = source.attach_producer(producer, scope=scope)

    assert attached is not closed
    assert attached.scope == scope
    assert attached.producer is producer


def test_cancel_requested_wakes_reader_without_waiting_for_callback(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    started = threading.Event()
    release = threading.Event()

    def cost_row(_index: int) -> int:
        started.set()
        release.wait(timeout=5.0)
        return 1

    producer = CostProducer(
        manifest,
        lambda row: row,
        lambda index: f"sample-{index}",
        cost_row,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        wait_timeout=5.0,
        poll_interval=0.01,
    ).start()
    reader = producer.reader()
    result: list[BaseException] = []
    waiting = threading.Thread(
        target=lambda: _capture_error(result, lambda: reader.get(0, timeout=2.0))
    )
    waiting.start()
    assert started.wait(timeout=1.0)
    producer.cancel()
    assert producer.status().cancel_requested
    waiting.join(timeout=1.0)
    release.set()
    waiting.join(timeout=2.0)
    assert result and isinstance(result[0], CostProducerCancelled)


def test_cost_producer_warns_when_consumer_frontier_leads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A persistent rank-local coverage gap is observable without fallback."""

    events: list[tuple[str, dict[str, object]]] = []

    def capture(
        _writer: Any,
        message: str,
        *,
        event: str,
        fields: Any,
    ) -> None:
        events.append((event, {"message": message, **dict(fields)}))

    monkeypatch.setattr(cost_module, "_write_cost_diagnostic", capture)
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    entered = threading.Event()
    release = threading.Event()
    scope = LocalShardScope((0, 1, 2), rank_id=0, world_size=1)

    def cost_row(_index: int) -> int:
        entered.set()
        release.wait(timeout=2.0)
        return 1

    producer = CostProducer(
        manifest,
        lambda row: row,
        lambda index: f"sample-{index}",
        cost_row,
        scope=scope,
        warn_after=0.02,
        poll_interval=0.005,
        wait_timeout=1.0,
    ).start()
    reader = producer.reader()
    try:
        assert entered.wait(timeout=1.0)
        reader.report_consumed(2)
        time.sleep(0.04)
        status = producer.status()
        assert status.frontier_lag == 2
        assert status.consumer_coverage == 2
        warnings = [
            fields
            for event, fields in events
            if event == "cost_producer_slow" and fields.get("reason") == "coverage_lag"
        ]
        assert warnings
        fields = warnings[-1]
        assert fields["rank_id"] == 0
        assert fields["scope_digest"] == scope.digest
        assert fields["stage"] == "cost_row"
        assert fields["frontier_lag"] == 2
        assert fields["consumer_watermark"] == 2
        assert fields["published_coverage"] == 0
        assert fields["message"] == (
            "cost producer is behind reported rank-local consumption"
        )
        assert fields["execution_scope"] == "rank_local_producer"
        assert fields["blocks_train_loop"] is None
    finally:
        release.set()
        producer.wait(timeout=2.0)


def test_cost_reader_wait_warning_identifies_active_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, dict[str, object]]] = []

    def capture(
        _writer: Any,
        message: str,
        *,
        event: str,
        fields: Any,
    ) -> None:
        events.append((event, {"message": message, **dict(fields)}))

    monkeypatch.setattr(cost_module, "_write_cost_diagnostic", capture)
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    release = threading.Event()
    scope = LocalShardScope((0,), rank_id=0, world_size=1)

    def cost_row(_index: int) -> int:
        release.wait(timeout=2.0)
        return 1

    producer = CostProducer(
        manifest,
        lambda row: row,
        lambda index: f"sample-{index}",
        cost_row,
        scope=scope,
        warn_after=0.02,
        poll_interval=0.005,
        wait_timeout=1.0,
    ).start()
    try:
        reader = producer.reader()
        with pytest.raises(TimeoutError, match="producer-published cost"):
            reader.get(0, timeout=0.08)
        warnings = [
            fields
            for event, fields in events
            if event == "cost_producer_slow" and fields.get("reason") == "reader_wait"
        ]
        assert warnings
        fields = warnings[-1]
        assert fields["rank_id"] == 0
        assert fields["scope_digest"] == scope.digest
        assert fields["index"] == 0
        assert fields["stage"] == "cost_row"
        assert fields["wait_seconds"] >= 0.02
        assert fields["message"] == (
            "cost publication did not satisfy a reader wait within the warning budget"
        )
        assert fields["execution_scope"] == "background_or_foreground_reader"
        assert fields["blocks_train_loop"] is None
    finally:
        release.set()
        producer.wait(timeout=2.0)


def test_cost_producer_start_serializes_against_fork_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Producer startup cannot race with DataLoader fork worker creation."""

    import anydataset.dataset.audit as audit_module

    fork_entered = threading.Event()
    release_fork = threading.Event()
    start_returned = threading.Event()

    def hold_fork_window() -> None:
        with audit_module._dataloader_cost_producer_fork_guard(
            num_workers=1,
            multiprocessing_context="fork",
        ):
            fork_entered.set()
            release_fork.wait(timeout=5.0)

    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    producer = CostProducer(
        manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
        lambda index: index + 1,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        poll_interval=0.001,
    )

    original = audit_module.active_cost_producer_thread
    monkeypatch.setattr(
        audit_module,
        "active_cost_producer_thread",
        lambda: False if fork_entered.is_set() else original(),
    )

    fork_thread = threading.Thread(target=hold_fork_window)
    producer_thread = threading.Thread(
        target=lambda: (producer.start(), start_returned.set())
    )
    fork_thread.start()
    try:
        assert fork_entered.wait(timeout=1.0)
        producer_thread.start()
        assert not start_returned.wait(timeout=0.05)
        release_fork.set()
        fork_thread.join(timeout=1.0)
        producer_thread.join(timeout=2.0)
        assert start_returned.is_set()
        assert producer.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
    finally:
        release_fork.set()
        if producer_thread.is_alive():
            producer.cancel()
        producer_thread.join(timeout=1.0)
        fork_thread.join(timeout=1.0)
        if producer.phase in {
            CostProducerPhase.STARTING,
            CostProducerPhase.RUNNING,
        }:
            producer.cancel()


def test_cost_reader_passes_pre_lookup_generation_to_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A notification during lookup must skip the following poll interval."""

    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    producer = CostProducer(
        manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
        lambda index: index,
        scope=scope,
        poll_interval=1.0,
    )
    reader = producer.reader()
    with producer._condition:
        producer._phase = CostProducerPhase.RUNNING
    lookup_count = 0

    def lookup(_sample_id: str, _status: Any) -> tuple[int | None, bool]:
        nonlocal lookup_count
        lookup_count += 1
        if lookup_count > 1:
            return 17, True
        # Simulate a producer publication/transition racing the manifest
        # lookup after get() captured its generation.
        with producer._condition:
            producer._notify_change_locked()
        return None, True

    monkeypatch.setattr(reader, "_lookup_cached", lookup)
    started = time.monotonic()
    try:
        assert reader.get(0, timeout=1.0) == 17
    finally:
        producer.close(drain=False)

    assert lookup_count == 2
    assert time.monotonic() - started < 0.2


@pytest.mark.parametrize(
    "phase",
    [CostProducerPhase.COMPLETED, CostProducerPhase.FAILED],
)
def test_cost_reader_wait_once_returns_promptly_for_terminal_phase(
    tmp_path: Path,
    phase: CostProducerPhase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An in-process terminal transition wakes an already blocked reader."""

    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    producer = CostProducer(
        manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
        lambda index: index,
        scope=scope,
    )
    reader = producer.reader()
    entered_wait = threading.Event()
    original_wait_for = producer._condition.wait_for

    def wait_for(predicate: Any, timeout: float | None = None) -> bool:
        entered_wait.set()
        return original_wait_for(predicate, timeout)

    monkeypatch.setattr(producer._condition, "wait_for", wait_for)
    with producer._condition:
        generation = producer._change_generation
    started = time.monotonic()
    waiting = threading.Thread(
        target=reader._wait_once,
        args=(1.0, producer),
        kwargs={"generation": generation},
    )
    try:
        waiting.start()
        assert entered_wait.wait(timeout=0.5)
        with producer._condition:
            producer._phase = phase
            producer._notify_change_locked()
        waiting.join(timeout=0.5)
    finally:
        producer.close(drain=False)

    assert not waiting.is_alive()
    assert time.monotonic() - started < 0.2


@pytest.mark.parametrize(
    ("field", "scope", "cost_row_version", "cost_fn_version"),
    (
        (
            "world_size",
            LocalShardScope((1,), rank_id=1, world_size=3),
            "rows-v1",
            "cost-v1",
        ),
        (
            "dataset_revision",
            LocalShardScope(
                (1,),
                dataset_revision="revision-2",
                rank_id=1,
                world_size=2,
            ),
            "rows-v1",
            "cost-v1",
        ),
        (
            "sharding_version",
            LocalShardScope(
                (1,),
                rank_id=1,
                world_size=2,
                sharding_version="v2",
            ),
            "rows-v1",
            "cost-v1",
        ),
        (
            "cost_row_version",
            LocalShardScope((1,), rank_id=1, world_size=2),
            "rows-v2",
            "cost-v1",
        ),
        (
            "cost_fn_version",
            LocalShardScope((1,), rank_id=1, world_size=2),
            "rows-v1",
            "cost-v2",
        ),
    ),
)
def test_group_identity_rejects_cross_rank_conflicts(
    tmp_path: Path,
    field: str,
    scope: LocalShardScope,
    cost_row_version: str,
    cost_fn_version: str,
) -> None:
    path = tmp_path / "costs"
    rank_zero_scope = LocalShardScope((0,), rank_id=0, world_size=2)
    rank_zero_manifest = CostManifest(path, CostContext("v1"), rank=0)
    rank_zero = CostProducer(
        rank_zero_manifest,
        lambda _row: 3,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=rank_zero_scope,
        identity=_identity_for_scope(
            rank_zero_scope,
            cost_row_version="rows-v1",
            cost_fn_version="cost-v1",
        ),
    ).start()
    try:
        assert rank_zero.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
    finally:
        rank_zero.close(drain=False)
        rank_zero_manifest.close()

    rank_one_manifest = CostManifest(path, CostContext("v1"), rank=1)
    rank_one = CostProducer(
        rank_one_manifest,
        lambda _row: 5,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
        identity=_identity_for_scope(
            scope,
            cost_row_version=cost_row_version,
            cost_fn_version=cost_fn_version,
        ),
    )
    try:
        with pytest.raises(CostManifestMismatch, match=field):
            rank_one.start()
        assert rank_one.phase is CostProducerPhase.IDLE
        assert not (path / "identity.rank-1.json").exists()
    finally:
        rank_one.close(drain=False)
        rank_one_manifest.close()


def test_concurrent_conflicting_group_writers_commit_exactly_one(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    manifests = (
        CostManifest(path, CostContext("v1"), rank=0),
        CostManifest(path, CostContext("v1"), rank=1),
    )
    scopes = (
        LocalShardScope((0,), rank_id=0, world_size=2),
        LocalShardScope((1,), rank_id=1, world_size=3),
    )
    producers = tuple(
        CostProducer(
            manifest,
            lambda _row: 7,
            lambda index: f"sample-{index}",
            lambda _index: object(),
            scope=scope,
        )
        for manifest, scope in zip(manifests, scopes, strict=True)
    )
    barrier = threading.Barrier(3)
    outcomes: list[tuple[int, BaseException | None]] = []

    def start(rank_id: int) -> None:
        barrier.wait(timeout=2.0)
        try:
            producers[rank_id].start()
        except BaseException as error:
            outcomes.append((rank_id, error))
        else:
            outcomes.append((rank_id, None))

    threads = tuple(threading.Thread(target=start, args=(rank,)) for rank in range(2))
    for thread in threads:
        thread.start()
    barrier.wait(timeout=2.0)
    for thread in threads:
        thread.join(timeout=2.0)

    try:
        assert all(not thread.is_alive() for thread in threads)
        assert len(outcomes) == 2
        winners = [rank for rank, error in outcomes if error is None]
        errors = [error for _rank, error in outcomes if error is not None]
        assert len(winners) == 1
        assert len(errors) == 1
        assert isinstance(errors[0], CostManifestMismatch)
        assert "world_size" in str(errors[0])
        winner = winners[0]
        assert producers[winner].wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
        group = json.loads((path / "group-identity.json").read_text(encoding="utf-8"))
        assert group["world_size"] == scopes[winner].world_size
        identity_files = tuple(path.glob("identity.rank-*.json"))
        assert len(identity_files) == 1
        assert identity_files[0].name == f"identity.rank-{winner}.json"
    finally:
        for producer in producers:
            producer.close(drain=False)
        for manifest in manifests:
            manifest.close()


def test_concurrent_matching_group_writers_both_succeed(tmp_path: Path) -> None:
    path = tmp_path / "costs"
    manifests = (
        CostManifest(path, CostContext("v1"), rank=0),
        CostManifest(path, CostContext("v1"), rank=1),
    )
    scopes = (
        LocalShardScope((0,), rank_id=0, world_size=2),
        LocalShardScope((1,), rank_id=1, world_size=2),
    )
    producers = tuple(
        CostProducer(
            manifest,
            lambda _row: 7,
            lambda index: f"sample-{index}",
            lambda _index: object(),
            scope=scope,
        )
        for manifest, scope in zip(manifests, scopes, strict=True)
    )
    barrier = threading.Barrier(3)
    errors: list[BaseException] = []

    def start(producer: CostProducer) -> None:
        barrier.wait(timeout=2.0)
        try:
            producer.start()
        except BaseException as error:
            errors.append(error)

    threads = tuple(
        threading.Thread(target=start, args=(value,)) for value in producers
    )
    for thread in threads:
        thread.start()
    barrier.wait(timeout=2.0)
    for thread in threads:
        thread.join(timeout=2.0)

    try:
        assert all(not thread.is_alive() for thread in threads)
        assert errors == []
        for producer in producers:
            assert producer.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
        assert len(tuple(path.glob("identity.rank-*.json"))) == 2
    finally:
        for producer in producers:
            producer.close(drain=False)
        for manifest in manifests:
            manifest.close()


def test_legacy_rank_identity_requires_explicit_group_migration(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    path.mkdir()
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    _write_rank_identity(path, _identity_for_scope(scope))
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    producer = CostProducer(
        manifest,
        lambda _row: 7,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
    )
    try:
        with pytest.raises(CostManifestMismatch, match="allow_scan=True"):
            producer.start()
        assert not (path / "group-identity.json").exists()
    finally:
        producer.close(drain=False)
        manifest.close()


def test_complete_legacy_rank_set_migrates_group_identity(tmp_path: Path) -> None:
    path = tmp_path / "costs"
    path.mkdir()
    scopes = (
        LocalShardScope((0,), rank_id=0, world_size=2),
        LocalShardScope((1,), rank_id=1, world_size=2),
    )
    for scope in scopes:
        _write_rank_identity(
            path,
            _identity_for_scope(
                scope,
                cost_row_version="rows-v1",
                cost_fn_version="cost-v1",
            ),
        )

    rank_zero_manifest = CostManifest(
        path,
        CostContext("v1"),
        rank=0,
        allow_scan=True,
    )
    rank_zero = CostProducer(
        rank_zero_manifest,
        lambda _row: 3,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scopes[0],
        identity=_identity_for_scope(
            scopes[0],
            cost_row_version="rows-v1",
            cost_fn_version="cost-v1",
        ),
    ).start()
    try:
        assert rank_zero.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
    finally:
        rank_zero.close(drain=False)
        rank_zero_manifest.close()

    group = json.loads((path / "group-identity.json").read_text(encoding="utf-8"))
    assert group["world_size"] == 2
    assert group["dataset_revision"] == scopes[0].dataset_revision
    assert group["cost_row_version"] == "rows-v1"
    assert group["cost_fn_version"] == "cost-v1"

    rank_one_manifest = CostManifest(path, CostContext("v1"), rank=1)
    rank_one = CostProducer(
        rank_one_manifest,
        lambda _row: 5,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scopes[1],
        identity=_identity_for_scope(
            scopes[1],
            cost_row_version="rows-v1",
            cost_fn_version="cost-v1",
        ),
    ).start()
    try:
        assert rank_one.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
    finally:
        rank_one.close(drain=False)
        rank_one_manifest.close()


@pytest.mark.parametrize("mismatch", [False, True], ids=["incomplete", "mismatched"])
def test_legacy_group_migration_rejects_incomplete_or_mismatched_ranks(
    tmp_path: Path,
    mismatch: bool,
) -> None:
    path = tmp_path / "costs"
    path.mkdir()
    scope = LocalShardScope((0,), rank_id=0, world_size=2)
    _write_rank_identity(path, _identity_for_scope(scope))
    if mismatch:
        other_scope = LocalShardScope(
            (1,),
            dataset_revision="different-revision",
            rank_id=1,
            world_size=2,
        )
        _write_rank_identity(path, _identity_for_scope(other_scope))
    manifest = CostManifest(
        path,
        CostContext("v1"),
        rank=0,
        allow_scan=True,
    )
    producer = CostProducer(
        manifest,
        lambda _row: 7,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
    )
    expected = "disagree" if mismatch else "every rank header"
    try:
        with pytest.raises(CostManifestMismatch, match=expected):
            producer.start()
        assert not (path / "group-identity.json").exists()
    finally:
        producer.close(drain=False)
        manifest.close()


def test_reader_partial_identity_is_completed_from_group_header(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    producer_manifest = CostManifest(path, CostContext("v1"), rank=0)
    producer = CostProducer(
        producer_manifest,
        lambda _row: 17,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
    ).start()
    try:
        assert producer.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
    finally:
        producer.close(drain=False)
        producer_manifest.close()

    reader_manifest = CostManifest(path, CostContext("v1"), rank=0)
    reader = CostReader(
        reader_manifest,
        lambda index: f"sample-{index}",
        scope=scope,
        identity=CostIdentity("v1", rank_id=0, world_size=1),
    )
    try:
        assert reader.identity is not None
        assert reader.identity.dataset_revision == scope.dataset_revision
        assert reader.get(0, timeout=1.0) == 17
    finally:
        reader.close()
        reader_manifest.close()


def _capture_error(target: list[BaseException], operation: Any) -> None:
    try:
        operation()
    except BaseException as error:
        target.append(error)
