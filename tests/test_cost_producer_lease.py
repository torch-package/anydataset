from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import anydataset.dataset.cost as cost_module
from anydataset.dataset import (
    CostContext,
    CostManifest,
    CostProducer,
    CostProducerError,
    CostProducerPhase,
    CostProductionError,
    CostReader,
    LocalShardScope,
    ManifestCostSource,
)


def test_local_shard_scope_digest_is_cached_after_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scope = LocalShardScope((0, 2, 4), rank_id=0, world_size=2)
    expected = scope.digest

    def forbid_serialization(*_args: object, **_kwargs: object) -> str:
        raise AssertionError("scope digest was recomputed")

    monkeypatch.setattr(cost_module.json, "dumps", forbid_serialization)
    assert scope.digest == expected
    assert scope.scope_digest == expected


def test_local_shard_scope_incremental_digest_matches_canonical_json() -> None:
    scope = LocalShardScope(
        (0, 2, 5),
        dataset_revision="revision-\u6d4b\u8bd5",
        rank_id=1,
        world_size=2,
        sharding_version="scope-v2",
        metadata={"z": "last", "a": "first"},
    )
    encoded = json.dumps(
        scope.to_dict(include_digest=False),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    assert scope.digest == hashlib.sha256(encoded).hexdigest()


def test_contiguous_local_shard_scope_retains_compact_range() -> None:
    scope = LocalShardScope.contiguous(100, rank_id=2, world_size=4)

    assert isinstance(scope.indexes, range)
    assert scope.indexes == range(50, 75)


def test_local_shard_scope_reuses_compact_membership_across_readers(
    tmp_path: Path,
) -> None:
    ordered = LocalShardScope((2, 4, 6), rank_id=0, world_size=1)
    unordered = LocalShardScope((6, 2, 4), rank_id=0, world_size=1)

    assert 4 in ordered
    assert 3 not in ordered
    assert ordered._index_lookup is None
    assert 4 in unordered
    assert 3 not in unordered
    assert unordered._index_lookup == frozenset({2, 4, 6})

    manifest = CostManifest(
        tmp_path / "reader-membership",
        CostContext("v1"),
        rank=0,
    )
    first = CostReader(manifest, lambda index: f"sample-{index}", scope=ordered)
    second = CostReader(manifest, lambda index: f"sample-{index}", scope=ordered)
    try:
        assert first.scope is second.scope is ordered
        with pytest.raises(CostProducerError, match="outside.*scope"):
            first.try_get(3)
    finally:
        first.close()
        second.close()
        manifest.close()


def test_manifest_claim_renewal_keeps_the_original_token(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    claim = manifest._try_claim("sample", lease_seconds=0.2, local=True)
    assert claim is not None

    time.sleep(0.02)
    renewed = manifest._renew_claim(claim, lease_seconds=0.4)
    assert renewed is not None
    assert renewed.token == claim.token
    assert renewed.expires_at > claim.expires_at

    time.sleep(0.05)
    assert manifest._has_active_claim("sample", local=True)
    manifest.close()

    reopened = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    try:
        assert reopened._has_active_claim("sample", local=True)
        reopened._release_claim(renewed)
    finally:
        reopened.close()


def test_cost_producer_holds_rank_lease_during_slow_callback(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    started = threading.Event()
    release = threading.Event()
    rows: list[int] = []

    def cost_row(index: int) -> int:
        rows.append(index)
        started.set()
        assert release.wait(timeout=2.0)
        return 7

    producer = CostProducer(
        manifest,
        lambda row: row,
        lambda index: f"sample-{index}",
        cost_row,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        claim_timeout=0.05,
        wait_timeout=1.0,
        poll_interval=0.005,
    ).start()

    try:
        assert started.wait(timeout=1.0)
        time.sleep(0.15)
        release.set()
        status = producer.wait(timeout=2.0)
        assert status.phase is CostProducerPhase.COMPLETED
        assert status.published_count == 1
        assert rows == [0]
        assert manifest.lookup("sample-0") == 7
        assert not manifest._has_active_claim("sample-0", local=True)
    finally:
        release.set()
        producer.close(drain=False)
        manifest.close()


def test_close_without_drain_joins_callback_and_retains_lease(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    competing_manifest = CostManifest(path, CostContext("v1"), rank=0)
    callback_started = threading.Event()
    release_callback = threading.Event()

    def slow_row(_index: int) -> object:
        callback_started.set()
        assert release_callback.wait(timeout=2.0)
        return object()

    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    producer = CostProducer(
        manifest,
        lambda _row: 7,
        lambda index: f"sample-{index}",
        slow_row,
        scope=scope,
        poll_interval=0.005,
    ).start()
    competitor = CostProducer(
        competing_manifest,
        lambda _row: 11,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
    )
    assert callback_started.wait(timeout=1.0)

    close_errors: list[BaseException] = []

    def close_producer() -> None:
        try:
            producer.close(drain=False)
        except BaseException as error:
            close_errors.append(error)

    closer = threading.Thread(target=close_producer)
    closer.start()
    try:
        # close() is the resource barrier, so it waits for the callback while
        # the producer lease continues to reject another same-rank owner.
        time.sleep(0.05)
        assert closer.is_alive()
        assert producer.status().cancel_requested
        with pytest.raises(RuntimeError, match="live CostProducer"):
            competitor.start()
    finally:
        release_callback.set()
        closer.join(timeout=1.0)

    assert not closer.is_alive()
    assert close_errors == []
    assert producer.status().phase is CostProducerPhase.CANCELLED
    assert manifest.lookup("sample-0") is None

    # Returning from close means no worker can touch the caller-owned handle.
    manifest.close()
    competitor.start()
    try:
        assert competitor.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
        assert competing_manifest.lookup("sample-0") == 11
    finally:
        competitor.close(drain=False)
        competing_manifest.close()


def test_close_with_drain_joins_worker_after_terminal_phase(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    diagnostic_started = threading.Event()
    release_diagnostic = threading.Event()
    producer = CostProducer(
        manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
        lambda _index: 7,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        poll_interval=0.005,
    )

    def blocked_completion_diagnostic() -> None:
        diagnostic_started.set()
        assert release_diagnostic.wait(timeout=2.0)

    monkeypatch.setattr(
        producer,
        "_emit_completion_diagnostic",
        blocked_completion_diagnostic,
    )
    producer.start()
    assert diagnostic_started.wait(timeout=1.0)
    assert producer.phase is CostProducerPhase.COMPLETED

    close_errors: list[BaseException] = []

    def close_producer() -> None:
        try:
            producer.close(drain=True)
        except BaseException as error:
            close_errors.append(error)

    closer = threading.Thread(target=close_producer)
    closer.start()
    try:
        time.sleep(0.05)
        assert closer.is_alive()
    finally:
        release_diagnostic.set()
        closer.join(timeout=1.0)

    assert not closer.is_alive()
    assert close_errors == []
    assert producer._thread is not None
    assert not producer._thread.is_alive()
    manifest.close()


def test_cancel_does_not_wait_on_blocked_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    publication_started = threading.Event()
    release_publication = threading.Event()
    original_publish = manifest._publish_local_many

    def blocked_publish(
        costs: Any,
        *,
        blocking: bool = True,
    ) -> dict[str, int]:
        publication_started.set()
        assert release_publication.wait(timeout=2.0)
        return original_publish(costs, blocking=blocking)

    monkeypatch.setattr(manifest, "_publish_local_many", blocked_publish)
    producer = CostProducer(
        manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
        lambda _index: 7,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        wait_timeout=2.0,
        poll_interval=0.005,
    ).start()
    cancel_errors: list[BaseException] = []
    cancel_thread: threading.Thread | None = None
    try:
        deadline = time.monotonic() + 1.0
        while producer.status().current_stage != "publish":
            assert time.monotonic() < deadline
            time.sleep(0.005)
        assert publication_started.wait(timeout=1.0)

        def request_cancel() -> None:
            try:
                producer.cancel()
            except BaseException as error:
                cancel_errors.append(error)

        cancel_thread = threading.Thread(target=request_cancel)
        cancel_thread.start()
        cancel_thread.join(timeout=0.5)
        assert not cancel_thread.is_alive()
        assert cancel_errors == []
        assert producer.status().cancel_requested
    finally:
        release_publication.set()
        if cancel_thread is not None:
            cancel_thread.join(timeout=1.0)
        producer.close(drain=False)
        manifest.close()


def test_worker_rejects_wait_and_draining_close_on_itself(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    producer_ref: list[CostProducer] = []
    observed: list[BaseException] = []

    def cost_row(_index: int) -> int:
        producer = producer_ref[0]
        try:
            producer.wait()
        except BaseException as error:
            observed.append(error)
        try:
            producer.close()
        except BaseException as error:
            observed.append(error)
        return 7

    producer = CostProducer(
        manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
        cost_row,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        poll_interval=0.005,
    )
    producer_ref.append(producer)
    producer.start()
    try:
        assert producer.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
        assert len(observed) == 2
        assert all(isinstance(error, RuntimeError) for error in observed)
        assert "own terminal state" in str(observed[0])
        assert "drain=True" in str(observed[1])
        assert not producer._closed
    finally:
        producer.close(drain=False)
        manifest.close()


def test_cancel_before_worker_body_releases_rank_lease(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    producer = CostProducer(
        manifest,
        lambda _row: 7,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
    )
    original_run = producer._run
    worker_entered = threading.Event()
    enter_worker_body = threading.Event()

    def delayed_run() -> None:
        worker_entered.set()
        assert enter_worker_body.wait(timeout=2.0)
        original_run()

    monkeypatch.setattr(producer, "_run", delayed_run)
    producer.start()
    assert worker_entered.wait(timeout=1.0)

    closer = threading.Thread(target=producer.close, kwargs={"drain": False})
    closer.start()
    time.sleep(0.05)
    assert closer.is_alive()
    enter_worker_body.set()
    closer.join(timeout=1.0)
    assert not closer.is_alive()
    assert producer.status().phase is CostProducerPhase.CANCELLED

    replacement_manifest = CostManifest(path, CostContext("v1"), rank=0)
    replacement = CostProducer(
        replacement_manifest,
        lambda _row: 9,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
    ).start()
    try:
        assert replacement.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
    finally:
        replacement.close(drain=False)
        replacement_manifest.close()
        manifest.close()


def test_thread_start_failure_releases_rank_lease(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    producer = CostProducer(
        manifest,
        lambda _row: 7,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
    )

    def fail_start(_thread: threading.Thread) -> None:
        raise RuntimeError("start failed")

    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", fail_start)
        with pytest.raises(RuntimeError, match="start failed"):
            producer.start()

    assert producer.status().phase is CostProducerPhase.IDLE
    assert producer.status().started_at is None
    replacement_manifest = CostManifest(path, CostContext("v1"), rank=0)
    replacement = CostProducer(
        replacement_manifest,
        lambda _row: 9,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
    ).start()
    try:
        assert replacement.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
    finally:
        producer.close(drain=False)
        replacement.close(drain=False)
        replacement_manifest.close()
        manifest.close()


def test_same_rank_live_producers_fail_fast(tmp_path: Path) -> None:
    """A rank-local shard has one explicit producer owner at a time."""

    path = tmp_path / "costs"
    first_manifest = CostManifest(path, CostContext("v1"), rank=0)
    second_manifest = CostManifest(path, CostContext("v1"), rank=0)
    started = threading.Event()
    release = threading.Event()

    def slow_cost_row(_index: int) -> object:
        started.set()
        assert release.wait(timeout=2.0)
        return object()

    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    first = CostProducer(
        first_manifest,
        lambda _row: 7,
        lambda index: f"sample-{index}",
        slow_cost_row,
        scope=scope,
        poll_interval=0.005,
    ).start()
    second = CostProducer(
        second_manifest,
        lambda _row: 7,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
    )
    try:
        assert started.wait(timeout=1.0)
        with pytest.raises(RuntimeError, match="live CostProducer"):
            second.start()
        release.set()
        assert first.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
    finally:
        release.set()
        second.close(drain=False)
        first.close(drain=False)
        second_manifest.close()
        first_manifest.close()


def test_second_live_producer_same_rank_fails_fast(tmp_path: Path) -> None:
    path = tmp_path / "costs"
    first_manifest = CostManifest(path, CostContext("v1"), rank=0)
    second_manifest = CostManifest(path, CostContext("v1"), rank=0)
    started = threading.Event()
    release = threading.Event()
    scope = LocalShardScope((0,), rank_id=0, world_size=1)

    def slow_row(_index: int) -> object:
        started.set()
        assert release.wait(timeout=2.0)
        return object()

    first = CostProducer(
        first_manifest,
        lambda _row: 7,
        lambda index: f"sample-{index}",
        slow_row,
        scope=scope,
        poll_interval=0.005,
    ).start()
    try:
        assert started.wait(timeout=1.0)
        second = CostProducer(
            second_manifest,
            lambda _row: 7,
            lambda index: f"sample-{index}",
            lambda _index: object(),
            scope=scope,
        )
        with pytest.raises(RuntimeError, match="live CostProducer"):
            second.start()
        assert second.phase is CostProducerPhase.IDLE
        release.set()
        assert first.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
    finally:
        release.set()
        first.close(drain=False)
        second_manifest.close()
        first_manifest.close()


def test_completed_producer_allows_identity_checked_read_only_replay(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    producer = CostProducer(
        manifest,
        lambda _row: 9,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
    ).start()

    try:
        assert producer.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
        replay = CostReader(
            manifest,
            lambda index: f"sample-{index}",
            producer=producer,
            scope=scope,
        )
        try:
            assert replay.get(0, timeout=0.2) == 9
        finally:
            replay.close()
    finally:
        producer.close(drain=False)
        manifest.close()


def test_public_record_failure_reconciles_an_unindexed_local_cost(
    tmp_path: Path,
) -> None:
    """A stale manifest handle must not persist failure over a published row."""

    path = tmp_path / "costs"
    writer = CostManifest(path, CostContext("v1"), rank=0)
    observer = CostManifest(path, CostContext("v1"), rank=0)
    try:
        writer.put("sample-0", 7)
        with pytest.raises(ValueError, match="after durable cost publication"):
            observer.record_failure(
                "sample-0",
                stage="cost_row",
                error=RuntimeError("late callback error"),
                index=0,
                local=True,
            )
        assert observer.lookup("sample-0") == 7
        assert observer.lookup_failure("sample-0") is None
        assert observer._lookup_failure_local("sample-0", blocking=True) is None
    finally:
        observer.close()
        writer.close()


def test_durable_cost_clears_stale_local_failure(tmp_path: Path) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    manifest.record_failure(
        "sample-0",
        stage="claim_wait",
        error="timeout",
        local=True,
    )
    assert manifest._lookup_failure_local("sample-0", blocking=True) is not None
    manifest.put("sample-0", 7)
    assert manifest.lookup("sample-0") == 7
    assert manifest._lookup_failure_local("sample-0", blocking=True) is None
    manifest.close()

    reopened = CostManifest(path, CostContext("v1"), rank=0)
    try:
        assert reopened.lookup("sample-0") == 7
        assert reopened._lookup_failure_local("sample-0", blocking=True) is None
    finally:
        reopened.close()


@pytest.mark.parametrize("failure_stage", ["cost_row", "cost_fn"])
def test_callback_failure_superseded_by_durable_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
) -> None:
    """A publication winning the callback race counts as successful."""

    manifest = CostManifest(tmp_path / failure_stage, CostContext("v1"), rank=0)

    def cost_row(_index: int) -> object:
        if failure_stage == "cost_row":
            raise RuntimeError("callback failed after peer publication")
        return object()

    def cost_fn(_row: object) -> int:
        if failure_stage == "cost_fn":
            raise RuntimeError("callback failed after peer publication")
        return 7

    producer = CostProducer(
        manifest,
        cost_fn,
        lambda index: f"sample-{index}",
        cost_row,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        poll_interval=0.001,
    )

    def publish_then_report_none(
        index: int,
        sample_id: str,
        stage: str,
        error: BaseException,
    ) -> None:
        del index, stage, error
        manifest.put(sample_id, 7)
        return None

    monkeypatch.setattr(producer, "_record_index_failure", publish_then_report_none)
    producer.start()
    try:
        status = producer.wait(timeout=2.0)
        assert status.phase is CostProducerPhase.COMPLETED
        assert status.published_count == 1
        assert status.failed_count == 0
        assert manifest.lookup("sample-0") == 7
    finally:
        producer.close(drain=False)
        manifest.close()


def test_producer_does_not_mark_completed_when_durable_row_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cursor/counter progress cannot certify an unpersisted cost row."""

    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)

    # Simulate a broken publication implementation that reports success but
    # leaves no durable row.  The terminal whole-shard coverage check must
    # convert that inconsistency into a producer failure.
    monkeypatch.setattr(
        manifest,
        "_publish_local_many",
        lambda *_args, **_kwargs: {"sample-0": 7},
    )
    producer = CostProducer(
        manifest,
        lambda _row: 7,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        poll_interval=0.001,
    ).start()

    try:
        with pytest.raises(CostProducerError, match="durable coverage"):
            producer.wait(timeout=2.0)
        assert producer.status().phase is CostProducerPhase.FAILED
    finally:
        producer.close(drain=False)
        manifest.close()


def test_per_index_failure_is_terminal_by_default(
    tmp_path: Path,
) -> None:
    """Durable callback failures must not silently produce a degraded success."""

    manifest = CostManifest(tmp_path / "strict", CostContext("v1"), rank=0)
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    producer = CostProducer(
        manifest,
        lambda _row: (_ for _ in ()).throw(ValueError("bad cost")),
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
        retries=0,
        poll_interval=0.001,
    ).start()
    try:
        with pytest.raises(CostProducerError, match="strict coverage"):
            producer.wait(timeout=2.0)
        status = producer.status()
        assert status.phase is CostProducerPhase.FAILED
        assert status.failed_count == 1
        assert status.degraded
        detached = CostReader(
            manifest,
            lambda index: f"sample-{index}",
            scope=scope,
            poll_interval=0.001,
        )
        try:
            with pytest.raises(CostProductionError, match="cost production failed"):
                detached.get(0, timeout=1.0)
        finally:
            detached.close()
    finally:
        producer.close(drain=False)
        manifest.close()


def test_degraded_completion_requires_explicit_opt_in(tmp_path: Path) -> None:
    manifest = CostManifest(tmp_path / "degraded", CostContext("v1"), rank=0)
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    producer = CostProducer(
        manifest,
        lambda _row: (_ for _ in ()).throw(ValueError("bad cost")),
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
        retries=0,
        allow_degraded=True,
        poll_interval=0.001,
    ).start()
    try:
        status = producer.wait(timeout=2.0)
        assert status.phase is CostProducerPhase.COMPLETED
        assert status.degraded
        with pytest.raises(CostProductionError, match="cost production failed"):
            producer.reader().get(0, timeout=1.0)
    finally:
        producer.close(drain=False)
        manifest.close()


def test_cost_producer_failure_retention_growth_is_diagnosed(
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
    producer = CostProducer(
        manifest,
        lambda _row: (_ for _ in ()).throw(ValueError("bad cost")),
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=LocalShardScope(range(3), rank_id=0, world_size=1),
        retries=0,
        allow_degraded=True,
        publish_batch_size=1,
        poll_interval=0.001,
    ).start()
    try:
        status = producer.wait(timeout=2.0)
        assert status.phase is CostProducerPhase.COMPLETED
        growth = [
            fields
            for event, fields in events
            if event == "cost_producer_failure_retention_growth"
        ]
        assert len(growth) == 1
        assert growth[0]["retained_failure_detail_count"] == 1
        assert growth[0]["failure_detail_retention_bounded"] is True
        assert growth[0]["failure_detail_limit"] == 128
        assert growth[0]["status_snapshot_copies_failure_details"] is True
        started = [
            fields for event, fields in events if event == "cost_producer_started"
        ]
        assert len(started) == 1
        assert started[0]["scope_index_count"] == 3
        assert started[0]["publication_buffer_limit"] == 1
    finally:
        producer.close(drain=False)
        manifest.close()


def test_cost_producer_failure_preview_is_bounded_and_durable_rows_remain(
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
    manifest = CostManifest(tmp_path / "bounded", CostContext("v1"), rank=0)
    scope = LocalShardScope(range(3), rank_id=0, world_size=1)
    producer = CostProducer(
        manifest,
        lambda _row: (_ for _ in ()).throw(ValueError("bad cost")),
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
        retries=0,
        allow_degraded=True,
        publish_batch_size=1,
        failure_detail_limit=2,
        poll_interval=0.001,
    ).start()
    try:
        status = producer.wait(timeout=2.0)
        assert status.phase is CostProducerPhase.COMPLETED
        assert status.failed_count == 3
        assert status.retained_error_count == 2
        assert status.error_detail_limit == 2
        assert status.errors_truncated
        assert [failure.index for failure in status.errors] == [1, 2]
        assert manifest._lookup_failure_local("sample-0", blocking=True) is not None
        truncations = [
            fields
            for event, fields in events
            if event == "cost_producer_failure_retention_truncated"
        ]
        assert len(truncations) == 1
        assert truncations[0]["failure_detail_limit"] == 2
    finally:
        producer.close(drain=False)
        manifest.close()


def test_explicit_producer_does_not_use_claim_or_manifest_wide_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    scope = LocalShardScope((0, 1), rank_id=0, world_size=1)

    def forbidden(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("explicit producer touched a legacy manifest path")

    for name in (
        "_try_claim",
        "_try_claim_many",
        "_renew_claim",
        "_publish_claim",
        "_refresh_unlocked",
    ):
        monkeypatch.setattr(manifest, name, forbidden)
    monkeypatch.setattr(cost_module, "_durable_write_gate", forbidden)
    producer = CostProducer(
        manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
        lambda index: index + 3,
        scope=scope,
        poll_interval=0.001,
    ).start()
    try:
        assert producer.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
        assert manifest._lookup_local("sample-0", blocking=True) == 3
        assert manifest._lookup_local("sample-1", blocking=True) == 4
    finally:
        producer.close(drain=False)
        manifest.close()


def test_explicit_producer_completes_while_claims_lock_is_held(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    producer = CostProducer(
        manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
        lambda index: index + 1,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        poll_interval=0.001,
    )
    try:
        with manifest._claims_lock(blocking=True):
            producer.start()
            assert producer.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
        assert manifest.lookup("sample-0") == 1
    finally:
        producer.close(drain=False)
        manifest.close()


def test_different_rank_producers_publish_in_parallel(tmp_path: Path) -> None:
    path = tmp_path / "costs"
    rank_zero = CostManifest(path, CostContext("v1"), rank=0)
    rank_one = CostManifest(path, CostContext("v1"), rank=1)
    entered_zero = threading.Event()
    entered_one = threading.Event()
    release = threading.Event()

    def cost_row_zero(_index: int) -> object:
        entered_zero.set()
        assert entered_one.wait(timeout=2.0)
        assert release.wait(timeout=2.0)
        return object()

    def cost_row_one(_index: int) -> object:
        entered_one.set()
        assert entered_zero.wait(timeout=2.0)
        assert release.wait(timeout=2.0)
        return object()

    scope_zero = LocalShardScope((0,), rank_id=0, world_size=2)
    scope_one = LocalShardScope((1,), rank_id=1, world_size=2)
    producer_zero = CostProducer(
        rank_zero,
        lambda _row: 7,
        lambda index: f"sample-{index}",
        cost_row_zero,
        scope=scope_zero,
        poll_interval=0.001,
    ).start()
    producer_one = CostProducer(
        rank_one,
        lambda _row: 11,
        lambda index: f"sample-{index}",
        cost_row_one,
        scope=scope_one,
        poll_interval=0.001,
    ).start()
    try:
        assert entered_zero.wait(timeout=1.0)
        assert entered_one.wait(timeout=1.0)
        release.set()
        assert producer_zero.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
        assert producer_one.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
        assert rank_zero._lookup_local("sample-0", blocking=True) == 7
        assert rank_one._lookup_local("sample-1", blocking=True) == 11
    finally:
        release.set()
        producer_zero.close(drain=False)
        producer_one.close(drain=False)
        rank_zero.close()
        rank_one.close()


def test_rank_local_lookup_ignores_foreign_dirty_suffix(tmp_path: Path) -> None:
    path = tmp_path / "costs"
    rank_zero = CostManifest(path, CostContext("v1"), rank=0)
    rank_one = CostManifest(path, CostContext("v1"), rank=1)
    scope_zero = LocalShardScope((0,), rank_id=0, world_size=2)
    try:
        rank_one_producer = CostProducer(
            rank_one,
            lambda _row: 11,
            lambda index: f"sample-{index}",
            lambda _index: object(),
            scope=LocalShardScope((1,), rank_id=1, world_size=2),
            poll_interval=0.001,
        ).start()
        try:
            assert (
                rank_one_producer.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
            )
        finally:
            rank_one_producer.close(drain=False)
        # Keep rank 0's handle intentionally stale. Its local lookup and
        # producer must not scan or replay rank 1's suffix.
        producer = CostProducer(
            rank_zero,
            lambda _row: 7,
            lambda index: f"sample-{index}",
            lambda _index: object(),
            scope=scope_zero,
            poll_interval=0.001,
        ).start()
        try:
            assert producer.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
            assert rank_zero._lookup_local("sample-0", blocking=True) == 7
            assert rank_one._lookup_local("sample-1", blocking=True) == 11
        finally:
            producer.close(drain=False)
    finally:
        rank_zero.close()
        rank_one.close()


def test_legacy_source_waits_for_explicit_producer_without_recomputing(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    producer_manifest = CostManifest(path, CostContext("v1"), rank=0)
    legacy_manifest = CostManifest(path, CostContext("v1"), rank=0)
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    callback_started = threading.Event()
    release_callback = threading.Event()
    legacy_calls: list[int] = []

    def explicit_row(_index: int) -> object:
        callback_started.set()
        assert release_callback.wait(timeout=2.0)
        return object()

    def legacy_cost(_row: object) -> int:
        legacy_calls.append(1)
        return 99

    producer = CostProducer(
        producer_manifest,
        lambda _row: 7,
        lambda index: f"sample-{index}",
        explicit_row,
        scope=scope,
        poll_interval=0.001,
    ).start()
    source = ManifestCostSource(
        legacy_manifest,
        legacy_cost,
        lambda index: f"sample-{index}",
        scope=scope,
        wait_timeout=1.0,
        poll_interval=0.005,
    )
    result: list[int] = []

    def read_legacy() -> None:
        result.append(source.compute_if_missing(0, object()))

    waiter = threading.Thread(target=read_legacy)
    try:
        assert callback_started.wait(timeout=1.0)
        waiter.start()
        time.sleep(0.05)
        assert legacy_calls == []
        release_callback.set()
        waiter.join(timeout=2.0)
        assert not waiter.is_alive()
        assert result == [7]
        assert legacy_calls == []
    finally:
        release_callback.set()
        waiter.join(timeout=1.0)
        source.close()
        producer.close(drain=False)
        legacy_manifest.close()
        producer_manifest.close()
