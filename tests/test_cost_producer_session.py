from __future__ import annotations

import json
import threading
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import pytest

from anydataset.dataset import (
    CostContext,
    CostManifest,
    CostManifestMismatch,
    CostProducer,
    CostProducerCancelled,
    CostProducerError,
    CostProducerPhase,
    CostReader,
    LocalShardScope,
)


_CONTEXT = CostContext("producer-session-v1")


def _session_path(path: Path, rank: int = 0) -> Path:
    return path / f"producer-session.rank-{rank}.json"


def _read_session(path: Path, rank: int = 0) -> dict[str, Any]:
    value = json.loads(_session_path(path, rank).read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _crashing_producer_worker(path: str, started: Any) -> None:
    manifest = CostManifest(path, _CONTEXT, rank=0)
    scope = LocalShardScope((0,), rank_id=0, world_size=1)

    def blocked_row(_index: int) -> object:
        started.set()
        while True:
            time.sleep(1.0)

    producer = CostProducer(
        manifest,
        lambda _row: 7,
        lambda index: f"sample-{index}",
        blocked_row,
        scope=scope,
        poll_interval=0.005,
    ).start()
    producer.wait()


def test_detached_reader_reports_completed_missing_without_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "costs"
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    producer_manifest = CostManifest(path, _CONTEXT, rank=0)
    producer = CostProducer(
        producer_manifest,
        lambda _row: 7,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
        poll_interval=0.005,
    )
    monkeypatch.setattr(
        producer,
        "_produce_index",
        lambda _index, _sample_id: "published",
    )
    monkeypatch.setattr(producer, "_validate_completion", lambda: None)

    producer.start()
    try:
        assert producer.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
    finally:
        producer.close(drain=False)
        producer_manifest.close()

    assert _read_session(path)["phase"] == CostProducerPhase.COMPLETED.value
    manifest = CostManifest(path, _CONTEXT, rank=0)
    reader = CostReader(
        manifest,
        lambda index: f"sample-{index}",
        scope=scope,
        poll_interval=0.005,
    )
    try:
        with pytest.raises(CostProducerError, match="completed"):
            reader.get(0, timeout=1.0)
    finally:
        reader.close()
        manifest.close()


def test_detached_reader_propagates_failed_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "costs"
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    producer_manifest = CostManifest(path, _CONTEXT, rank=0)
    producer = CostProducer(
        producer_manifest,
        lambda _row: 7,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
        poll_interval=0.005,
    )

    def fail_session(_index: int, _sample_id: str) -> str:
        raise RuntimeError("detached-session-boom")

    monkeypatch.setattr(producer, "_produce_index", fail_session)
    producer.start()
    try:
        with pytest.raises(CostProducerError, match="detached-session-boom"):
            producer.wait(timeout=2.0)
    finally:
        producer.close(drain=False)
        producer_manifest.close()

    session = _read_session(path)
    assert session["phase"] == CostProducerPhase.FAILED.value
    manifest = CostManifest(path, _CONTEXT, rank=0)
    reader = CostReader(
        manifest,
        lambda index: f"sample-{index}",
        scope=scope,
        poll_interval=0.005,
    )
    try:
        with pytest.raises(CostProducerError, match="detached-session-boom"):
            reader.get(0, timeout=1.0)
    finally:
        reader.close()
        manifest.close()


def test_detached_reader_propagates_cancelled_session(tmp_path: Path) -> None:
    path = tmp_path / "costs"
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    producer_manifest = CostManifest(path, _CONTEXT, rank=0)
    started = threading.Event()
    release = threading.Event()

    def blocked_row(_index: int) -> object:
        started.set()
        assert release.wait(timeout=2.0)
        return object()

    producer = CostProducer(
        producer_manifest,
        lambda _row: 7,
        lambda index: f"sample-{index}",
        blocked_row,
        scope=scope,
        poll_interval=0.005,
    ).start()
    try:
        assert started.wait(timeout=1.0)
        producer.cancel()
        release.set()
        with pytest.raises(CostProducerCancelled):
            producer.wait(timeout=2.0)
    finally:
        release.set()
        producer.close(drain=False)
        producer_manifest.close()

    assert _read_session(path)["phase"] == CostProducerPhase.CANCELLED.value
    manifest = CostManifest(path, _CONTEXT, rank=0)
    reader = CostReader(
        manifest,
        lambda index: f"sample-{index}",
        scope=scope,
        poll_interval=0.005,
    )
    try:
        with pytest.raises(CostProducerCancelled, match="cancel"):
            reader.get(0, timeout=1.0)
    finally:
        reader.close()
        manifest.close()


def test_detached_reader_reports_stale_running_session_after_process_exit(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    context = get_context("spawn")
    started = context.Event()
    process = context.Process(
        target=_crashing_producer_worker,
        args=(str(path), started),
    )
    process.start()
    try:
        assert started.wait(timeout=10.0)
        session = _read_session(path)
        assert session["phase"] == CostProducerPhase.RUNNING.value
        process.terminate()
        process.join(timeout=10.0)
        assert not process.is_alive()

        manifest = CostManifest(path, _CONTEXT, rank=0)
        reader = CostReader(
            manifest,
            lambda index: f"sample-{index}",
            scope=LocalShardScope((0,), rank_id=0, world_size=1),
            poll_interval=0.005,
        )
        try:
            with pytest.raises(CostProducerError, match="stale|disappeared|crash"):
                reader.get(0, timeout=1.0)
        finally:
            reader.close()
            manifest.close()
    finally:
        if process.is_alive():
            process.terminate()
        process.join(timeout=5.0)


def test_detached_reader_waits_while_rank_lease_is_active(tmp_path: Path) -> None:
    path = tmp_path / "costs"
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    producer_manifest = CostManifest(path, _CONTEXT, rank=0)
    started = threading.Event()
    release = threading.Event()

    def blocked_row(_index: int) -> object:
        started.set()
        assert release.wait(timeout=2.0)
        return object()

    producer = CostProducer(
        producer_manifest,
        lambda _row: 7,
        lambda index: f"sample-{index}",
        blocked_row,
        scope=scope,
        poll_interval=0.005,
    ).start()
    manifest = CostManifest(path, _CONTEXT, rank=0)
    reader = CostReader(
        manifest,
        lambda index: f"sample-{index}",
        scope=scope,
        poll_interval=0.005,
    )
    try:
        assert started.wait(timeout=1.0)
        assert _read_session(path)["phase"] == CostProducerPhase.RUNNING.value
        with pytest.raises(TimeoutError, match="producer-published cost"):
            reader.get(0, timeout=0.05)

        release.set()
        assert producer.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
        assert reader.get(0, timeout=1.0) == 7
    finally:
        release.set()
        reader.close()
        producer.close(drain=False)
        manifest.close()
        producer_manifest.close()


def test_new_session_replaces_old_terminal_before_detached_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "costs"
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    first_manifest = CostManifest(path, _CONTEXT, rank=0)
    first = CostProducer(
        first_manifest,
        lambda _row: 5,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
        poll_interval=0.005,
    )

    def fail_first(_index: int, _sample_id: str) -> str:
        raise RuntimeError("old-session-failure")

    monkeypatch.setattr(first, "_produce_index", fail_first)
    first.start()
    try:
        with pytest.raises(CostProducerError, match="old-session-failure"):
            first.wait(timeout=2.0)
    finally:
        first.close(drain=False)
        first_manifest.close()
    old_session_id = _read_session(path)["session_id"]

    second_manifest = CostManifest(path, _CONTEXT, rank=0)
    started = threading.Event()
    release = threading.Event()

    def blocked_row(_index: int) -> object:
        started.set()
        assert release.wait(timeout=2.0)
        return object()

    second = CostProducer(
        second_manifest,
        lambda _row: 13,
        lambda index: f"sample-{index}",
        blocked_row,
        scope=scope,
        poll_interval=0.005,
    ).start()
    reader_manifest = CostManifest(path, _CONTEXT, rank=0)
    reader = CostReader(
        reader_manifest,
        lambda index: f"sample-{index}",
        scope=scope,
        poll_interval=0.005,
    )
    outcome: list[int | BaseException] = []

    def read_cost() -> None:
        try:
            outcome.append(reader.get(0, timeout=2.0))
        except BaseException as error:
            outcome.append(error)

    waiter = threading.Thread(target=read_cost)
    try:
        assert started.wait(timeout=1.0)
        running = _read_session(path)
        assert running["phase"] == CostProducerPhase.RUNNING.value
        assert running["session_id"] != old_session_id

        waiter.start()
        time.sleep(0.05)
        assert waiter.is_alive()
        assert outcome == []

        release.set()
        waiter.join(timeout=2.0)
        assert not waiter.is_alive()
        assert outcome == [13]
        assert second.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
    finally:
        release.set()
        waiter.join(timeout=2.0)
        reader.close()
        second.close(drain=False)
        reader_manifest.close()
        second_manifest.close()


def test_detached_reader_ignores_old_terminal_after_replacement_lease(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "costs"
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    first_manifest = CostManifest(path, _CONTEXT, rank=0)
    callback_started = threading.Event()
    release_callback = threading.Event()

    def blocked_first_row(_index: int) -> object:
        callback_started.set()
        assert release_callback.wait(timeout=2.0)
        return object()

    first = CostProducer(
        first_manifest,
        lambda _row: 5,
        lambda index: f"sample-{index}",
        blocked_first_row,
        scope=scope,
        poll_interval=0.005,
    ).start()
    try:
        assert callback_started.wait(timeout=1.0)
        first.cancel()
        release_callback.set()
        with pytest.raises(CostProducerCancelled):
            first.wait(timeout=2.0)
    finally:
        release_callback.set()
        first.close(drain=False)
        first_manifest.close()

    old_session = _read_session(path)
    assert old_session["phase"] == CostProducerPhase.CANCELLED.value

    reader_manifest = CostManifest(path, _CONTEXT, rank=0)
    reader = CostReader(
        reader_manifest,
        lambda index: f"sample-{index}",
        scope=scope,
        poll_interval=0.005,
    )
    second_manifest = CostManifest(path, _CONTEXT, rank=0)
    marker_blocked = threading.Event()
    release_marker = threading.Event()
    original_write = second_manifest._write_producer_session

    def delayed_start_marker(snapshot: dict[str, Any]) -> None:
        if (
            snapshot["phase"] == CostProducerPhase.STARTING.value
            and not marker_blocked.is_set()
        ):
            marker_blocked.set()
            assert release_marker.wait(timeout=2.0)
        original_write(snapshot)

    monkeypatch.setattr(
        second_manifest,
        "_write_producer_session",
        delayed_start_marker,
    )
    second = CostProducer(
        second_manifest,
        lambda _row: 13,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
        poll_interval=0.005,
    )
    start_errors: list[BaseException] = []

    def start_second() -> None:
        try:
            second.start()
        except BaseException as error:
            start_errors.append(error)

    starter = threading.Thread(target=start_second)
    outcome: list[int | BaseException] = []

    def read_cost() -> None:
        try:
            outcome.append(reader.get(0, timeout=2.0))
        except BaseException as error:
            outcome.append(error)

    waiter = threading.Thread(target=read_cost)
    try:
        starter.start()
        assert marker_blocked.wait(timeout=1.0)
        # The replacement owns the rank lease, but its STARTING write is
        # deliberately paused so a detached reader still sees the old marker.
        assert _read_session(path)["session_id"] == old_session["session_id"]
        assert reader.try_get(0) is None

        waiter.start()
        time.sleep(0.05)
        assert waiter.is_alive()
        assert outcome == []

        release_marker.set()
        starter.join(timeout=2.0)
        waiter.join(timeout=2.0)
        assert not starter.is_alive()
        assert not waiter.is_alive()
        assert start_errors == []
        assert outcome == [13]
        assert second.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
    finally:
        release_marker.set()
        starter.join(timeout=2.0)
        waiter.join(timeout=2.0)
        reader.close()
        second.close(drain=False)
        reader_manifest.close()
        second_manifest.close()


def test_producer_session_markers_are_rank_local(tmp_path: Path) -> None:
    path = tmp_path / "costs"
    rank_zero_scope = LocalShardScope((0,), rank_id=0, world_size=2)
    rank_one_scope = LocalShardScope((1,), rank_id=1, world_size=2)

    rank_zero_manifest = CostManifest(path, _CONTEXT, rank=0)
    rank_zero = CostProducer(
        rank_zero_manifest,
        lambda _row: 3,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=rank_zero_scope,
        poll_interval=0.005,
    ).start()
    try:
        assert rank_zero.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
    finally:
        rank_zero.close(drain=False)
        rank_zero_manifest.close()

    rank_one_manifest = CostManifest(path, _CONTEXT, rank=1)
    started = threading.Event()
    release = threading.Event()

    def blocked_rank_one(_index: int) -> object:
        started.set()
        assert release.wait(timeout=2.0)
        return object()

    rank_one = CostProducer(
        rank_one_manifest,
        lambda _row: 11,
        lambda index: f"sample-{index}",
        blocked_rank_one,
        scope=rank_one_scope,
        poll_interval=0.005,
    ).start()
    reader_manifest = CostManifest(path, _CONTEXT, rank=1)
    reader = CostReader(
        reader_manifest,
        lambda index: f"sample-{index}",
        scope=rank_one_scope,
        poll_interval=0.005,
    )
    try:
        assert started.wait(timeout=1.0)
        rank_zero_session = _read_session(path, rank=0)
        rank_one_session = _read_session(path, rank=1)
        assert rank_zero_session["session_id"] != rank_one_session["session_id"]
        assert rank_zero_session["identity"]["rank_id"] == 0
        assert rank_one_session["identity"]["rank_id"] == 1

        with pytest.raises(TimeoutError, match="producer-published cost"):
            reader.get(1, timeout=0.05)
        release.set()
        assert reader.get(1, timeout=1.0) == 11
        assert rank_one.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
    finally:
        release.set()
        reader.close()
        rank_one.close(drain=False)
        reader_manifest.close()
        rank_one_manifest.close()


def test_detached_reader_rejects_corrupt_session_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "costs"
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    producer_manifest = CostManifest(path, _CONTEXT, rank=0)
    producer = CostProducer(
        producer_manifest,
        lambda _row: 7,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
    )
    monkeypatch.setattr(
        producer,
        "_produce_index",
        lambda _index, _sample_id: (_ for _ in ()).throw(RuntimeError("terminal")),
    )
    producer.start()
    try:
        with pytest.raises(CostProducerError):
            producer.wait(timeout=2.0)
    finally:
        producer.close(drain=False)
        producer_manifest.close()

    _session_path(path).write_text("{not-json\n", encoding="utf-8")
    manifest = CostManifest(path, _CONTEXT, rank=0)
    reader = CostReader(
        manifest,
        lambda index: f"sample-{index}",
        scope=scope,
        poll_interval=0.005,
    )
    try:
        with pytest.raises(CostManifestMismatch, match="producer session"):
            reader.get(0, timeout=1.0)
    finally:
        reader.close()
        manifest.close()


def test_detached_reader_rejects_session_identity_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "costs"
    scope = LocalShardScope((0,), rank_id=0, world_size=1)
    producer_manifest = CostManifest(path, _CONTEXT, rank=0)
    producer = CostProducer(
        producer_manifest,
        lambda _row: 7,
        lambda index: f"sample-{index}",
        lambda _index: object(),
        scope=scope,
    )

    def fail_session(_index: int, _sample_id: str) -> str:
        raise RuntimeError("terminal")

    monkeypatch.setattr(producer, "_produce_index", fail_session)
    producer.start()
    try:
        with pytest.raises(CostProducerError):
            producer.wait(timeout=2.0)
    finally:
        producer.close(drain=False)
        producer_manifest.close()

    session = _read_session(path)
    identity = session["identity"]
    assert isinstance(identity, dict)
    identity["signature"] = "different-cost-universe"
    _session_path(path).write_text(
        json.dumps(session, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    manifest = CostManifest(path, _CONTEXT, rank=0)
    reader = CostReader(
        manifest,
        lambda index: f"sample-{index}",
        scope=scope,
        poll_interval=0.005,
    )
    try:
        with pytest.raises(CostManifestMismatch, match="session|identity"):
            reader.get(0, timeout=1.0)
    finally:
        reader.close()
        manifest.close()


def test_scoped_reader_latches_successful_persisted_identity_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "costs"
    scope = LocalShardScope((0, 1), rank_id=0, world_size=1)
    reader_manifest = CostManifest(path, _CONTEXT, rank=0)
    original_read_identity = reader_manifest._read_identity_file
    identity_reads = 0

    def counted_read_identity() -> Any:
        nonlocal identity_reads
        identity_reads += 1
        return original_read_identity()

    monkeypatch.setattr(reader_manifest, "_read_identity_file", counted_read_identity)
    reader = CostReader(
        reader_manifest,
        lambda index: f"sample-{index}",
        scope=scope,
        poll_interval=0.005,
    )
    assert identity_reads == 1

    producer_manifest = CostManifest(path, _CONTEXT, rank=0)
    producer = CostProducer(
        producer_manifest,
        lambda row: int(row),
        lambda index: f"sample-{index}",
        lambda index: index + 10,
        scope=scope,
        poll_interval=0.005,
    ).start()
    try:
        assert producer.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
        assert reader.get(0, timeout=1.0) == 10
        assert identity_reads == 2
        assert reader.get(1, timeout=1.0) == 11
        reader.wait_for((0, 1), timeout=1.0)
        assert identity_reads == 2
    finally:
        reader.close()
        producer.close(drain=False)
        reader_manifest.close()
        producer_manifest.close()
