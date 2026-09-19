from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import pytest

import anydataset
import anydataset.dataset as dataset_api
from anydataset.dataset import (
    CostContext,
    CostIdentity,
    CostManifest,
    CostProducerPhase,
    CostProducerCancelled,
    CostProducerError,
    CostReader,
    CostReuse,
    LocalShardScope,
    ManifestCostSource,
)
from anydataset.dataset.cost._cost_limits import _DEFAULT_WAIT_TIMEOUT
from anydataset.dataset.cost.produce import main as produce_main
from anydataset.dataset.cost.producer_process import (
    read_producer_session_snapshot,
)

_PROCESS_WAIT_TIMEOUT = 60.0


def _cost_fn(row: object) -> int:
    return cast(int, row) + 1


def _cost_row(index: int) -> int:
    return index * 10


def _slow_cost_row(index: int) -> int:
    time.sleep(0.04)
    return index * 10


def _fast_cost_row(index: int) -> int:
    time.sleep(0.002)
    return index * 10


def _cost_rows(indexes: Sequence[int]) -> list[int]:
    return [index * 10 for index in indexes]


def _sample_ids(indexes: Sequence[int]) -> list[str]:
    return [f"sample-{index}" for index in indexes]


def _sample_id(index: int) -> str:
    return f"sample-{index}"


_FOLLOW_COUNT: int | None = 2


def _follow_count() -> int | None:
    """Committed source length for the follow CLI test; ``None`` seals it."""

    return _FOLLOW_COUNT


def _follow_file_count() -> int | None:
    value = (Path(os.environ["ANYDATASET_HOME"]) / "follow-count").read_text()
    if value == "fail":
        raise RuntimeError("follow count failed")
    return None if value == "sealed" else int(value)


def _failing_row(_index: int) -> int:
    raise RuntimeError("isolated-producer-test-boom")


def _blocking_row(_index: int) -> int:
    time.sleep(3600.0)
    return 1


def _producer_environment(repo: Path, data_home: Path) -> dict[str, str]:
    environment = os.environ.copy()
    import_paths = [str(repo / "src"), str(repo / "tests")]
    inherited = environment.get("PYTHONPATH")
    if inherited:
        import_paths.append(inherited)
    environment["PYTHONPATH"] = os.pathsep.join(import_paths)
    environment["ANYDATASET_HOME"] = str(data_home)
    return environment


def _start_producer(
    tmp_path: Path,
    *,
    signature: str,
    sample_count: int,
    cost_row: str = "_cost_row",
    extra_args: Sequence[str] = (),
) -> tuple[subprocess.Popen[str], Path, Path]:
    repo = Path(__file__).resolve().parents[1]
    manifest_path = tmp_path / "costs"
    data_home = tmp_path / "anydataset-home"
    module = Path(__file__).stem
    command = [
        sys.executable,
        "-m",
        "anydataset.dataset.cost.produce",
        "--manifest",
        str(manifest_path),
        "--signature",
        signature,
        "--rank",
        "0",
        "--world-size",
        "1",
        "--sample-count",
        str(sample_count),
        f"--cost-fn={module}:_cost_fn",
        f"--cost-row={module}:{cost_row}",
        f"--sample-id={module}:_sample_id",
        "--poll-interval",
        "0.01",
        *extra_args,
    ]
    process = subprocess.Popen(
        command,
        cwd=repo,
        env=_producer_environment(repo, data_home),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return process, manifest_path, data_home


def _communicate(process: subprocess.Popen[str]) -> tuple[str, str]:
    try:
        return process.communicate(timeout=_PROCESS_WAIT_TIMEOUT)
    except BaseException:
        process.terminate()
        process.wait(timeout=10.0)
        raise


def _wait_for_session_phase(
    manifest_path: Path,
    process: subprocess.Popen[str],
    *phases: str,
    timeout: float = 30.0,
) -> Mapping[str, object] | None:
    deadline = time.monotonic() + timeout
    snapshot: Mapping[str, object] | None = None
    while time.monotonic() < deadline:
        snapshot = read_producer_session_snapshot(manifest_path, rank=0)
        if snapshot is not None and snapshot.get("phase") in phases:
            return snapshot
        if process.poll() is not None:
            return snapshot
        time.sleep(0.02)
    raise AssertionError(
        f"producer process did not reach {phases} within {timeout}s; "
        f"last_snapshot={snapshot!r}."
    )


def _read_events(data_home: Path) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    for path in (data_home / "logs").glob("*/events.jsonl"):
        events.extend(json.loads(line) for line in path.read_text().splitlines())
    return events


def test_training_public_api_is_consumer_only(tmp_path: Path) -> None:
    for module in (anydataset, dataset_api):
        assert not hasattr(module, "CostProducer")
        assert not hasattr(module, "SubprocessCostProducer")
        assert not hasattr(module, "run_cost_producer")

    manifest = CostManifest(tmp_path / "costs", CostContext("consumer-only-v1"))
    source = ManifestCostSource(manifest, _sample_id)
    try:
        assert not hasattr(source, "attach_producer")
        assert not hasattr(source, "spawn_producer")
        assert not hasattr(source, "producer")
        with pytest.raises(TypeError, match="unexpected keyword argument 'producer'"):
            ManifestCostSource(manifest, _sample_id, producer=object())  # type: ignore[call-arg]
    finally:
        source.close()


def test_standalone_producer_publishes_incrementally_before_full_scan(
    tmp_path: Path,
) -> None:
    signature = "incremental-process-v1"
    sample_count = 12
    scope = LocalShardScope(range(sample_count), rank_id=0, world_size=1)
    manifest_path = tmp_path / "costs"
    # Initialize only the durable schema. The producer process remains the sole
    # owner of cost callbacks, scope production, and publication.
    CostManifest(manifest_path, CostContext(signature), rank=0).close()
    process, _manifest_path, data_home = _start_producer(
        tmp_path,
        signature=signature,
        sample_count=sample_count,
        cost_row="_slow_cost_row",
        extra_args=(
            "--publish-batch-size",
            "100",
            "--publish-interval",
            "0.08",
        ),
    )
    manifest = CostManifest(manifest_path, CostContext(signature), rank=0)
    reader = CostReader(manifest, _sample_id, scope=scope, poll_interval=0.01)
    try:
        assert reader.get(0, timeout=5.0) == 1
        assert process.poll() is None, "first publication waited for the full scan"
        snapshot = read_producer_session_snapshot(manifest_path, rank=0)
        assert snapshot is not None
        assert snapshot["publish_batch_size"] == 100
        assert snapshot["publish_interval_seconds"] == pytest.approx(0.08)
        stdout, stderr = _communicate(process)
        assert process.returncode == 0, (stdout, stderr)
        assert reader.wait_for(range(sample_count), timeout=5.0) == {
            index: index * 10 + 1 for index in range(sample_count)
        }
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10.0)
        reader.close()
        manifest.close()

    complete = [
        event
        for event in _read_events(data_home)
        if event.get("event") == "cost_producer_complete"
    ]
    assert len(complete) == 1
    fields = complete[0]["fields"]
    assert isinstance(fields, dict)
    assert fields["publish_batch_size"] == 100
    assert fields["publish_interval_seconds"] == pytest.approx(0.08)
    assert int(fields["publication_count"]) > 1
    assert 0 < float(fields["average_rows_per_publication"]) < sample_count
    assert int(fields["cache_hit_count"]) == 0
    assert int(fields["computed_count"]) == sample_count


def test_standalone_producer_logs_reloaded_cost_cache_hits(tmp_path: Path) -> None:
    signature = "reloaded-cache-v1"
    sample_count = 5
    manifest_path = tmp_path / "costs"
    CostManifest(manifest_path, CostContext(signature), rank=0).close()
    first, _path, data_home = _start_producer(
        tmp_path,
        signature=signature,
        sample_count=sample_count,
        extra_args=("--publish-batch-size", "2"),
    )
    stdout, stderr = _communicate(first)
    assert first.returncode == 0, (stdout, stderr)

    second, _path, _data_home = _start_producer(
        tmp_path,
        signature=signature,
        sample_count=sample_count,
        extra_args=("--publish-batch-size", "2"),
    )
    stdout, stderr = _communicate(second)
    assert second.returncode == 0, (stdout, stderr)
    complete = [
        event
        for event in _read_events(data_home)
        if event.get("event") == "cost_producer_complete"
    ]
    assert len(complete) == 2
    field_rows = [event["fields"] for event in complete]
    assert all(isinstance(value, Mapping) for value in field_rows)
    fields = max(
        (cast(Mapping[str, object], value) for value in field_rows),
        key=lambda value: int(value["cache_hit_count"]),
    )
    assert isinstance(fields, dict)
    assert fields["cache_hit_count"] == sample_count
    assert fields["computed_count"] == 0
    assert fields["cache_hit_ratio"] == pytest.approx(1.0)


def test_faster_isolated_producer_has_zero_steady_state_reader_wait(
    tmp_path: Path,
) -> None:
    signature = "producer-faster-v1"
    sample_count = 40
    scope = LocalShardScope(range(sample_count), rank_id=0, world_size=1)
    manifest_path = tmp_path / "costs"
    CostManifest(manifest_path, CostContext(signature), rank=0).close()
    process, _manifest_path, _data_home = _start_producer(
        tmp_path,
        signature=signature,
        sample_count=sample_count,
        cost_row="_fast_cost_row",
        extra_args=(
            "--publish-batch-size",
            "4",
            "--publish-interval",
            "0.02",
        ),
    )
    manifest = CostManifest(manifest_path, CostContext(signature), rank=0)
    reader = CostReader(manifest, _sample_id, scope=scope, poll_interval=0.005)
    try:
        # The first publication is the permitted cold-start window.
        assert reader.get(0, timeout=5.0) == 1
        cold_status = reader.status()
        time.sleep(0.05)

        for index in range(1, sample_count):
            time.sleep(0.01)  # slower than the 2 ms producer callback
            assert reader.get(index, timeout=2.0) == index * 10 + 1

        status = reader.status()
        assert status.waited_miss_count == cold_status.waited_miss_count
        assert (
            status.immediate_hit_count - cold_status.immediate_hit_count
            == sample_count - 1
        )
        stdout, stderr = _communicate(process)
        assert process.returncode == 0, (stdout, stderr)
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10.0)
        reader.close()
        manifest.close()


def test_standalone_producer_failure_marks_failed_session(tmp_path: Path) -> None:
    process, manifest_path, _data_home = _start_producer(
        tmp_path,
        signature="isolated-failure-v1",
        sample_count=1,
        cost_row="_failing_row",
    )
    stdout, stderr = _communicate(process)
    assert process.returncode == 1, (stdout, stderr)
    snapshot = read_producer_session_snapshot(manifest_path, rank=0)
    assert snapshot is not None
    assert snapshot["phase"] == CostProducerPhase.FAILED.value
    error = snapshot["error"]
    assert isinstance(error, dict)
    assert "isolated-producer-test-boom" in str(error.get("message"))


def test_standalone_producer_termination_releases_lease(tmp_path: Path) -> None:
    signature = "isolated-stop-v1"
    process, manifest_path, _data_home = _start_producer(
        tmp_path,
        signature=signature,
        sample_count=4,
        cost_row="_blocking_row",
    )
    _wait_for_session_phase(
        manifest_path,
        process,
        CostProducerPhase.STARTING.value,
        CostProducerPhase.RUNNING.value,
    )
    manifest = CostManifest(manifest_path, CostContext(signature), rank=0)
    try:
        assert process.poll() is None
        process.terminate()
        process.wait(timeout=10.0)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and manifest._producer_lease_active():
            time.sleep(0.02)
        assert not manifest._producer_lease_active()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10.0)
        manifest.close()


def test_session_snapshot_returns_none_without_marker(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert read_producer_session_snapshot(empty, rank=0) is None


def test_detached_reader_timeout_message_names_standalone_producer(
    tmp_path: Path,
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    manifest = CostManifest(empty, CostContext("timeout-hint-v1"), rank=0)
    reader = CostReader(
        manifest,
        _sample_id,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        poll_interval=0.01,
    )
    try:
        with pytest.raises(TimeoutError, match="no live producer owns") as captured:
            reader.get(0, timeout=0.1)
        assert "anydataset.dataset.cost.produce" in str(captured.value)
    finally:
        reader.close()
        manifest.close()


def test_default_wait_timeout_is_tightened() -> None:
    assert 0.0 < _DEFAULT_WAIT_TIMEOUT <= 60.0


def test_produce_cli_completes_and_publishes(tmp_path: Path) -> None:
    module = Path(__file__).stem
    exitcode = produce_main(
        [
            "--manifest",
            str(tmp_path / "cli-costs"),
            "--signature",
            "cli-v1",
            "--rank",
            "0",
            "--world-size",
            "1",
            "--sample-count",
            "4",
            f"--cost-fn={module}:_cost_fn",
            f"--cost-row={module}:_cost_row",
            f"--cost-rows={module}:_cost_rows",
            f"--sample-id={module}:_sample_id",
            f"--sample-ids={module}:_sample_ids",
            "--publish-batch-size",
            "2",
            "--publish-interval",
            "0",
            "--poll-interval",
            "0.01",
        ]
    )

    assert exitcode == 0
    scope = LocalShardScope(range(4), rank_id=0, world_size=1)
    manifest = CostManifest(tmp_path / "cli-costs", CostContext("cli-v1"), rank=0)
    reader = CostReader(manifest, _sample_id, scope=scope, poll_interval=0.01)
    try:
        assert reader.wait_for(range(4), timeout=5.0) == {
            index: index * 10 + 1 for index in range(4)
        }
    finally:
        reader.close()
        manifest.close()


def test_produce_cli_propagates_identity_versions(tmp_path: Path) -> None:
    module = Path(__file__).stem
    path = tmp_path / "cli-costs"
    assert (
        produce_main(
            [
                "--manifest",
                str(path),
                "--signature",
                "cli-identity-v1",
                "--sample-count",
                "2",
                f"--cost-fn={module}:_cost_fn",
                f"--cost-row={module}:_cost_row",
                f"--sample-id={module}:_sample_id",
                "--cost-row-version",
                "row-v9",
                "--cost-fn-version",
                "fn-v9",
            ]
        )
        == 0
    )
    manifest = CostManifest(path, CostContext("cli-identity-v1"), rank=0)
    try:
        persisted = manifest.identity
        assert isinstance(persisted, CostIdentity)
        assert persisted.cost_row_version == "row-v9"
        assert persisted.cost_fn_version == "fn-v9"
    finally:
        manifest.close()


def test_produce_cli_rejects_missing_scope(tmp_path: Path) -> None:
    module = Path(__file__).stem
    exitcode = produce_main(
        [
            "--manifest",
            str(tmp_path / "cli-costs"),
            "--signature",
            "cli-v1",
            f"--cost-fn={module}:_cost_fn",
            f"--cost-row={module}:_cost_row",
            f"--sample-id={module}:_sample_id",
        ]
    )
    assert exitcode == 2


def test_produce_cli_rejects_unknown_callback_module(tmp_path: Path) -> None:
    exitcode = produce_main(
        [
            "--manifest",
            str(tmp_path / "cli-costs"),
            "--signature",
            "cli-v1",
            "--sample-count",
            "4",
            "--cost-fn=no_such_module_for_test:fn",
            "--cost-row=no_such_module_for_test:row",
            "--sample-id=no_such_module_for_test:id",
        ]
    )
    assert exitcode == 2


def _wait_for_published(path: Path, count: int, *, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snapshot = read_producer_session_snapshot(path, rank=0)
        if (
            snapshot is not None
            and int(snapshot.get("published_count", 0) or 0) >= count
        ):
            return
        time.sleep(0.02)
    raise AssertionError(f"producer did not publish {count} rows before timeout")


def test_produce_cli_follow_extends_scope_and_reuses_prefix(tmp_path: Path) -> None:
    """A follow producer extends the same rank shard as the source grows."""

    global _FOLLOW_COUNT
    module = Path(__file__).stem
    path = tmp_path / "cli-follow"
    _FOLLOW_COUNT = 2
    outcome: list[int] = []

    def run() -> None:
        outcome.append(
            produce_main(
                [
                    "--manifest",
                    str(path),
                    "--signature",
                    "follow-v1",
                    "--rank",
                    "0",
                    "--world-size",
                    "1",
                    "--follow",
                    f"--sample-count-fn={module}:_follow_count",
                    "--follow-interval",
                    "0.02",
                    f"--cost-fn={module}:_cost_fn",
                    f"--cost-row={module}:_cost_row",
                    f"--cost-rows={module}:_cost_rows",
                    f"--sample-id={module}:_sample_id",
                    f"--sample-ids={module}:_sample_ids",
                    "--publish-batch-size",
                    "2",
                    "--publish-interval",
                    "0",
                    "--poll-interval",
                    "0.01",
                ]
            )
        )

    worker = threading.Thread(target=run, name="follow-producer")
    worker.start()
    try:
        _wait_for_published(path, 2, timeout=15.0)
        _FOLLOW_COUNT = 4
        _wait_for_published(path, 4, timeout=15.0)
    finally:
        _FOLLOW_COUNT = None
    worker.join(timeout=15.0)

    assert not worker.is_alive()
    assert outcome == [0]
    manifest = CostManifest(
        path,
        CostContext("follow-v1"),
        rank=0,
        reuse=CostReuse.SAMPLE_IDENTITY,
    )
    scope = LocalShardScope(range(4), rank_id=0, world_size=1)
    reader = CostReader(manifest, _sample_id, scope=scope, poll_interval=0.01)
    try:
        assert reader.wait_for(range(4), timeout=5.0) == {
            index: index * 10 + 1 for index in range(4)
        }
    finally:
        reader.close()
        manifest.close()


@pytest.mark.parametrize("initial_count", [0, 2])
@pytest.mark.parametrize("terminal", ["sealed", "cancelled", "killed", "failed"])
def test_follow_reader_waits_across_cycles_and_observes_terminal_state(
    tmp_path: Path, initial_count: int, terminal: str
) -> None:
    from anydataset._io.locking import FileLease, FileLockError

    path = tmp_path / "costs"
    data_home = tmp_path / "anydataset-home"
    data_home.mkdir()
    count_path = data_home / "follow-count"

    def publish_count(value: str) -> None:
        staging = count_path.with_suffix(".tmp")
        staging.write_text(value)
        staging.replace(count_path)

    publish_count(str(initial_count))
    manifest = CostManifest(
        path, CostContext("follow-reader-v1"), reuse=CostReuse.SAMPLE_IDENTITY
    )
    # Training starts first and already sees more committed source rows than
    # the producer's current snapshot, including an initially empty source.
    reader = CostReader(
        manifest,
        _sample_id,
        scope=LocalShardScope.contiguous(initial_count + 2),
        wait_timeout=10,
        poll_interval=0.01,
    )
    module = Path(__file__).stem
    process, _, _ = _start_producer(
        tmp_path,
        signature="follow-reader-v1",
        sample_count=initial_count,
        extra_args=(
            "--follow",
            f"--sample-count-fn={module}:_follow_file_count",
            "--follow-interval=0.02",
            "--publish-batch-size=1",
        ),
    )

    def wait_for_idle(count: int) -> None:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            snapshot = read_producer_session_snapshot(path, rank=0)
            if (
                snapshot is not None
                and snapshot["phase"] == CostProducerPhase.RUNNING.value
                and snapshot["current_stage"] == "follow_wait"
                and snapshot["total_count"] == count
            ):
                return
            assert process.poll() is None
            time.sleep(0.01)
        raise AssertionError("follow producer did not reach its idle frontier")

    try:
        wait_for_idle(initial_count)
        # Caught up is still live, with exclusive ownership across cycles.
        with pytest.raises(FileLockError):
            with FileLease(manifest.producer_lease_path, mode="exclusive"):
                pass
        assert reader.try_get(initial_count) is None
        with pytest.raises(TimeoutError):
            reader.get(initial_count, timeout=0.06)
        publish_count(str(initial_count + 2))
        assert reader.get(initial_count) == initial_count * 10 + 1
        assert reader.get(initial_count + 1) == (initial_count + 1) * 10 + 1
        wait_for_idle(initial_count + 2)
        reader.declare_scope(LocalShardScope.contiguous(initial_count + 4))
        assert reader.try_get(initial_count + 2) is None

        if terminal == "sealed":
            publish_count("sealed")
        elif terminal == "failed":
            publish_count("fail")
        elif terminal == "cancelled":
            process.terminate()
        else:
            process.kill()
        stdout, stderr = _communicate(process)
        if terminal == "sealed":
            assert process.returncode == 0, (stdout, stderr)
            expected = CostProducerError
            message = "completed without publishing"
        elif terminal == "cancelled":
            expected = CostProducerCancelled
            message = "cancelled"
        elif terminal == "failed":
            expected = CostProducerError
            message = "follow count failed"
        else:
            expected = CostProducerError
            message = "stale producer session"
        with pytest.raises(expected, match=message):
            reader.get(initial_count + 2, timeout=1)
        # Durable prefix values always survive shutdown and failure.
        assert reader.get(initial_count) == initial_count * 10 + 1
        with FileLease(manifest.producer_lease_path, mode="exclusive"):
            pass
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=10)
        reader.close()
        manifest.close()
