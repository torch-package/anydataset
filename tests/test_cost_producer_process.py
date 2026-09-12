from __future__ import annotations

import pickle
import time
from pathlib import Path

import pytest

from anydataset.dataset import (
    CostContext,
    CostIdentity,
    CostManifest,
    CostProducerPhase,
    CostProducerStatus,
    CostReader,
    CostScopeError,
    LocalShardScope,
    ManifestCostSource,
    SubprocessCostProducer,
    run_cost_producer,
)
from anydataset.dataset.audit import validate_no_fork_with_active_cost_producer
from anydataset.dataset.cost._cost_limits import _DEFAULT_WAIT_TIMEOUT
from anydataset.dataset.cost.produce import main as produce_main
from anydataset.dataset.cost.producer_process import (
    read_producer_session_snapshot,
)

_SPAWN_WAIT_TIMEOUT = 60.0


def _cost_fn(row: object) -> int:
    return int(row) + 1


def _cost_row(index: int) -> int:
    return index * 10


def _cost_rows(indexes: object) -> list[int]:
    return [int(index) * 10 for index in indexes]  # type: ignore[arg-type]


def _sample_ids(indexes: object) -> list[str]:
    return [f"sample-{int(index)}" for index in indexes]  # type: ignore[arg-type]


def _sample_id(index: int) -> str:
    return f"sample-{index}"


def _failing_row(_index: int) -> int:
    raise RuntimeError("subprocess-producer-test-boom")


def _blocking_row(_index: int) -> int:
    time.sleep(3600.0)
    return 1


def _wait_for_session_phase(
    handle: SubprocessCostProducer,
    *phases: str,
    timeout: float = 30.0,
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snapshot = handle.session_status()
        if snapshot is not None and snapshot.get("phase") in phases:
            return
        if handle.poll() is not None:
            return
        time.sleep(0.02)
    raise AssertionError(
        f"producer subprocess did not reach {phases} within {timeout}s."
    )


def test_subprocess_producer_publishes_costs_and_completes(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    context = CostContext("subprocess-producer-v1")
    scope = LocalShardScope(range(6), rank_id=0, world_size=1)

    handle = SubprocessCostProducer(
        path,
        context,
        0,
        _cost_fn,
        _sample_id,
        _cost_row,
        scope=scope,
        poll_interval=0.01,
    ).start()

    try:
        assert handle.pid is not None
        assert handle.wait(timeout=_SPAWN_WAIT_TIMEOUT) == 0
    finally:
        handle.stop()

    snapshot = handle.session_status()
    assert snapshot is not None
    assert snapshot["phase"] == CostProducerPhase.COMPLETED.value
    assert snapshot["published_count"] == 6
    assert snapshot["total_count"] == 6
    assert handle.terminal_phase() is CostProducerPhase.COMPLETED

    manifest = CostManifest(path, context, rank=0)
    reader = CostReader(manifest, _sample_id, scope=scope, poll_interval=0.01)
    try:
        values = reader.wait_for(list(range(6)), timeout=5.0)
        assert values == {index: index * 10 + 1 for index in range(6)}
    finally:
        reader.close()
        manifest.close()


def test_subprocess_producer_accepts_cost_rows_batch_loader(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    context = CostContext("subprocess-producer-cost-rows-v1")
    scope = LocalShardScope(range(6), rank_id=0, world_size=1)

    handle = SubprocessCostProducer(
        path,
        context,
        0,
        _cost_fn,
        _sample_id,
        _cost_row,
        scope=scope,
        poll_interval=0.01,
        cost_rows=_cost_rows,
    ).start()

    try:
        assert handle.wait(timeout=_SPAWN_WAIT_TIMEOUT) == 0
    finally:
        handle.stop()

    snapshot = handle.session_status()
    assert snapshot is not None
    assert snapshot["phase"] == CostProducerPhase.COMPLETED.value
    assert snapshot["published_count"] == 6

    manifest = CostManifest(path, context, rank=0)
    reader = CostReader(manifest, _sample_id, scope=scope, poll_interval=0.01)
    try:
        values = reader.wait_for(list(range(6)), timeout=5.0)
        assert values == {index: index * 10 + 1 for index in range(6)}
    finally:
        reader.close()
        manifest.close()


def test_subprocess_producer_rejects_non_callable_cost_rows(
    tmp_path: Path,
) -> None:
    with pytest.raises(TypeError, match="cost_rows"):
        SubprocessCostProducer(
            tmp_path / "costs",
            CostContext("v1"),
            0,
            _cost_fn,
            _sample_id,
            _cost_row,
            scope=LocalShardScope(range(3), rank_id=0, world_size=1),
            cost_rows=1,
        )


def test_subprocess_producer_accepts_sample_ids_batch_resolver(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    context = CostContext("subprocess-producer-sample-ids-v1")
    scope = LocalShardScope(range(6), rank_id=0, world_size=1)

    handle = SubprocessCostProducer(
        path,
        context,
        0,
        _cost_fn,
        _sample_id,
        _cost_row,
        scope=scope,
        poll_interval=0.01,
        sample_ids=_sample_ids,
    ).start()

    try:
        assert handle.wait(timeout=_SPAWN_WAIT_TIMEOUT) == 0
    finally:
        handle.stop()

    snapshot = handle.session_status()
    assert snapshot is not None
    assert snapshot["phase"] == CostProducerPhase.COMPLETED.value
    assert snapshot["published_count"] == 6

    manifest = CostManifest(path, context, rank=0)
    reader = CostReader(manifest, _sample_id, scope=scope, poll_interval=0.01)
    try:
        values = reader.wait_for(list(range(6)), timeout=5.0)
        assert values == {index: index * 10 + 1 for index in range(6)}
    finally:
        reader.close()
        manifest.close()


def test_subprocess_producer_rejects_non_callable_sample_ids(
    tmp_path: Path,
) -> None:
    with pytest.raises(TypeError, match="sample_ids"):
        SubprocessCostProducer(
            tmp_path / "costs",
            CostContext("v1"),
            0,
            _cost_fn,
            _sample_id,
            _cost_row,
            scope=LocalShardScope(range(3), rank_id=0, world_size=1),
            sample_ids=1,
        )


def test_subprocess_producer_failure_marks_failed_session(
    tmp_path: Path,
) -> None:
    handle = SubprocessCostProducer(
        tmp_path / "costs",
        CostContext("subprocess-producer-fail-v1"),
        0,
        _cost_fn,
        _sample_id,
        _failing_row,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        poll_interval=0.01,
    ).start()

    assert handle.wait(timeout=_SPAWN_WAIT_TIMEOUT) != 0
    snapshot = handle.session_status()
    assert snapshot is not None
    assert snapshot["phase"] == CostProducerPhase.FAILED.value
    error = snapshot["error"]
    assert isinstance(error, dict)
    assert "subprocess-producer-test-boom" in str(error.get("message"))
    assert handle.terminal_phase() is CostProducerPhase.FAILED


def test_subprocess_producer_stop_terminates_child_and_releases_lease(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("subprocess-producer-stop-v1"), rank=0)
    handle = SubprocessCostProducer(
        path,
        CostContext("subprocess-producer-stop-v1"),
        0,
        _cost_fn,
        _sample_id,
        _blocking_row,
        scope=LocalShardScope(range(4), rank_id=0, world_size=1),
        poll_interval=0.01,
    ).start()
    try:
        _wait_for_session_phase(
            handle,
            CostProducerPhase.STARTING.value,
            CostProducerPhase.RUNNING.value,
        )
        assert handle.poll() is None
    finally:
        handle.stop()

    assert handle.exitcode is not None and handle.exitcode != 0
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and manifest._producer_lease_active():
        time.sleep(0.02)
    assert not manifest._producer_lease_active()
    manifest.close()


def test_manifest_cost_source_spawn_producer_keeps_fork_loader_valid(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    context = CostContext("spawn-facade-v1")
    scope = LocalShardScope(range(4), rank_id=0, world_size=1)
    source = ManifestCostSource(CostManifest(path, context, rank=0), _sample_id)
    source.declare_scope(scope)
    try:
        handle = source.spawn_producer(_cost_fn, _cost_row, poll_interval=0.01)
        try:
            # A live subprocess producer owns no thread in this process, so a
            # fork-context DataLoader with workers must remain valid.
            validate_no_fork_with_active_cost_producer("fork", num_workers=4)
        finally:
            assert handle.wait(timeout=_SPAWN_WAIT_TIMEOUT) == 0
        values = source.wait_for(list(range(4)), timeout=5.0)
        assert values == {index: index * 10 + 1 for index in range(4)}
        assert source.producer is None
    finally:
        source.close()


def test_manifest_cost_source_spawn_producer_requires_scope(
    tmp_path: Path,
) -> None:
    source = ManifestCostSource(
        CostManifest(
            tmp_path / "costs", CostContext("spawn-facade-noscope-v1"), rank=0
        ),
        _sample_id,
    )
    try:
        with pytest.raises(CostScopeError, match="requires a declared"):
            source.spawn_producer(_cost_fn, _cost_row)
    finally:
        source.close()


def test_subprocess_producer_rejects_pickle(tmp_path: Path) -> None:
    handle = SubprocessCostProducer(
        tmp_path / "costs",
        CostContext("subprocess-pickle-v1"),
        0,
        _cost_fn,
        _sample_id,
        _cost_row,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
    )
    with pytest.raises(TypeError, match="cannot be pickled"):
        pickle.dumps(handle)


def test_subprocess_producer_rejects_unpicklable_callbacks(
    tmp_path: Path,
) -> None:
    handle = SubprocessCostProducer(
        tmp_path / "costs",
        CostContext("subprocess-lambda-v1"),
        0,
        lambda row: 1,
        _sample_id,
        _cost_row,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
    )
    with pytest.raises(TypeError, match="picklable"):
        handle.start()


def test_subprocess_producer_scope_rank_must_match_manifest(tmp_path: Path) -> None:
    with pytest.raises(CostScopeError, match="scope rank does not match"):
        SubprocessCostProducer(
            tmp_path / "costs",
            CostContext("subprocess-rank-v1"),
            0,
            _cost_fn,
            _sample_id,
            _cost_row,
            scope=LocalShardScope((0,), rank_id=1, world_size=2),
        )


def test_subprocess_producer_wait_requires_start(tmp_path: Path) -> None:
    handle = SubprocessCostProducer(
        tmp_path / "costs",
        CostContext("subprocess-unstarted-v1"),
        0,
        _cost_fn,
        _sample_id,
        _cost_row,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
    )
    with pytest.raises(RuntimeError, match="has not been started"):
        handle.wait(timeout=1.0)


def test_run_cost_producer_completes_in_process(tmp_path: Path) -> None:
    status = run_cost_producer(
        tmp_path / "costs",
        CostContext("run-in-process-v1"),
        0,
        _cost_fn,
        _sample_id,
        _cost_row,
        scope=LocalShardScope(range(3), rank_id=0, world_size=1),
        poll_interval=0.01,
    )

    assert isinstance(status, CostProducerStatus)
    assert status.phase is CostProducerPhase.COMPLETED
    assert status.published_count == 3


def test_run_cost_producer_propagates_identity(tmp_path: Path) -> None:
    scope = LocalShardScope(range(2), rank_id=0, world_size=1)
    identity = CostIdentity(
        signature="run-identity-v1",
        rank_id=0,
        world_size=1,
        dataset_revision=scope.dataset_revision,
        scope_digest=scope.digest,
        cost_row_version="row-v9",
        cost_fn_version="fn-v9",
    )
    run_cost_producer(
        tmp_path / "costs",
        CostContext("run-identity-v1"),
        0,
        _cost_fn,
        _sample_id,
        _cost_row,
        scope=scope,
        identity=identity,
        poll_interval=0.01,
    )

    manifest = CostManifest(tmp_path / "costs", CostContext("run-identity-v1"), rank=0)
    try:
        persisted = manifest.identity
        assert isinstance(persisted, CostIdentity)
        assert persisted.cost_row_version == "row-v9"
        assert persisted.cost_fn_version == "fn-v9"
    finally:
        manifest.close()


def test_session_snapshot_returns_none_without_marker(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert read_producer_session_snapshot(empty, rank=0) is None


def test_detached_reader_timeout_message_names_missing_producer(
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
        with pytest.raises(TimeoutError, match="no live producer owns"):
            reader.get(0, timeout=0.1)
    finally:
        reader.close()
        manifest.close()


def test_default_wait_timeout_is_tightened() -> None:
    # The deliberate contract: a misconfigured deployment (no producer
    # started, wrong manifest root) must surface within minutes, not the
    # historical five.
    assert 0.0 < _DEFAULT_WAIT_TIMEOUT <= 60.0


def test_produce_cli_completes_and_publishes(tmp_path: Path) -> None:
    module = __name__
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
            f"--sample-id={module}:_sample_id",
            "--poll-interval",
            "0.01",
        ]
    )

    assert exitcode == 0
    manifest = CostManifest(tmp_path / "cli-costs", CostContext("cli-v1"), rank=0)
    reader = CostReader(
        manifest,
        _sample_id,
        scope=LocalShardScope(range(4), rank_id=0, world_size=1),
        poll_interval=0.01,
    )
    try:
        values = reader.wait_for(list(range(4)), timeout=5.0)
        assert values == {index: index * 10 + 1 for index in range(4)}
    finally:
        reader.close()
        manifest.close()


def test_produce_cli_rejects_missing_scope(tmp_path: Path) -> None:
    module = __name__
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
