from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from threading import Event, Thread
import time
from typing import Any
import warnings

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import anydataset.dataset._ddp as ddp_module

from anydataset.dataset import (
    AuditSink,
    LengthBucketOrder,
    LengthBucketTelemetry,
    MapStyleABC,
)
from anydataset.dataset._ddp import (
    _validate_process_group,
    synchronized_plan_identity,
    synchronized_plans,
)
from anydataset.dataset.batching import _BatchSampler
from anydataset.dataset.cost import (
    CostContext,
    CostManifest,
    CostProducerError,
    LocalShardScope,
)
from anydataset.dataset.cost._core import CostProducer


_BUCKET_SAMPLE_COUNT = 8
_BUCKET_LOCAL_COUNT = _BUCKET_SAMPLE_COUNT // 2


def _bucket_cost(row: int) -> int:
    return row


def _bucket_sample_id(index: int) -> str:
    return f"ddp-bucket-sample-{index}"


class _BucketDataset(MapStyleABC):
    def __init__(
        self,
        rank: int,
        *,
        producer_blocked: Event | None = None,
        producer_release: Event | None = None,
        fail_rank_zero: bool = False,
    ) -> None:
        self.rank = rank
        self.producer_blocked = producer_blocked
        self.producer_release = producer_release
        self.fail_rank_zero = fail_rank_zero

    def __len__(self) -> int:
        return _BUCKET_SAMPLE_COUNT

    def __getitem__(self, index: int) -> int:
        return index

    def cost_row(self, index: int) -> int:
        if self.fail_rank_zero and self.rank == 0 and index == 0:
            raise ValueError("rank 0 cost row failed")
        if self.rank == 1 and index == _BUCKET_LOCAL_COUNT:
            blocked = self.producer_blocked
            release = self.producer_release
            if blocked is not None and release is not None:
                blocked.set()
                if not release.wait(timeout=10.0):
                    raise TimeoutError("rank 1 cost producer was not released")
        return index + 1


class _BucketAuditSink(AuditSink):
    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []

    def emit(self, event: str, **fields: object) -> None:
        if event == "bucket_pool_demand_done":
            self.records.append({"event": event, **fields})


class _SignalingBucketReader:
    """Delegate to a real CostReader while exposing its blocking edge."""

    def __init__(self, reader: Any, wait_entered: Event | None) -> None:
        self._reader = reader
        self._wait_entered = wait_entered

    def get(self, index: int, *, timeout: float | None = None) -> int:
        if timeout is None:
            return self._reader.get(index)
        return self._reader.get(index, timeout=timeout)

    def wait_for(
        self,
        indexes: Any,
        *,
        timeout: float | None = None,
    ) -> Any:
        return self._reader.wait_for(indexes, timeout=timeout)

    def _wait_for_cancelable(
        self,
        indexes: Any,
        *,
        timeout: float | None = None,
        cancel_event: Event,
    ) -> Any:
        if self._wait_entered is not None:
            self._wait_entered.set()
        return self._reader._wait_for_cancelable(
            indexes,
            timeout=timeout,
            cancel_event=cancel_event,
        )

    def __getattr__(self, name: str) -> Any:
        # Preserve the CostReader's manifest/producer/scope/identity
        # declarations so the planner's live identity handshake still sees the
        # real rank-local cost universe.
        return getattr(self._reader, name)


class _RankLocalBucketSampler:
    def __init__(self, rank: int) -> None:
        self.rank = rank

    def __iter__(self):
        start = self.rank * _BUCKET_LOCAL_COUNT
        for offset in range(_BUCKET_LOCAL_COUNT):
            yield start + offset

    def index_groups(self):
        yield tuple(self)

    def planner_identity(self) -> str:
        return "ddp-rank-local-length-bucket-v1"


def _make_bucket_producer(
    rank: int,
    manifest_root: str,
    dataset: _BucketDataset,
) -> tuple[CostManifest, CostProducer]:
    manifest = CostManifest(
        Path(manifest_root),
        CostContext(
            "ddp-length-bucket-cost-v1",
            universe_id="ddp-length-bucket-dataset-v1",
        ),
        rank=rank,
    )
    scope = LocalShardScope.contiguous(
        _BUCKET_SAMPLE_COUNT,
        rank_id=rank,
        world_size=2,
        dataset_revision="ddp-length-bucket-v1",
    )
    producer = CostProducer(
        manifest,
        _bucket_cost,
        _bucket_sample_id,
        dataset.cost_row,
        scope=scope,
        retries=0,
        publish_retries=0,
        publish_batch_size=1,
        wait_timeout=5.0,
        poll_interval=0.001,
    ).start()
    return manifest, producer


def _make_bucket_sampler(
    dataset: _BucketDataset,
    rank: int,
    reader: Any,
    telemetry: LengthBucketTelemetry,
    planner_group: Any,
    sink: _BucketAuditSink,
) -> _BatchSampler:
    return _BatchSampler(
        dataset,
        costs=reader,
        max_batch_memory=100,
        sampler=_RankLocalBucketSampler(rank),
        sampler_identity="ddp-rank-local-length-bucket-v1",
        shuffle=False,
        seed=19,
        epoch=0,
        planning_window=2,
        distributed_plan_window=2,
        distributed_plan_sync="window",
        planner_process_group=planner_group,
        max_batch_samples=2,
        length_bucket=LengthBucketOrder(
            pool_size=2,
            shuffle_ties=False,
            prefetch_pools=1,
        ),
        length_bucket_telemetry=telemetry,
        audit_sink=sink,
    )


def _length_bucket_readiness_worker(
    rank: int,
    world_size: int,
    init_method: str,
    manifest_root: str,
    rank_zero_ready: Any,
    rank_one_blocked: Any,
    begin_planning: Any,
    rank_one_wait_entered: Any,
    release_rank_one: Any,
    result_queue: Any,
) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=15),
    )
    planner_group = dist.new_group(backend="gloo")
    manifest: CostManifest | None = None
    producer: CostProducer | None = None
    try:
        dataset = _BucketDataset(
            rank,
            producer_blocked=rank_one_blocked if rank == 1 else None,
            producer_release=release_rank_one if rank == 1 else None,
        )
        manifest, producer = _make_bucket_producer(rank, manifest_root, dataset)
        reader = _SignalingBucketReader(
            producer.reader(),
            rank_one_wait_entered if rank == 1 else None,
        )
        telemetry = LengthBucketTelemetry()
        sink = _BucketAuditSink()
        sampler = _make_bucket_sampler(
            dataset,
            rank,
            reader,
            telemetry,
            planner_group,
            sink,
        )

        if rank == 0:
            producer.wait(timeout=5.0)
            rank_zero_ready.set()
        else:
            if not rank_zero_ready.wait(timeout=10.0):
                raise TimeoutError("rank 0 producer did not become ready")
            if not rank_one_blocked.wait(timeout=10.0):
                raise TimeoutError("rank 1 producer did not enter its blocked row")
            begin_planning.set()
        if not begin_planning.wait(timeout=10.0):
            raise TimeoutError("DDP bucket planning rendezvous timed out")

        releaser: Thread | None = None
        if rank == 1:

            def release_after_demand() -> None:
                if rank_one_wait_entered.wait(timeout=10.0):
                    # Keep the demand observably blocked long enough for the
                    # rank-local telemetry to record a meaningful wait.
                    time.sleep(0.05)
                    release_rank_one.set()

            releaser = Thread(target=release_after_demand, daemon=True)
            releaser.start()

        batches = tuple(tuple(batch) for batch in sampler)
        if releaser is not None:
            releaser.join(timeout=10.0)
            if releaser.is_alive():
                raise TimeoutError("rank 1 demand release thread did not finish")
        status = telemetry.status()
        result_queue.put(
            (
                rank,
                "ok",
                batches,
                status,
                tuple(sink.records),
            )
        )
    except BaseException as error:
        result_queue.put((rank, type(error).__name__, str(error)))
    finally:
        release_rank_one.set()
        if producer is not None:
            producer.close(drain=False)
        if manifest is not None:
            manifest.close()
        dist.destroy_process_group(planner_group)
        dist.destroy_process_group()


def _length_bucket_failure_worker(
    rank: int,
    world_size: int,
    init_method: str,
    manifest_root: str,
    terminal_events: Any,
    begin_planning: Any,
    result_queue: Any,
) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=15),
    )
    planner_group = dist.new_group(backend="gloo")
    manifest: CostManifest | None = None
    producer: CostProducer | None = None
    try:
        dataset = _BucketDataset(rank, fail_rank_zero=True)
        manifest, producer = _make_bucket_producer(rank, manifest_root, dataset)
        reader = producer.reader()
        telemetry = LengthBucketTelemetry()
        sink = _BucketAuditSink()
        sampler = _make_bucket_sampler(
            dataset,
            rank,
            reader,
            telemetry,
            planner_group,
            sink,
        )
        try:
            producer.wait(timeout=5.0)
        except CostProducerError:
            pass
        terminal_events[rank].set()
        if rank == 0:
            if not terminal_events[1].wait(timeout=10.0):
                raise TimeoutError("rank 1 producer did not reach terminal state")
            begin_planning.set()
        if not begin_planning.wait(timeout=10.0):
            raise TimeoutError("DDP bucket failure rendezvous timed out")
        try:
            tuple(sampler)
        except BaseException as error:
            status = telemetry.status()
            result_queue.put(
                (
                    rank,
                    type(error).__name__,
                    str(error),
                    status,
                )
            )
        else:
            result_queue.put((rank, "ok", telemetry.status()))
    except BaseException as error:
        result_queue.put((rank, type(error).__name__, str(error)))
    finally:
        if producer is not None:
            producer.close(drain=False)
        if manifest is not None:
            manifest.close()
        dist.destroy_process_group(planner_group)
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="Gloo distributed backend is unavailable.",
)
def test_ddp_length_bucket_telemetry_is_rank_local_with_asymmetric_readiness(
    tmp_path: Path,
) -> None:
    """Different local producer readiness must not change DDP step counts."""

    context = mp.get_context("spawn")
    result_queue = context.Queue()
    rank_zero_ready = context.Event()
    rank_one_blocked = context.Event()
    begin_planning = context.Event()
    rank_one_wait_entered = context.Event()
    release_rank_one = context.Event()
    init_method = f"file://{tmp_path / 'ddp-length-bucket-readiness-init'}"

    mp.spawn(
        _length_bucket_readiness_worker,
        args=(
            2,
            init_method,
            str(tmp_path / "costs"),
            rank_zero_ready,
            rank_one_blocked,
            begin_planning,
            rank_one_wait_entered,
            release_rank_one,
            result_queue,
        ),
        nprocs=2,
        join=True,
    )

    results = sorted(result_queue.get(timeout=5.0) for _ in range(2))
    assert all(result[1] == "ok" for result in results), results
    by_rank = {result[0]: result for result in results}
    assert set(by_rank) == {0, 1}

    for rank, result in by_rank.items():
        batches = result[2]
        status = result[3]
        events = result[4]
        assert len(batches) == 2
        assert all(len(batch) == 2 for batch in batches)
        assert sorted(index for batch in batches for index in batch) == list(
            range(rank * _BUCKET_LOCAL_COUNT, (rank + 1) * _BUCKET_LOCAL_COUNT)
        )
        assert status.demand_count == 2
        assert status.failed_demand_count == 0
        assert status.cancelled_demand_count == 0
        assert (
            status.ready_at_demand_count + status.blocked_at_demand_count
            == status.demand_count
        )
        assert len(events) == status.demand_count
        assert all(event["rank_id"] == rank for event in events)
        # Pool demand happens in the plan-prefetch transport thread. Its wait
        # is rank-local, but can overlap a plan already consumed by training.
        assert all(event["execution_scope"] == "background" for event in events)
        assert all(event["blocks_train_loop"] is False for event in events)

    rank_zero_status = by_rank[0][3]
    rank_one_status = by_rank[1][3]
    # Rank 1's first pool is deliberately demanded while its producer callback
    # is blocked; rank 0 has already completed its whole local shard.  The
    # wait counters therefore prove that telemetry is local to each consumer.
    assert rank_one_status.blocked_at_demand_count >= 1
    assert rank_one_status.demand_wait_total_seconds >= 0.03
    assert (
        rank_one_status.demand_wait_total_seconds
        > rank_zero_status.demand_wait_total_seconds
    )


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="Gloo distributed backend is unavailable.",
)
def test_ddp_length_bucket_failure_propagates_without_stranding_peer(
    tmp_path: Path,
) -> None:
    """A rank-local bucket error must become a peer-visible DDP failure."""

    context = mp.get_context("spawn")
    result_queue = context.Queue()
    terminal_events = (context.Event(), context.Event())
    begin_planning = context.Event()
    init_method = f"file://{tmp_path / 'ddp-length-bucket-failure-init'}"

    mp.spawn(
        _length_bucket_failure_worker,
        args=(
            2,
            init_method,
            str(tmp_path / "costs"),
            terminal_events,
            begin_planning,
            result_queue,
        ),
        nprocs=2,
        join=True,
    )

    results = sorted(result_queue.get(timeout=5.0) for _ in range(2))
    assert [result[0] for result in results] == [0, 1]
    rank_zero, rank_one = results
    assert rank_zero[1] == "CostBucketError"
    assert "rank 0 cost row failed" in rank_zero[2]
    assert rank_zero[3].failed_demand_count >= 1
    assert rank_zero[3].demand_count >= rank_zero[3].failed_demand_count
    assert rank_one[1] == "RuntimeError"
    assert "remote planning failure" in rank_one[2]
    assert rank_one[3].failed_demand_count == 0
    assert rank_one[3].cancelled_demand_count == 0


class _RefreshCollectiveDataset(MapStyleABC):
    """Dataset whose planning path would enter a collective after refresh."""

    def __init__(self, rank: int) -> None:
        self.rank = rank
        self.planning_entered = False

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> int:
        return index

    def refresh(self):
        if self.rank == 0:
            raise TimeoutError("rank 0 refresh failed")
        return None

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ):
        del shuffle, seed, epoch, num_replicas, rank
        self.planning_entered = True
        value = torch.tensor(1, dtype=torch.int64)
        dist.all_reduce(value)
        yield (0,)


def _interleaved_collective_worker(
    rank: int,
    world_size: int,
    init_method: str,
    model_collective_started: Any,
) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=15),
    )
    try:
        # Epoch mode is intentionally used here: it proves the conservative
        # default-group contract still keeps a late ``next`` local after the
        # model collective. Window mode has its own explicit planner-group
        # integration coverage.
        plans = iter(synchronized_plans(range(65), drop_tail=True, mode="epoch"))
        assert [next(plans) for _ in range(32)] == list(range(32))

        value = torch.tensor(rank + 1, dtype=torch.int64)
        if rank == 1:
            work = dist.all_reduce(value, async_op=True)
            model_collective_started.set()
            work.wait()
        else:
            assert model_collective_started.wait(timeout=5)
            assert next(plans) == 32
            dist.all_reduce(value)

        assert value.item() == 3
    finally:
        dist.destroy_process_group()


def _preflight_failure_worker(
    rank: int,
    world_size: int,
    init_method: str,
    result_queue: Any,
) -> None:
    """Exercise accepted-plan preflight without a post-yield collective."""

    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=15),
    )
    try:
        observed: list[int] = []

        def observe(plan: int) -> None:
            observed.append(plan)
            if rank == 0 and plan == 1:
                raise ValueError("observer failed on rank 0")

        try:
            yielded = list(
                synchronized_plans(
                    range(2),
                    drop_tail=True,
                    mode="epoch",
                    before_yield=observe,
                )
            )
        except BaseException as error:
            result_queue.put((rank, type(error).__name__, str(error), tuple(observed)))
        else:
            result_queue.put((rank, "ok", tuple(yielded), tuple(observed)))
    finally:
        dist.destroy_process_group()


def _mode_mismatch_worker(
    rank: int,
    world_size: int,
    init_method: str,
    result_queue: Any,
) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=15),
    )
    consumed: list[int] = []
    try:

        def plans():
            consumed.append(rank)
            yield rank

        try:
            next(
                synchronized_plans(
                    plans(),
                    drop_tail=True,
                    mode="epoch" if rank == 0 else "window",
                )
            )
        except BaseException as error:
            result_queue.put((rank, type(error).__name__, str(error), tuple(consumed)))
        else:
            result_queue.put((rank, "ok", tuple(consumed)))
    finally:
        dist.destroy_process_group()


def _plan_identity_mismatch_worker(
    rank: int,
    world_size: int,
    init_method: str,
    result_queue: Any,
) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=15),
    )
    consumed: list[int] = []
    try:

        def plans():
            consumed.append(rank)
            yield rank

        try:
            next(
                synchronized_plans(
                    plans(),
                    drop_tail=True,
                    mode="epoch",
                    plan_identity=f"train-loader:epoch:{rank}",
                )
            )
        except BaseException as error:
            result_queue.put((rank, type(error).__name__, str(error), tuple(consumed)))
        else:
            result_queue.put((rank, "ok", tuple(consumed)))
    finally:
        dist.destroy_process_group()


def _fixed_sequence_worker(
    rank: int,
    world_size: int,
    init_method: str,
    scenario: str,
    result_queue: Any,
) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=15),
    )
    entered: list[int] = []
    try:

        def plans():
            entered.append(rank)
            if scenario == "rank_failure" and rank == 0:
                raise TimeoutError("rank 0 reader wait failed")
            if scenario == "all_empty" or (scenario == "one_empty" and rank == 0):
                return
            yield rank

        try:
            yielded = tuple(
                synchronized_plans(
                    plans(),
                    drop_tail=True,
                    mode="epoch",
                    plan_identity=f"fixed-sequence:{scenario}",
                )
            )
        except BaseException as error:
            result_queue.put((rank, type(error).__name__, str(error), tuple(entered)))
        else:
            result_queue.put((rank, "ok", yielded, tuple(entered)))
    finally:
        dist.destroy_process_group()


def _window_rank_exhaustion_worker(
    rank: int,
    world_size: int,
    init_method: str,
    result_queue: Any,
) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=15),
    )
    planner_group = dist.new_group(backend="gloo")
    yielded: list[int] = []
    truncations: list[str] = []
    error: BaseException | None = None
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                for plan in synchronized_plans(
                    range(2 + rank),
                    drop_tail=True,
                    mode="window",
                    plan_window=2,
                    plan_identity="window-rank-exhaustion",
                    process_group=planner_group,
                ):
                    yielded.append(plan)
            except BaseException as failure:
                error = failure
            truncations.extend(
                str(item.message)
                for item in caught
                if "dropped rank-local final batches" in str(item.message)
            )
    finally:
        dist.destroy_process_group(planner_group)
        dist.destroy_process_group()
    if error is not None:
        result_queue.put((rank, type(error).__name__, str(error), tuple(yielded)))
    else:
        result_queue.put((rank, "ok", tuple(yielded), tuple(truncations)))


def _window_tail_rebatch_worker(
    rank: int,
    world_size: int,
    init_method: str,
    result_queue: Any,
) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=15),
    )
    planner_group = dist.new_group(backend="gloo")
    plans = ((0, 1), (2, 3)) if rank == 0 else ((4, 5),)

    def split(local: Sequence[tuple[int, ...]], target: int):
        if len(local) == target:
            return tuple(local)
        return tuple((value,) for plan in local for value in plan)

    try:
        yielded = tuple(
            synchronized_plans(
                plans,
                drop_tail=False,
                mode="window",
                plan_window=4,
                plan_identity="window-tail-rebatch",
                rebatch=split,
                process_group=planner_group,
            )
        )
        result_queue.put((rank, yielded))
    finally:
        dist.destroy_process_group(planner_group)
        dist.destroy_process_group()


def _window_asymmetric_delivery_error_worker(
    rank: int,
    world_size: int,
    init_method: str,
    result_queue: Any,
) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=15),
    )
    planner_group = dist.new_group(backend="gloo")
    if rank == 0:
        warnings.simplefilter("error", RuntimeWarning)
    try:
        try:
            yielded = tuple(
                synchronized_plans(
                    range(3 if rank == 0 else 2),
                    drop_tail=True,
                    mode="window",
                    plan_window=4,
                    plan_identity="window-asymmetric-delivery-error",
                    process_group=planner_group,
                )
            )
        except BaseException as error:
            result_queue.put((rank, type(error).__name__, str(error), ()))
        else:
            result_queue.put((rank, "ok", yielded, ()))
    finally:
        dist.destroy_process_group(planner_group)
        dist.destroy_process_group()


def _planner_group_mismatch_worker(
    rank: int,
    world_size: int,
    init_method: str,
    scenario: str,
    result_queue: Any,
) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=15),
    )
    first_group = dist.new_group(backend="gloo")
    second_group = dist.new_group(
        ranks=None if scenario == "different_full_groups" else [0],
        backend="gloo",
    )
    selected_group = first_group if rank == 0 else second_group
    consumed: list[int] = []
    try:

        def plans():
            consumed.append(rank)
            yield rank

        try:
            next(
                synchronized_plans(
                    plans(),
                    drop_tail=True,
                    mode="window",
                    plan_window=1,
                    plan_identity=f"planner-group-mismatch:{scenario}",
                    process_group=selected_group,
                )
            )
        except BaseException as error:
            result_queue.put((rank, type(error).__name__, str(error), tuple(consumed)))
        else:
            result_queue.put((rank, "ok", tuple(consumed)))
    finally:
        if second_group != dist.GroupMember.NON_GROUP_MEMBER:
            dist.destroy_process_group(second_group)
        dist.destroy_process_group(first_group)
        dist.destroy_process_group()


def _window_validation_mismatch_worker(
    rank: int,
    world_size: int,
    init_method: str,
    result_queue: Any,
) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=15),
    )
    consumed: list[int] = []
    try:

        def plans():
            consumed.append(rank)
            yield rank

        try:
            next(
                synchronized_plans(
                    plans(),
                    drop_tail=True,
                    mode="epoch",
                    plan_window=0 if rank == 0 else 1,
                )
            )
        except BaseException as error:
            result_queue.put((rank, type(error).__name__, str(error), tuple(consumed)))
        else:
            result_queue.put((rank, "ok", tuple(consumed)))
    finally:
        dist.destroy_process_group()


def _tail_policy_mismatch_worker(
    rank: int,
    world_size: int,
    init_method: str,
    result_queue: Any,
) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=15),
    )
    consumed: list[int] = []
    try:

        def plans():
            consumed.append(rank)
            yield rank

        try:
            next(
                synchronized_plans(
                    plans(),
                    drop_tail=rank == 0,
                    mode="epoch",
                )
            )
        except BaseException as error:
            result_queue.put((rank, type(error).__name__, str(error), tuple(consumed)))
        else:
            result_queue.put((rank, "ok", tuple(consumed)))
    finally:
        dist.destroy_process_group()


def _refresh_failure_worker(
    rank: int,
    world_size: int,
    init_method: str,
    result_queue: Any,
) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=15),
    )
    planner_group = dist.new_group(backend="gloo")
    dataset = _RefreshCollectiveDataset(rank)
    sampler = _BatchSampler(
        dataset,
        costs=None,
        max_batch_memory=1,
        sampler=None,
        shuffle=False,
        seed=0,
        epoch=0,
        planner_process_group=planner_group,
    )
    try:
        try:
            next(iter(sampler))
        except BaseException as error:
            result_queue.put(
                (rank, type(error).__name__, str(error), dataset.planning_entered)
            )
        else:
            result_queue.put((rank, "ok", dataset.planning_entered))
    finally:
        dist.destroy_process_group(planner_group)
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="Gloo distributed backend is unavailable.",
)
def test_ddp_observer_failure_is_synchronized_before_first_yield(
    tmp_path: Path,
) -> None:
    """A rank-local observer error cannot strand a peer in a later collective."""

    context = mp.get_context("spawn")
    result_queue = context.Queue()
    init_method = f"file://{tmp_path / 'ddp-preflight-init'}"

    mp.spawn(
        _preflight_failure_worker,
        args=(2, init_method, result_queue),
        nprocs=2,
        join=True,
    )

    results = sorted(result_queue.get(timeout=2.0) for _ in range(2))
    assert results[0][0] == 0
    assert results[0][1:] == (
        "ValueError",
        "observer failed on rank 0",
        (0, 1),
    )
    assert results[1][0] == 1
    assert results[1][1] == "RuntimeError"
    assert "remote accepted-plan preflight failure" in results[1][2]
    assert results[1][3] == (0, 1)


def test_ddp_window_mode_is_rejected_before_consuming_plans(monkeypatch) -> None:
    consumed: list[int] = []

    def plans():
        consumed.append(0)
        yield 0

    monkeypatch.setattr("anydataset.dataset._ddp.dist.is_available", lambda: True)
    monkeypatch.setattr("anydataset.dataset._ddp.dist.is_initialized", lambda: True)
    monkeypatch.setattr(
        "anydataset.dataset._ddp.dist.get_world_size",
        lambda *_args, **_kwargs: 2,
    )
    monkeypatch.setattr("anydataset.dataset._ddp.plan_mode_codes", lambda *_: (1, 1))

    with pytest.raises(
        RuntimeError,
        match="window.*requires an explicit planner process group",
    ):
        next(
            synchronized_plans(
                plans(),
                drop_tail=True,
                mode="window",
                plan_window=1,
            )
        )

    assert consumed == []


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="Gloo distributed backend is unavailable.",
)
def test_ddp_mode_mismatch_is_reported_before_planning(tmp_path: Path) -> None:
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    init_method = f"file://{tmp_path / 'ddp-mode-init'}"

    mp.spawn(
        _mode_mismatch_worker,
        args=(2, init_method, result_queue),
        nprocs=2,
        join=True,
    )

    results = sorted(result_queue.get(timeout=2.0) for _ in range(2))
    assert all(result[1] == "RuntimeError" for result in results)
    assert all("disagree on planner configuration" in result[2] for result in results)
    assert all(result[3] == () for result in results)


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="Gloo distributed backend is unavailable.",
)
def test_ddp_plan_identity_mismatch_is_reported_before_planning(
    tmp_path: Path,
) -> None:
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    init_method = f"file://{tmp_path / 'ddp-plan-identity-init'}"

    mp.spawn(
        _plan_identity_mismatch_worker,
        args=(2, init_method, result_queue),
        nprocs=2,
        join=True,
    )

    results = sorted(result_queue.get(timeout=2.0) for _ in range(2))
    assert all(result[1] == "RuntimeError" for result in results)
    assert all("disagree on planner configuration" in result[2] for result in results)
    assert all(
        "local_plan_identity='train-loader:epoch:" in result[2] for result in results
    )
    assert all(result[3] == () for result in results)


@pytest.mark.parametrize("plan_identity", ["", 7])
def test_plan_identity_requires_a_non_empty_string(plan_identity: object) -> None:
    with pytest.raises(TypeError, match="plan_identity must be a non-empty string"):
        next(
            synchronized_plans(
                (1,),
                drop_tail=True,
                plan_identity=plan_identity,  # type: ignore[arg-type]
            )
        )


def test_invalid_plan_identity_uses_configuration_sentinel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    consumed: list[int] = []
    agreement_codes: list[int] = []

    def plans():
        consumed.append(0)
        yield 0

    def gather(code: int, world_size: int) -> tuple[int, ...]:
        agreement_codes.append(code)
        assert world_size == 2
        return (-1, 0)

    monkeypatch.setattr("anydataset.dataset._ddp.dist.is_available", lambda: True)
    monkeypatch.setattr("anydataset.dataset._ddp.dist.is_initialized", lambda: True)
    monkeypatch.setattr("anydataset.dataset._ddp.dist.get_world_size", lambda: 2)
    monkeypatch.setattr("anydataset.dataset._ddp.plan_mode_codes", gather)

    with pytest.raises(RuntimeError, match="disagree on planner configuration"):
        next(
            synchronized_plans(
                plans(),
                drop_tail=True,
                plan_identity="",
            )
        )

    assert agreement_codes == [-1]
    assert consumed == []


def test_callable_plan_identity_failure_uses_configuration_sentinel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fallible identity declaration cannot strand peers before planning."""

    consumed: list[int] = []
    agreement_codes: list[int] = []

    def plans():
        consumed.append(0)
        yield 0

    def failed_identity() -> str:
        raise ValueError("identity construction failed")

    def gather(code: int, world_size: int) -> tuple[int, ...]:
        agreement_codes.append(code)
        assert world_size == 2
        return (code, code)

    monkeypatch.setattr("anydataset.dataset._ddp.dist.is_available", lambda: True)
    monkeypatch.setattr("anydataset.dataset._ddp.dist.is_initialized", lambda: True)
    monkeypatch.setattr("anydataset.dataset._ddp.dist.get_world_size", lambda: 2)
    monkeypatch.setattr("anydataset.dataset._ddp.plan_mode_codes", gather)

    with pytest.raises(ValueError, match="identity construction failed"):
        next(
            synchronized_plans(
                plans(),
                drop_tail=True,
                plan_identity=failed_identity,
            )
        )

    assert agreement_codes == [-1]
    assert consumed == []


def test_live_plan_identity_rejects_callable_none_locally() -> None:
    with pytest.raises(TypeError, match="plan_identity must be a non-empty string"):
        synchronized_plan_identity(lambda: None)  # type: ignore[arg-type,return-value]


def test_live_plan_identity_callable_none_uses_ddp_sentinel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agreement_codes: list[int] = []

    def gather(code: int, world_size: int) -> tuple[int, ...]:
        agreement_codes.append(code)
        return (code,) * world_size

    monkeypatch.setattr("anydataset.dataset._ddp.dist.is_available", lambda: True)
    monkeypatch.setattr("anydataset.dataset._ddp.dist.is_initialized", lambda: True)
    monkeypatch.setattr("anydataset.dataset._ddp.dist.get_world_size", lambda: 2)
    monkeypatch.setattr("anydataset.dataset._ddp.plan_mode_codes", gather)

    with pytest.raises(TypeError, match="plan_identity must be a non-empty string"):
        synchronized_plan_identity(lambda: None)  # type: ignore[arg-type,return-value]

    assert agreement_codes == [-1]


def test_invalid_plan_count_output_uses_configuration_sentinel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A malformed output box fails all ranks before plan-count collectives."""

    consumed: list[int] = []
    agreement_codes: list[int] = []

    def plans():
        consumed.append(0)
        yield 0

    def gather(code: int, world_size: int) -> tuple[int, ...]:
        agreement_codes.append(code)
        assert world_size == 2
        return (code, code)

    monkeypatch.setattr("anydataset.dataset._ddp.dist.is_available", lambda: True)
    monkeypatch.setattr("anydataset.dataset._ddp.dist.is_initialized", lambda: True)
    monkeypatch.setattr("anydataset.dataset._ddp.dist.get_world_size", lambda: 2)
    monkeypatch.setattr("anydataset.dataset._ddp.plan_mode_codes", gather)

    with pytest.raises(TypeError, match="plan_count_out must be a list or None"):
        next(
            synchronized_plans(
                plans(),
                drop_tail=True,
                plan_count_out=object(),  # type: ignore[arg-type]
            )
        )

    assert agreement_codes == [-1]
    assert consumed == []


def test_plan_identity_agreement_code_is_stable_and_int64_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agreement_codes: list[int] = []

    def gather(code: int, world_size: int) -> tuple[int, ...]:
        agreement_codes.append(code)
        return (code,) * world_size

    monkeypatch.setattr("anydataset.dataset._ddp.dist.is_available", lambda: True)
    monkeypatch.setattr("anydataset.dataset._ddp.dist.is_initialized", lambda: True)
    monkeypatch.setattr("anydataset.dataset._ddp.dist.get_world_size", lambda: 2)
    monkeypatch.setattr("anydataset.dataset._ddp.plan_mode_codes", gather)
    monkeypatch.setattr(
        "anydataset.dataset._ddp.plan_counts",
        lambda *_args, **_kwargs: (0, 0),
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp.plan_preflight_failures",
        lambda *_args, **_kwargs: (False, False),
    )

    for drop_tail, identity in (
        (True, "train-loader:epoch:9"),
        (False, "train-loader:epoch:9"),
        (True, "train-loader:epoch:9"),
        (True, None),
    ):
        list(
            synchronized_plans(
                (),
                drop_tail=drop_tail,
                mode="epoch",
                plan_identity=identity,
            )
        )

    assert 4 <= agreement_codes[0] <= torch.iinfo(torch.int64).max
    assert agreement_codes[1] == agreement_codes[0] + 2
    assert agreement_codes[2] == agreement_codes[0]
    assert agreement_codes[3] == 0


def test_plan_window_participates_in_configuration_agreement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Different valid windows must not enter divergent collective cadences."""

    agreement_codes: list[int] = []

    def gather(
        code: int,
        world_size: int,
        **kwargs: object,
    ) -> tuple[int, ...]:
        agreement_codes.append(code)
        assert world_size == 2
        # The real runtime supplies WORLD explicitly. This lightweight test
        # has no initialized default group, so the helper uses its legacy
        # implicit-default call shape.
        assert kwargs == {}
        return (code, code)

    monkeypatch.setattr("anydataset.dataset._ddp.dist.is_available", lambda: True)
    monkeypatch.setattr("anydataset.dataset._ddp.dist.is_initialized", lambda: True)
    monkeypatch.setattr(
        "anydataset.dataset._ddp.dist.get_world_size",
        lambda *_args, **_kwargs: 2,
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp.dist.get_rank",
        lambda *_args, **_kwargs: 0,
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp.dist.get_process_group_ranks",
        lambda _group: [0, 1],
        raising=False,
    )
    monkeypatch.setattr("anydataset.dataset._ddp.plan_mode_codes", gather)
    monkeypatch.setattr(
        "anydataset.dataset._ddp.plan_counts",
        lambda *_args, **_kwargs: (0, 0),
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp.plan_preflight_failures",
        lambda *_args, **_kwargs: (False, False),
    )

    list(
        synchronized_plans(
            (),
            drop_tail=True,
            mode="window",
            plan_window=32,
            process_group=object(),
        )
    )
    list(
        synchronized_plans(
            (),
            drop_tail=True,
            mode="window",
            plan_window=64,
            process_group=object(),
        )
    )

    assert len(agreement_codes) == 2
    assert agreement_codes[0] != agreement_codes[1]


@pytest.mark.parametrize("bulk_mode", ["missing", "failure"])
def test_planner_group_rank_validation_falls_back_to_global_rank_lookup(
    monkeypatch: pytest.MonkeyPatch,
    bulk_mode: str,
) -> None:
    group = object()
    requested_group_ranks: list[int] = []

    def failed_bulk_lookup(_group: object) -> list[int]:
        raise RuntimeError("bulk lookup failed")

    def global_rank(_group: object, group_rank: int) -> int:
        requested_group_ranks.append(group_rank)
        return group_rank

    monkeypatch.setattr(
        "anydataset.dataset._ddp.dist.get_world_size",
        lambda *_args, **_kwargs: 2,
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp.dist.get_process_group_ranks",
        None if bulk_mode == "missing" else failed_bulk_lookup,
        raising=False,
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp.dist.get_global_rank",
        global_rank,
        raising=False,
    )

    assert _validate_process_group(group, 2) == (0, 1)
    assert requested_group_ranks == [0, 1]


def test_planner_group_rank_fallback_rejects_wrong_global_rank_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "anydataset.dataset._ddp.dist.get_world_size",
        lambda *_args, **_kwargs: 2,
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp.dist.get_process_group_ranks",
        None,
        raising=False,
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp.dist.get_global_rank",
        lambda _group, group_rank: 1 - group_rank,
        raising=False,
    )

    with pytest.raises(
        ValueError,
        match=r"preserve global rank order.*ranks=\(1, 0\)",
    ):
        _validate_process_group(object(), 2)


@pytest.mark.parametrize("fallback_mode", ["missing", "failure"])
def test_planner_group_rank_validation_fails_when_membership_is_unverifiable(
    monkeypatch: pytest.MonkeyPatch,
    fallback_mode: str,
) -> None:
    def failed_bulk_lookup(_group: object) -> list[int]:
        raise RuntimeError("bulk lookup failed")

    def failed_global_lookup(_group: object, _group_rank: int) -> int:
        raise ValueError("global lookup failed")

    monkeypatch.setattr(
        "anydataset.dataset._ddp.dist.get_world_size",
        lambda *_args, **_kwargs: 2,
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp.dist.get_process_group_ranks",
        failed_bulk_lookup,
        raising=False,
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp.dist.get_global_rank",
        None if fallback_mode == "missing" else failed_global_lookup,
        raising=False,
    )

    with pytest.raises(
        RuntimeError,
        match="refusing to enter an unverifiable planner collective",
    ) as error:
        _validate_process_group(object(), 2)

    message = str(error.value)
    assert "get_process_group_ranks RuntimeError: bulk lookup failed" in message
    if fallback_mode == "missing":
        assert "get_global_rank is unavailable" in message
    else:
        assert "get_global_rank failed with ValueError: global lookup failed" in message


def test_validated_planner_context_skips_transient_membership_revalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    group = object()
    monkeypatch.setattr(
        "anydataset.dataset._ddp.dist.is_available",
        lambda: True,
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp.dist.is_initialized",
        lambda: True,
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp.dist.get_world_size",
        lambda *_args, **_kwargs: 2,
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp._validate_process_group",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("membership was revalidated after the handshake")
        ),
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp._call_plan_mode_codes",
        lambda _code, _world_size, _group: (7, 7),
    )

    from anydataset.dataset._ddp import _use_planner_process_group

    with _use_planner_process_group(group, validated=True):
        assert synchronized_plan_identity("same", process_group=group) == "same"


def test_direct_group_helper_synchronizes_membership_failure_on_default_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    group = object()
    group_collective_entered = False

    monkeypatch.setattr(
        "anydataset.dataset._ddp.dist.is_available",
        lambda: True,
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp.dist.is_initialized",
        lambda: True,
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp.dist.get_world_size",
        lambda *_args, **_kwargs: 2,
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp._planner_process_group_identity",
        lambda _group: (_ for _ in ()).throw(RuntimeError("membership failed")),
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp._call_default_plan_mode_codes",
        lambda code, _world_size: (code, 7),
    )

    def group_collective(*_args: object, **_kwargs: object) -> tuple[int, ...]:
        nonlocal group_collective_entered
        group_collective_entered = True
        return (0, 0)

    monkeypatch.setattr(
        "anydataset.dataset._ddp._call_plan_mode_codes",
        group_collective,
    )

    with pytest.raises(RuntimeError, match="disagree on planner identity"):
        synchronized_plan_identity("same", process_group=group)

    assert group_collective_entered is False


def test_validated_planner_context_is_reset_before_yield(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "anydataset.dataset._ddp.dist.is_available",
        lambda: True,
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp.dist.is_initialized",
        lambda: True,
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp.dist.get_world_size",
        lambda *_args, **_kwargs: 2,
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp._planner_process_group_identity",
        lambda _group: "planner",
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp._call_default_plan_mode_codes",
        lambda code, _world_size: (code, code),
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp._call_plan_counts",
        lambda _count, _world_size, _group: (1, 1),
    )
    monkeypatch.setattr(
        "anydataset.dataset._ddp._call_plan_preflight_failures",
        lambda _failed, _world_size, _group: (False, False),
    )

    iterator = synchronized_plans(
        (1,),
        drop_tail=True,
        mode="epoch",
        process_group=object(),
    )
    assert next(iterator) == 1
    assert ddp_module._ACTIVE_PLANNER_PROCESS_GROUP.get() is None
    assert ddp_module._VALIDATED_PLANNER_PROCESS_GROUP.get() is None
    iterator.close()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="Gloo distributed backend is unavailable.",
)
def test_ddp_local_plan_failure_is_synchronized_before_first_yield(
    tmp_path: Path,
) -> None:
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    init_method = f"file://{tmp_path / 'ddp-local-plan-failure-init'}"

    mp.spawn(
        _fixed_sequence_worker,
        args=(2, init_method, "rank_failure", result_queue),
        nprocs=2,
        join=True,
    )

    results = sorted(result_queue.get(timeout=2.0) for _ in range(2))
    assert results[0][1:3] == ("TimeoutError", "rank 0 reader wait failed")
    assert results[1][1] == "RuntimeError"
    assert "remote planning failure" in results[1][2]
    assert all(result[3] == (result[0],) for result in results)


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="Gloo distributed backend is unavailable.",
)
def test_ddp_all_empty_plans_finish_on_every_rank(tmp_path: Path) -> None:
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    init_method = f"file://{tmp_path / 'ddp-all-empty-init'}"

    mp.spawn(
        _fixed_sequence_worker,
        args=(2, init_method, "all_empty", result_queue),
        nprocs=2,
        join=True,
    )

    results = sorted(result_queue.get(timeout=2.0) for _ in range(2))
    assert all(result[1] == "ok" for result in results)
    assert all(result[2] == () for result in results)
    assert all(result[3] == (result[0],) for result in results)


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="Gloo distributed backend is unavailable.",
)
def test_ddp_one_empty_rank_fails_before_first_yield(tmp_path: Path) -> None:
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    init_method = f"file://{tmp_path / 'ddp-one-empty-init'}"

    mp.spawn(
        _fixed_sequence_worker,
        args=(2, init_method, "one_empty", result_queue),
        nprocs=2,
        join=True,
    )

    results = sorted(result_queue.get(timeout=2.0) for _ in range(2))
    assert all(result[1] == "RuntimeError" for result in results)
    assert all("produced zero batches" in result[2] for result in results)
    assert all(result[3] == (result[0],) for result in results)


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="Gloo distributed backend is unavailable.",
)
def test_ddp_window_rank_exhaustion_stops_epoch_after_first_chunk(
    tmp_path: Path,
) -> None:
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    init_method = f"file://{tmp_path / 'ddp-window-rank-exhaustion-init'}"

    mp.spawn(
        _window_rank_exhaustion_worker,
        args=(2, init_method, result_queue),
        nprocs=2,
        join=True,
    )

    results = sorted(result_queue.get(timeout=2.0) for _ in range(2))
    # Both ranks keep the first full window and end the epoch together; the
    # longer rank reports the prepared batches the truncation discarded.
    assert [result[:3] for result in results] == [
        (0, "ok", (0, 1)),
        (1, "ok", (0, 1)),
    ]
    assert results[0][3] == ()
    assert len(results[1][3]) == 1
    assert "epoch ended early on rank-local plan exhaustion" in results[1][3][0]
    assert "dropped_batches=1" in results[1][3][0]


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="Gloo distributed backend is unavailable.",
)
def test_ddp_window_tail_rebatch_preserves_uneven_rank_coverage(
    tmp_path: Path,
) -> None:
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    init_method = f"file://{tmp_path / 'ddp-window-tail-rebatch-init'}"

    mp.spawn(
        _window_tail_rebatch_worker,
        args=(2, init_method, result_queue),
        nprocs=2,
        join=True,
    )

    results = sorted(result_queue.get(timeout=2.0) for _ in range(2))
    assert results == [
        (0, ((0, 1), (2, 3))),
        (1, ((4,), (5,))),
    ]


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="Gloo distributed backend is unavailable.",
)
def test_ddp_window_asymmetric_delivery_error_is_synchronized(
    tmp_path: Path,
) -> None:
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    init_method = f"file://{tmp_path / 'ddp-window-asymmetric-delivery-init'}"

    mp.spawn(
        _window_asymmetric_delivery_error_worker,
        args=(2, init_method, result_queue),
        nprocs=2,
        join=True,
    )

    results = sorted(result_queue.get(timeout=2.0) for _ in range(2))
    assert results[0][0] == 0
    assert results[0][1] == "RuntimeWarning"
    assert "dropped rank-local final batches" in results[0][2]
    assert results[1][0] == 1
    assert results[1][1] == "RuntimeError"
    assert "remote accepted-plan preflight failure" in results[1][2]


@pytest.mark.parametrize("scenario", ["different_full_groups", "non_member"])
@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="Gloo distributed backend is unavailable.",
)
def test_ddp_mismatched_planner_groups_fail_before_group_collective(
    tmp_path: Path,
    scenario: str,
) -> None:
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    init_method = f"file://{tmp_path / f'ddp-planner-group-{scenario}-init'}"

    mp.spawn(
        _planner_group_mismatch_worker,
        args=(2, init_method, scenario, result_queue),
        nprocs=2,
        join=True,
    )

    results = sorted(result_queue.get(timeout=2.0) for _ in range(2))
    assert all(result[1] == "RuntimeError" for result in results)
    assert all("planner process group" in result[2] for result in results)
    assert all("before planning" in result[2] for result in results)
    assert all(result[3] == () for result in results)


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="Gloo distributed backend is unavailable.",
)
def test_ddp_window_validation_mismatch_is_reported_before_planning(
    tmp_path: Path,
) -> None:
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    init_method = f"file://{tmp_path / 'ddp-window-validation-init'}"

    mp.spawn(
        _window_validation_mismatch_worker,
        args=(2, init_method, result_queue),
        nprocs=2,
        join=True,
    )

    results = sorted(result_queue.get(timeout=2.0) for _ in range(2))
    assert all(result[1] == "RuntimeError" for result in results)
    assert all("disagree on planner configuration" in result[2] for result in results)
    assert all(result[3] == () for result in results)


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="Gloo distributed backend is unavailable.",
)
def test_ddp_tail_policy_mismatch_is_reported_before_planning(
    tmp_path: Path,
) -> None:
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    init_method = f"file://{tmp_path / 'ddp-tail-policy-init'}"

    mp.spawn(
        _tail_policy_mismatch_worker,
        args=(2, init_method, result_queue),
        nprocs=2,
        join=True,
    )

    results = sorted(result_queue.get(timeout=2.0) for _ in range(2))
    assert all(result[1] == "RuntimeError" for result in results)
    assert all("disagree on planner configuration" in result[2] for result in results)
    assert all(result[3] == () for result in results)


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="Gloo distributed backend is unavailable.",
)
def test_ddp_refresh_failure_stops_all_ranks_before_planning_collective(
    tmp_path: Path,
) -> None:
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    init_method = f"file://{tmp_path / 'ddp-refresh-failure-init'}"

    mp.spawn(
        _refresh_failure_worker,
        args=(2, init_method, result_queue),
        nprocs=2,
        join=True,
    )

    results = sorted(result_queue.get(timeout=2.0) for _ in range(2))
    assert results[0][1:3] == ("TimeoutError", "rank 0 refresh failed")
    assert results[1][1] == "RuntimeError"
    assert "remote cost planner setup failure" in results[1][2]
    assert not any(result[3] for result in results)


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="Gloo distributed backend is unavailable.",
)
def test_training_collective_cannot_interleave_with_late_plan_collective(
    tmp_path: Path,
) -> None:
    context = mp.get_context("spawn")
    model_collective_started = context.Event()
    init_method = f"file://{tmp_path / 'ddp-init'}"

    mp.spawn(
        _interleaved_collective_worker,
        args=(2, init_method, model_collective_started),
        nprocs=2,
        join=True,
    )
