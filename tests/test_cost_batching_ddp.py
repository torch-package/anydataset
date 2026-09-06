from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from anydataset.dataset import AuditSink
from anydataset.dataset._ddp import synchronized_plans


def _interleaved_collective_worker(
    rank: int,
    world_size: int,
    init_method: str,
    model_collective_started: Any,
    consumed: Any,
) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=15),
    )
    planner_group = dist.new_group(ranks=list(range(world_size)))

    def source() -> Any:
        for index in range(65):
            consumed[rank] = index + 1
            yield index

    try:
        plans = iter(
            synchronized_plans(
                source(),
                drop_tail=True,
                mode="window",
                plan_window=32,
                process_group=planner_group,
            )
        )
        assert next(plans) == 0
        assert consumed[rank] == 32
        assert [next(plans) for _ in range(31)] == list(range(1, 32))

        value = torch.tensor(rank + 1, dtype=torch.int64)
        if rank == 1:
            work = dist.all_reduce(value, async_op=True)
            model_collective_started.set()
            # The planner collective is intentionally issued before waiting
            # on the model collective.  It can make progress because it uses
            # the separate planner group.
            assert next(plans) == 32
            work.wait()
        else:
            assert model_collective_started.wait(timeout=5)
            assert next(plans) == 32
            dist.all_reduce(value)

        assert value.item() == 3
        assert consumed[rank] == 64
    finally:
        dist.destroy_process_group(planner_group)
        dist.destroy_process_group()


def _window_edge_case_worker(
    rank: int,
    world_size: int,
    init_method: str,
    completed: Any,
) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=15),
    )
    planner_group = dist.new_group(ranks=list(range(world_size)))

    class FailingStartSink(AuditSink):
        def emit(self, event: str, **fields: object) -> None:
            if event == "plan_sync_start":
                raise TimeoutError("rank-local audit failure")

    try:
        try:
            list(
                synchronized_plans(
                    range(1 if rank == 0 else 0),
                    drop_tail=True,
                    mode="window",
                    plan_window=8,
                    process_group=planner_group,
                )
            )
        except RuntimeError as error:
            assert "produced zero batches" in str(error)
        else:  # pragma: no cover - a missing error fails in the subprocess
            raise AssertionError("empty first-rank window was accepted")
        completed[rank] |= 1

        local_length = 9 if rank == 0 else 8
        kept = list(
            synchronized_plans(
                range(local_length),
                drop_tail=True,
                mode="window",
                plan_window=8,
                process_group=planner_group,
            )
        )
        assert kept == list(range(8))
        completed[rank] |= 2

        try:
            list(
                synchronized_plans(
                    range(local_length),
                    drop_tail=False,
                    mode="window",
                    plan_window=8,
                    process_group=planner_group,
                )
            )
        except RuntimeError as error:
            assert "equal rank-local batch counts" in str(error)
        else:  # pragma: no cover - a missing error fails in the subprocess
            raise AssertionError("unequal tail window was accepted")
        completed[rank] |= 4

        try:
            list(
                synchronized_plans(
                    (rank,),
                    drop_tail=True,
                    mode="window",
                    plan_window=8,
                    process_group=planner_group,
                    audit_sink=FailingStartSink() if rank == 0 else None,
                )
            )
        except Exception as error:
            if rank == 0:
                assert isinstance(error, TimeoutError)
                assert "rank-local audit failure" in str(error)
            else:
                assert isinstance(error, RuntimeError)
                assert "remote planning failure" in str(error)
        else:  # pragma: no cover - a missing error fails in the subprocess
            raise AssertionError("plan_sync_start failure was not propagated")
        completed[rank] |= 8

        value = torch.tensor(rank + 1, dtype=torch.int64)
        dist.all_reduce(value)
        assert value.item() == 3
        completed[rank] |= 16
    finally:
        dist.destroy_process_group(planner_group)
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="Gloo distributed backend is unavailable.",
)
def test_late_planner_collective_uses_separate_group_from_training(
    tmp_path: Path,
) -> None:
    context = mp.get_context("spawn")
    model_collective_started = context.Event()
    consumed = context.Array("i", [0, 0])
    init_method = f"file://{tmp_path / 'ddp-init'}"

    mp.spawn(
        _interleaved_collective_worker,
        args=(2, init_method, model_collective_started, consumed),
        nprocs=2,
        join=True,
    )


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="Gloo distributed backend is unavailable.",
)
def test_window_tail_and_plan_start_failures_are_rank_consistent(
    tmp_path: Path,
) -> None:
    context = mp.get_context("spawn")
    completed = context.Array("i", [0, 0])
    init_method = f"file://{tmp_path / 'ddp-window-edge-init'}"

    mp.spawn(
        _window_edge_case_worker,
        args=(2, init_method, completed),
        nprocs=2,
        join=True,
    )

    assert list(completed) == [31, 31]
