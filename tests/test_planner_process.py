from __future__ import annotations

import os
import random
import threading
import time
from collections.abc import Sequence

import pytest

from anydataset.dataset import MapStyleABC
from anydataset.dataset._planner_process import Planner
from anydataset.dataset._planning import _Record, _plans
import anydataset.dataset._planning as core
import anydataset.dataset.batching as batching


CONFIG = dict(
    max_batch_memory=10688,
    cost_aggregation="padded_max",
    planning_window=512,
    max_batch_samples=64,
    max_padding_ratio=0.2,
    ordered=False,
    drop_oversized=False,
)


class Dataset(MapStyleABC):
    def __init__(self, size=8192):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return index

    def cost_row(self, index):
        raise AssertionError("precomputed cost must not open a payload")

    def __getstate__(self):
        raise AssertionError("dataset must not be pickled to the planner")


class Costs(Sequence):
    def __init__(self, size):
        self.size = size
        self.reads = []

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        assert isinstance(index, int)
        if not 0 <= index < self.size:
            raise IndexError(index)
        self.reads.append(index)
        return 32 + index % 135


def fail(*args, **kwargs):
    raise AssertionError("CPU selection executed in the training process")


def test_loader_forces_process_without_scanning_or_serializing(monkeypatch):
    costs = Costs(10_000_000)
    loader = (
        Dataset(len(costs))
        .loading("cost_aware")
        .costs(costs, max_batch_memory=10688)
        .batching(
            planning_window=512, max_batch_samples=64, cost_aggregation="padded_max"
        )
        .build()
    )
    assert costs.reads == []
    monkeypatch.setattr(core, "_select_candidate", fail)
    monkeypatch.setattr(batching, "_plans", fail)
    iterator = iter(loader.batch_sampler)
    try:
        assert next(iterator)
        assert loader.batch_sampler._planner.pid != os.getpid()
        assert 512 <= len(costs.reads) <= 5 * 512
    finally:
        iterator.close()
        loader.batch_sampler._planner.close()


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("aggregation", ["sum", "padded_max"])
def test_exact_plans_and_persistent_epoch_process(ordered, aggregation):
    rng = random.Random(7)
    records = [_Record(i, rng.randint(1, 167)) for i in range(1800)]
    config = dict(CONFIG, ordered=ordered, cost_aggregation=aggregation)
    expected = list(_plans(records, **config))
    worker = Planner()
    try:
        actual = list(worker.plans(records, **config))
        pid = worker.pid
        assert actual == expected
        assert list(worker.plans(records, **config)) == expected
        assert worker.pid == pid
        assert sorted(r.index for p in actual for r in p.records) == list(range(1800))
    finally:
        worker.close()


def test_first_window_does_not_wait_for_future_costs_and_close_cancels():
    future_started = threading.Event()
    cancel = threading.Event()
    released = threading.Event()

    def records():
        try:
            for index in range(1000):
                if index == 8:
                    future_started.set()
                    assert cancel.wait(3), "future cost should still be blocked"
                yield _Record(index, 1)
        finally:
            released.set()

    worker = Planner(timeout=3)
    config = dict(CONFIG, max_batch_memory=4, planning_window=8, max_batch_samples=4)
    iterator = worker.plans(records(), cancel_event=cancel, **config)
    try:
        assert len(next(iterator).records) == 4
        assert future_started.wait(1)
        started = time.perf_counter()
        iterator.close()
        assert time.perf_counter() - started < 0.5
        assert released.is_set()
        assert worker.pid is None
    finally:
        cancel.set()
        iterator.close()
        worker.close()


def test_bounded_prefetch_progresses_without_next_call():
    reached = threading.Event()
    consumed = []

    def records():
        for index in range(1000):
            consumed.append(index)
            if index == 31:
                reached.set()
            yield _Record(index, 1)

    worker = Planner()
    config = dict(CONFIG, max_batch_memory=8, planning_window=8, max_batch_samples=8)
    iterator = worker.plans(records(), **config)
    try:
        next(iterator)
        assert reached.wait(1), "planner must refill while caller computes"
        assert len(consumed) <= 5 * 8
    finally:
        iterator.close()
        worker.close()


def test_child_crash_is_explicit_and_reaped():
    worker = Planner(timeout=1)
    config = dict(CONFIG, planning_window=4, max_batch_samples=4)
    iterator = worker.plans((_Record(i, 1) for i in range(1000)), **config)
    try:
        next(iterator)
        process = worker.process
        assert process is not None
        process.kill()
        with pytest.raises((RuntimeError, EOFError, OSError), match=""):
            list(iterator)
        assert process.poll() is not None
    finally:
        iterator.close()
        worker.close()


def test_worker_and_source_failures_do_not_silently_fallback():
    worker = Planner()
    try:
        with pytest.raises(ValueError, match="exceeds max_batch_memory"):
            list(worker.plans([_Record(0, 20000)], **CONFIG))
        assert worker.pid is None

        def records():
            yield _Record(0, 1)
            raise LookupError("missing duration")

        with pytest.raises(LookupError, match="missing duration"):
            list(worker.plans(records(), **CONFIG))
        assert worker.pid is None
    finally:
        worker.close()


def test_bucket_sort_is_process_isolated_and_seed_stable():
    worker = Planner()
    records = [_Record(i, i % 5 + 1) for i in range(30)]
    expected = list(records)
    random.Random("7:3:2:0").shuffle(expected)
    expected.sort(key=lambda r: r.cost, reverse=True)
    try:
        assert worker.sort(
            records, shuffle_ties=True, seed=7, epoch=3, pool_number=2
        ) == tuple(expected)
        assert worker.pid != os.getpid()
    finally:
        worker.close()
