from __future__ import annotations

import os
import json
import random
import sys
import threading
import time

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


class Costs:
    def __init__(self, size):
        self.size = size
        self.reads = []

    def __len__(self):
        return self.size

    def get(self, index, *, timeout=None):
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


@pytest.mark.parametrize("lock_name", ["samples", "reader", "parquet"])
@pytest.mark.parametrize("close_worker", [False, True])
def test_close_cancels_store_sample_id_lock_wait(
    tmp_path, monkeypatch, lock_name, close_worker
):
    import anydataset._runtime.cancellation as cancellation
    import anydataset.store.reader as store_reader
    from anydataset.dataset import CostContext, CostManifest, CostReader
    from anydataset.store import DatasetWriter
    from anydataset.store.reader import read_store_dataset
    from anydataset.types import Modality, Role, TextItem, TextView

    root = tmp_path / "store"
    DatasetWriter(root, dataset_id="cancel-lock", split="train").write(
        [{(Role.DEFAULT, Modality.TEXT): TextItem(views={TextView.TEXT: "row"})}] * 32
    )
    dataset = read_store_dataset(root)
    manifest = CostManifest(tmp_path / "costs", CostContext("cancel-lock"), rank=0)
    for index in range(len(dataset)):
        manifest.put(dataset.sample_id(index), 1)
    entered = threading.Event()
    proceed = threading.Event()
    released = threading.Event()

    def sample_id(index):
        if index == 8:
            entered.set()
            assert proceed.wait(3)
        return dataset.sample_id(index)

    reader = CostReader(manifest, sample_id)
    cancel = threading.Event()

    def records():
        try:
            for start in range(0, len(dataset), 8):
                costs = reader.wait_for(range(start, start + 8), cancel_event=cancel)
                yield from (_Record(index, cost) for index, cost in costs.items())
        finally:
            released.set()

    lock = {
        "samples": dataset.samples._lock,
        "reader": dataset._reader_lock._lock,
        "parquet": dataset.samples._manifest_cache._lock,
    }[lock_name]
    acquiring = threading.Event()
    acquire = cancellation.acquire

    def tracked_acquire(target):
        if target is lock and threading.current_thread() is not threading.main_thread():
            acquiring.set()
        acquire(target)

    monkeypatch.setattr(cancellation, "acquire", tracked_acquire)
    monkeypatch.setattr(store_reader, "acquire", tracked_acquire)
    worker = Planner(timeout=0.5)
    config = dict(CONFIG, max_batch_memory=4, planning_window=8, max_batch_samples=4)
    iterator = worker.plans(records(), cancel_event=cancel, **config)
    try:
        assert len(next(iterator).records) == 4
        assert entered.wait(1)
        # Force a cold sample row group so the Parquet lock is also exercised.
        dataset.samples._validated_groups.clear()
        dataset.samples._row_group_cache.clear()
        with lock:
            proceed.set()
            assert acquiring.wait(1)
            thread = worker._thread
            if close_worker:
                worker.close()
            else:
                iterator.close()
            assert released.is_set()
            assert thread is not None and not thread.is_alive()
            assert worker.pid is None
        iterator.close()
        assert list(worker.plans([_Record(0, 1)], **config))
    finally:
        proceed.set()
        cancel.set()
        if worker._thread is not None:
            worker._thread.join(2)
        iterator.close()
        worker.close()
        reader.close()
        manifest.close()
        dataset.close()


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


def test_store_sequential_groups_allow_planner_cost_reads(tmp_path):
    from anydataset.dataset import CostContext, CostManifest, CostReader
    from anydataset.store import DatasetWriter
    from anydataset.store.reader import read_store_dataset
    from anydataset.types import Modality, Role, TextItem, TextView

    root = tmp_path / "store"
    DatasetWriter(
        root, dataset_id="sequential-planner", split="train", max_shard_samples=2
    ).write(
        [{(Role.DEFAULT, Modality.TEXT): TextItem(views={TextView.TEXT: "row"})}] * 8
    )
    dataset = read_store_dataset(root)
    manifest = CostManifest(tmp_path / "costs", CostContext("sequential"), rank=0)
    for index in range(len(dataset)):
        manifest.put(dataset.sample_id(index), 1)
    reader = CostReader(manifest, dataset.sample_id, wait_timeout=1)
    loader = (
        dataset.loading("cost_aware")
        .costs(reader, max_batch_memory=2)
        .batching(planning_window=2, max_batch_samples=2, shuffle=False)
        .build()
    )
    sampler = loader.batch_sampler
    sampler._planner.timeout = 1
    try:
        assert list(sampler) == [[0, 1], [2, 3], [4, 5], [6, 7]]
    finally:
        sampler.close()
        reader.close()
        manifest.close()
        dataset.close()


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


def test_selector_prunes_only_strictly_dominated_cost_ranges(monkeypatch):
    records = [core._PendingRecord(i, _Record(i, i + 1)) for i in range(4096)]
    calls = []
    padding = core._padding_ratio

    def counted(*args):
        calls.append(1)
        return padding(*args)

    monkeypatch.setattr(core, "_padding_ratio", counted)
    selected = core._select_candidate(
        records,
        max_batch_memory=1000000,
        cost_aggregation="padded_max",
        max_batch_samples=16,
        max_padding_ratio=0.2,
    )
    assert [r.record.index for r in selected.records] == list(range(4080, 4096))
    assert len(calls) < 20  # structural bound, not a flaky wall-clock assertion


def test_selector_keeps_equal_cost_arrival_ties():
    records = [core._PendingRecord(i, _Record(i, 10)) for i in range(100)]
    selected = core._select_candidate(
        records,
        max_batch_memory=1000,
        cost_aggregation="padded_max",
        max_batch_samples=16,
        max_padding_ratio=0.0,
    )
    assert [r.record.index for r in selected.records] == list(range(16))


def test_benchmark_coverage_and_pacing(monkeypatch, capsys):
    from scripts.benchmark_batch_planner import main

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--samples",
            "48",
            "--epochs",
            "2",
            "--window",
            "8",
            "--cap",
            "4",
            "--budget",
            "10688",
            "--consumer-ms",
            "1",
        ],
    )
    main()
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(records) == 2
    assert records[0]["plan_sha256"] == records[1]["plan_sha256"]
    for record in records:
        assert record["samples"] == record["cost_reads"] == 48
        assert 8 <= record["first_batch_cost_reads"] <= 5 * 8
        assert record["valid_cost_units"] == sum(1 + i * 73 % 167 for i in range(48))
        assert record["padded_cost_units"] >= record["valid_cost_units"]
        assert 0 <= record["post_first_demand_s"] < record["elapsed_s"]
        assert record["synthetic_consumer_ms"] == 1


def test_benchmark_cost_delay_is_per_point_read(monkeypatch):
    from scripts.benchmark_batch_planner import DurationCosts

    sleeps = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    costs = DurationCosts(8, delay=0.003)
    assert len(costs) == 8 and costs.reads == 0
    assert costs.get(0) == 1 and costs.get(1) == 74
    assert costs.reads == 2 and sleeps == [0.003, 0.003]


@pytest.mark.parametrize("value", ["nan", "inf", "-1"])
def test_benchmark_rejects_invalid_delay(monkeypatch, value):
    from scripts.benchmark_batch_planner import main

    monkeypatch.setattr(sys, "argv", ["benchmark", "--consumer-ms", value])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
