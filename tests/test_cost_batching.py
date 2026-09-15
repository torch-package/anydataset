from __future__ import annotations

import gc
import inspect
import json
import random
import threading
import time
import weakref
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from threading import Event, Lock
from time import sleep
from typing import Any
from unittest import mock

import pytest
import torch

import anydataset
import anydataset.dataset
import anydataset.dataset._ddp as dataset_ddp
import anydataset.dataset.batching as batching_module
import anydataset.dataset.cost as cost_module
from anydataset import AnyDataset, Source, Spec
from anydataset.dataset import (
    AppendOnlyMapStyleABC,
    AuditSink,
    CostBatching,
    LengthBucketOrder,
    LengthBucketStatus,
    LengthBucketTelemetry,
    LoadingPlan,
    MapStyleABC,
)
from anydataset.dataset._ddp import _local_plans, plan_counts, synchronized_plans
from anydataset.dataset.batching import (
    _MAX_CALLABLE_COST_CACHE,
    _MAX_BUCKET_INDEX_PREVIEW,
    _MAX_COST_SLICE_ENTRIES,
    _MAX_ITERABLE_COST_CATCH_UP,
    _CallableCosts,
    _IterableCosts,
    _length_bucket_records,
    _Plan,
    _plans,
    _Record,
    _records,
    _sort_length_bucket,
)
from anydataset.dataset.cost import (
    CostBucketError,
    CostContext,
    CostManifest,
    CostProducerCancelled,
    CostProducerPhase,
    LocalShardScope,
    _planner_group_identity,
)
from anydataset.dataset.cost._core import CostProducer


_PLANNER_GROUP = object()


class _RecordingAuditSink(AuditSink):
    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []

    def emit(self, event: str, **fields: object) -> None:
        self.records.append({"event": event, **fields})


class _RaisingAuditSink(AuditSink):
    def __init__(self, event: str, *, fail_flush: bool = False) -> None:
        self.event = event
        self.fail_flush = fail_flush
        self.events: list[str] = []
        self.flush_calls = 0

    def emit(self, event: str, **fields: object) -> None:
        del fields
        self.events.append(event)
        if event == self.event:
            raise RuntimeError(f"audit sink failed at {event}")

    def flush(self) -> None:
        self.flush_calls += 1
        if self.fail_flush:
            raise RuntimeError("audit sink flush failed")


@pytest.fixture(autouse=True)
def _mock_ddp_preflight_for_unit_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep mocked DDP tests focused on planner behavior, not torch setup."""

    monkeypatch.setattr(
        dataset_ddp,
        "plan_mode_codes",
        lambda mode_code, world_size, **kwargs: (mode_code,) * world_size,
    )
    monkeypatch.setattr(
        dataset_ddp,
        "plan_preflight_failures",
        lambda local_failed, world_size, **kwargs: (local_failed,) * world_size,
    )


def _dataset(rows, *, parse_fn=lambda row: row):
    dataset = AnyDataset(
        Spec(source=Source.STORE, path="unused"),
        parse_fn=parse_fn,
    )
    dataset._dataset = rows
    return dataset


class _ColdDataset(AnyDataset):
    def __init__(self, source: Source = Source.HF) -> None:
        super().__init__(Spec(source=source, path="example/cold-loading"))
        self.prepare_calls = 0

    def prepare(self) -> list[int]:
        if self._dataset is None:
            self.prepare_calls += 1
            self._dataset = [1]
        return self._dataset


def test_loading_plan_is_public() -> None:
    assert anydataset.dataset.LoadingPlan is LoadingPlan
    assert anydataset.dataset.CostBatching is CostBatching
    assert anydataset.dataset.LengthBucketOrder is LengthBucketOrder
    parameters = inspect.signature(LoadingPlan.batching).parameters
    assert parameters["locality_window"].default is None
    assert parameters["max_batch_samples"].default is None
    assert parameters["length_bucket"].default is None


@pytest.mark.parametrize("world_size", [0, -1])
def test_planner_group_identity_rejects_invalid_world_size_metadata(
    world_size: int,
) -> None:
    with pytest.raises((ValueError, TypeError), match="world_size"):
        _planner_group_identity(
            CostContext("v1", metadata={"world_size": str(world_size)})
        )


def test_loading_build_rejects_cold_dataset_without_preparing() -> None:
    dataset = _ColdDataset()

    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        dataset.loading().batching(batch_size=1).build()

    assert dataset.prepare_calls == 0

    dataset.prepare()
    loader = dataset.loading().batching(batch_size=1).runtime(collate_fn=list).build()
    assert list(loader) == [[1]]


def test_loading_build_allows_cold_store_prepare_without_scan() -> None:
    dataset = _ColdDataset(source=Source.STORE)

    loader = dataset.loading().batching(batch_size=1).runtime(collate_fn=list).build()

    assert list(loader) == [[1]]
    assert dataset.prepare_calls == 1


def _simulate_ddp(monkeypatch, world_size: int) -> None:
    monkeypatch.setattr("torch.distributed.is_available", lambda: True)
    monkeypatch.setattr("torch.distributed.is_initialized", lambda: True)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda: world_size)
    monkeypatch.setattr("torch.distributed.get_rank", lambda: 0)


def test_loading_build_rejects_window_mode_without_planner_group(
    monkeypatch,
) -> None:
    dataset = _ColdDataset(source=Source.STORE)
    _simulate_ddp(monkeypatch, world_size=2)

    with pytest.raises(
        RuntimeError,
        match="window.*requires an explicit planner process group",
    ):
        dataset.loading().batching(batch_size=1).build()


def test_loading_build_rejects_default_group_as_planner_group(monkeypatch) -> None:
    from types import SimpleNamespace

    from torch import distributed as dist

    dataset = _ColdDataset(source=Source.STORE)
    _simulate_ddp(monkeypatch, world_size=2)
    default_group = object()
    monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD=default_group))

    with pytest.raises(ValueError, match="must be a separate process group"):
        dataset.loading().batching(
            batch_size=1,
            planner_process_group=default_group,
        ).build()


@pytest.mark.parametrize(
    ("world_size", "initialized"),
    [(1, True), (2, False)],
)
def test_loading_build_keeps_window_default_outside_multi_rank_ddp(
    monkeypatch,
    world_size: int,
    initialized: bool,
) -> None:
    dataset = _ColdDataset(source=Source.STORE)
    monkeypatch.setattr("torch.distributed.is_available", lambda: True)
    monkeypatch.setattr("torch.distributed.is_initialized", lambda: initialized)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda: world_size)
    monkeypatch.setattr("torch.distributed.get_rank", lambda: 0)

    loader = dataset.loading().batching(batch_size=1).runtime(collate_fn=list).build()

    assert list(loader) == [[1]]


def test_loading_builds_sequential_dataloader() -> None:
    dataloader = (
        _dataset([1, 2, 3])
        .loading()
        .batching(batch_size=2)
        .runtime(collate_fn=list)
        .build()
    )

    assert list(dataloader) == [[1, 2], [3]]


def test_loading_cost_aware_plan_matches_dataloader() -> None:
    dataloader = (
        _dataset([4, 1, 3, 2])
        .loading("cost_aware")
        .costs([4, 1, 3, 2], max_batch_memory=8)
        .batching(planning_window=4)
        .runtime(collate_fn=list)
        .build()
    )

    assert list(dataloader) == [[4, 3], [1, 2]]


def test_cost_aware_plan_observer_reports_budget_cost() -> None:
    observed: list[tuple[list[int], list[int], int, int]] = []

    def observe(indexes, costs, cost, budget) -> None:
        observed.append((list(indexes), list(costs), cost, budget))

    plan = (
        _dataset([0, 1])
        .loading("cost_aware")
        .costs([6, 4], max_batch_memory=12)
        .batching(
            cost_aggregation="padded_max",
            max_padding_ratio=1.0,
            plan_observer=observe,
        )
    )
    dataloader = plan.build()

    assert list(dataloader.batch_sampler) == [[0, 1]]
    assert observed == [([0, 1], [6, 4], 12, 12)]
    assert plan.effective_config()["plan_observer"] == (
        f"{observe.__module__}.{observe.__qualname__}"
    )
    assert (
        f"plan_observer={observe.__module__}.{observe.__qualname__}" in plan.explain()
    )


def test_loading_plan_requires_callable_plan_observer() -> None:
    with pytest.raises(TypeError, match="plan_observer must be callable"):
        _dataset([1]).loading().batching(
            batch_size=1,
            plan_observer=object(),  # type: ignore[arg-type]
        )


def test_loading_plan_rejects_sampler_identity_without_custom_sampler() -> None:
    dataset = _dataset([1])

    with pytest.raises(ValueError, match="requires a custom sampler"):
        dataset.loading().batching(
            batch_size=1,
            sampler_identity="rank-local-v1",
        )


def test_loading_plan_resets_identity_when_custom_sampler_changes() -> None:
    dataset = _dataset([1, 2])
    first = torch.utils.data.SequentialSampler(dataset)
    second = torch.utils.data.RandomSampler(dataset)
    plan = dataset.loading().batching(
        batch_size=1,
        sampler=first,
        sampler_identity="first-rank-local-v1",
    )

    replaced = plan.batching(sampler=second)

    assert replaced.sampler is second
    assert replaced.sampler_identity is None


def test_loading_plan_direct_construction_rejects_orphan_sampler_identity() -> None:
    plan = LoadingPlan(
        dataset=_dataset([1]),
        preset="sequential",
        max_batch_memory=1,
        sampler_identity="rank-local-v1",
    )

    with pytest.raises(ValueError, match="requires a custom sampler"):
        plan.build()


def test_locality_aware_requires_costs() -> None:
    config = _dataset([1]).loading("locality_aware").effective_config()
    assert config["cost_batching"]["planning_window"] == 2048
    assert config["locality_window"] == 2048
    assert config["cost_scan"] == "lazy_planning_window"
    assert config["distributed_plan_sync"] == "window"

    with pytest.raises(ValueError, match="requires explicit costs"):
        _dataset([1]).loading("locality_aware").batching(max_batch_memory=1).build()


def test_locality_aware_keeps_callable_costs_bounded_by_default() -> None:
    dataset = _CostRowDataset([1] * 100)
    loader = (
        dataset.loading("locality_aware")
        .costs(lambda row: row["cost"], max_batch_memory=1)
        .batching(max_batch_samples=1, planning_window=4)
        .build()
    )

    assert next(iter(loader.batch_sampler)) == [0]
    assert dataset.cost_rows == list(range(len(dataset.cost_rows)))
    assert 1 <= len(dataset.cost_rows) <= 4


def test_loading_effective_config_records_preset_and_overrides() -> None:
    plan = (
        _dataset([1])
        .loading("locality_aware")
        .costs([1], max_batch_memory=4)
        .batching(
            cost_aggregation="padded_max",
            planning_window=512,
            locality_window=128,
            max_padding_ratio=0.1,
            ordered=True,
        )
        .runtime(num_workers=2, collate_fn=list)
    )

    config = plan.effective_config()

    assert config["preset"] == "locality_aware"
    assert config["cost_batching"]["planning_window"] == 512
    assert config["locality_window"] == 128
    assert config["cost_batching"]["cost_aggregation"] == "padded_max"
    assert config["cost_batching"]["max_padding_ratio"] == 0.1
    assert config["cost_batching"]["ordered"] is True
    assert config["length_bucket_telemetry"] is None
    assert config["loader_kwargs"] == {
        "collate_fn": "builtins.list",
        "num_workers": 2,
    }
    assert plan.cost_batching == CostBatching(
        cost_aggregation="padded_max",
        planning_window=512,
        max_padding_ratio=0.1,
        ordered=True,
    )
    assert "locality_window=128" in plan.explain()


def test_locality_window_bounds_cost_planner_reordering() -> None:
    dataloader = (
        _dataset([0, 1, 2, 3])
        .loading("cost_aware")
        .costs([1, 100, 1, 100], max_batch_memory=101)
        .batching(
            planning_window=4,
            locality_window=2,
            max_padding_ratio=1.0,
        )
        .build()
    )

    assert list(dataloader.batch_sampler) == [[0, 1], [2, 3]]


def test_cost_planner_default_preserves_effective_batching() -> None:
    plans = list(
        _plans(
            (_Record(index, cost) for index, cost in enumerate([100, 1, 1, 1])),
            max_batch_memory=101,
            planning_window=4,
            max_batch_samples=2,
            max_padding_ratio=0.0,
        )
    )

    assert [record.index for record in plans[0].records] == [1, 2]
    assert [record.index for record in plans[1].records] == [0, 3]


@pytest.mark.parametrize(
    ("ordered", "expected"),
    [
        (True, [0, 1]),
        (False, [1, 2]),
    ],
)
def test_cost_planner_ordered_packing(
    ordered: bool,
    expected: list[int],
) -> None:
    first = next(
        _plans(
            (_Record(index, cost) for index, cost in enumerate([100, 1, 1, 1])),
            max_batch_memory=101,
            planning_window=4,
            max_batch_samples=2,
            max_padding_ratio=0.0,
            ordered=ordered,
        )
    )

    assert [record.index for record in first.records] == expected


def test_cost_batching_validates_and_serializes_fields() -> None:
    batching = CostBatching(
        cost_aggregation="padded_max",
        planning_window=32,
        max_padding_ratio=0.05,
        ordered=True,
    )

    assert batching.fields() == {
        "cost_aggregation": "padded_max",
        "planning_window": 32,
        "max_padding_ratio": 0.05,
        "ordered": True,
        "drop_oversized": False,
    }
    with pytest.raises(TypeError, match="ordered"):
        CostBatching(ordered=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="drop_oversized"):
        CostBatching(drop_oversized=1)  # type: ignore[arg-type]


def test_requires_positive_locality_window() -> None:
    with pytest.raises(ValueError, match="locality_window"):
        _dataset([1]).loading().batching(
            max_batch_memory=1,
            locality_window=0,
        ).build()


def test_cost_does_not_parse_sample() -> None:
    rows = [4, 1, 3, 2]
    parsed: list[int] = []
    measured: list[int] = []

    def parse(row: int) -> int:
        parsed.append(row)
        return row * 10

    class RawRows:
        def __len__(self) -> int:
            return len(rows)

        def __getitem__(self, index: int) -> int:
            return rows[index]

        def cost_row(self, index: int) -> int:
            return rows[index]

    dataset = _dataset(RawRows(), parse_fn=parse)

    loader = (
        dataset.loading("cost_aware")
        .costs(lambda row: measured.append(row) or row, max_batch_memory=8)
        .batching(planning_window=4)
        .runtime(collate_fn=list)
        .build()
    )

    iterator = iter(loader)
    assert parsed == []
    batches = list(iterator)

    assert measured == [4, 1, 3, 2]
    assert parsed == [4, 3, 1, 2]
    assert batches == [[40, 30], [10, 20]]


def test_records_closes_caller_owned_index_iterator_on_early_close() -> None:
    class Indexes:
        def __init__(self) -> None:
            self.values = iter((0, 1, 2))
            self.closed = False

        def __iter__(self):
            return self

        def __next__(self) -> int:
            return next(self.values)

        def close(self) -> None:
            self.closed = True

    indexes = Indexes()
    records = _records(None, indexes, planning_window=2)
    assert next(records) == _Record(index=0, cost=1)
    records.close()
    assert indexes.closed is True


def test_local_plans_closes_caller_owned_iterator_on_early_close() -> None:
    class Plans:
        def __init__(self) -> None:
            self.values = iter((1, 2, 3))
            self.closed = False

        def __iter__(self):
            return self

        def __next__(self) -> int:
            return next(self.values)

        def close(self) -> None:
            self.closed = True

    plans = Plans()
    stream = _local_plans(
        plans,
        before_yield=None,
        plan_count_out=None,
    )
    assert next(stream) == 1
    stream.close()
    assert plans.closed is True


def test_explicit_producer_advances_the_complete_scope_without_loader_requests(
    tmp_path: Path,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    dataset = _CostRowDataset(list(range(100)))
    scope = LocalShardScope(range(100), rank_id=0, world_size=1)
    producer = CostProducer(
        manifest,
        lambda row: row["cost"] + 1,
        lambda index: f"sample-{index}",
        dataset.cost_row,
        scope=scope,
        wait_timeout=1.0,
        poll_interval=0.001,
    ).start()
    costs = _CallableCosts(dataset, producer.reader())

    records = _records(costs, range(100), planning_window=2)

    try:
        first = next(records)
        status = producer.wait(timeout=2.0)
    finally:
        producer.close(drain=False)

    assert first.index == 0
    assert first.cost == 1
    assert status.phase is CostProducerPhase.COMPLETED
    assert dataset.cost_rows == list(range(100))
    assert manifest.lookup("sample-0") == 1


def test_manifest_shuffle_uses_explicit_producer_from_first_epoch(
    tmp_path: Path,
) -> None:
    class WarmupDataset(_CostRowDataset):
        def __init__(self) -> None:
            super().__init__([100, 1, 1, 1])
            self.shuffle_calls: list[tuple[bool, int]] = []

        def __getitem__(self, index: int) -> int:
            return index

        def _shuffle(
            self,
            *,
            shuffle: bool,
            seed: int,
            epoch: int,
            num_replicas: int,
            rank: int,
        ):
            del seed, num_replicas, rank
            self.shuffle_calls.append((shuffle, epoch))
            yield [3, 2, 1, 0] if shuffle else [0, 1, 2, 3]

    dataset = WarmupDataset()
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    producer = CostProducer(
        manifest,
        lambda row: row["cost"],
        lambda index: f"sample-{index}",
        dataset.cost_row,
        scope=LocalShardScope(range(4), rank_id=0, world_size=1),
        wait_timeout=1.0,
        poll_interval=0.001,
    ).start()
    source = producer.reader()
    loader = (
        dataset.loading("cost_aware")
        .costs(source, max_batch_memory=101)
        .batching(
            shuffle=True,
            planning_window=4,
            max_batch_samples=2,
            max_padding_ratio=1.0,
        )
        .build()
    )

    try:
        assert list(loader.batch_sampler) == [[1, 0], [3, 2]]
        assert dataset.shuffle_calls == [(True, 0)]
        assert len(manifest) == 4

        loader.set_epoch(1)
        assert list(loader.batch_sampler) == [[1, 0], [3, 2]]
        assert dataset.shuffle_calls[-1] == (True, 1)
    finally:
        producer.close(drain=False)

    event_paths = list((tmp_path / "anydataset-home" / "logs").glob("*/events.jsonl"))
    assert len(event_paths) == 1
    events = [
        json.loads(line)
        for line in event_paths[0].read_text(encoding="utf-8").splitlines()
    ]
    assert not any(event["event"] == "cost_ordered_warmup" for event in events)
    assert not any(event["event"] == "cost_shuffle_restored" for event in events)


def test_manifest_producer_covers_contiguous_rank_block_in_order(
    tmp_path: Path,
) -> None:
    dataset = _CostRowDataset(list(range(10)))
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=1)
    producer = CostProducer(
        manifest,
        lambda _row: 1,
        lambda index: f"sample-{index}",
        dataset.cost_row,
        scope=LocalShardScope((4, 5, 6, 7), rank_id=1, world_size=3),
        wait_timeout=1.0,
        poll_interval=0.001,
    ).start()
    source = producer.reader()
    loader = (
        dataset.loading("cost_aware")
        .costs(source, max_batch_memory=10)
        .batching(
            shuffle=False,
            planning_window=2,
            max_batch_samples=2,
        )
        .build()
    )

    try:
        with mock.patch.object(batching_module, "rank", return_value=(3, 1)):
            assert list(loader.batch_sampler) == [[4, 5], [6, 7]]
    finally:
        producer.close(drain=False)

    assert dataset.cost_rows == [4, 5, 6, 7]


def test_manifest_producer_executes_cost_rows_serially_in_rank_order(
    tmp_path: Path,
) -> None:
    class ObservedDataset(_CostRowDataset):
        def __init__(self) -> None:
            super().__init__(list(range(10)))
            self.active = 0
            self.max_active = 0
            self.execution_order: list[int] = []
            self.lock = Lock()

        def cost_row(self, index: int):
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
                self.execution_order.append(index)
            try:
                # Release the GIL long enough for a multi-worker regression to
                # overlap row reads instead of passing this assertion by luck.
                sleep(0.01)
                return {"cost": 1}
            finally:
                with self.lock:
                    self.active -= 1

    dataset = ObservedDataset()
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=1)
    producer = CostProducer(
        manifest,
        lambda row: row["cost"],
        lambda index: f"sample-{index}",
        dataset.cost_row,
        scope=LocalShardScope((4, 5, 6, 7), rank_id=1, world_size=3),
        wait_timeout=1.0,
        poll_interval=0.001,
    ).start()
    source = producer.reader()
    loader = (
        dataset.loading("cost_aware")
        .costs(source, max_batch_memory=10)
        .batching(
            shuffle=False,
            planning_window=2,
            max_batch_samples=2,
        )
        .build()
    )

    try:
        with mock.patch.object(batching_module, "rank", return_value=(3, 1)):
            assert list(loader.batch_sampler) == [[4, 5], [6, 7]]
    finally:
        producer.close(drain=False)

    assert dataset.execution_order == [4, 5, 6, 7]
    assert dataset.max_active == 1


def test_manifest_producer_parallelizes_callbacks_but_serializes_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active = 0
    max_active = 0
    callback_threads: set[str] = set()
    publish_calls: list[tuple[str, tuple[str, ...]]] = []
    lock = Lock()

    def cost_row(index: int) -> dict[str, int]:
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
            callback_threads.add(threading.current_thread().name)
        try:
            # Ensure all admitted workers overlap instead of relying on
            # scheduler timing to demonstrate that the opt-in path is real.
            sleep(0.01)
            return {"cost": index + 1}
        finally:
            with lock:
                active -= 1

    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    original_publish = manifest._publish_local_many

    def record_publish(
        costs: Any,
        *,
        blocking: bool = True,
    ) -> dict[str, int]:
        publish_calls.append(
            (
                threading.current_thread().name,
                tuple(sample_id for sample_id, _cost in costs),
            )
        )
        return original_publish(costs, blocking=blocking)

    monkeypatch.setattr(manifest, "_publish_local_many", record_publish)
    producer = CostProducer(
        manifest,
        lambda row: row["cost"],
        lambda index: f"sample-{index}",
        cost_row,
        scope=LocalShardScope(range(12), rank_id=0, world_size=1),
        publish_batch_size=4,
        compute_workers=4,
        wait_timeout=1.0,
        poll_interval=0.001,
    ).start()

    try:
        status = producer.wait(timeout=3.0)
        assert status.phase is CostProducerPhase.COMPLETED
        assert status.published_count == 12
        assert status.queue_depth == 0
        assert max_active > 1
        assert callback_threads
        assert all(
            name.startswith("anydataset-cost-compute") for name in callback_threads
        )
        assert publish_calls
        assert {name for name, _costs in publish_calls} == {"anydataset-cost-producer"}
        assert [sample_id for _name, costs in publish_calls for sample_id in costs] == [
            f"sample-{index}" for index in range(12)
        ]
    finally:
        producer.close(drain=False)
        manifest.close()


def test_parallel_producer_keeps_warm_terminal_lookups_batched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    scope = LocalShardScope(range(25), rank_id=0, world_size=1)
    warm = CostProducer(
        manifest,
        lambda row: row + 1,
        lambda index: f"sample-{index}",
        lambda index: index,
        scope=scope,
        publish_batch_size=8,
        poll_interval=0.001,
    ).start()
    assert warm.wait(timeout=3.0).phase is CostProducerPhase.COMPLETED
    warm.close()

    lookup_batches: list[tuple[str, ...]] = []
    original_lookup = manifest._lookup_local_result_many

    def count_batches(
        sample_ids: Sequence[str], *, blocking: bool
    ) -> dict[str, tuple[int | None, Any]]:
        lookup_batches.append(tuple(sample_ids))
        return original_lookup(sample_ids, blocking=blocking)

    monkeypatch.setattr(manifest, "_lookup_local_result_many", count_batches)

    def reject_callback(_index: int) -> int:
        raise AssertionError("warm cached costs must not invoke cost_row")

    producer = CostProducer(
        manifest,
        lambda row: row,
        lambda index: f"sample-{index}",
        reject_callback,
        scope=scope,
        publish_batch_size=8,
        compute_workers=4,
        poll_interval=0.001,
    ).start()
    try:
        assert producer.wait(timeout=3.0).phase is CostProducerPhase.COMPLETED
        assert tuple(map(len, lookup_batches)) == (8, 8, 8, 1)
    finally:
        producer.close(drain=False)
        manifest.close()


def test_parallel_callback_slow_log_keeps_worker_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    head_started = Event()
    later_started = Event()
    release_head = Event()
    release_later = Event()
    later_logged = Event()
    logged_indexes: list[int | None] = []
    slow_fields: list[Mapping[str, object]] = []
    log_lock = Lock()

    def capture(
        _writer: Any,
        _message: str,
        *,
        event: str,
        fields: Mapping[str, object],
    ) -> None:
        if (
            event != "cost_producer_slow"
            or fields.get("reason") != "stage_latency"
            or fields.get("stage") != "cost_row"
        ):
            return
        index = fields.get("index")
        with log_lock:
            logged_indexes.append(index if isinstance(index, int) else None)
            slow_fields.append(dict(fields))
        if index == 1:
            later_logged.set()

    monkeypatch.setattr(cost_module, "_write_cost_diagnostic", capture)

    def cost_row(index: int) -> int:
        if index == 0:
            head_started.set()
            assert release_head.wait(timeout=2.0)
        elif index == 1:
            later_started.set()
            assert release_later.wait(timeout=2.0)
        return index + 1

    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    producer = CostProducer(
        manifest,
        lambda row: row,
        lambda index: f"sample-{index}",
        cost_row,
        scope=LocalShardScope(range(2), rank_id=0, world_size=1),
        publish_batch_size=2,
        compute_workers=2,
        warn_after=0.001,
        poll_interval=0.001,
    ).start()
    try:
        assert head_started.wait(timeout=1.0)
        assert later_started.wait(timeout=1.0)
        sleep(0.01)
        release_later.set()
        assert later_logged.wait(timeout=1.0)
        release_head.set()
        assert producer.wait(timeout=3.0).phase is CostProducerPhase.COMPLETED
        assert 1 in logged_indexes
        assert all(fields["diagnostic_schema_version"] == 1 for fields in slow_fields)
        assert all("stage_metrics" in fields for fields in slow_fields)
    finally:
        release_later.set()
        release_head.set()
        producer.close(drain=False)
        manifest.close()


def test_parallel_producer_persists_callback_failures_on_producer_thread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    original_record = manifest._record_failure_if_unpublished
    failure_writer_threads: list[str] = []

    def record_failure(*args: Any, **kwargs: Any) -> Any:
        failure_writer_threads.append(threading.current_thread().name)
        return original_record(*args, **kwargs)

    monkeypatch.setattr(manifest, "_record_failure_if_unpublished", record_failure)

    def cost_fn(row: int) -> int:
        if row == 2:
            raise ValueError("bad cost")
        return row + 1

    producer = CostProducer(
        manifest,
        cost_fn,
        lambda index: f"sample-{index}",
        lambda index: index,
        scope=LocalShardScope(range(6), rank_id=0, world_size=1),
        compute_workers=3,
        allow_degraded=True,
        publish_batch_size=3,
        wait_timeout=1.0,
        poll_interval=0.001,
    ).start()
    try:
        status = producer.wait(timeout=3.0)
        assert status.phase is CostProducerPhase.COMPLETED
        assert status.failed_count == 1
        assert failure_writer_threads == ["anydataset-cost-producer"]
        assert manifest._lookup_local("sample-2", blocking=True) is None
    finally:
        producer.close(drain=False)
        manifest.close()


def test_parallel_producer_cancellation_discards_inflight_results(
    tmp_path: Path,
) -> None:
    callback_started = Event()
    release_callback = Event()

    def cost_row(index: int) -> int:
        if index == 0:
            callback_started.set()
            assert release_callback.wait(timeout=2.0)
        return index + 1

    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    producer = CostProducer(
        manifest,
        lambda row: row,
        lambda index: f"sample-{index}",
        cost_row,
        scope=LocalShardScope(range(8), rank_id=0, world_size=1),
        publish_batch_size=4,
        compute_workers=3,
        poll_interval=0.001,
    ).start()

    try:
        assert callback_started.wait(timeout=1.0)
        producer.cancel()
        release_callback.set()
        with pytest.raises(CostProducerCancelled):
            producer.wait(timeout=3.0)
        status = producer.status()
        assert status.phase is CostProducerPhase.CANCELLED
        assert status.queue_depth == 0
        assert status.processed_count == 0
        assert manifest._lookup_local("sample-0", blocking=True) is None
    finally:
        release_callback.set()
        producer.close(drain=False)
        manifest.close()


def test_manifest_shuffle_does_not_depend_on_warmup_logging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _CostRowDataset([100, 1, 1, 1])
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    producer = CostProducer(
        manifest,
        lambda row: row["cost"],
        lambda index: f"sample-{index}",
        dataset.cost_row,
        scope=LocalShardScope(range(4), rank_id=0, world_size=1),
        wait_timeout=1.0,
        poll_interval=0.001,
    ).start()
    source = producer.reader()
    loader = (
        dataset.loading("cost_aware")
        .costs(source, max_batch_memory=101)
        .batching(
            shuffle=True,
            planning_window=4,
            max_batch_samples=2,
            max_padding_ratio=1.0,
        )
        .build()
    )

    def fail_log(*_args: object, **_kwargs: object) -> None:
        raise OSError("run log is not writable")

    monkeypatch.setattr(batching_module, "write_warning", fail_log)
    try:
        batches = list(loader.batch_sampler)
        assert sum(len(batch) for batch in batches) == len(dataset)

        loader.set_epoch(1)
        batches = list(loader.batch_sampler)
        assert sum(len(batch) for batch in batches) == len(dataset)
    finally:
        producer.close(drain=False)


def test_fixed_costs_reject_append_only_dataset_growth() -> None:
    class GrowingDataset(AppendOnlyMapStyleABC):
        def __init__(self) -> None:
            self.rows = [1]
            self.refreshes = 0

        def _refresh_impl(self) -> None:
            self.refreshes += 1
            if self.refreshes == 2:
                self.rows.append(2)

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> int:
            return self.rows[index]

    loader = (
        GrowingDataset()
        .loading("cost_aware")
        .costs((1,), max_batch_memory=1)
        .runtime(collate_fn=list)
        .build()
    )

    assert list(loader) == [[1]]
    loader.set_epoch(1)
    with pytest.raises(ValueError, match="fixed costs cannot follow"):
        list(loader)


def test_append_only_planning_uses_shortest_rank_visible_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class GrowingDataset(AppendOnlyMapStyleABC):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, index: int) -> int:
            return index

        def _refresh_impl(self) -> None:
            return

    monkeypatch.setattr(dataset_ddp.dist, "is_available", lambda: True)
    monkeypatch.setattr(dataset_ddp.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dataset_ddp.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dataset_ddp.dist, "get_backend", lambda: "gloo")

    def reduce_min(value: torch.Tensor, *, op: object) -> None:
        assert op == dataset_ddp.dist.ReduceOp.MIN
        value.fill_(1)

    monkeypatch.setattr(dataset_ddp.dist, "all_reduce", reduce_min)

    assert GrowingDataset()._planning_length() == 1


def test_live_planning_broadcasts_source_rank_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dataset_ddp.dist, "is_available", lambda: True)
    monkeypatch.setattr(dataset_ddp.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dataset_ddp.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dataset_ddp.dist, "get_rank", lambda: 1)
    monkeypatch.setattr(dataset_ddp.dist, "get_backend", lambda: "gloo")
    calls: list[tuple[int, int]] = []

    def broadcast(value: torch.Tensor, *, src: int) -> None:
        calls.append((int(value.item()), src))
        value.fill_(3)

    monkeypatch.setattr(dataset_ddp.dist, "broadcast", broadcast)

    assert dataset_ddp.broadcast_rank_length(7) == 3
    assert calls == [(0, 0)]


def test_callable_cost_cache_is_bounded_and_reuses_small_epochs() -> None:
    class ExplicitRows:
        def __init__(self, values: Sequence[int]) -> None:
            self.values = tuple(values)

        def __len__(self) -> int:
            return len(self.values)

        def __getitem__(self, index: int) -> int:
            return self.values[index]

        def cost_row(self, index: int) -> int:
            return self.values[index]

    small_calls: list[int] = []
    small = _CallableCosts(
        ExplicitRows(range(8)),
        lambda row: small_calls.append(row) or row + 1,
    )
    assert tuple(small) == tuple(range(1, 9))
    assert tuple(small) == tuple(range(1, 9))
    assert small_calls == list(range(8))

    sample_count = _MAX_CALLABLE_COST_CACHE + 1
    large_calls: list[int] = []
    large = _CallableCosts(
        ExplicitRows(range(sample_count)),
        lambda row: large_calls.append(row) or row + 1,
    )
    for index in range(sample_count):
        assert large[index] == index + 1

    assert len(large._cache) == _MAX_CALLABLE_COST_CACHE
    assert large[sample_count - 1] == sample_count
    assert len(large_calls) == sample_count
    assert large[0] == 1
    assert len(large_calls) == sample_count + 1


def test_cost_sequence_slices_are_bounded() -> None:
    class ExplicitRows:
        def __init__(self, values: Sequence[int]) -> None:
            self.values = tuple(values)

        def __len__(self) -> int:
            return len(self.values)

        def __getitem__(self, index: int) -> int:
            return self.values[index]

        def cost_row(self, index: int) -> int:
            return self.values[index]

    callable_costs = _CallableCosts(
        ExplicitRows(range(_MAX_COST_SLICE_ENTRIES + 1)),
        lambda row: row + 1,
    )
    with pytest.raises(ValueError, match="bounded materialization limit"):
        callable_costs[:]
    assert callable_costs[:3] == (1, 2, 3)

    iterable_costs = _IterableCosts(
        iter(range(_MAX_COST_SLICE_ENTRIES + 1)),
        sample_count=_MAX_COST_SLICE_ENTRIES + 1,
    )
    with pytest.raises(ValueError, match="bounded materialization limit"):
        iterable_costs[:]
    assert iterable_costs[:3] == (0, 1, 2)
    iterable_costs.close()


def test_accepts_plain_iterable_costs() -> None:
    loader = (
        _dataset([4, 1, 3, 2])
        .loading("cost_aware")
        .costs((cost for cost in [4, 1, 3, 2]), max_batch_memory=8)
        .batching(planning_window=4)
        .runtime(collate_fn=list)
        .build()
    )

    assert list(loader) == [[4, 3], [1, 2]]


def test_plain_iterable_costs_are_lazy_until_first_batch() -> None:
    consumed: list[int] = []

    class Values:
        started = False

        def __iter__(self):
            self.started = True
            for index in range(10_000):
                consumed.append(index)
                yield 1

    values = Values()

    plan = (
        _dataset([1] * 10_000)
        .loading("cost_aware")
        .costs(values, max_batch_memory=1)
        .batching(max_batch_samples=1, planning_window=64)
    )

    # Constructing a loader must not drain a one-pass cost source.
    loader = plan.build()
    assert values.started is False
    assert consumed == []

    iterator = iter(loader.batch_sampler)
    assert next(iterator) == [0]
    assert values.started is True
    # One active singleton plus two queued and one in-flight plan. Mandatory
    # asynchronous planning may prefetch, but never scans the full source.
    assert 1 <= len(consumed) <= 4
    iterator.close()


def test_plain_iterable_costs_validate_length_after_epoch() -> None:
    def values():
        yield from (1, 2, 3)

    costs = _IterableCosts(values(), sample_count=3)
    assert costs.consumed == 0
    assert costs[0] == 1
    assert costs.consumed == 1
    assert costs[2] == 3
    costs.validate_complete()
    assert costs.consumed == 3

    with pytest.raises(ValueError, match="costs and dataset must have equal length"):
        _IterableCosts(iter((1, 2)), sample_count=3)[2]


def test_plain_iterable_cost_retention_growth_is_diagnosed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diagnostics: list[dict[str, object]] = []

    def capture(_writer, _message, *, event, fields) -> None:
        diagnostics.append({"event": event, **dict(fields)})

    monkeypatch.setattr(batching_module, "_write_cost_diagnostic", capture)
    costs = _IterableCosts(iter([1] * 4096), sample_count=4096)

    assert costs[0] == 1
    assert costs[1023] == 1
    assert costs[4095] == 1
    costs.validate_complete()

    enabled = [
        record
        for record in diagnostics
        if record["event"] == "cost_iterable_cache_enabled"
    ]
    growth = [
        record
        for record in diagnostics
        if record["event"] == "cost_iterable_cache_growth"
    ]
    assert len(enabled) == 1
    assert [record["retained_cost_count"] for record in growth] == [
        1,
        1024,
        4096,
        4096,
    ]
    assert all(record["retention_bounded"] is True for record in growth)
    assert all(record["disk_retention_bounded"] is False for record in growth)
    assert all(record["memory_retention_bounded"] is True for record in growth)
    assert growth[-1]["validated"] is True


def test_plain_iterable_costs_use_random_access_disk_spool_and_cleanup() -> None:
    huge = 2**10_000 + 123
    costs = _IterableCosts(iter((huge, 7, 11)), sample_count=3)

    assert costs[0] == huge
    assert costs[2] == 11
    assert not hasattr(costs, "_values")
    assert costs._spool_directory is not None
    spool_path = Path(costs._spool_directory.name)
    assert spool_path.is_dir()

    costs.close()
    assert not spool_path.exists()
    costs.close()
    with pytest.raises(RuntimeError, match="iterable costs are closed"):
        costs[0]


def test_plain_iterable_cost_spool_gc_removes_directory() -> None:
    costs = _IterableCosts(iter((1, 2)), sample_count=2)
    costs[0]
    assert costs._spool_directory is not None
    spool_path = Path(costs._spool_directory.name)
    reference = weakref.ref(costs)
    del costs
    gc.collect()

    assert reference() is None
    assert not spool_path.exists()


def test_plain_iterable_cost_spool_gc_closes_source() -> None:
    class Values:
        closed = 0

        def __iter__(self):
            return iter((1,))

        def close(self):
            self.closed += 1

    values = Values()
    costs = _IterableCosts(values, sample_count=1)
    costs[0]
    reference = weakref.ref(costs)
    del costs
    gc.collect()

    assert reference() is None
    assert values.closed == 1


def test_plain_iterable_cost_close_releases_unstarted_iterator() -> None:
    class Values:
        closed = False

        def __iter__(self):
            return iter((1,))

        def close(self):
            self.closed = True

    values = Values()
    costs = _IterableCosts(values, sample_count=1)
    costs.close()
    assert values.closed is True


def test_batch_sampler_close_releases_iterable_cost_spool() -> None:
    source = iter((1, 2))
    sampler = batching_module._BatchSampler(
        _dataset([0, 1]),
        costs=source,
        max_batch_memory=2,
        sampler=None,
        shuffle=False,
        seed=0,
        epoch=0,
    )
    costs = sampler.costs
    assert isinstance(costs, _IterableCosts)
    costs[0]
    spool_path = Path(costs._spool_directory.name)  # type: ignore[union-attr]

    sampler.close()

    assert not spool_path.exists()
    with pytest.raises(RuntimeError, match="iterable costs are closed"):
        costs[0]


def test_plain_iterable_cost_spool_is_thread_safe() -> None:
    costs = _IterableCosts(iter(range(256)), sample_count=256)
    with ThreadPoolExecutor(max_workers=8) as executor:
        values = list(executor.map(costs.__getitem__, range(256)))
    assert values == list(range(256))
    costs.close()


def test_plain_iterable_cost_spool_failure_is_logged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diagnostics: list[dict[str, object]] = []

    def capture(_writer, _message, *, event, fields) -> None:
        diagnostics.append({"event": event, **dict(fields)})

    def fail_connect(*_args, **_kwargs):
        raise OSError("temporary directory unavailable")

    monkeypatch.setattr(batching_module, "_write_cost_diagnostic", capture)
    monkeypatch.setattr(batching_module.sqlite3, "connect", fail_connect)
    costs = _IterableCosts(iter((1,)), sample_count=1)

    with pytest.raises(OSError, match="temporary directory unavailable"):
        costs[0]

    failures = [
        record
        for record in diagnostics
        if record["event"] == "cost_iterable_cache_error"
    ]
    assert failures
    assert failures[-1]["error_type"] == "OSError"


def test_plain_iterable_cost_encoding_failure_is_terminal_and_releases_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diagnostics: list[dict[str, object]] = []

    def capture(_writer, _message, *, event, fields) -> None:
        diagnostics.append({"event": event, **dict(fields)})

    class Values:
        next_count = 0
        close_count = 0

        def __iter__(self):
            return self

        def __next__(self):
            self.next_count += 1
            return object() if self.next_count == 1 else 7

        def close(self) -> None:
            self.close_count += 1

    monkeypatch.setattr(batching_module, "_write_cost_diagnostic", capture)
    values = Values()
    costs = _IterableCosts(values, sample_count=2)

    with pytest.raises(TypeError) as first:
        costs[0]
    assert values.next_count == 1
    assert values.close_count == 1
    assert costs._spool_connection is None
    assert costs._spool_directory is None

    with pytest.raises(RuntimeError, match="terminal failure state") as repeated:
        costs[0]
    assert str(first.value) in str(repeated.value)
    assert values.next_count == 1
    assert values.close_count == 1
    costs.close()

    terminal = [
        record
        for record in diagnostics
        if record["event"] == "cost_iterable_source_terminal_failure"
    ]
    assert len(terminal) == 1
    assert terminal[0]["source_position"] == 0
    assert terminal[0]["operation"] == "spool_append"
    assert terminal[0]["error_type"] == "TypeError"
    assert terminal[0]["resources_released"] is True
    assert terminal[0]["terminal"] is True


def test_plain_iterable_cost_short_source_is_terminal_and_releases_spool() -> None:
    class Values:
        close_count = 0

        def __init__(self) -> None:
            self._values = iter((1,))

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._values)

        def close(self) -> None:
            self.close_count += 1

    source = Values()
    costs = _IterableCosts(source, sample_count=2)
    assert costs[0] == 1
    assert costs._spool_directory is not None
    spool_path = Path(costs._spool_directory.name)

    with pytest.raises(ValueError, match="costs and dataset must have equal length"):
        costs[1]

    assert source.close_count == 1
    assert costs._spool_connection is None
    assert costs._spool_directory is None
    assert not spool_path.exists()
    with pytest.raises(RuntimeError, match="terminal failure state"):
        costs[0]
    assert source.close_count == 1


@pytest.mark.parametrize("failure", ["read", "decode", "commit"])
def test_plain_iterable_cost_spool_failures_are_terminal_and_release_resources(
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    real_connect = batching_module.sqlite3.connect
    diagnostics: list[dict[str, object]] = []

    def capture(_writer, _message, *, event, fields) -> None:
        diagnostics.append({"event": event, **dict(fields)})

    class Connection:
        def __init__(self, *args, **kwargs) -> None:
            self.connection = real_connect(*args, **kwargs)
            self.fail_read = False
            self.fail_commit = False

        def execute(self, statement, parameters=()):
            if self.fail_read and statement.startswith("SELECT"):
                raise OSError("forced spool read failure")
            return self.connection.execute(statement, parameters)

        def commit(self) -> None:
            if self.fail_commit:
                raise OSError("forced spool commit failure")
            self.connection.commit()

        def close(self) -> None:
            self.connection.close()

    connections: list[Connection] = []

    def connect(*args, **kwargs):
        connection = Connection(*args, **kwargs)
        connections.append(connection)
        return connection

    class Values:
        close_count = 0

        def __init__(self) -> None:
            self._values = iter((7,))

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._values)

        def close(self) -> None:
            self.close_count += 1

    monkeypatch.setattr(batching_module, "_write_cost_diagnostic", capture)
    monkeypatch.setattr(batching_module.sqlite3, "connect", connect)
    source = Values()
    costs = _IterableCosts(source, sample_count=1)
    assert costs[0] == 7
    assert len(connections) == 1
    connection = connections[0]
    assert costs._spool_directory is not None
    spool_path = Path(costs._spool_directory.name)

    def read_cost() -> int:
        return costs[0]

    if failure == "read":
        connection.fail_read = True
        operation = read_cost
    elif failure == "decode":
        connection.execute("UPDATE costs SET value = ?", (b"",))
        operation = read_cost
    else:
        connection.fail_commit = True
        operation = costs.validate_complete

    with pytest.raises((OSError, RuntimeError), match="spool|invalid value"):
        operation()

    assert source.close_count == 1
    assert costs._spool_connection is None
    assert costs._spool_directory is None
    assert not spool_path.exists()
    with pytest.raises(RuntimeError, match="terminal failure state"):
        costs[0]
    assert source.close_count == 1
    terminal = [
        record
        for record in diagnostics
        if record["event"] == "cost_iterable_source_terminal_failure"
    ]
    assert len(terminal) == 1
    assert (
        terminal[0]["operation"]
        == {
            "read": "spool_read",
            "decode": "spool_decode",
            "commit": "spool_commit",
        }[failure]
    )
    assert terminal[0]["resources_released"] is True
    assert terminal[0]["memory_retention_bounded"] is True


def test_plain_iterable_costs_bound_far_away_lookup() -> None:
    consumed: list[int] = []

    def values():
        for index in range(100_000):
            consumed.append(index)
            yield 1

    costs = _IterableCosts(values(), sample_count=100_000)
    with pytest.raises(RuntimeError, match="far-away index lookup"):
        costs[_MAX_ITERABLE_COST_CATCH_UP]
    assert consumed == []


def test_empty_dataset_does_not_probe_plain_iterable_costs() -> None:
    consumed: list[int] = []

    class Values:
        closed = False

        def __iter__(self):
            consumed.append(0)
            yield 1

        def close(self) -> None:
            self.closed = True

    values = Values()
    costs = _IterableCosts(values, sample_count=0)
    costs.validate_complete()
    assert consumed == []
    assert values.closed is True
    assert costs._source_input == ()


def test_padded_max_enforces_padded_batch_cost() -> None:
    summed = (
        _dataset([60, 40])
        .loading("cost_aware")
        .costs([60, 40], max_batch_memory=100)
        .batching(planning_window=2)
        .runtime(collate_fn=list)
        .build()
    )
    padded = (
        _dataset([60, 40])
        .loading("cost_aware")
        .costs([60, 40], max_batch_memory=100)
        .batching(cost_aggregation="padded_max", planning_window=2)
        .runtime(collate_fn=list)
        .build()
    )

    assert list(summed) == [[60, 40]]
    assert list(padded) == [[60], [40]]


def test_padded_max_fallback_never_exceeds_budget() -> None:
    loader = (
        _dataset([100, 1])
        .loading("cost_aware")
        .costs([100, 1], max_batch_memory=101)
        .batching(
            cost_aggregation="padded_max",
            planning_window=2,
            max_padding_ratio=0.0,
        )
        .runtime(collate_fn=list)
        .build()
    )

    assert list(loader) == [[100], [1]]


def test_padded_max_still_maximizes_effective_sample_cost() -> None:
    plans = list(
        _plans(
            (_Record(index, cost) for index, cost in enumerate([18, 18, 18, 30])),
            max_batch_memory=60,
            cost_aggregation="padded_max",
            planning_window=4,
            max_batch_samples=None,
            max_padding_ratio=0.2,
        )
    )

    assert [record.index for record in plans[0].records] == [0, 1, 2]
    assert plans[0].cost == 54


@pytest.mark.parametrize("cost_aggregation", ["mean"])
def test_requires_supported_cost_aggregation(cost_aggregation: object) -> None:
    with pytest.raises(ValueError, match="cost_aggregation"):
        (
            _dataset([1])
            .loading("cost_aware")
            .costs([1], max_batch_memory=1)
            .batching(
                cost_aggregation=cost_aggregation,  # type: ignore[arg-type]
            )
            .build()
        )


def test_requires_supported_costs() -> None:
    dataset = _dataset([1])

    with pytest.raises(TypeError, match="costs must be None"):
        (
            dataset.loading("cost_aware")
            .costs(object(), max_batch_memory=1)  # type: ignore[arg-type]
            .build()
        )


def test_requires_costs_to_match_dataset_length() -> None:
    with pytest.raises(ValueError, match="costs and dataset must have equal length"):
        (_dataset([1]).loading("cost_aware").costs([1, 1], max_batch_memory=1).build())


def test_none_costs_use_unit_cost() -> None:
    loader = (
        _dataset([1, 2, 3])
        .loading()
        .batching(batch_size=2)
        .runtime(collate_fn=list)
        .build()
    )

    assert list(loader) == [[1, 2], [3]]


def test_rejects_integer_costs() -> None:
    with pytest.raises(TypeError, match="costs must be None"):
        (
            _dataset([1])
            .loading("cost_aware")
            .costs(99, max_batch_memory=1)  # type: ignore[arg-type]
            .build()
        )


def test_rejects_oversized_sample() -> None:
    loader = _dataset([9]).loading("cost_aware").costs([9], max_batch_memory=8).build()

    with pytest.raises(ValueError, match="index=0 memory=9 budget=8"):
        list(loader)


def test_drop_oversized_sample_warns_and_continues() -> None:
    loader = (
        _dataset([9, 2, 1])
        .loading("cost_aware")
        .costs([9, 2, 1], max_batch_memory=8)
        .batching(planning_window=3, drop_oversized=True)
        .runtime(collate_fn=list)
        .build()
    )

    with pytest.warns(RuntimeWarning, match="Dropped oversized sample.*index=0"):
        assert list(loader) == [[2, 1]]


def test_drop_oversized_sample_handles_non_oldest_pending_record() -> None:
    loader = (
        _dataset([1, 9, 2])
        .loading("cost_aware")
        .costs([1, 9, 2], max_batch_memory=3)
        .batching(planning_window=3, drop_oversized=True)
        .runtime(collate_fn=list)
        .build()
    )

    with pytest.warns(RuntimeWarning, match="Dropped oversized sample.*index=1"):
        assert list(loader) == [[1, 2]]


def test_rejects_non_positive_sample_cost() -> None:
    loader = _dataset([0]).loading("cost_aware").costs([0], max_batch_memory=1).build()

    with pytest.raises(ValueError, match="sample cost must be a positive integer"):
        list(loader)


def test_batch_count_is_explicitly_unavailable() -> None:
    loader = _dataset([1]).loading("cost_aware").costs([1], max_batch_memory=1).build()

    with pytest.raises(TypeError, match="unavailable before planning"):
        len(loader)


def test_set_epoch_forwards_to_custom_sampler() -> None:
    class EpochSampler:
        epoch = None

        def __iter__(self):
            return iter([0])

        def set_epoch(self, epoch: int) -> None:
            self.epoch = epoch

    sampler = EpochSampler()
    loader = (
        _dataset([1])
        .loading("cost_aware")
        .costs([1], max_batch_memory=1)
        .batching(sampler=sampler)
        .build()
    )

    loader.set_epoch(4)

    assert sampler.epoch == 4


def test_dataloader_uses_dataset_shuffle_groups() -> None:
    dataset = _GroupedDataset()
    loader = (
        dataset.loading()
        .batching(
            batch_size=2,
            max_batch_samples=2,
            shuffle=True,
            seed=7,
            epoch=2,
        )
        .runtime(collate_fn=list)
        .build()
    )

    assert list(loader) == [[1, 0], [3, 2]]
    assert dataset.calls == [(True, 7, 2, 1, 0)]

    loader.set_epoch(5)

    assert list(loader) == [[1, 0], [3, 2]]
    assert dataset.calls[-1] == (True, 7, 5, 1, 0)


def test_pytorch_sampler_epoch_contract_advances_dataset_shuffle() -> None:
    dataset = _GroupedDataset()
    loader = (
        dataset.loading()
        .batching(
            batch_size=2,
            max_batch_samples=2,
            shuffle=True,
            seed=7,
            epoch=2,
        )
        .runtime(collate_fn=list)
        .build()
    )

    loader.batch_sampler.sampler.set_epoch(5)

    assert list(loader) == [[1, 0], [3, 2]]
    assert dataset.calls == [(True, 7, 5, 1, 0)]


def test_map_style_abc_can_build_loading_plan() -> None:
    dataset = _IndexDataset([4, 1, 3, 2])

    loader = (
        dataset.loading("cost_aware")
        .costs(dataset.rows, max_batch_memory=8)
        .batching(planning_window=4)
        .runtime(collate_fn=list)
        .build()
    )

    assert list(loader) == [[40, 30], [10, 20]]


def test_callable_costs_use_map_style_cost_row() -> None:
    dataset = _CostRowDataset([4, 1, 3, 2])

    with pytest.warns(RuntimeWarning, match="metadata transport thread"):
        loader = (
            dataset.loading("cost_aware")
            .costs(lambda row: row["cost"], max_batch_memory=8)
            .batching(planning_window=4)
            .runtime(collate_fn=list)
            .build()
        )

    assert list(loader) == [[40, 30], [10, 20]]
    assert dataset.cost_rows == [0, 1, 2, 3]


def test_reader_costs_wait_in_batches_without_binding_or_prefetching() -> None:
    """A loader consumes a strict reader and never owns cost production."""

    class Reader:
        cost_row_required = False

        def __init__(self) -> None:
            self.waits: list[tuple[int, ...]] = []
            self.gets: list[int] = []
            self.watermarks: list[int] = []

        def wait_for(self, indexes, *, timeout=None) -> None:
            del timeout
            self.waits.append(tuple(indexes))

        def get(self, index: int, *, timeout=None) -> int:
            del timeout
            self.gets.append(index)
            return index + 1

        def report_consumed(self, watermark: int) -> None:
            self.watermarks.append(watermark)

    dataset = _CostRowDataset([10, 20, 30, 40])
    reader = Reader()
    loader = (
        dataset.loading("cost_aware")
        .costs(reader, max_batch_memory=10)
        .batching(planning_window=2, max_batch_samples=1)
        .build()
    )

    assert list(loader.batch_sampler) == [[0], [1], [2], [3]]
    assert reader.waits == [(0,), (1,), (2,), (3,)]
    assert reader.gets == [0, 1, 2, 3]
    # An exact-index report is intentionally not downgraded to a synthetic
    # max-index watermark when the reader only exposes the legacy API.
    assert reader.watermarks == []
    assert dataset.cost_rows == []


def test_reader_planner_does_not_report_consumption_for_sparse_order() -> None:
    class Reader:
        cost_row_required = False

        def __init__(self) -> None:
            self.consumed: list[tuple[int, ...]] = []

        def wait_for(self, indexes, *, timeout=None) -> None:
            del indexes, timeout

        def get(self, index: int, *, timeout=None) -> int:
            del timeout
            return index + 1

        def report_consumed_indexes(self, indexes) -> None:
            self.consumed.append(tuple(indexes))

        def report_consumed(self, watermark: int) -> None:
            raise AssertionError(f"unexpected legacy watermark: {watermark}")

    reader = Reader()
    loader = (
        _dataset([0, 1, 2, 3])
        .loading("cost_aware")
        .costs(reader, max_batch_memory=10)
        .batching(
            sampler=[3, 0],
            planning_window=1,
            max_batch_samples=1,
        )
        .build()
    )

    assert list(loader.batch_sampler) == [[3], [0]]
    assert reader.consumed == []


def test_reader_cost_consumption_reports_are_forwarded_in_bounded_chunks() -> None:
    class Reader:
        cost_row_required = False

        def __init__(self) -> None:
            self.chunks: list[tuple[int, ...]] = []
            self.source_counts_at_report: list[int] = []

        def report_consumed_indexes(self, indexes) -> None:
            self.chunks.append(tuple(indexes))
            self.source_counts_at_report.append(len(source_values))

    batch_size = batching_module._CONSUMED_INDEX_REPORT_BATCH_SIZE
    source_values: list[int] = []

    def indexes():
        for index in range(batch_size * 2 + 1):
            source_values.append(index)
            yield index

    reader = Reader()
    costs = _CallableCosts(_CostRowDataset([]), reader)
    costs.report_consumed_indexes(indexes())

    assert [len(chunk) for chunk in reader.chunks] == [batch_size, batch_size, 1]
    assert reader.source_counts_at_report == [
        batch_size,
        batch_size * 2,
        batch_size * 2 + 1,
    ]
    assert tuple(index for chunk in reader.chunks for index in chunk) == tuple(
        range(batch_size * 2 + 1)
    )


def test_reader_cost_consumption_rejects_infinite_duplicate_source_and_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diagnostics: list[dict[str, object]] = []

    def capture(_writer, _message, *, event, fields) -> None:
        diagnostics.append({"event": event, **dict(fields)})

    class Reader:
        cost_row_required = False

        def report_consumed_indexes(self, indexes) -> None:
            # The adapter must pass finite chunks even when the caller source
            # itself never terminates.
            tuple(indexes)

    closed = False

    def indexes():
        nonlocal closed
        try:
            while True:
                yield 5
        finally:
            closed = True

    monkeypatch.setattr(batching_module, "_write_cost_diagnostic", capture)
    monkeypatch.setattr(batching_module, "_CONSUMED_INDEX_REPORT_BATCH_SIZE", 8)
    monkeypatch.setattr(batching_module, "_MAX_CONSUMER_REPORT_NO_PROGRESS_CHUNKS", 2)
    costs = _CallableCosts(_CostRowDataset([]), Reader())

    with pytest.raises(ValueError, match="no coverage progress"):
        costs.report_consumed_indexes(indexes())

    assert closed is True
    assert any(
        record["event"] == "cost_consumer_tracking_no_progress"
        for record in diagnostics
    )


def test_reader_costs_wait_for_planning_window_once() -> None:
    class Reader:
        cost_row_required = False

        def __init__(self) -> None:
            self.waits: list[tuple[int, ...]] = []

        def wait_for(self, indexes, *, timeout=None) -> None:
            del timeout
            self.waits.append(tuple(indexes))

        def get(self, index: int, *, timeout=None) -> int:
            del timeout
            return index + 1

    reader = Reader()
    costs = _CallableCosts(_CostRowDataset([1, 1, 1, 1, 1]), reader)
    assert [
        record.index for record in _records(costs, range(5), planning_window=3)
    ] == [
        0,
        1,
        2,
        3,
        4,
    ]
    assert reader.waits == [(0, 1, 2), (3, 4)]


def test_reader_wait_result_reuses_costs_without_point_lookups() -> None:
    class Reader:
        cost_row_required = False

        def __init__(self) -> None:
            self.waits: list[tuple[int, ...]] = []

        def wait_for(self, indexes, *, timeout=None):
            del timeout
            values = tuple(indexes)
            self.waits.append(values)
            return {index: index + 1 for index in values}

        def get(self, index: int, *, timeout=None) -> int:
            del index, timeout
            raise AssertionError("wait_for result must avoid a second point lookup")

    reader = Reader()
    costs = _CallableCosts(_CostRowDataset([1, 1, 1, 1, 1]), reader)

    assert [
        (record.index, record.cost)
        for record in _records(costs, range(5), planning_window=3)
    ] == [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
    assert reader.waits == [(0, 1, 2), (3, 4)]


def test_reader_wait_result_mapping_is_bounded_and_diagnosed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class OversizedMapping(Mapping[int, int]):
        def __iter__(self):
            return iter(range(batching_module._MAX_COST_BATCH_ENTRIES + 1))

        def __len__(self) -> int:
            return batching_module._MAX_COST_BATCH_ENTRIES + 1

        def __getitem__(self, index: int) -> int:
            return index + 1

    class Reader:
        cost_row_required = False

        def wait_for(self, indexes, *, timeout=None):
            del indexes, timeout
            return OversizedMapping()

    diagnostics: list[dict[str, object]] = []

    def capture(_writer, _message, *, event, fields) -> None:
        diagnostics.append({"event": event, **dict(fields)})

    monkeypatch.setattr(batching_module, "_write_cost_diagnostic", capture)
    costs = _CallableCosts(_CostRowDataset([1]), Reader())

    with pytest.raises(ValueError, match="maximum batch size"):
        costs.wait_for((0,))

    truncations = [
        record
        for record in diagnostics
        if record["event"] == "cost_reader_result_retention_truncated"
    ]
    assert len(truncations) == 1
    assert truncations[0]["observed_entry_count"] == (
        batching_module._MAX_COST_BATCH_ENTRIES + 1
    )
    assert truncations[0]["retention_bounded"] is True
    assert truncations[0]["memory_retention_bounded"] is True


def test_length_bucket_reuses_reader_wait_result_without_point_lookups() -> None:
    class Reader:
        cost_row_required = False

        def wait_for(self, indexes, *, timeout=None):
            del timeout
            return {index: index + 1 for index in indexes}

        def _wait_for_cancelable(self, indexes, *, timeout=None, cancel_event=None):
            del cancel_event
            return self.wait_for(indexes, timeout=timeout)

        def get(self, index: int, *, timeout=None) -> int:
            del index, timeout
            raise AssertionError("bucket join must reuse its batch wait result")

    records = _sort_length_bucket(
        _CallableCosts(_CostRowDataset([1, 1, 1]), Reader()),
        (0, 1, 2),
        shuffle_ties=False,
        seed=0,
        epoch=0,
        pool_number=0,
        pool_id="rank=0/epoch=0/pool=0",
        cancel_event=Event(),
    )

    assert [(record.index, record.cost) for record in records] == [
        (2, 3),
        (1, 2),
        (0, 1),
    ]


def test_reader_wait_result_rejects_non_positive_cost() -> None:
    class Reader:
        cost_row_required = False

        def wait_for(self, indexes, *, timeout=None):
            del timeout
            return {index: 0 for index in indexes}

        def get(self, index: int, *, timeout=None) -> int:
            del index, timeout
            raise AssertionError("wait_for returned a value")

    costs = _CallableCosts(_CostRowDataset([1]), Reader())

    with pytest.raises(ValueError, match="positive integer: index=0"):
        list(_records(costs, (0,), planning_window=1))


def test_reader_costs_do_not_reuse_planner_cache_after_a_new_read() -> None:
    class Reader:
        cost_row_required = False

        def __init__(self) -> None:
            self.value = 3
            self.waits: list[tuple[int, ...]] = []

        def wait_for(self, indexes, *, timeout=None) -> None:
            del timeout
            self.waits.append(tuple(indexes))

        def get(self, index: int, *, timeout=None) -> int:
            del timeout
            assert index == 0
            return self.value

    reader = Reader()
    costs = _CallableCosts(_CostRowDataset([object()]), reader)

    assert costs[0] == 3
    reader.value = 7
    assert costs[0] == 7


def test_length_bucket_reader_waits_once_per_pool() -> None:
    class Reader:
        cost_row_required = False

        def __init__(self) -> None:
            self.waits: list[tuple[int, ...]] = []

        def wait_for(self, indexes, *, timeout=None) -> None:
            del timeout
            self.waits.append(tuple(indexes))

        def _wait_for_cancelable(
            self, indexes, *, timeout=None, cancel_event=None
        ) -> None:
            del cancel_event
            self.wait_for(indexes, timeout=timeout)

        def get(self, index: int, *, timeout=None) -> int:
            del timeout
            return (index % 2) + 1

    reader = Reader()
    dataset = _CostRowDataset(list(range(6)))
    loader = (
        dataset.loading("cost_aware")
        .costs(reader, max_batch_memory=4)
        .batching(
            planning_window=1,
            max_batch_samples=2,
            length_bucket=LengthBucketOrder(
                pool_size=3,
                shuffle_ties=False,
                prefetch_pools=1,
            ),
        )
        .build()
    )

    assert sorted(index for batch in loader.batch_sampler for index in batch) == list(
        range(6)
    )
    assert sorted(reader.waits) == [(0, 1, 2), (3, 4, 5)]
    assert dataset.cost_rows == []


def test_length_bucket_error_keeps_pool_context_and_cause() -> None:
    class Reader:
        cost_row_required = False

        def wait_for(self, indexes, *, timeout=None) -> None:
            del indexes, timeout
            raise TimeoutError("producer did not publish the pool")

        def get(self, index: int, *, timeout=None) -> int:
            del index, timeout
            raise AssertionError("get should not run after wait_for fails")

    costs = _CallableCosts(_CostRowDataset([1, 1]), Reader())
    with pytest.raises(CostBucketError) as raised:
        _sort_length_bucket(
            costs,
            (0, 1),
            shuffle_ties=False,
            seed=11,
            epoch=4,
            pool_number=0,
            pool_id="rank=0/epoch=4/pool=0",
        )

    error = raised.value
    assert error.pool_id == "rank=0/epoch=4/pool=0"
    assert error.epoch == 4
    assert error.indexes == (0, 1)
    assert error.stage == "join"
    assert isinstance(error.cause, TimeoutError)
    assert error.__cause__ is error.cause


def test_length_bucket_error_bounds_large_indexes_and_cause_traceback() -> None:
    cause: BaseException
    try:
        raise RuntimeError("pool callback failed")
    except RuntimeError as raised:
        cause = raised
    error = CostBucketError(
        pool_id="large-pool",
        epoch=1,
        indexes=range(_MAX_BUCKET_INDEX_PREVIEW * 4),
        stage="join",
        cause=cause,
    )

    assert error.cause is cause
    assert len(error.indexes) == _MAX_BUCKET_INDEX_PREVIEW
    assert error.index_count == _MAX_BUCKET_INDEX_PREVIEW * 4
    assert error.indexes_truncated is True
    assert "index_count=256" in str(error)
    # A retained bucket exception must not keep callback frames and their
    # potentially large locals alive.
    assert cause.__traceback__ is None
    assert cause.__context__ is None


def test_length_bucket_error_bounds_exception_slot_payload() -> None:
    class SlotError(RuntimeError):
        __slots__ = ("payload",)

    cause = SlotError("pool callback failed")
    cause.payload = [object() for _ in range(10_000)]
    error = CostBucketError(
        pool_id="slot-pool",
        epoch=1,
        indexes=(0,),
        stage="join",
        cause=cause,
    )

    assert error.cause is cause
    assert cause.payload == "<list>"


def test_length_bucket_producer_cancellation_is_not_wrapped() -> None:
    class Reader:
        cost_row_required = False

        def wait_for(self, indexes, *, timeout=None) -> None:
            del indexes, timeout
            raise CostProducerCancelled("producer session cancelled")

        def get(self, index: int, *, timeout=None) -> int:
            del index, timeout
            raise AssertionError("get should not run after cancellation")

    costs = _CallableCosts(_CostRowDataset([1, 1]), Reader())
    with pytest.raises(CostProducerCancelled, match="producer session cancelled"):
        _sort_length_bucket(
            costs,
            (0, 1),
            shuffle_ties=False,
            seed=11,
            epoch=4,
            pool_number=0,
            pool_id="rank=0/epoch=4/pool=0",
        )


def test_length_bucket_rejects_duplicate_indexes() -> None:
    costs = _CallableCosts(_CostRowDataset([1, 1]), [1, 2])

    with pytest.raises(ValueError, match="pool indexes must be unique"):
        _sort_length_bucket(
            costs,
            (0, 0),
            shuffle_ties=False,
            seed=11,
            epoch=4,
            pool_number=0,
            pool_id="rank=0/epoch=4/pool=0",
        )

    records = _length_bucket_records(
        costs,
        (0, 0),
        order=LengthBucketOrder(pool_size=2),
        seed=11,
        epoch=4,
    )
    with pytest.raises(ValueError, match="pool indexes must be unique"):
        next(records)
    records.close()


def test_length_bucket_validates_each_pool_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, ...]] = []
    original_validate = batching_module._validate_bucket_indexes

    def count_validation(indexes: Sequence[int]) -> None:
        calls.append(tuple(indexes))
        original_validate(indexes)

    monkeypatch.setattr(
        batching_module,
        "_validate_bucket_indexes",
        count_validation,
    )
    costs = _CallableCosts(
        _CostRowDataset([1, 2, 3, 4]),
        lambda row: row["cost"],
    )
    records = list(
        _length_bucket_records(
            costs,
            range(4),
            order=LengthBucketOrder(pool_size=4),
            seed=11,
            epoch=4,
        )
    )

    assert len(records) == 4
    assert calls == [(0, 1, 2, 3)]


def test_length_bucket_large_pool_uniqueness_does_not_open_sqlite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_sqlite(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("pool-bounded uniqueness must not open SQLite")

    monkeypatch.setattr(batching_module.sqlite3, "connect", reject_sqlite)
    indexes = tuple(range(_MAX_BUCKET_INDEX_PREVIEW + 1))
    batching_module._validate_bucket_indexes(indexes)

    with pytest.raises(ValueError, match="pool indexes must be unique"):
        batching_module._validate_bucket_indexes((*indexes[:-1], indexes[0]))


def test_length_bucket_generator_close_shuts_down_executor() -> None:
    class Reader:
        cost_row_required = False

        def wait_for(self, indexes, *, timeout=None) -> None:
            del indexes, timeout

        def _wait_for_cancelable(
            self, indexes, *, timeout=None, cancel_event=None
        ) -> None:
            del cancel_event
            self.wait_for(indexes, timeout=timeout)

        def get(self, index: int, *, timeout=None) -> int:
            del timeout
            return index + 1

    costs = _CallableCosts(_CostRowDataset(list(range(8))), Reader())
    records = _length_bucket_records(
        costs,
        range(8),
        order=LengthBucketOrder(pool_size=2, prefetch_pools=2),
        seed=7,
        epoch=3,
    )
    try:
        assert next(records).index in {0, 1}
    finally:
        records.close()

    assert not any(
        thread.name.startswith("anydataset-length-bucket")
        for thread in threading.enumerate()
    )


def test_length_bucket_background_wait_hidden_by_prefetch_is_not_a_consumer_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    second_entered = Event()
    release_second = Event()
    second_done = Event()
    submitted = []

    class RecordingExecutor(ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            future = super().submit(fn, *args, **kwargs)
            submitted.append(future)
            return future

    monkeypatch.setattr(batching_module, "ThreadPoolExecutor", RecordingExecutor)

    class Reader:
        cost_row_required = False

        def wait_for(self, indexes, *, timeout=None):
            del timeout
            values = tuple(indexes)
            if values == (2, 3):
                second_entered.set()
                assert release_second.wait(timeout=2.0)
            return {index: index + 1 for index in values}

        def _wait_for_cancelable(self, indexes, *, timeout=None, cancel_event=None):
            del cancel_event
            return self.wait_for(indexes, timeout=timeout)

        def get(self, index: int, *, timeout=None) -> int:
            del index, timeout
            raise AssertionError("bucket join must reuse the wait result")

    telemetry = LengthBucketTelemetry()
    records = _length_bucket_records(
        _CallableCosts(_CostRowDataset([0, 1, 2, 3]), Reader()),
        range(4),
        order=LengthBucketOrder(pool_size=2, prefetch_pools=1),
        seed=7,
        epoch=3,
        telemetry=telemetry,
    )
    try:
        next(records)
        next(records)
        assert second_entered.wait(timeout=1.0)
        assert len(submitted) == 2
        submitted[1].add_done_callback(lambda _: second_done.set())
        before_background_completion = telemetry.status()

        release_second.set()
        assert second_done.wait(timeout=1.0)
        before_demand = telemetry.status()
        next(records)
        after = telemetry.status()
    finally:
        release_second.set()
        records.close()

    assert before_background_completion.stage_metrics["join"].count == 1
    assert before_demand.stage_metrics["join"].count == 2
    assert (
        before_demand.stage_metrics["join"].total_seconds
        > before_background_completion.stage_metrics["join"].total_seconds
    )
    assert after.demand_count == before_demand.demand_count + 1
    assert after.ready_at_demand_count == before_demand.ready_at_demand_count + 1
    assert after.blocked_at_demand_count == before_demand.blocked_at_demand_count


def test_length_bucket_records_consumer_visible_pool_wait() -> None:
    second_entered = Event()
    release_second = Event()

    class Reader:
        cost_row_required = False

        def wait_for(self, indexes, *, timeout=None):
            del timeout
            values = tuple(indexes)
            if values == (2, 3):
                second_entered.set()
                assert release_second.wait(timeout=2.0)
            return {index: index + 1 for index in values}

        def _wait_for_cancelable(self, indexes, *, timeout=None, cancel_event=None):
            del cancel_event
            return self.wait_for(indexes, timeout=timeout)

        def get(self, index: int, *, timeout=None) -> int:
            del index, timeout
            raise AssertionError("bucket join must reuse the wait result")

    telemetry = LengthBucketTelemetry()
    records = _length_bucket_records(
        _CallableCosts(_CostRowDataset([0, 1, 2, 3]), Reader()),
        range(4),
        order=LengthBucketOrder(pool_size=2, prefetch_pools=1),
        seed=7,
        epoch=3,
        telemetry=telemetry,
    )
    result: list[_Record] = []

    try:
        next(records)
        next(records)
        assert second_entered.wait(timeout=1.0)

        demand = threading.Thread(target=lambda: result.append(next(records)))
        started = time.monotonic()
        demand.start()
        time.sleep(0.05)
        release_second.set()
        demand.join(timeout=1.0)

        assert not demand.is_alive()
        assert len(result) == 1
        status = telemetry.status()
        assert status.demand_count == 2
        assert status.blocked_at_demand_count >= 1
        assert status.demand_wait_total_seconds >= 0.04
        assert status.demand_wait_max_seconds >= 0.04
        assert status.stage_metrics["join"].count == 2
        assert status.stage_metrics["sort"].count == 2
        assert time.monotonic() - started >= 0.04
    finally:
        release_second.set()
        records.close()


def test_length_bucket_failed_future_counts_one_failed_demand_and_join() -> None:
    second_entered = Event()
    release_second = Event()
    demand_entered = Event()
    demand_done = Event()
    sentinel = TimeoutError("producer did not publish the second pool")

    class Reader:
        cost_row_required = False

        def wait_for(self, indexes, *, timeout=None):
            del timeout
            values = tuple(indexes)
            if values == (2, 3):
                second_entered.set()
                assert release_second.wait(timeout=2.0)
                raise sentinel
            return {index: index + 1 for index in values}

        def _wait_for_cancelable(self, indexes, *, timeout=None, cancel_event=None):
            del cancel_event
            return self.wait_for(indexes, timeout=timeout)

        def get(self, index: int, *, timeout=None) -> int:
            del index, timeout
            raise AssertionError("bucket join must reuse the wait result")

    telemetry = LengthBucketTelemetry()
    records = _length_bucket_records(
        _CallableCosts(_CostRowDataset([0, 1, 2, 3]), Reader()),
        range(4),
        order=LengthBucketOrder(pool_size=2, prefetch_pools=1),
        seed=7,
        epoch=3,
        telemetry=telemetry,
    )
    errors: list[BaseException] = []

    def demand_second_pool() -> None:
        demand_entered.set()
        try:
            next(records)
        except BaseException as error:
            errors.append(error)
        finally:
            demand_done.set()

    try:
        next(records)
        next(records)
        assert second_entered.wait(timeout=1.0)
        before = telemetry.status()

        demand = threading.Thread(target=demand_second_pool)
        demand.start()
        assert demand_entered.wait(timeout=1.0)
        assert not demand_done.wait(timeout=0.05)
        release_second.set()
        demand.join(timeout=1.0)

        assert not demand.is_alive()
        assert len(errors) == 1
        error = errors[0]
        assert isinstance(error, CostBucketError)
        assert error.cause is sentinel
        after = telemetry.status()
        assert after.demand_count == before.demand_count + 1
        assert after.failed_demand_count == before.failed_demand_count + 1
        assert after.ready_at_demand_count == before.ready_at_demand_count
        assert after.blocked_at_demand_count == before.blocked_at_demand_count
        assert after.cancelled_demand_count == before.cancelled_demand_count
        assert after.stage_metrics["join"].count == 2
        assert after.stage_metrics["sort"].count == 1

        records.close()
        assert telemetry.status() == after
    finally:
        release_second.set()
        records.close()


def test_length_bucket_audit_failure_does_not_change_success() -> None:
    class RaisingSink(AuditSink):
        def __init__(self) -> None:
            self.records: list[dict[str, object]] = []

        def emit(self, event: str, **fields: object) -> None:
            self.records.append({"event": event, **fields})
            if event == "bucket_pool_demand_done":
                raise RuntimeError("audit sink failed")

    sink = RaisingSink()
    records = _length_bucket_records(
        [1, 2],
        range(2),
        order=LengthBucketOrder(pool_size=2),
        seed=7,
        epoch=3,
    )

    with batching_module._use_audit_sink(sink):
        result = list(records)

    assert [(record.index, record.cost) for record in result] == [(1, 2), (0, 1)]
    demand_events = [
        record
        for record in sink.records
        if record["event"] == "bucket_pool_demand_done"
    ]
    assert len(demand_events) == 1
    assert demand_events[0]["status"] == "ready"


def test_length_bucket_audit_failure_preserves_original_bucket_error() -> None:
    sentinel = TimeoutError("producer did not publish the pool")

    class Reader:
        cost_row_required = False

        def wait_for(self, indexes, *, timeout=None):
            del indexes, timeout
            raise sentinel

        def _wait_for_cancelable(self, indexes, *, timeout=None, cancel_event=None):
            del cancel_event
            return self.wait_for(indexes, timeout=timeout)

        def get(self, index: int, *, timeout=None) -> int:
            del index, timeout
            raise AssertionError("get should not run after wait_for fails")

    class RaisingSink(AuditSink):
        def __init__(self) -> None:
            self.records: list[dict[str, object]] = []

        def emit(self, event: str, **fields: object) -> None:
            self.records.append({"event": event, **fields})
            if event == "bucket_pool_demand_done":
                raise RuntimeError("audit sink failed")

    sink = RaisingSink()
    telemetry = LengthBucketTelemetry()
    records = _length_bucket_records(
        _CallableCosts(_CostRowDataset([0, 1]), Reader()),
        range(2),
        order=LengthBucketOrder(pool_size=2),
        seed=7,
        epoch=3,
        telemetry=telemetry,
    )

    with batching_module._use_audit_sink(sink):
        with pytest.raises(CostBucketError) as raised:
            next(records)

    assert raised.value.cause is sentinel
    after = telemetry.status()
    records.close()
    assert telemetry.status() == after
    demand_events = [
        record
        for record in sink.records
        if record["event"] == "bucket_pool_demand_done"
    ]
    assert len(demand_events) == 1
    assert demand_events[0]["status"] == "error"
    assert demand_events[0]["ready_at_demand"] is False
    assert demand_events[0]["blocked_at_demand"] is False
    assert demand_events[0]["failed_at_demand"] is True
    assert demand_events[0]["cancelled_at_demand"] is False
    assert demand_events[0]["blocks_train_loop"] is False


def test_length_bucket_cancelled_future_has_distinct_demand_outcome() -> None:
    class Reader:
        cost_row_required = False

        def wait_for(self, indexes, *, timeout=None):
            del indexes, timeout
            raise CostProducerCancelled("producer stopped")

        def _wait_for_cancelable(self, indexes, *, timeout=None, cancel_event=None):
            del cancel_event
            return self.wait_for(indexes, timeout=timeout)

        def get(self, index: int, *, timeout=None) -> int:
            del index, timeout
            raise AssertionError("get should not run after cancellation")

    sink = _RecordingAuditSink()
    telemetry = LengthBucketTelemetry()
    records = _length_bucket_records(
        _CallableCosts(_CostRowDataset([0, 1]), Reader()),
        range(2),
        order=LengthBucketOrder(pool_size=2),
        seed=7,
        epoch=3,
        telemetry=telemetry,
    )

    with batching_module._use_audit_sink(sink):
        with pytest.raises(CostProducerCancelled, match="producer stopped"):
            next(records)
    records.close()

    status = telemetry.status()
    assert status.demand_count == 1
    assert status.ready_at_demand_count == 0
    assert status.blocked_at_demand_count == 0
    assert status.failed_demand_count == 0
    assert status.cancelled_demand_count == 1
    demand_event = next(
        record
        for record in sink.records
        if record["event"] == "bucket_pool_demand_done"
    )
    assert demand_event["status"] == "cancelled"
    assert demand_event["ready_at_demand"] is False
    assert demand_event["blocked_at_demand"] is False
    assert demand_event["failed_at_demand"] is False
    assert demand_event["cancelled_at_demand"] is True
    assert demand_event["blocks_train_loop"] is False


def test_length_bucket_error_and_demand_audit_share_pool_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = TimeoutError("producer did not publish the pool")
    diagnostics: list[dict[str, object]] = []

    class Reader:
        cost_row_required = False

        def wait_for(self, indexes, *, timeout=None):
            del indexes, timeout
            raise sentinel

        def _wait_for_cancelable(self, indexes, *, timeout=None, cancel_event=None):
            del cancel_event
            return self.wait_for(indexes, timeout=timeout)

        def get(self, index: int, *, timeout=None) -> int:
            del index, timeout
            raise AssertionError("get should not run after wait_for fails")

    def record_diagnostic(writer, message, *, event, fields) -> None:
        del writer, message
        diagnostics.append({"event": event, **fields})

    monkeypatch.setattr(
        batching_module,
        "_write_cost_diagnostic",
        record_diagnostic,
    )
    sink = _RecordingAuditSink()
    records = _length_bucket_records(
        _CallableCosts(_CostRowDataset([0, 1]), Reader()),
        range(2),
        order=LengthBucketOrder(pool_size=2),
        seed=7,
        epoch=3,
    )

    with batching_module._use_audit_sink(sink):
        with pytest.raises(CostBucketError) as raised:
            next(records)
    records.close()

    error_diagnostic = next(
        record for record in diagnostics if record["event"] == "cost_bucket_error"
    )
    demand_event = next(
        record
        for record in sink.records
        if record["event"] == "bucket_pool_demand_done"
    )
    assert error_diagnostic["pool_id"] == raised.value.pool_id
    assert demand_event["pool_id"] == raised.value.pool_id
    assert "/stream=0/pool=0/config=v1:size=2:shuffle_ties=1:prefetch=1" in str(
        raised.value.pool_id
    )


def test_length_bucket_status_is_asdict_compatible() -> None:
    telemetry = LengthBucketTelemetry()
    telemetry._record_stage("join", 0.25)

    payload = asdict(telemetry.status())

    assert payload["stage_metrics"]["join"] == {
        "count": 1,
        "total_seconds": 0.25,
        "last_seconds": 0.25,
    }


def test_length_bucket_slow_warnings_are_throttled_and_scoped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diagnostics: list[dict[str, object]] = []

    class Source:
        warn_after = 0.01

    def record_diagnostic(writer, message, *, event, fields) -> None:
        del writer, message
        diagnostics.append({"event": event, **fields})

    monkeypatch.setattr(
        batching_module,
        "_write_cost_diagnostic",
        record_diagnostic,
    )
    costs = _CallableCosts(_CostRowDataset([]), Source())
    telemetry = LengthBucketTelemetry()
    for _ in range(2):
        batching_module._report_bucket_stage_slow(
            costs,
            telemetry=telemetry,
            pool_id="pool-0",
            epoch=3,
            pool_number=0,
            indexes=(0,),
            stage="join",
            elapsed=0.02,
        )
        batching_module._report_bucket_stage_slow(
            costs,
            telemetry=telemetry,
            pool_id="pool-0",
            epoch=3,
            pool_number=0,
            indexes=(0,),
            stage="sort",
            elapsed=0.02,
        )
        batching_module._report_bucket_demand_slow(
            costs,
            telemetry=telemetry,
            pool_id="pool-0",
            epoch=3,
            pool_number=0,
            elapsed=0.02,
        )
    batching_module._report_bucket_demand_slow(
        costs,
        telemetry=telemetry,
        pool_id="pool-1",
        epoch=4,
        pool_number=1,
        elapsed=0.02,
    )

    assert [record["event"] for record in diagnostics] == [
        "bucket_stage_slow",
        "bucket_stage_slow",
        "bucket_demand_slow",
        "bucket_demand_slow",
    ]
    assert diagnostics[0]["execution_scope"] == "background"
    assert diagnostics[0]["blocks_train_loop"] is False
    assert diagnostics[2]["execution_scope"] == "foreground"
    assert diagnostics[2]["blocks_train_loop"] is True


def test_length_bucket_diagnostics_bound_large_index_preview(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diagnostics: list[dict[str, object]] = []

    def record_diagnostic(writer, message, *, event, fields) -> None:
        del writer, message
        diagnostics.append({"event": event, **fields})

    monkeypatch.setattr(
        batching_module,
        "_write_cost_diagnostic",
        record_diagnostic,
    )

    class Source:
        warn_after = 0.01

    costs = _CallableCosts(_CostRowDataset([]), Source())
    indexes = tuple(range(_MAX_BUCKET_INDEX_PREVIEW * 4))
    batching_module._report_bucket_stage_slow(
        costs,
        telemetry=LengthBucketTelemetry(),
        pool_id="large-pool",
        epoch=1,
        pool_number=0,
        indexes=indexes,
        stage="join",
        elapsed=0.02,
    )

    diagnostic = diagnostics[0]
    assert diagnostic["indexes"] == indexes[:_MAX_BUCKET_INDEX_PREVIEW]
    assert diagnostic["index_count"] == len(indexes)
    assert diagnostic["indexes_truncated"] is True


def test_length_bucket_logs_bounded_pool_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diagnostics: list[dict[str, object]] = []

    def record_diagnostic(writer, message, *, event, fields) -> None:
        del writer, message
        diagnostics.append({"event": event, **fields})

    monkeypatch.setattr(
        batching_module,
        "_write_cost_diagnostic",
        record_diagnostic,
    )

    records = tuple(
        _length_bucket_records(
            None,
            range(6),
            order=LengthBucketOrder(
                pool_size=2,
                shuffle_ties=False,
                prefetch_pools=1,
            ),
            seed=3,
            epoch=2,
        )
    )

    assert len(records) == 6
    configs = [
        record
        for record in diagnostics
        if record["event"] == "cost_bucket_buffer_config"
    ]
    assert len(configs) == 1
    assert configs[0]["pool_size"] == 2
    assert configs[0]["prefetched_pool_limit"] == 2
    assert configs[0]["resident_pool_entry_reference_upper_bound"] == 8
    assert configs[0]["retention_bounded"] is True


def test_length_bucket_pool_ids_are_unique_across_loader_iterations() -> None:
    sink = _RecordingAuditSink()
    loader = (
        _dataset([0, 1, 2, 3])
        .loading("cost_aware")
        .costs([1, 2, 3, 4], max_batch_memory=10)
        .batching(
            planning_window=1,
            max_batch_samples=1,
            length_bucket=LengthBucketOrder(
                pool_size=2,
                shuffle_ties=False,
                prefetch_pools=1,
            ),
        )
        .runtime(audit_sink=sink)
        .build()
    )

    list(loader.batch_sampler)
    list(loader.batch_sampler)

    pool_ids = [
        record["pool_id"]
        for record in sink.records
        if record["event"] == "bucket_pool_demand_done"
    ]
    assert len(pool_ids) == 4
    for record in sink.records:
        if record["event"] == "bucket_pool_demand_done":
            assert record["execution_scope"] == "background"
            assert record["blocks_train_loop"] is False
    assert len(set(pool_ids)) == len(pool_ids)
    assert any("/iteration=0/" in str(pool_id) for pool_id in pool_ids)
    assert any("/iteration=1/" in str(pool_id) for pool_id in pool_ids)


def test_length_bucket_pool_ids_are_unique_across_sibling_loaders() -> None:
    sink = _RecordingAuditSink()
    order = LengthBucketOrder(pool_size=2, shuffle_ties=False, prefetch_pools=1)

    def build_loader():
        return (
            _dataset([0, 1, 2, 3])
            .loading("cost_aware")
            .costs([1, 2, 3, 4], max_batch_memory=10)
            .batching(
                planning_window=1,
                max_batch_samples=1,
                length_bucket=order,
            )
            .runtime(audit_sink=sink)
            .build()
        )

    first_loader = build_loader()
    second_loader = build_loader()
    list(first_loader.batch_sampler)
    list(second_loader.batch_sampler)

    pool_ids = [
        str(record["pool_id"])
        for record in sink.records
        if record["event"] == "bucket_pool_demand_done"
    ]
    consumer_ids = {
        pool_id.split("/consumer=", 1)[1].split("/", 1)[0] for pool_id in pool_ids
    }
    assert len(pool_ids) == 4
    assert len(set(pool_ids)) == len(pool_ids)
    assert len(consumer_ids) == 2


def test_length_bucket_telemetry_is_loader_local_and_public() -> None:
    order = LengthBucketOrder(pool_size=2, prefetch_pools=1)
    first_plan = (
        _dataset([0, 1, 2, 3])
        .loading("cost_aware")
        .costs([1, 2, 3, 4], max_batch_memory=10)
        .batching(length_bucket=order)
    )
    first_loader = first_plan.build()
    second_loader = (
        _dataset([0, 1, 2, 3])
        .loading("cost_aware")
        .costs([1, 2, 3, 4], max_batch_memory=10)
        .batching(length_bucket=order)
        .build()
    )

    list(first_loader.batch_sampler)

    first_status = first_loader.length_bucket_status()
    second_status = second_loader.length_bucket_status()
    assert isinstance(first_status, LengthBucketStatus)
    assert isinstance(second_status, LengthBucketStatus)
    assert first_status.demand_count == 2
    assert second_status.demand_count == 0
    assert first_plan.effective_config()["length_bucket_telemetry"] == "loader_local"


def test_injected_length_bucket_telemetry_matches_loader_status() -> None:
    telemetry = LengthBucketTelemetry()
    plan = (
        _dataset([0, 1])
        .loading("cost_aware")
        .costs([1, 2], max_batch_memory=10)
        .batching(
            length_bucket=LengthBucketOrder(pool_size=2),
            length_bucket_telemetry=telemetry,
        )
    )
    loader = plan.build()

    list(loader.batch_sampler)

    assert loader.length_bucket_status() == telemetry.status()
    assert plan.effective_config()["length_bucket_telemetry"] == "injected"


def test_length_bucket_telemetry_requires_bucket_order() -> None:
    with pytest.raises(ValueError, match="telemetry requires length_bucket"):
        (
            _dataset([0])
            .loading("cost_aware")
            .costs([1], max_batch_memory=1)
            .batching(length_bucket_telemetry=LengthBucketTelemetry())
        )


def test_cost_reader_wait_for_cancel_event_interrupts_large_poll_interval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bucket cancellation hook must wake a reader condition wait promptly."""

    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    callback_started = threading.Event()
    release = threading.Event()

    def cost_row(index: int) -> int:
        del index
        callback_started.set()
        assert release.wait(timeout=2.0)
        return 7

    producer = CostProducer(
        manifest,
        lambda row: row,
        lambda index: f"sample-{index}",
        cost_row,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        wait_timeout=5.0,
        poll_interval=5.0,
    ).start()
    reader = producer.reader()
    wait_entered = threading.Event()
    original_wait_once = reader._wait_once

    def wrapped_wait_once(*args: object, **kwargs: object) -> None:
        wait_entered.set()
        original_wait_once(*args, **kwargs)

    monkeypatch.setattr(reader, "_wait_once", wrapped_wait_once)
    cancel_event = threading.Event()
    outcome: list[BaseException] = []

    def wait_for_cost() -> None:
        try:
            reader.wait_for((0,), timeout=5.0, cancel_event=cancel_event)
        except BaseException as error:
            outcome.append(error)

    waiter = threading.Thread(target=wait_for_cost)
    waiter.start()
    try:
        assert callback_started.wait(timeout=1.0)
        assert wait_entered.wait(timeout=1.0)
        started = time.monotonic()
        cancel_event.set()
        waiter.join(timeout=0.5)
        elapsed = time.monotonic() - started
        assert not waiter.is_alive()
        assert elapsed < 0.5
        assert len(outcome) == 1
        assert isinstance(outcome[0], CostProducerCancelled)
    finally:
        release.set()
        waiter.join(timeout=1.0)
        producer.close(drain=False)
        manifest.close()


def test_cost_reader_close_wakes_active_wait_without_cancelling_producer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closing a view interrupts its wait but leaves the producer running."""

    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    callback_started = threading.Event()
    release = threading.Event()

    def cost_row(index: int) -> int:
        del index
        callback_started.set()
        assert release.wait(timeout=2.0)
        return 7

    producer = CostProducer(
        manifest,
        lambda row: row,
        lambda index: f"sample-{index}",
        cost_row,
        scope=LocalShardScope((0,), rank_id=0, world_size=1),
        wait_timeout=5.0,
        poll_interval=5.0,
    ).start()
    reader = producer.reader()
    wait_entered = threading.Event()
    original_wait_once = reader._wait_once

    def wrapped_wait_once(*args: object, **kwargs: object) -> None:
        wait_entered.set()
        original_wait_once(*args, **kwargs)

    monkeypatch.setattr(reader, "_wait_once", wrapped_wait_once)
    outcome: list[BaseException] = []

    def get_cost() -> None:
        try:
            reader.get(0, timeout=5.0)
        except BaseException as error:
            outcome.append(error)

    waiter = threading.Thread(target=get_cost)
    waiter.start()
    try:
        assert callback_started.wait(timeout=1.0)
        assert wait_entered.wait(timeout=1.0)
        started = time.monotonic()
        reader.close()
        waiter.join(timeout=0.5)
        elapsed = time.monotonic() - started
        assert not waiter.is_alive()
        assert elapsed < 0.5
        assert len(outcome) == 1
        assert isinstance(outcome[0], RuntimeError)
        assert "CostReader is closed" in str(outcome[0])
        assert producer.status().phase is CostProducerPhase.RUNNING
        assert not producer.status().cancel_requested
    finally:
        release.set()
        waiter.join(timeout=1.0)
        producer.close(drain=False)
        manifest.close()


def test_length_bucket_close_cancels_pool_without_closing_shared_producer(
    tmp_path: Path,
) -> None:
    """Closing a bucket stream only stops bucket work, never its producer."""

    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    callback_started = threading.Event()
    release = threading.Event()

    def cost_row(index: int) -> int:
        if index == 2:
            callback_started.set()
            assert release.wait(timeout=2.0)
        return index + 1

    producer = CostProducer(
        manifest,
        lambda row: row,
        lambda index: f"sample-{index}",
        cost_row,
        scope=LocalShardScope((0, 1, 2, 3), rank_id=0, world_size=1),
        publish_batch_size=2,
        wait_timeout=5.0,
        poll_interval=5.0,
    ).start()
    reader = producer.reader()
    costs = _CallableCosts(_CostRowDataset([0, 1, 2, 3]), reader)
    records = _length_bucket_records(
        costs,
        range(4),
        order=LengthBucketOrder(pool_size=2, prefetch_pools=1),
        seed=7,
        epoch=3,
    )
    try:
        assert next(records).index in {0, 1}
        assert callback_started.wait(timeout=1.0)
        started = time.monotonic()
        records.close()
        elapsed = time.monotonic() - started
        assert elapsed < 0.5
        # The bucket owns only its executor and cancellation event.  The
        # reader and producer remain usable until the orchestrator closes them.
        assert reader.get(0, timeout=0.5) == 1
        assert producer.status().phase is CostProducerPhase.RUNNING
        assert not any(
            thread.name.startswith("anydataset-length-bucket")
            for thread in threading.enumerate()
        )
    finally:
        release.set()
        assert producer.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
        producer.close(drain=False)
        manifest.close()


def test_callable_costs_remain_lazy_with_bounded_planning() -> None:
    dataset = _CostRowDataset([1] * 100)
    loader = (
        dataset.loading("cost_aware")
        .costs(lambda row: row["cost"], max_batch_memory=1)
        .batching(max_batch_samples=1)
        .build()
    )

    assert next(iter(loader.batch_sampler)) == [0]
    assert dataset.cost_rows == list(range(len(dataset.cost_rows)))
    assert 1 <= len(dataset.cost_rows) <= 4


def test_map_style_shuffle_keeps_rank_local_ownership_across_epochs() -> None:
    dataset = _IndexDataset(list(range(10)))
    shuffled = [
        index
        for group in dataset._shuffle(
            shuffle=True,
            seed=7,
            epoch=3,
            num_replicas=1,
            rank=0,
        )
        for index in group
    ]

    rank_indexes = [
        [
            index
            for group in dataset._shuffle(
                shuffle=True,
                seed=7,
                epoch=3,
                num_replicas=3,
                rank=rank,
            )
            for index in group
        ]
        for rank in range(3)
    ]

    assert set(rank_indexes[0]).isdisjoint(rank_indexes[1])
    assert set(rank_indexes[1]).isdisjoint(rank_indexes[2])
    assert {
        index
        for rank_indexes_for_rank in rank_indexes
        for index in rank_indexes_for_rank
    } == set(shuffled)

    next_epoch = [
        {
            index
            for group in dataset._shuffle(
                shuffle=True,
                seed=7,
                epoch=4,
                num_replicas=3,
                rank=rank,
            )
            for index in group
        }
        for rank in range(3)
    ]
    assert next_epoch == [set(values) for values in rank_indexes]


def test_cost_dataloader_uses_rank_environment() -> None:
    from anydataset.dataset.batching import _BatchSampler

    dataset = _GroupedDataset()
    sampler = _BatchSampler(
        dataset,
        costs=None,
        max_batch_memory=1,
        sampler=None,
        shuffle=False,
        seed=0,
        epoch=0,
    )
    with mock.patch.dict("os.environ", {"WORLD_SIZE": "2", "RANK": "1"}):
        list(sampler._dataset_index_groups())

    assert dataset.calls == [(False, 0, 0, 2, 1)]


def test_cost_planning_is_lazy() -> None:
    measured: list[int] = []
    costs = _MeasuredCosts([1] * 100, measured)
    loader = (
        _dataset([1] * 100)
        .loading("cost_aware")
        .costs(costs, max_batch_memory=1)
        .batching(max_batch_samples=1, planning_window=4)
        .runtime(collate_fn=list)
        .build()
    )

    first = next(iter(loader))

    assert first == [1]
    assert measured == list(range(len(measured)))
    assert 1 <= len(measured) <= 4


def test_batch_sampler_close_closes_owned_synchronized_planner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed = False
    sampler = batching_module._BatchSampler(
        _dataset([0, 1]),
        costs=None,
        max_batch_memory=1,
        sampler=None,
        shuffle=False,
        seed=0,
        epoch=0,
    )

    def plans(*, iteration: int):
        nonlocal closed
        assert iteration == 0
        try:
            yield _Plan(records=(_Record(index=0, cost=1),), cost=1)
            yield _Plan(records=(_Record(index=1, cost=1),), cost=1)
        finally:
            closed = True

    monkeypatch.setattr(sampler, "_iter_plans", plans)
    iterator = iter(sampler)

    assert next(iterator) == [0]
    assert closed is False

    iterator.close()

    assert closed is True


def test_close_planner_iterator_returns_cleanup_failure() -> None:
    class FailingIterator:
        def close(self) -> None:
            raise RuntimeError("close failed")

    error = batching_module._close_planner_iterator(FailingIterator())  # type: ignore[arg-type]

    assert isinstance(error, RuntimeError)
    assert str(error) == "close failed"


def test_batch_sampler_close_cancels_nested_bucket_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    callback_started = threading.Event()
    release = threading.Event()

    def cost_row(index: int) -> int:
        if index == 2:
            callback_started.set()
            assert release.wait(timeout=2.0)
        return index + 1

    producer = CostProducer(
        manifest,
        lambda row: row,
        lambda index: f"sample-{index}",
        cost_row,
        scope=LocalShardScope((0, 1, 2, 3), rank_id=0, world_size=1),
        publish_batch_size=2,
        wait_timeout=5.0,
        poll_interval=5.0,
    ).start()
    reader = producer.reader()
    bucket_wait_entered = threading.Event()
    original_wait_once = reader._wait_once

    def observe_wait(*args: object, **kwargs: object) -> None:
        if kwargs.get("cancel_event") is not None:
            bucket_wait_entered.set()
        original_wait_once(*args, **kwargs)

    monkeypatch.setattr(reader, "_wait_once", observe_wait)
    sampler = batching_module._BatchSampler(
        _CostRowDataset([0, 1, 2, 3]),
        costs=reader,
        max_batch_memory=10,
        sampler=None,
        shuffle=False,
        seed=7,
        epoch=3,
        planning_window=1,
        max_batch_samples=1,
        length_bucket=LengthBucketOrder(pool_size=2, prefetch_pools=1),
    )
    iterator = iter(sampler)
    try:
        assert next(iterator) in ([0], [1])
        assert callback_started.wait(timeout=1.0)
        assert bucket_wait_entered.wait(timeout=1.0)

        started = time.monotonic()
        iterator.close()

        assert time.monotonic() - started < 0.5
        assert not any(
            thread.name.startswith("anydataset-length-bucket")
            for thread in threading.enumerate()
        )
        assert reader.get(0, timeout=0.5) == 1
        assert producer.status().phase is CostProducerPhase.RUNNING
    finally:
        release.set()
        iterator.close()
        assert producer.wait(timeout=2.0).phase is CostProducerPhase.COMPLETED
        producer.close(drain=False)
        manifest.close()


def test_bucket_planner_selects_sorted_length_window() -> None:
    loader = (
        _dataset([100, 1, 100, 1, 100, 1])
        .loading("cost_aware")
        .costs([100, 1, 100, 1, 100, 1], max_batch_memory=201)
        .batching(planning_window=6)
        .runtime(collate_fn=list)
        .build()
    )

    assert next(iter(loader)) == [100, 100]


def test_length_bucket_reorders_a_bounded_pool_before_planning() -> None:
    costs = [1, 100, 1, 100, 1, 100, 1, 100]
    baseline = (
        _dataset(list(range(len(costs))))
        .loading("cost_aware")
        .costs(costs, max_batch_memory=200)
        .batching(
            cost_aggregation="padded_max",
            planning_window=4,
            max_batch_samples=2,
            max_padding_ratio=0.0,
        )
        .build()
    )
    loader = (
        _dataset(list(range(len(costs))))
        .loading("cost_aware")
        .costs(costs, max_batch_memory=200)
        .batching(
            cost_aggregation="padded_max",
            planning_window=4,
            max_batch_samples=2,
            max_padding_ratio=0.0,
            length_bucket=LengthBucketOrder(
                pool_size=8,
                shuffle_ties=False,
            ),
        )
        .build()
    )

    batches = list(loader.batch_sampler)

    assert next(iter(baseline.batch_sampler)) == [1, 3]
    assert batches == [[1, 3], [5, 7], [0, 2], [4, 6]]
    assert all(len({costs[index] for index in batch}) == 1 for batch in batches)


def test_length_bucket_sync_reads_only_the_first_pool_for_first_batch() -> None:
    dataset = _CostRowDataset(list(range(1, 101)))
    measured: list[int] = []
    costs = _MeasuredCosts(dataset.rows, measured)
    loader = (
        dataset.loading("cost_aware")
        .costs(costs, max_batch_memory=100)
        .batching(
            planning_window=1,
            max_batch_samples=1,
            length_bucket=LengthBucketOrder(
                pool_size=4,
                shuffle_ties=False,
            ),
        )
        .build()
    )

    iterator = iter(loader.batch_sampler)
    assert next(iterator) == [3]
    assert measured == list(range(len(measured)))
    assert 4 <= len(measured) <= 8
    assert dataset.cost_rows == []
    iterator.close()


def test_length_bucket_real_reader_first_batch_is_bounded_and_consumer_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class TrackingSampler:
        def __init__(self, sample_count: int) -> None:
            self.sample_count = sample_count
            self.consumed: list[int] = []

        def __iter__(self):
            for index in range(self.sample_count):
                self.consumed.append(index)
                yield index

    sample_count = 100
    dataset = _CostRowDataset(list(range(sample_count)))
    sampler = TrackingSampler(sample_count)
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    producer_rows: list[int] = []
    cost_fn_threads: list[str] = []
    next_row_entered = Event()
    release_producer = Event()

    def producer_cost_row(index: int) -> int:
        producer_rows.append(index)
        if index == 4:
            next_row_entered.set()
            assert release_producer.wait(timeout=5.0)
        return index

    def producer_cost_fn(row: int) -> int:
        cost_fn_threads.append(threading.current_thread().name)
        return row + 1

    producer = CostProducer(
        manifest,
        producer_cost_fn,
        lambda index: f"sample-{index}",
        producer_cost_row,
        scope=LocalShardScope(range(sample_count), rank_id=0, world_size=1),
        publish_batch_size=4,
        wait_timeout=1.0,
        poll_interval=0.001,
    ).start()
    reader = producer.reader()
    completed_waits: list[tuple[int, ...]] = []
    original_wait = reader._wait_for_cancelable

    def record_wait(
        indexes,
        *,
        timeout=None,
        cancel_event,
    ) -> dict[int, int]:
        values = tuple(indexes)
        published = original_wait(
            values,
            timeout=timeout,
            cancel_event=cancel_event,
        )
        completed_waits.append(values)
        return published

    monkeypatch.setattr(reader, "_wait_for_cancelable", record_wait)
    assert next_row_entered.wait(timeout=1.0)
    before = producer.status()
    loader = (
        dataset.loading("cost_aware")
        .costs(reader, max_batch_memory=100)
        .batching(
            sampler=sampler,
            planning_window=1,
            max_batch_samples=1,
            length_bucket=LengthBucketOrder(
                pool_size=4,
                shuffle_ties=False,
                prefetch_pools=1,
            ),
        )
        .build()
    )
    iterator = iter(loader.batch_sampler)

    try:
        assert next(iterator) == [3]
        after = producer.status()
        assert completed_waits == [(0, 1, 2, 3)]
        # One asynchronous sibling pool may be queued, but the sampler never
        # scans the remaining local shard to produce the first batch.
        assert sampler.consumed == list(range(8))
        assert before.processed_count == after.processed_count == 4
        assert before.current_index == after.current_index == 4
        assert producer_rows == [0, 1, 2, 3, 4]
        assert cost_fn_threads == ["anydataset-cost-producer"] * 4
        assert dataset.cost_rows == []
    finally:
        iterator.close()
        release_producer.set()
        producer.close(drain=False)
        manifest.close()


def test_length_bucket_real_reader_unpublished_pool_fails_within_deadline(
    tmp_path: Path,
) -> None:
    class TrackingSampler:
        def __init__(self, sample_count: int) -> None:
            self.sample_count = sample_count
            self.consumed: list[int] = []

        def __iter__(self):
            for index in range(self.sample_count):
                self.consumed.append(index)
                yield index

    sample_count = 100
    dataset = _CostRowDataset(list(range(sample_count)))
    sampler = TrackingSampler(sample_count)
    manifest = CostManifest(tmp_path / "costs", CostContext("v1"), rank=0)
    producer_rows: list[int] = []
    cost_fn_calls: list[int] = []
    first_row_entered = Event()
    release_producer = Event()

    def producer_cost_row(index: int) -> int:
        producer_rows.append(index)
        first_row_entered.set()
        assert release_producer.wait(timeout=5.0)
        return index

    producer = CostProducer(
        manifest,
        lambda row: cost_fn_calls.append(row) or row + 1,
        lambda index: f"sample-{index}",
        producer_cost_row,
        scope=LocalShardScope(range(sample_count), rank_id=0, world_size=1),
        wait_timeout=0.05,
        poll_interval=0.001,
    ).start()
    reader = producer.reader()
    assert first_row_entered.wait(timeout=1.0)
    loader = (
        dataset.loading("cost_aware")
        .costs(reader, max_batch_memory=100)
        .batching(
            sampler=sampler,
            planning_window=1,
            max_batch_samples=1,
            length_bucket=LengthBucketOrder(
                pool_size=4,
                shuffle_ties=False,
                prefetch_pools=1,
            ),
        )
        .build()
    )
    started = time.monotonic()

    try:
        with pytest.raises(CostBucketError) as raised:
            next(iter(loader.batch_sampler))
        elapsed = time.monotonic() - started
        error = raised.value
        assert elapsed < 1.0
        assert error.stage == "join"
        assert error.indexes == (0, 1, 2, 3)
        assert isinstance(error.cause, TimeoutError)
        assert error.__cause__ is error.cause
        assert sampler.consumed == list(range(8))
        status = producer.status()
        assert status.processed_count == 0
        assert status.current_index == 0
        assert producer_rows == [0]
        assert cost_fn_calls == []
        assert dataset.cost_rows == []
    finally:
        release_producer.set()
        producer.close(drain=False)
        manifest.close()


def test_length_bucket_prefetch_stays_bounded() -> None:
    dataset = _CostRowDataset(list(range(1, 101)))
    measured: list[int] = []
    costs = _MeasuredCosts(dataset.rows, measured)
    plan = (
        dataset.loading("cost_aware")
        .costs(costs, max_batch_memory=100)
        .batching(
            planning_window=1,
            max_batch_samples=1,
            length_bucket=LengthBucketOrder(
                pool_size=4,
                shuffle_ties=False,
                prefetch_pools=1,
            ),
        )
    )
    iterator = iter(plan.build().batch_sampler)

    assert next(iterator) == [3]
    assert 4 <= len(measured) <= 8
    assert set(measured) <= set(range(8))
    assert dataset.cost_rows == []
    iterator.close()
    assert plan.effective_config()["cost_scan"] == "bounded_length_bucket_pool"
    assert plan.effective_config()["length_bucket"] == {
        "pool_size": 4,
        "shuffle_ties": False,
        "prefetch_pools": 1,
    }
    assert any("asynchronous length bucket" in note for note in plan.explain())


def test_length_bucket_is_always_asynchronous_and_deterministic() -> None:
    costs = [1, 9, 2, 8, 3, 7, 4, 6, 5, 10, 5, 10]
    order = LengthBucketOrder(pool_size=4, shuffle_ties=False)
    assert order.fields() == {
        "pool_size": 4,
        "shuffle_ties": False,
        "prefetch_pools": 1,
    }
    batches = list(
        _dataset(list(range(len(costs))))
        .loading("cost_aware")
        .costs(costs, max_batch_memory=20)
        .batching(
            planning_window=3,
            max_batch_samples=2,
            length_bucket=order,
        )
        .build()
        .batch_sampler
    )
    assert sorted(index for batch in batches for index in batch) == list(
        range(len(costs))
    )


def test_length_bucket_then_ordered_packing_reuses_one_cost_stream() -> None:
    """Length ordering feeds the ordered planner without a second cost source."""

    costs = [4, 1, 3, 2]
    batches = list(
        _dataset(list(range(len(costs))))
        .loading("cost_aware")
        .costs(costs, max_batch_memory=5)
        .batching(
            planning_window=3,
            max_batch_samples=2,
            ordered=True,
            length_bucket=LengthBucketOrder(
                pool_size=4,
                shuffle_ties=False,
                prefetch_pools=1,
            ),
        )
        .build()
        .batch_sampler
    )

    # The bucket emits the one pool as [0, 2, 3, 1] (descending cost). The
    # ordered planner then consumes that arrival order as contiguous prefixes:
    # [0], [2, 3], [1]. No second length/cost stream is materialized.
    assert batches == [[0], [2, 3], [1]]
    assert sorted(index for batch in batches for index in batch) == list(range(4))


def test_length_bucket_preserves_dataset_index_group_boundaries() -> None:
    loader = (
        _GroupedDataset()
        .loading("cost_aware")
        .costs([1, 100, 1, 100], max_batch_memory=150)
        .batching(
            cost_aggregation="padded_max",
            planning_window=4,
            max_batch_samples=2,
            max_padding_ratio=0.0,
            length_bucket=LengthBucketOrder(
                pool_size=4,
                shuffle_ties=False,
            ),
        )
        .build()
    )

    assert list(loader.batch_sampler) == [[1], [0], [3], [2]]


def test_length_bucket_requires_explicit_costs() -> None:
    with pytest.raises(ValueError, match="length_bucket requires explicit costs"):
        (
            _dataset([1])
            .loading()
            .batching(
                batch_size=1,
                length_bucket=LengthBucketOrder(),
            )
            .build()
        )


def test_length_bucket_validates_and_serializes_fields() -> None:
    order = LengthBucketOrder(
        pool_size=32,
        shuffle_ties=False,
        prefetch_pools=2,
    )

    assert order.fields() == {
        "pool_size": 32,
        "shuffle_ties": False,
        "prefetch_pools": 2,
    }
    with pytest.raises(ValueError, match="length_bucket.pool_size"):
        LengthBucketOrder(pool_size=0)


def test_plan_sync_audit_separates_local_planning_from_collective_wait() -> None:
    sink = _RecordingAuditSink()
    timing: dict[str, float] = {}

    def plans():
        assert sink.records == []
        yield 1

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch("anydataset.dataset._ddp.plan_counts", return_value=(1, 1)),
        mock.patch(
            "anydataset.dataset._ddp.perf_counter",
            side_effect=(0.0, 0.4, 0.4, 0.6),
        ),
    ):
        assert list(
            synchronized_plans(
                plans(),
                drop_tail=True,
                mode="epoch",
                plan_window=8,
                audit_name="train",
                audit_sink=sink,
                audit_operation_id="planner:0",
                _timing_out=timing,
            )
        ) == [1]

    assert [record["event"] for record in sink.records] == [
        "plan_sync_start",
        "plan_sync_done",
    ]
    start, done = sink.records
    assert start["operation_id"] == done["operation_id"] == "planner:0:chunk:0"
    assert start["planning_ms"] == pytest.approx(400.0)
    assert done["planning_ms"] == pytest.approx(400.0)
    assert done["plan_sync_ms"] == pytest.approx(200.0)
    assert done["latency_ms"] == pytest.approx(200.0)
    assert done["counts"] == (1, 1)
    assert done["local_count"] == 1
    assert timing["seconds"] == pytest.approx(0.2)


def test_plan_sync_audit_fields_cannot_override_span_context() -> None:
    sink = _RecordingAuditSink()

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch("anydataset.dataset._ddp.plan_counts", return_value=(1, 1)),
    ):
        assert list(
            synchronized_plans(
                (1,),
                drop_tail=True,
                mode="epoch",
                plan_window=8,
                audit_name="train",
                audit_sink=sink,
                audit_fields={
                    "event": "caller-event",
                    "sink": "caller-sink",
                    "execution_scope": "caller-scope",
                    "blocks_train_loop": False,
                    "custom_field": "kept",
                },
            )
        ) == [1]

    assert [record["event"] for record in sink.records] == [
        "plan_sync_start",
        "plan_sync_done",
    ]
    assert all(record["execution_scope"] == "foreground" for record in sink.records)
    assert all(record["blocks_train_loop"] is True for record in sink.records)
    assert all(record["custom_field"] == "kept" for record in sink.records)


@pytest.mark.parametrize(
    ("counts", "drop_tail", "stage", "message"),
    [
        ((1, -1), True, "remote_planning", "remote planning failure"),
        ((1, -2), True, "count_validation", "invalid rank-local plan counts"),
        ((1, 0), True, "rank_balance", "produced zero batches"),
        ((1, 2), False, "rank_balance", "equal rank-local batch counts"),
    ],
)
def test_epoch_plan_sync_validation_failure_emits_error(
    counts: tuple[int, int],
    drop_tail: bool,
    stage: str,
    message: str,
) -> None:
    sink = _RecordingAuditSink()

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch("anydataset.dataset._ddp.plan_counts", return_value=counts),
        pytest.raises(RuntimeError, match=message),
    ):
        list(
            synchronized_plans(
                (1,),
                drop_tail=drop_tail,
                mode="epoch",
                plan_window=8,
                audit_name="train",
                audit_sink=sink,
                audit_operation_id="planner:0",
            )
        )

    assert [record["event"] for record in sink.records] == [
        "plan_sync_start",
        "plan_sync_error",
    ]
    start, error = sink.records
    assert start["operation_id"] == error["operation_id"]
    assert error["stage"] == stage
    assert error["error_type"] == "RuntimeError"
    assert error["counts"] == counts
    assert error["local_count"] == 1
    assert error["latency_ms"] == error["plan_sync_ms"]
    assert "planning_ms" in error


def test_plan_sync_local_planning_failure_emits_only_error() -> None:
    sink = _RecordingAuditSink()

    def plans():
        raise TimeoutError("cost manifest busy")
        yield  # pragma: no cover

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch("anydataset.dataset._ddp.plan_counts", return_value=(-1, 1)),
        pytest.raises(TimeoutError, match="cost manifest busy"),
    ):
        list(
            synchronized_plans(
                plans(),
                drop_tail=True,
                mode="epoch",
                plan_window=8,
                audit_name="train",
                audit_sink=sink,
            )
        )

    assert [record["event"] for record in sink.records] == [
        "plan_sync_start",
        "plan_sync_error",
    ]
    error = sink.records[-1]
    assert error["stage"] == "local_planning"
    assert error["error_type"] == "TimeoutError"
    assert error["error"] == "cost manifest busy"
    assert error["local_count"] == -1
    assert error["counts"] == (-1, 1)


def test_plan_sync_collective_failure_emits_only_error() -> None:
    sink = _RecordingAuditSink()

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch(
            "anydataset.dataset._ddp.plan_counts",
            side_effect=OSError("collective connection closed"),
        ),
        pytest.raises(OSError, match="collective connection closed"),
    ):
        list(
            synchronized_plans(
                (1,),
                drop_tail=True,
                mode="epoch",
                plan_window=8,
                audit_name="train",
                audit_sink=sink,
            )
        )

    assert [record["event"] for record in sink.records] == [
        "plan_sync_start",
        "plan_sync_error",
    ]
    error = sink.records[-1]
    assert error["stage"] == "count_collective"
    assert error["error_type"] == "OSError"
    assert error["counts"] == ()
    assert error["local_count"] == 1


def test_plan_sync_start_sink_failure_is_carried_through_count_collective() -> None:
    """A diagnostic sink cannot make one rank skip the planner rendezvous."""

    sink = _RaisingAuditSink("plan_sync_start")
    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch("anydataset.dataset._ddp.plan_mode_codes", return_value=(0, 0)),
        mock.patch(
            "anydataset.dataset._ddp.plan_counts", return_value=(-1, 1)
        ) as counts,
        pytest.raises(RuntimeError, match="audit sink failed at plan_sync_start"),
    ):
        list(
            synchronized_plans(
                (1,),
                drop_tail=True,
                mode="epoch",
                audit_sink=sink,
            )
        )

    counts.assert_called_once_with(-1, 2)
    assert sink.events == ["plan_sync_start", "plan_sync_error"]


def test_plan_sync_error_sink_failure_does_not_replace_planning_error() -> None:
    sink = _RaisingAuditSink("plan_sync_error")

    def plans():
        raise TimeoutError("cost manifest busy")
        yield  # pragma: no cover

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch("anydataset.dataset._ddp.plan_mode_codes", return_value=(0, 0)),
        mock.patch("anydataset.dataset._ddp.plan_counts", return_value=(-1, 1)),
        pytest.raises(TimeoutError, match="cost manifest busy"),
    ):
        list(
            synchronized_plans(
                plans(),
                drop_tail=True,
                mode="epoch",
                audit_sink=sink,
            )
        )

    assert sink.events == ["plan_sync_start", "plan_sync_error"]


@pytest.mark.parametrize(
    "helper",
    [dataset_ddp.minimum_rank_length, dataset_ddp.broadcast_rank_length],
)
def test_setup_collectives_emit_audited_spans(helper) -> None:
    sink = _RecordingAuditSink()

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch("anydataset.dataset._ddp.dist.get_backend", return_value="gloo"),
    ):
        if helper is dataset_ddp.minimum_rank_length:

            def reduce_min(value: torch.Tensor, *, op: object) -> None:
                assert op == dataset_ddp.dist.ReduceOp.MIN
                value.fill_(3)

            with mock.patch(
                "anydataset.dataset._ddp.dist.all_reduce", side_effect=reduce_min
            ):
                result = helper(
                    7,
                    audit_name="live-loader",
                    audit_sink=sink,
                    audit_operation_id="setup:length",
                )
        else:

            def broadcast(value: torch.Tensor, *, src: int) -> None:
                assert src == 0
                value.fill_(3)

            with mock.patch(
                "anydataset.dataset._ddp.dist.broadcast", side_effect=broadcast
            ):
                result = helper(
                    7,
                    audit_name="live-loader",
                    audit_sink=sink,
                    audit_operation_id="setup:length",
                )

    assert result == 3
    assert [record["event"] for record in sink.records] == [
        "collective_start",
        "collective_done",
    ]
    start, done = sink.records
    assert start["collective"] == done["collective"]
    assert start["operation_id"] == done["operation_id"] == "setup:length"
    assert start["source"].startswith("anydataset.dataset._ddp.")
    assert done["execution_scope"] == "foreground"
    assert done["blocks_train_loop"] is True


@pytest.mark.parametrize("failing_event", ["collective_start", "collective_done"])
def test_setup_collective_audit_failure_does_not_skip_collective(
    failing_event: str,
) -> None:
    """A diagnostic failure cannot change whether a setup collective runs."""

    sink = _RaisingAuditSink(failing_event)

    def reduce_min(value: torch.Tensor, *, op: object) -> None:
        assert op == dataset_ddp.dist.ReduceOp.MIN
        value.fill_(3)

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch("anydataset.dataset._ddp.dist.get_backend", return_value="gloo"),
        mock.patch(
            "anydataset.dataset._ddp.dist.all_reduce", side_effect=reduce_min
        ) as collective,
    ):
        assert dataset_ddp.minimum_rank_length(7, audit_sink=sink) == 3

    collective.assert_called_once()
    assert failing_event in sink.events


def test_synchronized_flag_audit_error_and_flush_failures_preserve_local_error() -> (
    None
):
    """Error diagnostics cannot mask a failure after ranks rendezvous."""

    sink = _RaisingAuditSink("collective_error", fail_flush=True)

    def fail_readiness() -> bool:
        raise TimeoutError("cost readiness timed out")

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch(
            "anydataset.dataset._ddp.plan_counts", return_value=(-1, 1)
        ) as collective,
        pytest.raises(TimeoutError, match="cost readiness timed out"),
    ):
        dataset_ddp.synchronized_flag(
            fail_readiness,
            context="cost readiness",
            audit_sink=sink,
        )

    collective.assert_called_once_with(-1, 2)
    assert sink.events == [
        "collective_start",
        "collective_start",
        "collective_done",
        "collective_error",
    ]
    assert sink.flush_calls == 1


@pytest.mark.parametrize("initialized", [False, True])
@pytest.mark.parametrize(
    ("helper", "collective"),
    [
        (dataset_ddp.minimum_rank_length, "anydataset.minimum_rank_length"),
        (dataset_ddp.broadcast_rank_length, "anydataset.broadcast_rank_length"),
    ],
)
def test_setup_length_helpers_audit_local_paths(
    helper,
    collective: str,
    initialized: bool,
) -> None:
    sink = _RecordingAuditSink()

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch(
            "anydataset.dataset._ddp.dist.is_initialized",
            return_value=initialized,
        ),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=1),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
    ):
        result = helper(
            7,
            audit_name="probe-loader",
            audit_sink=sink,
            audit_operation_id="setup:local-length",
        )

    assert result == 7
    assert [record["event"] for record in sink.records] == [
        "collective_start",
        "collective_done",
    ]
    start, done = sink.records
    assert start["collective"] == done["collective"] == collective
    assert start["operation_id"] == done["operation_id"] == "setup:local-length"
    assert start["dataloader"] == done["dataloader"] == "probe-loader"
    assert start["distributed"] is done["distributed"] is False
    assert start["collective_op"] == done["collective_op"] == "local"
    assert start["world_size"] == done["world_size"] == 1


@pytest.mark.parametrize("initialized", [False, True])
def test_synchronized_flag_audits_local_error(initialized: bool) -> None:
    sink = _RecordingAuditSink()

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch(
            "anydataset.dataset._ddp.dist.is_initialized",
            return_value=initialized,
        ),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=1),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        pytest.raises(TimeoutError, match="probe timed out"),
    ):
        dataset_ddp.synchronized_flag(
            lambda: (_ for _ in ()).throw(TimeoutError("probe timed out")),
            context="cost readiness",
            audit_name="probe-loader",
            audit_sink=sink,
            audit_operation_id="setup:local-ready",
        )

    assert [record["event"] for record in sink.records] == [
        "collective_start",
        "collective_error",
    ]
    start, error = sink.records
    assert start["collective"] == error["collective"] == "anydataset.synchronized_flag"
    assert start["operation_id"] == error["operation_id"] == "setup:local-ready"
    assert start["distributed"] is error["distributed"] is False
    assert error["error_type"] == "TimeoutError"
    assert error["error"] == "probe timed out"


def test_setup_collective_audit_fields_cannot_duplicate_owned_fields() -> None:
    sink = _RecordingAuditSink()

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch("anydataset.dataset._ddp.dist.get_backend", return_value="gloo"),
    ):

        def reduce_min(value: torch.Tensor, *, op: object) -> None:
            assert op == dataset_ddp.dist.ReduceOp.MIN
            value.fill_(3)

        with mock.patch(
            "anydataset.dataset._ddp.dist.all_reduce", side_effect=reduce_min
        ):
            assert (
                dataset_ddp.minimum_rank_length(
                    7,
                    audit_name="loader",
                    audit_sink=sink,
                    audit_fields={
                        "name": "caller-name",
                        "operation": "caller-operation",
                        "dataloader": "caller-loader",
                        "local_length": 99,
                        "world_size": 99,
                        "reduce_op": "caller-op",
                    },
                )
                == 3
            )

        with mock.patch("anydataset.dataset._ddp.plan_counts", return_value=(1, 1)):
            assert dataset_ddp.synchronized_flag(
                lambda: True,
                context="cost readiness",
                audit_name="loader",
                audit_sink=sink,
                audit_fields={
                    "name": "caller-name",
                    "operation": "caller-operation",
                    "dataloader": "caller-loader",
                    "context": "caller-context",
                    "local_count": 99,
                    "world_size": 99,
                    "collective_op": "caller-op",
                },
            )

    outer = [
        record
        for record in sink.records
        if record["collective"] == "anydataset.synchronized_flag"
    ]
    inner = [
        record
        for record in sink.records
        if record["collective"] == "anydataset.plan_counts"
    ]
    assert outer[0]["dataloader"] == outer[1]["dataloader"] == "loader"
    assert outer[0]["context"] == outer[1]["context"] == "cost readiness"
    assert inner[0]["local_count"] == inner[1]["local_count"] == 1
    assert inner[0]["collective_op"] == inner[1]["collective_op"] == "all_gather"


def test_synchronized_flag_collective_error_is_terminal() -> None:
    sink = _RecordingAuditSink()

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.plan_counts", return_value=(-1, 1)),
        pytest.raises(TimeoutError, match="manifest busy"),
    ):
        dataset_ddp.synchronized_flag(
            lambda: (_ for _ in ()).throw(TimeoutError("manifest busy")),
            context="cost readiness",
            audit_name="cost-loader",
            audit_sink=sink,
            audit_operation_id="setup:cost-ready",
        )

    # The outer readiness span contains a nested all-gather span.  The local
    # readiness failure is terminal for the outer operation, while the inner
    # collective still completes so healthy ranks cannot be stranded.
    outer = [
        record
        for record in sink.records
        if record["collective"] == "anydataset.synchronized_flag"
    ]
    inner = [
        record
        for record in sink.records
        if record["collective"] == "anydataset.plan_counts"
    ]
    assert [record["event"] for record in outer] == [
        "collective_start",
        "collective_error",
    ]
    assert [record["event"] for record in inner] == [
        "collective_start",
        "collective_done",
    ]
    start, error = outer
    assert start["collective"] == error["collective"] == "anydataset.synchronized_flag"
    assert error["operation_id"] == "setup:cost-ready"
    assert error["error_type"] == "TimeoutError"
    assert error["error"] == "manifest busy"
    assert error["execution_scope"] == "foreground"
    assert error["blocks_train_loop"] is True
    inner_start, inner_done = inner
    assert (
        inner_start["operation_id"]
        == inner_done["operation_id"]
        == "setup:cost-ready:counts"
    )


def test_distributed_planning_runs_count_sync_before_first_yield_only() -> None:
    consumed: list[int] = []

    def plans():
        for index in range(65):
            consumed.append(index)
            yield _Plan(records=(_Record(index=index, cost=1),), cost=1)

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch(
            "anydataset.dataset._ddp.plan_counts",
            return_value=(65, 65),
        ) as collective,
    ):
        synchronized = iter(synchronized_plans(plans(), drop_tail=True, mode="epoch"))

        first = next(synchronized)
        assert consumed == list(range(65))
        collective.assert_called_once_with(65, 2)

        remaining = list(synchronized)
        collective.assert_called_once()

    assert first.records[0].index == 0
    assert [plan.records[0].index for plan in remaining] == list(range(1, 65))


def test_epoch_plan_retention_diagnostic_reports_full_rank_local_materialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diagnostics: list[dict[str, object]] = []

    def capture(_writer, _message, *, event, fields) -> None:
        diagnostics.append({"event": event, **dict(fields)})

    monkeypatch.setattr(dataset_ddp, "_write_plan_retention_diagnostic", capture)

    plans = [
        _Plan(records=(_Record(index=index, cost=1),), cost=1) for index in range(65)
    ]
    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch("anydataset.dataset._ddp.plan_counts", return_value=(65, 65)),
    ):
        assert len(list(synchronized_plans(plans, drop_tail=True, mode="epoch"))) == 65

    assert [record["event"] for record in diagnostics] == [
        "cost_plan_epoch_retention_started",
        "cost_plan_epoch_retention_growth",
        "cost_plan_epoch_retention_finished",
    ]
    assert diagnostics[0]["retained_plan_count"] == 0
    assert diagnostics[1]["retained_plan_count"] == 1
    assert diagnostics[-1]["retained_plan_count"] == 65
    assert diagnostics[-1]["status"] == "ready"
    assert diagnostics[-1]["retention_bounded"] is True
    assert diagnostics[-1]["memory_retention_bounded"] is True
    assert diagnostics[-1]["retention_backend"] == "pickle_framed_sqlite_index"
    assert diagnostics[-1]["spool_bytes"] > 0


def test_epoch_plan_spool_replays_balanced_prefix_without_heap_retention() -> None:
    plans = [
        _Plan(records=(_Record(index=index, cost=cost),), cost=cost)
        for index, cost in enumerate((8, 2, 6, 4))
    ]

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch("anydataset.dataset._ddp.plan_counts", return_value=(4, 4)),
    ):
        result = list(
            synchronized_plans(
                plans,
                drop_tail=True,
                mode="epoch",
                balance_key=lambda plan: plan.cost,
            )
        )

    assert [plan.records[0].index for plan in result] == [1, 3, 2, 0]


def test_epoch_plan_spool_streams_pickle_without_payload_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_buffered_pickle(*_args, **_kwargs):
        raise AssertionError("epoch spool must stream pickle payloads")

    monkeypatch.setattr(dataset_ddp.pickle, "dumps", reject_buffered_pickle)
    monkeypatch.setattr(dataset_ddp.pickle, "loads", reject_buffered_pickle)
    spool = dataset_ddp._EpochPlanSpool()
    try:
        plan = _Plan(records=(_Record(index=3, cost=7),), cost=7)
        spool.append(plan, balance_key=plan.cost)
        spool.finish()

        assert list(spool.iter_prefix(1, balanced=True)) == [plan]
    finally:
        spool.close()


def test_epoch_plan_spool_rejects_oversized_single_frame_before_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dataset_ddp, "_MAX_EPOCH_PLAN_FRAME_BYTES", 32)
    spool = dataset_ddp._EpochPlanSpool()
    try:
        with pytest.raises(ValueError, match="bounded frame limit"):
            spool.append("x" * 1024)

        assert spool.count == 0
        assert spool.bytes_written == 0
    finally:
        spool.close()


def test_epoch_plan_spool_rejects_oversized_balance_key_before_encoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dataset_ddp, "_MAX_EPOCH_PLAN_BALANCE_KEY_BYTES", 1)
    spool = dataset_ddp._EpochPlanSpool()
    try:
        with pytest.raises(ValueError, match="bounded encoding limit"):
            spool.append(1, balance_key=1 << 16)

        assert spool.count == 0
        assert spool.bytes_written == 0
    finally:
        spool.close()


def test_epoch_plan_spool_rejects_unpickleable_plan_through_count_sync() -> None:
    def unpickleable() -> object:
        return lambda: None

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch(
            "anydataset.dataset._ddp.plan_counts", return_value=(-1, 1)
        ) as counts,
        pytest.raises(TypeError, match="requires pickleable plans"),
    ):
        list(synchronized_plans((unpickleable(),), drop_tail=True, mode="epoch"))

    counts.assert_called_once_with(-1, 2)


def test_single_rank_process_group_keeps_planning_lazy() -> None:
    consumed: list[int] = []

    def plans():
        for index in range(10):
            consumed.append(index)
            yield index

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=1),
        mock.patch("anydataset.dataset._ddp.plan_counts") as collective,
    ):
        synchronized = iter(synchronized_plans(plans(), drop_tail=True))

        assert next(synchronized) == 0
        assert consumed == [0]
        collective.assert_not_called()


def test_distributed_window_mode_is_rejected_before_consuming_plans() -> None:
    consumed: list[int] = []

    def plans():
        for index in range(1_000):
            consumed.append(index)
            yield _Plan(records=(_Record(index=index, cost=1),), cost=1)

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        pytest.raises(
            RuntimeError,
            match="window.*requires an explicit planner process group",
        ),
    ):
        list(
            synchronized_plans(
                plans(),
                drop_tail=True,
                mode="window",
                plan_window=8,
            )
        )

    assert consumed == []


def test_distributed_planning_balance_matches_order_statistics() -> None:
    left = [
        _Plan(records=(_Record(index, cost),), cost=cost)
        for index, cost in enumerate([8, 6, 4, 2])
    ]
    right = [
        _Plan(records=(_Record(index, cost),), cost=cost)
        for index, cost in enumerate([2, 4, 6, 8])
    ]

    def synchronize(plans: list[_Plan]) -> list[_Plan]:
        with (
            mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
            mock.patch(
                "anydataset.dataset._ddp.dist.is_initialized", return_value=True
            ),
            mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
            mock.patch(
                "anydataset.dataset._ddp.plan_counts",
                side_effect=lambda local, _world_size: (local, local),
            ),
        ):
            return list(
                synchronized_plans(
                    plans,
                    drop_tail=True,
                    mode="epoch",
                    plan_window=4,
                    balance_key=lambda plan: plan.cost,
                )
            )

    balanced_left = synchronize(left)
    balanced_right = synchronize(right)
    original_spread = max(
        abs(left_plan.cost - right_plan.cost)
        for left_plan, right_plan in zip(left, right)
    )
    balanced_spread = max(
        abs(left_plan.cost - right_plan.cost)
        for left_plan, right_plan in zip(balanced_left, balanced_right)
    )

    assert original_spread == 6
    assert balanced_spread == 0


def test_distributed_planning_balances_after_tail_truncation() -> None:
    plans = [
        _Plan(records=(_Record(index, cost),), cost=cost)
        for index, cost in enumerate([30, 10, 20])
    ]

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch(
            "anydataset.dataset._ddp.plan_counts",
            side_effect=lambda local, _world_size: (local, 2),
        ),
        pytest.warns(RuntimeWarning, match="dropped rank-local final batches"),
    ):
        synchronized = list(
            synchronized_plans(
                plans,
                drop_tail=True,
                mode="epoch",
                plan_window=3,
                balance_key=lambda plan: plan.cost,
            )
        )

    assert [plan.records[0].index for plan in synchronized] == [1, 0]
    assert {plan.records[0].index for plan in synchronized} == {0, 1}


def test_distributed_planning_balance_is_stable_with_multiple_chunks() -> None:
    plans = [
        _Plan(records=(_Record(index, cost),), cost=cost)
        for index, cost in enumerate([2, 1, 2, 3, 1, 3])
    ]

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch(
            "anydataset.dataset._ddp.plan_counts",
            side_effect=lambda local, _world_size: (local, local),
        ),
    ):
        synchronized = list(
            synchronized_plans(
                plans,
                drop_tail=True,
                mode="epoch",
                plan_window=3,
                balance_key=lambda plan: plan.cost,
            )
        )

    assert [plan.records[0].index for plan in synchronized] == [1, 4, 0, 2, 3, 5]


def test_distributed_planning_default_preserves_local_order() -> None:
    plans = [
        _Plan(records=(_Record(index, cost),), cost=cost)
        for index, cost in enumerate([3, 1, 2])
    ]

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch(
            "anydataset.dataset._ddp.plan_counts",
            side_effect=lambda local, _world_size: (local, local),
        ),
    ):
        synchronized = list(
            synchronized_plans(
                plans,
                drop_tail=True,
                mode="epoch",
                plan_window=3,
            )
        )

    assert synchronized == plans


def test_distributed_planning_does_not_balance_without_ddp() -> None:
    plans = [3, 1, 2]
    balance_key = mock.Mock(side_effect=lambda value: value)

    with mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=False):
        synchronized = list(
            synchronized_plans(
                plans,
                drop_tail=True,
                plan_window=3,
                balance_key=balance_key,
            )
        )

    assert synchronized == plans
    balance_key.assert_not_called()


def test_distributed_planning_does_not_balance_single_rank() -> None:
    plans = [3, 1, 2]
    balance_key = mock.Mock(side_effect=lambda value: value)

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=1),
        mock.patch(
            "anydataset.dataset._ddp.plan_counts",
            side_effect=lambda local, _world_size: (local,),
        ),
    ):
        synchronized = list(
            synchronized_plans(
                plans,
                drop_tail=True,
                plan_window=3,
                balance_key=balance_key,
            )
        )

    assert synchronized == plans
    balance_key.assert_not_called()


def test_distributed_planning_fails_fast_on_empty_rank() -> None:
    consumed: list[int] = []

    def plans():
        for index in range(8):
            consumed.append(index)
            yield _Plan(records=(_Record(index=index, cost=1),), cost=1)

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch(
            "anydataset.dataset._ddp.plan_counts",
            return_value=(8, 0),
        ),
        pytest.raises(
            RuntimeError,
            match="rank-local planning produced zero batches",
        ),
    ):
        list(synchronized_plans(plans(), drop_tail=True, plan_window=8, mode="epoch"))

    assert consumed == list(range(8))


def test_distributed_planning_propagates_remote_failure_before_yield() -> None:
    consumed: list[int] = []

    def plans():
        for index in range(8):
            consumed.append(index)
            yield _Plan(records=(_Record(index=index, cost=1),), cost=1)

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch(
            "anydataset.dataset._ddp.plan_counts",
            return_value=(8, -1),
        ),
        pytest.raises(
            RuntimeError,
            match="remote planning failure",
        ),
    ):
        list(synchronized_plans(plans(), drop_tail=True, plan_window=8, mode="epoch"))

    assert consumed == list(range(8))


def test_window_distributed_planning_syncs_local_failure_before_reraising() -> None:
    consumed: list[int] = []

    def plans():
        consumed.append(0)
        raise TimeoutError("cost manifest busy")
        yield  # pragma: no cover

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch(
            "anydataset.dataset._ddp.plan_counts",
            return_value=(-1, 8),
        ) as collective,
        pytest.raises(TimeoutError, match="cost manifest busy"),
    ):
        list(
            synchronized_plans(
                plans(),
                drop_tail=True,
                mode="epoch",
                plan_window=8,
            )
        )

    assert consumed == [0]
    collective.assert_called_once_with(-1, 2)


def test_distributed_planning_rejects_invalid_negative_counts() -> None:
    consumed: list[int] = []

    def plans():
        for index in range(8):
            consumed.append(index)
            yield _Plan(records=(_Record(index=index, cost=1),), cost=1)

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch(
            "anydataset.dataset._ddp.plan_counts",
            return_value=(8, -2),
        ),
        pytest.raises(
            RuntimeError,
            match="invalid rank-local plan counts",
        ),
    ):
        list(synchronized_plans(plans(), drop_tail=True, plan_window=8, mode="epoch"))

    assert consumed == list(range(8))


def test_distributed_planning_rethrows_local_error_after_count_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    consumed: list[int] = []
    diagnostics: list[dict[str, object]] = []

    def capture(_writer, _message, *, event, fields) -> None:
        diagnostics.append({"event": event, **dict(fields)})

    monkeypatch.setattr(dataset_ddp, "_write_plan_retention_diagnostic", capture)

    def plans():
        for index in range(2):
            consumed.append(index)
            yield _Plan(records=(_Record(index=index, cost=1),), cost=1)
        raise ValueError("boom")

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch(
            "anydataset.dataset._ddp.plan_counts",
            return_value=(-1, 5),
        ) as collective,
        pytest.raises(ValueError, match="boom"),
    ):
        next(iter(synchronized_plans(plans(), drop_tail=True, mode="epoch")))

    assert consumed == [0, 1]
    collective.assert_called_once_with(-1, 2)
    finished = next(
        record
        for record in diagnostics
        if record["event"] == "cost_plan_epoch_retention_finished"
    )
    assert finished["retained_plan_count"] == 2
    assert finished["status"] == "error"


def test_distributed_planning_allows_all_empty_ranks() -> None:
    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch(
            "anydataset.dataset._ddp.plan_counts",
            return_value=(0, 0),
        ) as collective,
    ):
        assert list(synchronized_plans((), drop_tail=True, mode="epoch")) == []

    collective.assert_called_once_with(0, 2)


def test_distributed_planning_drops_only_the_local_final_suffix() -> None:
    plans = [
        _Plan(records=(_Record(index=index, cost=1),), cost=1) for index in range(5)
    ]

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch(
            "anydataset.dataset._ddp.plan_counts",
            return_value=(5, 3),
        ),
        pytest.warns(RuntimeWarning, match="dropped rank-local final batches"),
    ):
        kept = list(synchronized_plans(plans, drop_tail=True, mode="epoch"))

    assert [plan.records[0].index for plan in kept] == [0, 1, 2]


def test_distributed_planning_requires_equal_counts_without_tail_drop() -> None:
    def plans():
        for index in range(8):
            yield _Plan(records=(_Record(index=index, cost=1),), cost=1)

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch(
            "anydataset.dataset._ddp.plan_counts",
            return_value=(8, 7),
        ),
        pytest.raises(RuntimeError, match="equal rank-local batch counts"),
    ):
        list(synchronized_plans(plans(), drop_tail=False, plan_window=8, mode="epoch"))


def test_window_planning_rebatches_without_dropping_rank_local_samples() -> None:
    plans = [
        _Plan(
            records=(
                _Record(index=0, cost=8),
                _Record(index=1, cost=7),
                _Record(index=2, cost=6),
            ),
            cost=21,
        ),
        _Plan(
            records=(
                _Record(index=3, cost=5),
                _Record(index=4, cost=4),
                _Record(index=5, cost=3),
            ),
            cost=12,
        ),
    ]

    with (
        mock.patch("anydataset.dataset._ddp._rank_id", return_value=0),
        mock.patch(
            "anydataset.dataset._ddp._call_plan_counts",
            return_value=(2, 3),
        ),
    ):
        result = list(
            dataset_ddp._synchronized_windows(
                plans,
                drop_tail=False,
                world_size=2,
                window=8,
                rebatch=batching_module._rebatch_plans_for_equal_steps,
                process_group=_PLANNER_GROUP,
            )
        )

    assert len(result) == 3
    assert [record.index for plan in result for record in plan.records] == list(range(6))
    assert sum(plan.cost for plan in result) == 33
    assert max(plan.cost for plan in result) <= max(plan.cost for plan in plans)


def test_tail_rebatch_fails_when_rank_has_insufficient_split_capacity() -> None:
    plans = [_Plan(records=(_Record(index=0, cost=8),), cost=8)]

    with pytest.raises(RuntimeError, match="local_samples=1 required_plans=2"):
        batching_module._rebatch_plans_for_equal_steps(plans, 2)


def test_distributed_plan_window_is_loader_configurable() -> None:
    loader = (
        _dataset([1])
        .loading()
        .batching(batch_size=1, distributed_plan_window=4)
        .build()
    )

    assert loader.batch_sampler.distributed_plan_window == 4


def test_distributed_plan_sync_is_loader_configurable() -> None:
    loader = (
        _dataset([1])
        .loading()
        .batching(batch_size=1, distributed_plan_sync="window")
        .build()
    )

    assert loader.batch_sampler.distributed_plan_sync == "window"


def test_distributed_plan_sync_defaults_to_window() -> None:
    plan = _dataset([1]).loading().batching(batch_size=1)

    assert plan.distributed_plan_sync == "window"
    assert plan.effective_config()["distributed_plan_sync"] == "window"
    assert plan.build().batch_sampler.distributed_plan_sync == "window"


def test_batch_sampler_default_epoch_sync_consumes_full_plan_before_first_yield() -> (
    None
):
    consumed: list[int] = []

    def plans():
        for index in range(100):
            consumed.append(index)
            yield _Plan(records=(_Record(index=index, cost=1),), cost=1)

    from anydataset.dataset.batching import _BatchSampler

    sampler = _BatchSampler(
        _dataset([0] * 100),
        costs=None,
        max_batch_memory=1,
        sampler=None,
        shuffle=False,
        seed=0,
        epoch=0,
        distributed_plan_window=4,
        distributed_plan_sync="epoch",
    )

    with (
        mock.patch.object(sampler, "_iter_plans", return_value=iter(plans())),
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch(
            "anydataset.dataset._ddp.plan_counts", return_value=(100, 100)
        ) as collective,
    ):
        first = next(iter(sampler))

    assert first == [0]
    assert consumed == list(range(100))
    assert collective.call_args_list == [mock.call(1, 2), mock.call(100, 2)]


def test_batch_sampler_passes_stable_plan_identity_to_ddp_handshake(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from anydataset.dataset.batching import _BatchSampler

    captured: list[dict[str, object]] = []
    original = batching_module.synchronized_plans

    def wrapped(plans, **kwargs):
        captured.append(dict(kwargs))
        return original(plans, **kwargs)

    monkeypatch.setattr(batching_module, "synchronized_plans", wrapped)
    sampler = _BatchSampler(
        _dataset([0]),
        costs=None,
        max_batch_memory=1,
        sampler=None,
        shuffle=True,
        seed=17,
        epoch=3,
        planning_window=8,
        distributed_plan_window=4,
        distributed_plan_sync="epoch",
        locality_window=2,
        max_batch_samples=1,
        ordered=True,
        drop_oversized=True,
        drop_distributed_tail=False,
        audit_name="train-loader",
    )

    assert next(iter(sampler)) == [0]
    assert len(captured) == 1
    assert captured[0]["rebatch"] is None
    identity = captured[0]["plan_identity"]
    assert isinstance(identity, str)
    fields = json.loads(identity)
    assert fields == {
        "audit_name": "train-loader",
        "cost_aggregation": "sum",
        "cost_source": None,
        "dataset_type": "anydataset.dataset.abc.AnyDataset",
        "distributed_plan_sync": "epoch",
        "distributed_plan_window": 4,
        "drop_distributed_tail": False,
        "drop_oversized": True,
        "epoch": 3,
        "iteration": 0,
        "length_bucket": None,
        "locality_window": 2,
        "max_batch_memory": 1,
        "max_batch_samples": 1,
        "max_padding_ratio": 0.2,
        "ordered": True,
        "planning_window": 8,
        "sampler_type": None,
        "schema_version": 1,
        "seed": 17,
        "shuffle": True,
    }


def test_batch_sampler_enables_upstream_tail_rebatch_for_window_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[object] = []
    original = batching_module.synchronized_plans

    def wrapped(plans, **kwargs):
        captured.append(kwargs.get("rebatch"))
        return original(plans, **kwargs)

    monkeypatch.setattr(batching_module, "synchronized_plans", wrapped)
    sampler = batching_module._BatchSampler(
        _dataset([0, 1]),
        costs=None,
        max_batch_memory=2,
        sampler=None,
        shuffle=False,
        seed=0,
        epoch=0,
        distributed_plan_sync="window",
        drop_distributed_tail=False,
    )

    assert list(sampler) == [[0, 1]]
    assert captured == [batching_module._rebatch_plans_for_equal_steps]


def test_batch_sampler_rejects_epoch_plan_shortfall_before_next_epoch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An accepted epoch count cannot end in a clean, shorter iterator."""

    from anydataset.dataset.batching import PlanShortfall, _BatchSampler

    sampler = _BatchSampler(
        _dataset([0, 1]),
        costs=None,
        max_batch_memory=1,
        sampler=None,
        shuffle=False,
        seed=0,
        epoch=4,
    )

    def truncated(plans, *, plan_count_out, **_kwargs):
        plan_count_out[:] = [2]
        yield next(iter(plans))

    monkeypatch.setattr(batching_module, "synchronized_plans", truncated)
    iterator = iter(sampler)
    assert next(iterator) == [0]
    with pytest.raises(PlanShortfall, match="expected=2, actual=1") as raised:
        next(iterator)
    assert raised.value.expected_count == 2
    assert raised.value.actual_count == 1
    assert raised.value.epoch == 4


def test_ddp_shard_override_error_uses_configuration_sentinel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rank-local env error cannot make peers skip the first collective."""

    from anydataset.dataset.batching import _BatchSampler

    sampler = _BatchSampler(
        _dataset([0]),
        costs=None,
        max_batch_memory=1,
        sampler=None,
        shuffle=False,
        seed=0,
        epoch=0,
    )
    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch(
            "anydataset.dataset.batching.validate_distributed_shard_override",
            side_effect=RuntimeError("conflicting shard override"),
        ),
        mock.patch(
            "anydataset.dataset._ddp.plan_mode_codes", return_value=(-1, -1)
        ) as sentinel,
    ):
        with pytest.raises(RuntimeError, match="conflicting shard override"):
            next(iter(sampler))

    sentinel.assert_called_once_with(-1, 2)


@pytest.mark.parametrize(
    "failing_event",
    ["planner_iterator_opened", "planner_batch_start"],
)
def test_batch_sampler_audit_emit_failure_still_enters_ddp_preflight(
    failing_event: str,
) -> None:
    """Metadata diagnostics cannot make one rank skip planner collectives."""

    from anydataset.dataset.batching import _BatchSampler

    sink = _RaisingAuditSink(failing_event)
    sampler = _BatchSampler(
        _dataset([0]),
        costs=None,
        max_batch_memory=1,
        sampler=None,
        shuffle=False,
        seed=0,
        epoch=0,
        audit_sink=sink,
        distributed_plan_sync="epoch",
    )

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset.batching.rank", return_value=(2, 0)),
        mock.patch(
            "anydataset.dataset._ddp.plan_counts", return_value=(1, 1)
        ) as counts,
        mock.patch(
            "anydataset.dataset._ddp.plan_preflight_failures",
            return_value=(False, False),
        ) as preflight,
    ):
        iterator = iter(sampler)
        assert next(iterator) == [0]
        iterator.close()

    assert counts.call_args_list == [mock.call(1, 2), mock.call(1, 2)]
    preflight.assert_called_once_with(False, 2)
    assert failing_event in sink.events


def test_batch_sampler_ready_audit_emit_failure_does_not_drop_batch() -> None:
    """A post-preflight diagnostic failure cannot replace an accepted plan."""

    from anydataset.dataset.batching import _BatchSampler

    sink = _RaisingAuditSink("planner_batch_done")
    sampler = _BatchSampler(
        _dataset([0]),
        costs=None,
        max_batch_memory=1,
        sampler=None,
        shuffle=False,
        seed=0,
        epoch=0,
        audit_sink=sink,
        distributed_plan_sync="epoch",
    )

    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset.batching.rank", return_value=(2, 0)),
        mock.patch("anydataset.dataset._ddp.plan_counts", return_value=(1, 1)),
        mock.patch(
            "anydataset.dataset._ddp.plan_preflight_failures",
            return_value=(False, False),
        ),
    ):
        iterator = iter(sampler)
        assert next(iterator) == [0]
        iterator.close()

    assert "planner_batch_done" in sink.events


def test_batch_sampler_audit_emit_and_flush_failures_preserve_planner_error() -> None:
    """Broken error diagnostics cannot mask the synchronized planner failure."""

    from anydataset.dataset.batching import _BatchSampler

    sink = _RaisingAuditSink("planner_batch_error")
    sampler = _BatchSampler(
        _dataset([0]),
        costs=None,
        max_batch_memory=1,
        sampler=None,
        shuffle=False,
        seed=0,
        epoch=0,
        audit_sink=sink,
        distributed_plan_sync="epoch",
    )

    with (
        mock.patch.object(
            sampler,
            "_iter_plans",
            side_effect=TimeoutError("cost manifest busy"),
        ),
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch(
            "anydataset.dataset._ddp.plan_counts",
            side_effect=((1, 1), (-1, 1)),
        ) as counts,
        mock.patch(
            "anydataset.dataset.batching.audit_flush",
            side_effect=RuntimeError("audit flush failed"),
        ) as flush,
        pytest.raises(TimeoutError, match="cost manifest busy"),
    ):
        next(iter(sampler))

    assert counts.call_args_list == [mock.call(1, 2), mock.call(-1, 2)]
    flush.assert_called_once_with(sink=sink)
    assert "planner_batch_error" in sink.events


@pytest.mark.parametrize("failure_stage", ["refresh", "advance", "declare"])
def test_batch_sampler_synchronizes_setup_failure_before_planning(
    failure_stage: str,
) -> None:
    from anydataset.dataset.batching import _BatchSampler

    failing = _BatchSampler(
        _dataset([0]),
        costs=None,
        max_batch_memory=1,
        sampler=None,
        shuffle=False,
        seed=0,
        epoch=0,
        distributed_plan_sync="epoch",
        planner_process_group=_PLANNER_GROUP,
    )
    healthy = _BatchSampler(
        _dataset([0]),
        costs=None,
        max_batch_memory=1,
        sampler=None,
        shuffle=False,
        seed=0,
        epoch=0,
        distributed_plan_sync="epoch",
        planner_process_group=_PLANNER_GROUP,
    )
    condition = threading.Condition()
    local_states: list[int] = []

    def rendezvous(
        local: int,
        world_size: int,
        **kwargs: object,
    ) -> tuple[int, ...]:
        assert kwargs == {"group": _PLANNER_GROUP}, kwargs
        assert world_size == 2
        with condition:
            local_states.append(local)
            if len(local_states) == world_size:
                condition.notify_all()
            elif not condition.wait_for(
                lambda: len(local_states) == world_size,
                timeout=1.0,
            ):
                raise TimeoutError("in-process setup collective did not rendezvous")
            return tuple(local_states)

    target = {
        "refresh": failing.dataset,
        "advance": failing,
        "declare": failing,
    }[failure_stage]
    attribute = {
        "refresh": "refresh",
        "advance": "_advance_costs",
        "declare": "_declare_cost_epoch",
    }[failure_stage]
    failing_plans = mock.Mock(side_effect=AssertionError("failing rank planned"))
    healthy_plans = mock.Mock(wraps=healthy._iter_plans)

    with (
        mock.patch.object(target, attribute, side_effect=TimeoutError("setup failed")),
        mock.patch.object(failing, "_iter_plans", failing_plans),
        mock.patch.object(healthy, "_iter_plans", healthy_plans),
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch(
            "anydataset.dataset._ddp.dist.get_process_group_ranks",
            return_value=[0, 1],
        ),
        mock.patch("anydataset.dataset._ddp.plan_counts", side_effect=rendezvous),
        mock.patch("anydataset.dataset.batching.rank", return_value=(2, 0)),
        ThreadPoolExecutor(max_workers=2) as executor,
    ):
        failed = executor.submit(lambda: next(iter(failing)))
        remote = executor.submit(lambda: next(iter(healthy)))
        with pytest.raises(TimeoutError, match="setup failed"):
            failed.result(timeout=2.0)
        with pytest.raises(
            RuntimeError,
            match="remote cost planner setup failure",
        ):
            remote.result(timeout=2.0)

    assert sorted(local_states) == [-1, 1]
    failing_plans.assert_not_called()
    healthy_plans.assert_not_called()


def test_slow_epoch_planning_warns_about_full_rank_scan() -> None:
    with (
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch(
            "anydataset.dataset._ddp.perf_counter",
            side_effect=(0.0, 2.0, 2.0, 2.0),
        ),
        mock.patch(
            "anydataset.dataset._ddp.plan_counts",
            return_value=(1, 1),
        ),
        pytest.warns(RuntimeWarning, match="full rank-local plan"),
    ):
        assert list(synchronized_plans((1,), drop_tail=True, mode="epoch")) == [1]


@pytest.mark.parametrize(
    ("cost_aggregation", "expected"),
    [("sum", [[0, 1], [2]]), ("padded_max", [[2], [0, 1]])],
)
def test_batch_sampler_only_balances_padded_max_by_padded_cost(
    cost_aggregation: str,
    expected: list[list[int]],
) -> None:
    from anydataset.dataset.batching import _BatchSampler

    plans = [
        _Plan(
            records=(_Record(index=0, cost=6), _Record(index=1, cost=4)),
            cost=10,
        ),
        _Plan(records=(_Record(index=2, cost=11),), cost=11),
    ]
    sampler = _BatchSampler(
        _dataset([0, 1, 2]),
        costs=[6, 4, 11],
        max_batch_memory=12,
        cost_aggregation=cost_aggregation,  # type: ignore[arg-type]
        sampler=None,
        shuffle=False,
        seed=0,
        epoch=0,
        distributed_plan_window=2,
        distributed_plan_sync="epoch",
    )

    with (
        mock.patch.object(sampler, "_iter_plans", return_value=iter(plans)),
        mock.patch("anydataset.dataset._ddp.dist.is_available", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.is_initialized", return_value=True),
        mock.patch("anydataset.dataset._ddp.dist.get_world_size", return_value=2),
        mock.patch("anydataset.dataset._ddp.dist.get_rank", return_value=0),
        mock.patch(
            "anydataset.dataset._ddp.plan_counts",
            side_effect=lambda local, _world_size: (local, local),
        ),
    ):
        batches = list(sampler)

    assert batches == expected


def test_debug_rank_local_index_groups() -> None:
    from anydataset.dataset.batching import _BatchSampler

    dataset = _GroupedDataset()
    sampler = _BatchSampler(
        dataset,
        costs=None,
        max_batch_memory=1,
        sampler=None,
        shuffle=True,
        seed=7,
        epoch=2,
    )

    with (
        mock.patch.dict("os.environ", {"ANYDATASET_DEBUG_DDP_PLANS": "1"}),
        mock.patch("anydataset.dataset.batching.rank", return_value=(2, 1)),
        mock.patch("anydataset.dataset.batching.log_debug_plan") as debug,
    ):
        groups = list(sampler._dataset_index_groups())

    assert groups == [[1, 0], [3, 2]]
    messages = [call.args[0] for call in debug.call_args_list]
    assert any(
        "rank=1 world_size=2 dataset_length=4" in message for message in messages
    )
    assert any("shuffle=True seed=7 epoch=2" in message for message in messages)
    assert any("group=0 length=2 head=(1, 0)" in message for message in messages)


def test_requires_positive_distributed_plan_window() -> None:
    with pytest.raises(ValueError, match="distributed_plan_window"):
        _dataset([1]).loading().batching(
            batch_size=1,
            distributed_plan_window=0,
        ).build()


@pytest.mark.parametrize("value", [1, True])
def test_requires_string_distributed_plan_sync(value: object) -> None:
    with pytest.raises(TypeError, match="distributed_plan_sync"):
        _dataset([1]).loading().batching(
            batch_size=1,
            distributed_plan_sync=value,  # type: ignore[arg-type]
        ).build()


def test_requires_supported_distributed_plan_sync() -> None:
    with pytest.raises(ValueError, match="distributed_plan_sync"):
        _dataset([1]).loading().batching(
            batch_size=1,
            distributed_plan_sync="batch",  # type: ignore[arg-type]
        ).build()


def test_distributed_plan_counts_use_scalar_list_collective() -> None:
    def gather(gathered: list[torch.Tensor], local: torch.Tensor) -> None:
        gathered[0].copy_(local)
        gathered[1].fill_(127)

    with (
        mock.patch("anydataset.dataset._ddp.dist.get_backend", return_value="gloo"),
        mock.patch(
            "anydataset.dataset._ddp.dist.all_gather",
            side_effect=gather,
        ) as collective,
    ):
        counts = plan_counts(128, 2)

    assert counts == (128, 127)
    collective.assert_called_once()


def test_distributed_plan_counts_use_cuda_device_for_nccl() -> None:
    class FakeTensor:
        def __init__(self, values: list[int]) -> None:
            self.values = values

        def item(self) -> int:
            return self.values[0]

    devices: list[object] = []

    def fake_tensor(
        values: list[int],
        *,
        dtype: object,
        device: object,
    ) -> FakeTensor:
        assert dtype is torch.int64
        devices.append(device)
        return FakeTensor(values)

    def fake_full(
        size: tuple[int, ...],
        fill_value: int,
        *,
        dtype: object,
        device: object,
    ) -> FakeTensor:
        assert size == (1,)
        assert fill_value == -1
        assert dtype is torch.int64
        devices.append(device)
        return FakeTensor([fill_value])

    def gather(gathered: list[FakeTensor], local: FakeTensor) -> None:
        gathered[0].values[:] = [local.values[0]]
        gathered[1].values[:] = [127]

    with (
        mock.patch("anydataset.dataset._ddp.dist.get_backend", return_value="nccl"),
        mock.patch("anydataset.dataset._ddp.torch.cuda.current_device", return_value=3),
        mock.patch("anydataset.dataset._ddp.torch.device") as device,
        mock.patch("anydataset.dataset._ddp.torch.tensor", side_effect=fake_tensor),
        mock.patch("anydataset.dataset._ddp.torch.full", side_effect=fake_full),
        mock.patch(
            "anydataset.dataset._ddp.dist.all_gather",
            side_effect=gather,
        ),
    ):
        device.side_effect = lambda kind, index=None: (kind, index)

        counts = plan_counts(128, 2)

    assert counts == (128, 127)
    assert devices == [("cuda", 3), ("cuda", 3), ("cuda", 3)]


@pytest.mark.parametrize(
    ("budget", "window", "max_samples"),
    [(97, 1, None), (128, 7, 4), (256, 32, 8), (512, 256, None)],
)
def test_streaming_planner_matches_reference_bucket_order(
    budget: int,
    window: int,
    max_samples: int | None,
) -> None:
    costs = [(index * 37) % 97 + 1 for index in range(300)]
    actual = [
        [record.index for record in plan.records]
        for plan in _plans(
            (_Record(index, cost) for index, cost in enumerate(costs)),
            max_batch_memory=budget,
            planning_window=window,
            max_batch_samples=max_samples,
        )
    ]

    assert actual == _reference_plans(
        costs,
        budget=budget,
        window=window,
        max_samples=max_samples,
    )


@pytest.mark.parametrize("cost_aggregation", ["sum", "padded_max"])
def test_streaming_planner_matches_randomized_reference(
    cost_aggregation: str,
) -> None:
    randomizer = random.Random(0)
    for _ in range(500):
        costs = [randomizer.randint(1, 20) for _ in range(randomizer.randint(1, 30))]
        budget = randomizer.randint(max(costs), max(costs) * 5)
        window = randomizer.randint(1, min(len(costs), 12))
        max_samples = randomizer.choice((None, 1, 2, 3, 5, 8))
        max_padding_ratio = randomizer.choice((0.0, 0.05, 0.2, 0.5, 1.0))
        plans = list(
            _plans(
                (_Record(index, cost) for index, cost in enumerate(costs)),
                max_batch_memory=budget,
                cost_aggregation=cost_aggregation,  # type: ignore[arg-type]
                planning_window=window,
                max_batch_samples=max_samples,
                max_padding_ratio=max_padding_ratio,
            )
        )
        actual = [[record.index for record in plan.records] for plan in plans]

        if cost_aggregation == "padded_max":
            for plan in plans:
                assert (
                    len(plan.records) * max(record.cost for record in plan.records)
                    <= budget
                )

        assert actual == _reference_plans(
            costs,
            budget=budget,
            cost_aggregation=cost_aggregation,
            window=window,
            max_samples=max_samples,
            max_padding_ratio=max_padding_ratio,
        )


@pytest.mark.parametrize("cost_aggregation", ["sum", "padded_max"])
@pytest.mark.parametrize("ordered", [True, False])
def test_ordered_packing_matches_randomized_reference(
    cost_aggregation: str,
    ordered: bool,
) -> None:
    randomizer = random.Random(f"{cost_aggregation}:{ordered}")
    for _ in range(200):
        costs = [randomizer.randint(1, 20) for _ in range(randomizer.randint(1, 30))]
        budget = randomizer.randint(max(costs), max(costs) * 5)
        window = randomizer.randint(1, min(len(costs), 12))
        max_samples = randomizer.choice((None, 1, 2, 3, 5, 8))
        max_padding_ratio = randomizer.choice((0.0, 0.05, 0.2, 0.5, 1.0))
        actual = [
            [record.index for record in plan.records]
            for plan in _plans(
                (_Record(index, cost) for index, cost in enumerate(costs)),
                max_batch_memory=budget,
                cost_aggregation=cost_aggregation,  # type: ignore[arg-type]
                planning_window=window,
                max_batch_samples=max_samples,
                max_padding_ratio=max_padding_ratio,
                ordered=ordered,
            )
        ]

        assert actual == _reference_plans(
            costs,
            budget=budget,
            cost_aggregation=cost_aggregation,
            window=window,
            max_samples=max_samples,
            max_padding_ratio=max_padding_ratio,
            ordered=ordered,
        )


def test_streaming_planner_preserves_fallback_float_plateau() -> None:
    largest_cost = 15 * 10**322
    costs = [largest_cost - 2, largest_cost - 1, largest_cost]

    plans = list(
        _plans(
            (_Record(index, cost) for index, cost in enumerate(costs)),
            max_batch_memory=sum(costs),
            planning_window=3,
            max_batch_samples=3,
            max_padding_ratio=0.0,
        )
    )

    assert [[record.index for record in plan.records] for plan in plans] == [[0, 1, 2]]


def test_loading_plan_is_the_only_public_loader_entrance() -> None:
    assert not hasattr(MapStyleABC, "dataloader")
    assert callable(MapStyleABC.loading)
    assert "AnyDataset" in anydataset.__all__
    assert "has_source" not in anydataset.__all__
    assert "MapStyleABC" in anydataset.dataset.__all__
    assert "collate_fn" in anydataset.dataset.__all__
    assert "FieldGroup" in anydataset.dataset.__all__
    assert "FieldRef" in anydataset.dataset.__all__
    assert all(not name.endswith(("Loader", "Sampler")) for name in anydataset.__all__)
    assert all(
        not name.endswith(("Loader", "Sampler")) for name in anydataset.dataset.__all__
    )


class _IndexDataset(MapStyleABC):
    def __init__(self, rows: list[int]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> int:
        return self.rows[index] * 10


class _CostRowDataset(_IndexDataset):
    def __init__(self, rows: list[int]) -> None:
        super().__init__(rows)
        self.cost_rows: list[int] = []

    def cost_row(self, index: int):
        self.cost_rows.append(index)
        return {"cost": self.rows[index]}


class _MeasuredCosts(Sequence[int]):
    def __init__(self, values: Sequence[int], measured: list[int]) -> None:
        self.values = tuple(values)
        self.measured = measured

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int | slice) -> int | tuple[int, ...]:
        if isinstance(index, slice):
            return self.values[index]
        self.measured.append(index)
        return self.values[index]


def _reference_plans(
    costs: Sequence[int],
    *,
    budget: int,
    cost_aggregation: str = "sum",
    window: int,
    max_samples: int | None,
    max_padding_ratio: float = 0.2,
    ordered: bool = False,
) -> list[list[int]]:
    pending: list[tuple[int, _Record]] = []
    source = iter(enumerate(costs))
    next_arrival = 0
    source_exhausted = False
    fill_window = 1 if max_samples == 1 else window
    plans = []
    while True:
        while len(pending) < fill_window and not source_exhausted:
            try:
                index, cost = next(source)
            except StopIteration:
                source_exhausted = True
                break
            pending.append((next_arrival, _Record(index, cost)))
            next_arrival += 1
        if not pending:
            return plans
        if ordered:
            selected = _reference_ordered_prefix(
                pending,
                budget=budget,
                cost_aggregation=cost_aggregation,
                max_samples=max_samples,
                max_padding_ratio=max_padding_ratio,
            )
        else:
            candidates = _reference_candidates(
                pending,
                budget=budget,
                cost_aggregation=cost_aggregation,
                max_samples=max_samples,
                min_count=2,
            )
            if candidates:
                selected = _reference_select(candidates, max_padding_ratio)
            else:
                selected = max(
                    _reference_candidates(
                        pending,
                        budget=budget,
                        cost_aggregation=cost_aggregation,
                        max_samples=max_samples,
                        min_count=1,
                        max_count=1,
                    ),
                    key=lambda candidate: (candidate[1], -candidate[3]),
                )
        selected_arrivals = {arrival for arrival, _record in selected[0]}
        pending = [item for item in pending if item[0] not in selected_arrivals]
        plans.append(
            [
                record.index
                for _arrival, record in sorted(selected[0], key=lambda item: item[0])
            ]
        )
    return plans


def _reference_ordered_prefix(
    pending: Sequence[tuple[int, _Record]],
    *,
    budget: int,
    cost_aggregation: str,
    max_samples: int | None,
    max_padding_ratio: float,
) -> tuple[tuple[tuple[int, _Record], ...], int, float, int]:
    ordered_pending = sorted(pending, key=lambda item: item[0])
    best_threshold = None
    best_fallback = None
    singleton = None
    total = 0
    max_cost = 0
    for stop, item in enumerate(ordered_pending):
        count = stop + 1
        if max_samples is not None and count > max_samples:
            break
        _arrival, record = item
        total += record.cost
        max_cost = max(max_cost, record.cost)
        memory = total if cost_aggregation == "sum" else max_cost * count
        if memory > budget:
            break
        padded = max_cost * count
        padding_ratio = 0.0 if padded == 0 else (padded - total) / padded
        candidate = (
            tuple(ordered_pending[:count]),
            total,
            padding_ratio,
            ordered_pending[0][0],
        )
        if count == 1:
            singleton = candidate
            continue
        if padding_ratio <= max_padding_ratio:
            if best_threshold is None or (candidate[1], -candidate[2]) > (
                best_threshold[1],
                -best_threshold[2],
            ):
                best_threshold = candidate
        elif best_fallback is None or (-candidate[2], candidate[1]) > (
            -best_fallback[2],
            best_fallback[1],
        ):
            best_fallback = candidate
    if best_threshold is not None:
        return best_threshold
    if best_fallback is not None:
        return best_fallback
    assert singleton is not None
    return singleton


def _reference_select(
    candidates: Sequence[tuple[tuple[tuple[int, _Record], ...], int, float, int]],
    max_padding_ratio: float,
) -> tuple[tuple[tuple[int, _Record], ...], int, float, int]:
    threshold = [
        candidate for candidate in candidates if candidate[2] <= max_padding_ratio
    ]
    if threshold:
        return max(
            threshold,
            key=lambda candidate: (
                candidate[1],
                -candidate[2],
                -candidate[3],
            ),
        )
    return max(
        candidates,
        key=lambda candidate: (
            -candidate[2],
            candidate[1],
            -candidate[3],
        ),
    )


def _reference_candidates(
    pending: Sequence[tuple[int, _Record]],
    *,
    budget: int,
    cost_aggregation: str,
    max_samples: int | None,
    min_count: int,
    max_count: int | None = None,
) -> list[tuple[tuple[tuple[int, _Record], ...], int, float, int]]:
    sorted_pending = sorted(pending, key=lambda item: (item[1].cost, item[0]))
    candidates = []
    for start in range(len(sorted_pending)):
        total = 0
        max_cost = 0
        for stop in range(start, len(sorted_pending)):
            count = stop - start + 1
            if max_samples is not None and count > max_samples:
                break
            if max_count is not None and count > max_count:
                break
            _arrival, record = sorted_pending[stop]
            total += record.cost
            max_cost = max(max_cost, record.cost)
            memory = total if cost_aggregation == "sum" else max_cost * count
            if memory > budget:
                break
            if count < min_count:
                continue
            records = tuple(sorted_pending[start : stop + 1])
            padded = max_cost * count
            padding_ratio = 0.0 if padded == 0 else (padded - total) / padded
            candidates.append(
                (records, total, padding_ratio, min(item[0] for item in records))
            )
    return candidates


class _GroupedDataset(MapStyleABC):
    def __init__(self) -> None:
        self.calls: list[tuple[bool, int, int, int, int]] = []

    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> int:
        return index

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ):
        self.calls.append((shuffle, seed, epoch, num_replicas, rank))
        yield [1, 0]
        yield [3, 2]
