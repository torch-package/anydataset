from __future__ import annotations

import inspect
import os
import pickle
import queue
import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import StrEnum, auto
from pathlib import Path
from typing import cast

import pytest
import torch

import anydataset.filter.runtime.collect as filter_runtime
import anydataset.filter.cache.storage as storage_module
from anydataset._runtime.resume import CompactIndexes
from anydataset.dataset import MapStyleABC
from anydataset.filter import DecisionRecord, DecisionView, FilterDecision, FilterRule
from anydataset.filter.cache.resume import (
    completed_filter_indexes,
    prepare_filter_resume_dir,
    write_filter_fragment,
)
from anydataset.filter.cache.storage import (
    MetricsWriter,
    PartitionWriter,
    merged_index,
    read_metrics,
    read_partitions,
)
from anydataset.filter.types import _FilterChunk, _FilterMetricsRow
from anydataset.runtime import Runtime
from anydataset.types import Modality, Role, Sample, TextItem, TextView


_TEXT = (Role.DEFAULT, Modality.TEXT)


class _Rows(MapStyleABC):
    def __init__(self, values: Sequence[int], universe: str) -> None:
        self.values = tuple(values)
        self._universe = universe

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int) -> Sample:
        return {
            _TEXT: TextItem(
                views={TextView.TEXT: str(self.values[index])},
                meta={},
            )
        }

    def sample_id(self, index: int) -> str:
        return f"{self._universe}:{self.values[index]}"

    def universe_id(self) -> str:
        return self._universe


@dataclass(frozen=True)
class _RowsFactory:
    values: tuple[int, ...]
    universe: str

    def __call__(self) -> _Rows:
        return _Rows(self.values, self.universe)


class _Route(StrEnum):
    REVIEW = auto()


def _value(sample: Sample) -> int:
    item = cast(TextItem, sample[_TEXT])
    return int(cast(str, item.views[TextView.TEXT]))


def _route(sample: Sample):
    value = _value(sample)
    if value == 0:
        return True
    if value in {1, 2}:
        return _Route.REVIEW
    return "reject"


def _route_factory():
    return _route


def _mod_three(sample: Sample) -> str:
    return ("zero", "one", "two")[_value(sample) % 3]


def _mod_three_factory():
    return _mod_three


def _isolated_mod_three_factory():
    assert os.environ["RANK"] == "0"
    assert os.environ["LOCAL_RANK"] == "0"
    assert os.environ["WORLD_SIZE"] == "1"
    assert os.environ["LOCAL_WORLD_SIZE"] == "1"
    assert os.environ["ANYDATASET_SHARD_COUNT"] == "2"
    assert os.environ["ANYDATASET_SHARD_INDEX"] in {"0", "1"}
    return _mod_three


class _BatchModThree:
    def __call__(self, _sample: Sample):
        raise AssertionError("batched predicates must use call_batch().")

    def call_batch(self, samples: Sequence[Sample]):
        return tuple(_mod_three(sample) for sample in samples)


class _SplitOnOom:
    def __init__(self) -> None:
        self.batches: list[tuple[int, ...]] = []

    def __call__(self, _sample: Sample):
        raise AssertionError("batched predicates must use call_batch().")

    def call_batch(self, samples: Sequence[Sample]):
        values = tuple(_value(sample) for sample in samples)
        self.batches.append(values)
        if len(samples) > 1:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return tuple(_mod_three(sample) for sample in samples)


class _ShortBatch:
    def __call__(self, _sample: Sample):
        raise AssertionError("batched predicates must use call_batch().")

    def call_batch(self, samples: Sequence[Sample]):
        return [True] * (len(samples) - 1)


class _PreparedModThree:
    def __init__(self) -> None:
        self.next_prepared = threading.Event()
        self.prepared: list[tuple[int, ...]] = []
        self.scored: list[tuple[int, ...]] = []

    def __call__(self, _sample: Sample):
        raise AssertionError("prepared predicates must use score_prepared().")

    def call_batch(self, samples: Sequence[Sample]):
        raise AssertionError("prepared predicates must use score_prepared().")

    def prepare_batch(self, samples: Sequence[Sample]):
        values = tuple(_value(sample) for sample in samples)
        self.prepared.append(values)
        if values == (2, 3):
            self.next_prepared.set()
        return values

    def score_prepared(self, prepared: object):
        values = tuple(prepared)
        if values == (0, 1):
            assert self.next_prepared.wait(timeout=2.0)
        self.scored.append(values)
        return tuple(("zero", "one", "two")[value % 3] for value in values)


class _PreparedOom:
    def __init__(self) -> None:
        self.prepared: list[tuple[int, ...]] = []
        self.scored: list[tuple[int, ...]] = []

    def __call__(self, _sample: Sample):
        raise AssertionError("prepared predicates must use score_prepared().")

    def call_batch(self, samples: Sequence[Sample]):
        values = tuple(_value(sample) for sample in samples)
        self.scored.append(values)
        if len(values) > 1:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return tuple(_mod_three(sample) for sample in samples)

    def prepare_batch(self, samples: Sequence[Sample]):
        values = tuple(_value(sample) for sample in samples)
        self.prepared.append(values)
        return values

    def score_prepared(self, prepared: object):
        values = tuple(prepared)
        if len(values) > 1:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return ("zero",)


class _UnorderedBatch:
    def __call__(self, _sample: Sample):
        raise AssertionError("batched predicates must use call_batch().")

    def call_batch(self, samples: Sequence[Sample]):
        return (True for _sample in samples)


class _FailOnce:
    def __init__(self, calls: Path, marker: Path) -> None:
        self.calls = calls
        self.marker = marker

    def __call__(self, sample: Sample) -> bool:
        value = _value(sample)
        with self.calls.open("a", encoding="utf-8") as file:
            file.write(f"{value}\n")
        if value == 2 and not self.marker.exists():
            self.marker.write_text("failed\n", encoding="utf-8")
            raise RuntimeError("fail after first fragment")
        return value % 2 == 0


@dataclass(frozen=True)
class _FailOnceFactory:
    calls: Path
    marker: Path

    def __call__(self) -> _FailOnce:
        return _FailOnce(self.calls, self.marker)


def _metric(sample: Sample) -> FilterDecision:
    value = _value(sample)
    return FilterDecision(
        label=value % 2 == 0,
        metrics={"value": value, "tags": ["even" if value % 2 == 0 else "odd"]},
    )


def _metric_factory():
    return _metric


def _complete(view, **kwargs):
    status = view.status()
    while status.completed_samples < status.total_samples:
        status = view.produce(**kwargs)
    return status


@pytest.mark.parametrize(
    "entry",
    [FilterRule.apply, DecisionView.produce, DecisionView.start],
)
def test_filter_entries_double_reader_capacity(entry) -> None:
    parameters = inspect.signature(entry).parameters

    assert parameters["num_workers"].default == 2
    assert parameters["prefetch_factor"].default == 4


def test_rule_routes_labels_and_reselects_complete_decisions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    factory = _RowsFactory((0, 1, 2, 3), "route-rows")
    decisions = FilterRule("route", _route_factory).bind(
        dataset_factory=factory,
        labels=(True, _Route.REVIEW, "reject"),
    )

    status = _complete(decisions, device="cpu", write_workers=0)

    assert status.counts == {"accept": 1, "reject": 1, "review": 2}
    with decisions.open() as selected:
        assert selected.indices == (0, 1, 2, 3)
    with decisions.select(_Route.REVIEW, "reject").open() as selected:
        assert selected.indices == (1, 2, 3)
    with decisions.select("missing").open() as selected:
        assert selected.indices == ()


def test_filter_rule_identity_is_immutable_and_pickleable() -> None:
    rule = FilterRule(
        "display",
        _route_factory,
        rule_id="semantic",
        version="2",
        content_id="sha256:test",
    )

    assert pickle.loads(pickle.dumps(rule)) == rule
    assert rule != FilterRule("display", _route_factory)
    with pytest.raises(AttributeError):
        rule.name = "changed"  # type: ignore[misc]


def test_filter_rule_pickle_state_migrates_optional_fields_at_boundary() -> None:
    restored = FilterRule("placeholder", _route_factory)

    restored.__setstate__((None, {"_name": "display", "_factory": _route_factory}))

    assert restored.name == "display"
    assert restored.rule_id == "display"
    assert restored.version is None
    assert restored.content_id is None


def test_filter_rule_pickle_state_rejects_unknown_fields() -> None:
    restored = FilterRule("placeholder", _route_factory)

    with pytest.raises(ValueError, match="unknown fields"):
        restored.__setstate__(
            (
                None,
                {
                    "_name": "display",
                    "_factory": _route_factory,
                    "_future": True,
                },
            )
        )


def test_filter_worker_completion_requires_canonical_summary_slot() -> None:
    output: queue.Queue[object] = queue.Queue()
    done: set[int] = set()
    output.put((filter_runtime._DONE, 0, None, None))
    filter_runtime._read_worker_message(
        output,
        (),
        {},
        done,
        rank=0,
        validate_modulo=False,
        worker_timeout=None,
        last_message=0.0,
    )
    assert done == {0}

    output.put((filter_runtime._DONE, 0, None))
    with pytest.raises(RuntimeError, match="unexpected message"):
        filter_runtime._read_worker_message(
            output,
            (),
            {},
            set(),
            rank=0,
            validate_modulo=False,
            worker_timeout=None,
            last_message=0.0,
        )


def test_filter_selection_identity_is_stable_for_downstream_inputs() -> None:
    rule = FilterRule(
        "display",
        _route_factory,
        rule_id="semantic",
        version="2",
        content_id="sha256:test",
    )
    decisions = rule.bind(
        dataset_factory=_RowsFactory((0, 1), "selection-id-rows"),
        labels=("review", "accept"),
        input_id="translated-text-v3",
    )

    assert decisions.selection_id == rule.selection_id(
        input_id="translated-text-v3",
        labels=("accept", "review"),
    )
    assert decisions.selection_id.startswith("filter-selection-v1:")
    assert decisions.selection_id != decisions.select("accept").selection_id
    assert decisions.selection_id != rule.selection_id(
        input_id="translated-text-v4",
        labels=("accept", "review"),
    )

    unbound_identity = rule.bind(
        dataset_factory=_RowsFactory((0, 1), "selection-id-rows"),
    )
    with pytest.raises(ValueError, match="requires the filter binding input_id"):
        _ = unbound_identity.selection_id


def test_batch_predicate_preserves_decision_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    factory = _RowsFactory(tuple(range(7)), "batch-rows")
    decisions = FilterRule("batch-mod-three", _BatchModThree).bind(
        dataset_factory=factory,
        labels=("one", "two"),
    )

    status = _complete(
        decisions,
        device="cpu",
        batch_size=3,
        write_workers=0,
    )

    assert status.counts == {"one": 2, "two": 2, "zero": 3}
    with decisions.open() as selected:
        assert selected.indices == (1, 2, 4, 5)


def test_prepared_predicate_overlaps_next_cpu_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    predicate = _PreparedModThree()
    decisions = FilterRule("prepared-mod-three", lambda: predicate).bind(
        dataset_factory=_RowsFactory(tuple(range(6)), "prepared-rows"),
        labels=("zero", "one", "two"),
    )

    status = _complete(
        decisions,
        device="cpu",
        batch_size=2,
        write_workers=0,
    )

    assert status.counts == {"one": 2, "two": 2, "zero": 2}
    assert predicate.prepared == [(0, 1), (2, 3), (4, 5)]
    assert predicate.scored == [(0, 1), (2, 3), (4, 5)]


def test_prepared_oom_falls_back_to_resilient_call_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    predicate = _PreparedOom()
    decisions = FilterRule("prepared-oom", lambda: predicate).bind(
        dataset_factory=_RowsFactory((0, 1, 2, 3), "prepared-oom-rows"),
        labels=("zero", "one", "two"),
    )

    _complete(decisions, device="cpu", batch_size=4, write_workers=0)

    assert predicate.prepared == [(0, 1, 2, 3)]
    assert predicate.scored == [(0, 1, 2, 3), (0, 1), (0,), (1,), (2, 3), (2,), (3,)]


def test_prepared_oom_releases_before_fallback_and_records_each_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    predicate = _PreparedOom()
    dataset = _Rows((0, 1, 2, 3), "prepared-oom-stats")
    samples = tuple(dataset[index] for index in range(len(dataset)))
    prepared = predicate.prepare_batch(samples)
    stats = filter_runtime._FilterWorkerStats(
        worker=0,
        predicate=type(predicate).__name__,
        requested_batch_size=4,
        num_workers=0,
        prefetch_factor=None,
    )
    cleanup: list[str] = []
    ticks = iter(float(value) for value in range(16))
    monkeypatch.setattr(filter_runtime.time, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(
        filter_runtime,
        "release_exception",
        lambda _error: cleanup.append("release"),
    )
    monkeypatch.setattr(
        filter_runtime,
        "clear_cuda_cache",
        lambda: cleanup.append("clear"),
    )
    monkeypatch.setattr(filter_runtime, "write_progress_message", lambda *_args: None)
    monkeypatch.setattr(filter_runtime, "write_warning", lambda *_args, **_kwargs: None)

    outputs = filter_runtime._prepared_predicate_outputs(
        predicate,
        samples,
        prepared,
        worker_id=0,
        stats=stats,
    )

    assert outputs == ("zero", "one", "two", "zero")
    assert cleanup == ["release", "clear"]
    assert stats.predicate_calls == 8
    assert stats.predicate_samples == 16
    assert stats.predicate_seconds == 8.0
    assert stats.oom_splits == 3


def test_oom_batches_split_without_reordering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    predicate = _SplitOnOom()
    decisions = FilterRule("oom-mod-three", lambda: predicate).bind(
        dataset_factory=_RowsFactory((0, 1, 2, 3), "oom-rows"),
        labels=("zero", "one", "two"),
    )

    _complete(decisions, device="cpu", batch_size=4, write_workers=0)

    assert predicate.batches == [
        (0, 1, 2, 3),
        (0, 1),
        (0,),
        (1,),
        (2, 3),
        (2,),
        (3,),
    ]
    with decisions.select("zero").open() as zero:
        assert zero.indices == (0, 3)


@pytest.mark.parametrize(
    ("factory", "message"),
    [
        (_ShortBatch, "one output per input sample"),
        (_UnorderedBatch, "ordered sequence"),
    ],
)
def test_batch_predicate_output_contract_is_explicit(
    factory,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    decisions = FilterRule(f"invalid-{factory.__name__}", factory).bind(
        dataset_factory=_RowsFactory((0, 1, 2), f"invalid-{factory.__name__}"),
    )

    with pytest.raises((TypeError, ValueError), match=message):
        decisions.produce(device="cpu", batch_size=3, write_workers=0)


def test_filter_resume_reuses_committed_fragments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    calls = tmp_path / "calls.txt"
    marker = tmp_path / "marker.txt"
    decisions = FilterRule(
        "resume-even",
        _FailOnceFactory(calls, marker),
    ).bind(dataset_factory=_RowsFactory((0, 1, 2, 3), "resume-rows"))

    with pytest.raises(RuntimeError, match="first fragment"):
        decisions.produce(
            device="cpu",
            commit_samples=2,
            write_workers=0,
        )
    status = decisions.produce(
        device="cpu",
        commit_samples=2,
        write_workers=0,
    )

    assert status.counts == {"accept": 2, "reject": 2}
    assert calls.read_text(encoding="utf-8").splitlines() == [
        "0",
        "1",
        "2",
        "2",
        "3",
    ]


def test_metrics_are_typed_and_resolve_sample_lineage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    decisions = FilterRule("metric-even", _metric_factory).bind(
        dataset_factory=_RowsFactory((10, 11), "metric-rows"),
        metrics=True,
    )
    _complete(decisions, device="cpu", write_workers=0)

    assert list(decisions.iter_metrics()) == [
        DecisionRecord(
            "metric-rows:10",
            "accept",
            {"tags": ["even"], "value": 10},
        ),
        DecisionRecord(
            "metric-rows:11",
            "reject",
            {"tags": ["odd"], "value": 11},
        ),
    ]


def test_metrics_require_decisions_and_json_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    missing = FilterRule("missing-metrics", lambda: lambda _sample: True).bind(
        dataset_factory=_RowsFactory((0,), "missing-metrics"),
        metrics=True,
    )
    with pytest.raises(TypeError, match="FilterDecision"):
        missing.produce(device="cpu", write_workers=0)

    invalid = FilterRule(
        "invalid-metrics",
        lambda: lambda _sample: FilterDecision(True, {"score": float("nan")}),
    ).bind(
        dataset_factory=_RowsFactory((0,), "invalid-metrics"),
        metrics=True,
    )
    with pytest.raises(ValueError, match="NaN or infinity"):
        invalid.produce(device="cpu", write_workers=0)


def test_loader_workers_cover_every_sample(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    decisions = FilterRule("loader-workers", _mod_three_factory).bind(
        dataset_factory=_RowsFactory(tuple(range(10)), "loader-workers"),
        labels=("zero", "one", "two"),
    )

    status = _complete(
        decisions,
        device="cpu",
        batch_size=3,
        num_workers=2,
        write_workers=0,
    )

    assert status.completed_samples == 10
    assert sum(status.counts.values()) == 10


def test_collect_shard_defers_explicit_iterable_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_factory():
        raise AssertionError("explicit iterable source opened before loader use")

    monkeypatch.setattr(filter_runtime, "_filter_loader", lambda *args, **kwargs: ())

    chunks = filter_runtime.collect_shard(
        fail_factory,
        _mod_three,
        False,
        1,
        worker_id=0,
        batch_size=1,
        num_workers=0,
        prefetch_factor=None,
        runtime=Runtime(process_start_method="spawn"),
        sample_count=None,
        use_map_style_loader=False,
    )

    assert tuple(chunks) == ()


def test_parallel_devices_cover_tail_samples(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    decisions = FilterRule("parallel-tail", _isolated_mod_three_factory).bind(
        dataset_factory=_RowsFactory(tuple(range(7)), "parallel-tail"),
        labels=("zero", "one", "two"),
    )

    status = _complete(
        decisions,
        device=("cpu:0", "cpu:1"),
        batch_size=2,
        write_workers=0,
        runtime=Runtime(process_start_method="spawn"),
    )

    assert status.counts == {"one": 2, "two": 2, "zero": 3}


def test_partition_storage_keeps_lazy_sorted_selection(tmp_path: Path) -> None:
    writer = PartitionWriter(tmp_path, max_shard_samples=2)
    writer.write_partitions({"even": (0, 2, 4), "odd": (1, 3, 5)})
    writer.close()
    (tmp_path / ".ready").write_text("ready\n", encoding="utf-8")

    partitions = read_partitions(tmp_path)
    assert tuple(partitions["even"]) == (0, 2, 4)
    assert tuple(merged_index((partitions["even"], partitions["odd"]))) == tuple(
        range(6)
    )


def test_index_shard_limit_is_checked_before_array_materialization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "oversized-index.parquet"
    storage_module.write_index_rows(path, (0, 1, 2))
    events: list[tuple[str, dict[str, object]]] = []

    def capture(_source, _message, *, event, fields):
        events.append((event, dict(fields)))

    monkeypatch.setattr(storage_module, "_MAX_INDEX_SHARD_VALUES", 2)
    monkeypatch.setattr(storage_module, "write_warning", capture)

    class UnexpectedArray:
        def __new__(cls, *_args, **_kwargs):
            raise AssertionError("oversized shard was materialized")

    monkeypatch.setattr(storage_module, "array", UnexpectedArray)
    with pytest.raises(ValueError, match="bounded row limit"):
        storage_module.read_index_rows(path)

    assert len(events) == 1
    event, fields = events[0]
    assert event == "filter_index_shard_retention_limit"
    assert fields["index_shard_row_limit"] == 2
    assert fields["observed_row_count"] == 3
    assert fields["retention_bounded"] is True
    assert fields["memory_retention_bounded"] is True
    assert fields["disk_retention_bounded"] is False


def test_metrics_storage_round_trips_validated_rows(tmp_path: Path) -> None:
    writer = MetricsWriter(tmp_path, max_shard_samples=1)
    writer.write_rows(
        (
            _FilterMetricsRow(0, "accept", {"score": 1}),
            _FilterMetricsRow(1, "reject", {"score": 0}),
        )
    )
    writer.close()

    assert list(read_metrics(tmp_path)) == [
        {"index": 0, "label": "accept", "metrics": {"score": 1}},
        {"index": 1, "label": "reject", "metrics": {"score": 0}},
    ]


def test_resume_indexes_remain_compact_and_complete(tmp_path: Path) -> None:
    path = prepare_filter_resume_dir(
        tmp_path / "cache",
        {"sample_count": 4},
        metrics=False,
    )
    write_filter_fragment(
        path,
        (0, 2),
        _FilterChunk(partitions={"accept": (0, 2)}, metrics=()),
    )
    write_filter_fragment(
        path,
        (1, 3),
        _FilterChunk(partitions={"reject": (1, 3)}, metrics=()),
    )

    completed = completed_filter_indexes(path, expected=4)
    assert isinstance(completed, CompactIndexes)
    assert tuple(completed) == (0, 1, 2, 3)


def test_map_style_default_shuffle_stays_available() -> None:
    rows = _Rows((0, 1, 2), "shuffle")

    groups: Iterator[Sequence[int]] = rows._shuffle(
        shuffle=False,
        seed=0,
        epoch=0,
        num_replicas=1,
        rank=0,
    )

    assert tuple(tuple(group) for group in groups) == ((0, 1, 2),)


class _SingletonOom:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def __call__(self, sample):
        value = _value(sample)
        self.calls.append(value)
        if value % 2:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return True


class _SingletonBatchOom(_SingletonOom):
    def call_batch(self, samples):
        return tuple(self(sample) for sample in samples)


class _SingletonPreparedOom(_SingletonBatchOom):
    def prepare_batch(self, samples):
        return samples

    def score_prepared(self, prepared):
        return self.call_batch(prepared)


@pytest.mark.parametrize(
    "predicate_type", [_SingletonOom, _SingletonBatchOom, _SingletonPreparedOom]
)
def test_singleton_oom_reject_is_audited_and_cached(
    tmp_path, monkeypatch, predicate_type
):
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    predicate = predicate_type()
    rule = FilterRule("oom-reject", lambda: predicate, oom_reject_limit=1)
    decisions = rule.bind(
        dataset_factory=_RowsFactory((0, 1, 2, 3), "oom-reject"),
        input_id="oom-reject-v1",
    )
    assert decisions.metrics
    _complete(decisions, device="cpu", batch_size=4, num_workers=0, write_workers=0)
    with decisions.open() as selected:
        assert selected.indices == (0, 2)
    records = list(decisions.iter_metrics())
    rejected = [row for row in records if row.label == "reject"]
    assert [row.sample_id for row in rejected] == ["oom-reject:1", "oom-reject:3"]
    assert all(
        row.metrics == {"reason": "oom", "error_type": "OutOfMemoryError"}
        for row in rejected
    )
    calls = list(predicate.calls)
    _complete(decisions, device="cpu", batch_size=4, num_workers=0, write_workers=0)
    assert predicate.calls == calls
    strict = FilterRule("oom-reject", lambda: predicate)
    assert strict.selection_id(input_id="oom-reject-v1") != decisions.selection_id
    with pytest.raises(torch.OutOfMemoryError):
        strict.bind(dataset_factory=_RowsFactory((0, 1), "strict")).produce(
            device="cpu", batch_size=2, num_workers=0, write_workers=0
        )


@pytest.mark.parametrize("batch_size", [1, 4])
def test_singleton_oom_limit_stops_systemic_failures(tmp_path, monkeypatch, batch_size):
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view = FilterRule("oom-limit", _SingletonBatchOom, oom_reject_limit=1).bind(
        dataset_factory=_RowsFactory((1, 3, 5, 7), "oom-limit"),
    )
    with pytest.raises(torch.OutOfMemoryError) as error:
        view.produce(
            device="cpu", batch_size=batch_size, num_workers=0, write_workers=0
        )
    assert any("oom_reject_limit=1" in note for note in error.value.__notes__)
    assert not view.status().sealed


def test_oom_rule_identity_pickle_and_non_oom_errors():
    from anydataset.filter.cache.identity import filter_path

    strict = FilterRule("oom", _SingletonOom)
    reject = FilterRule("oom", _SingletonOom, oom_reject_limit=2)
    different_limit = FilterRule("oom", _SingletonOom, oom_reject_limit=3)
    identity = {"kind": "logical", "input_id": "x"}
    assert (
        len({filter_path(rule, identity) for rule in (strict, reject, different_limit)})
        == 3
    )
    restored = pickle.loads(pickle.dumps(reject))
    assert restored == reject
    assert restored.oom_reject_limit == 2
    assert restored.factory()(_Rows((1,), "x")[0]).metrics["reason"] == "oom"
    for invalid in (0, -1, True, "reject"):
        with pytest.raises((TypeError, ValueError)):
            FilterRule("oom", _SingletonOom, oom_reject_limit=invalid)

    def broken(sample):
        raise ValueError("bad input")

    with pytest.raises(ValueError, match="bad input"):
        FilterRule("bad", lambda: broken, oom_reject_limit=1).factory()({})


def test_oom_factory_initialization_is_not_rejected():
    def broken():
        raise torch.OutOfMemoryError("model out of memory")

    with pytest.raises(torch.OutOfMemoryError):
        FilterRule("setup", broken, oom_reject_limit=1).factory()


def test_singleton_oom_reject_with_spawn_workers(tmp_path, monkeypatch):
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    decisions = FilterRule("spawn-oom", _SingletonBatchOom, oom_reject_limit=4).bind(
        dataset_factory=_RowsFactory(tuple(range(6)), "spawn-oom")
    )
    status = _complete(
        decisions,
        device=("cpu:0", "cpu:1"),
        batch_size=3,
        num_workers=0,
        write_workers=0,
        runtime=Runtime(process_start_method="spawn"),
    )
    assert status.counts == {"accept": 3, "reject": 3}
    assert [
        row.sample_id for row in decisions.iter_metrics() if row.label == "reject"
    ] == [
        "spawn-oom:1",
        "spawn-oom:3",
        "spawn-oom:5",
    ]


def test_oom_reject_resume_keeps_durable_rejections(tmp_path, monkeypatch):
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    calls = []
    fail = True

    def predicate(sample):
        value = _value(sample)
        calls.append(value)
        if value == 2 and fail:
            raise ValueError("stop after durable reject")
        if value == 1:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return True

    view = FilterRule("resume-oom", lambda: predicate, oom_reject_limit=1).bind(
        dataset_factory=_RowsFactory((0, 1, 2, 3), "resume-oom")
    )
    with pytest.raises(ValueError, match="stop after durable reject"):
        view.produce(device="cpu", num_workers=0, write_workers=0, commit_samples=2)
    fail = False
    view.produce(device="cpu", num_workers=0, write_workers=0, commit_samples=2)
    assert calls == [0, 1, 2, 2, 3]
    rejected = [row for row in view.iter_metrics() if row.label == "reject"]
    assert len(rejected) == 1
    assert rejected[0].sample_id == "resume-oom:1"
    assert rejected[0].metrics["reason"] == "oom"
