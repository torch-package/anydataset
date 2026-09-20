from __future__ import annotations

from cost_helpers import CostValues

import json
import os
import stat
import threading
import time
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from unittest import mock

import pytest
import torch

from anydataset._io.locking import FileLock, FileLockError
from anydataset._io.permissions import use_permissions
from anydataset._runtime.resume import CompactIndexes
from anydataset.dataset import CostBatching
from anydataset.dataset.abc import MapStyleABC
from anydataset.dataset.universe import DatasetUniverse
from anydataset.dataset.view import DecisionSet, SelectionView
from anydataset.provider_service import ProviderServer, RemoteProviderFactory
from anydataset.runtime import Runtime
from anydataset.store import (
    DatasetWriter,
    MaterializationStatus,
    pack_materialization_segments,
    pack_materializer_fragments,
)
from anydataset.permissions import WritePermissions
from anydataset.store.materialize import materializer as materializer_module
from anydataset.store.part import commit as store_parts
from anydataset.store.materialize.materializer import ViewMaterializer
from anydataset.store.materialize import segments as segment_module
from anydataset.store.materialize.segments import (
    CATALOG_FILENAME,
    CATALOG_SCHEMA_VERSION,
    SEGMENTS_DIRNAME,
    SegmentDataset,
    SegmentPublisher,
    producer_lock_path,
)
from anydataset.store.part.writer import DatasetFragmentWriter
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioReq,
    AudioView,
    Modality,
    Role,
    Schema,
    Sample,
    TextItem,
    TextReq,
    TextView,
)


_REF = (Role.DEFAULT, Modality.AUDIO)
_TEXT_REF = (Role.DEFAULT, Modality.TEXT)
_SCHEMA = cast(
    Schema,
    {
        _REF: AudioReq(
            views=frozenset({AudioView.LONGCAT}),
            meta=frozenset(),
        )
    },
)
_TEXT_SCHEMA = cast(
    Schema,
    {
        _TEXT_REF: TextReq(
            views=frozenset({TextView.TEXT}),
            meta=frozenset(),
        )
    },
)


class _Source(MapStyleABC):
    def __init__(self, count: int, *, sealed: bool = True) -> None:
        self.count = count
        self.sealed = sealed

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> Sample:
        return cast(
            Sample,
            {
                _REF: AudioItem(
                    views={
                        AudioView.WAVEFORM: (
                            torch.tensor([[float(index)]], dtype=torch.float32),
                            16_000,
                        )
                    },
                    meta={AudioMeta.DURATION: 1.0},
                )
            },
        )

    def sample_id(self, index: int) -> str:
        return f"source-{index}"


class _ClosableSource(_Source):
    def __init__(self, count: int, *, sealed: bool = True) -> None:
        super().__init__(count, sealed=sealed)
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1
        if self.close_calls > 1:
            raise AssertionError("source must be closed exactly once")


@dataclass
class _SourceState:
    count: int
    sealed: bool = True
    calls: int = 0


@dataclass(frozen=True)
class _SourceFactory:
    state: _SourceState

    def __call__(self) -> _Source:
        self.state.calls += 1
        return _Source(self.state.count, sealed=self.state.sealed)


@dataclass
class _ProviderState:
    factories: int = 0
    samples: list[int] | None = None

    def __post_init__(self) -> None:
        if self.samples is None:
            self.samples = []


@dataclass(frozen=True)
class _ProviderFactory:
    state: _ProviderState
    fail_at: int | None = None

    def __call__(self, device: str) -> Any:
        self.state.factories += 1
        return _Provider(self.state, device, fail_at=self.fail_at)


@dataclass
class _Provider:
    state: _ProviderState
    device: str
    fail_at: int | None = None

    output = AudioView.LONGCAT

    def __call__(self, views: dict[Any, Any]) -> dict[str, torch.Tensor]:
        waveform, _sample_rate = views[AudioView.WAVEFORM]
        index = int(waveform.item())
        if index == self.fail_at:
            raise RuntimeError("provider failed")
        samples = self.state.samples
        if samples is None:
            raise RuntimeError("provider state was not initialized")
        samples.append(index)
        return {"semantic_codes": waveform.to(torch.int64) + 10}


@dataclass(frozen=True)
class _ClosableProviderFactory:
    close_calls: Path

    def __call__(self, device: str) -> _ClosableProvider:
        return _ClosableProvider(device, self.close_calls)


@dataclass
class _ClosableProvider:
    device: str
    close_calls: Path

    output = TextView.TEXT

    def __call__(self, views: dict[Any, Any]) -> str:
        return f"remote:{views[TextView.TEXT]}"

    def close(self) -> None:
        with self.close_calls.open("a", encoding="utf-8") as stream:
            stream.write("close\n")


class _TextSource(MapStyleABC):
    sealed = True

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> Sample:
        if index not in range(2):
            raise IndexError(index)
        return cast(
            Sample,
            {
                _TEXT_REF: TextItem(
                    views={TextView.TEXT: f"source-{index}"},
                )
            },
        )

    def sample_id(self, index: int) -> str:
        if index not in range(2):
            raise IndexError(index)
        return f"source-{index}"


@dataclass(frozen=True)
class _TextSourceFactory:
    def __call__(self) -> _TextSource:
        return _TextSource()


@dataclass
class _BlockingProviderState:
    second_started: threading.Event
    release: threading.Event


@dataclass(frozen=True)
class _BlockingProviderFactory:
    state: _BlockingProviderState

    def __call__(self, device: str) -> _BlockingProvider:
        return _BlockingProvider(self.state, device)


@dataclass
class _BlockingProvider:
    state: _BlockingProviderState
    device: str

    output = AudioView.LONGCAT

    def __call__(self, views: dict[Any, Any]) -> dict[str, torch.Tensor]:
        waveform, _sample_rate = views[AudioView.WAVEFORM]
        if int(waveform.item()) == 1:
            self.state.second_started.set()
            if not self.state.release.wait(timeout=5):
                raise TimeoutError("test provider release timed out")
        return {"semantic_codes": waveform.to(torch.int64) + 10}


def _materializer(
    output: Path,
    staging: Path,
    *,
    shuffle: bool = False,
    **options: Any,
) -> ViewMaterializer:
    return ViewMaterializer(
        output,
        staging_dir=staging,
        split="train",
        dataset_id="train",
        input_id="source-v1",
        provider_id="provider-v1",
        output=AudioView.LONGCAT,
        schema=_SCHEMA,
        shuffle=shuffle,
        fragment_samples=1,
        write_workers=0,
        **options,
    )


def _codes(sample: Any) -> int:
    item = cast(AudioItem, sample[_REF])
    value = cast(dict[str, torch.Tensor], item.views[AudioView.LONGCAT])
    return int(value["semantic_codes"].item())


def _materialized_sample(index: int) -> Sample:
    return cast(
        Sample,
        {
            _REF: AudioItem(
                views={
                    AudioView.LONGCAT: {"semantic_codes": torch.tensor([[index + 10]])}
                },
                meta={},
            )
        },
    )


def _write_materialized_fragment(
    fragments: Path,
    name: str,
    indexes: tuple[int, ...],
    *,
    provenance: dict[str, str],
) -> None:
    DatasetFragmentWriter(
        fragments / name,
        dataset_id="train",
        split="train",
        fragment_id=name,
        max_shard_samples=10,
        max_shard_bytes=None,
        provenance=provenance,
    ).write(
        tuple(
            (index, f"source-{index}", _materialized_sample(index)) for index in indexes
        )
    )


def _fail_factory() -> Any:
    raise AssertionError("consumer must not construct its source")


def test_live_segment_planning_broadcasts_setup_prefix(monkeypatch: Any) -> None:
    dataset = cast(SegmentDataset, object.__new__(SegmentDataset))
    dataset._follow = True
    calls: list[int] = []
    monkeypatch.setattr(SegmentDataset, "__len__", lambda _self: 7)

    def broadcast(length: int) -> int:
        calls.append(length)
        return 5

    monkeypatch.setattr(
        "anydataset.store.materialize.segments.broadcast_rank_length",
        broadcast,
    )

    assert dataset._planning_length() == 5
    assert calls == [7]


def test_fixed_segment_planning_keeps_local_prefix(monkeypatch: Any) -> None:
    dataset = cast(SegmentDataset, object.__new__(SegmentDataset))
    dataset._follow = False
    monkeypatch.setattr(SegmentDataset, "__len__", lambda _self: 7)
    monkeypatch.setattr(
        "anydataset.store.materialize.segments.broadcast_rank_length",
        lambda _length: pytest.fail("fixed segment planning synchronized ranks"),
    )

    assert dataset._planning_length() == 7


def test_consumer_open_is_read_only_before_first_segment(tmp_path: Path) -> None:
    materializer = _materializer(tmp_path / "output", tmp_path / "staging")

    dataset = materializer.open(dataset_factory=_fail_factory)
    try:
        assert len(dataset) == 0
    finally:
        dataset.close()

    assert not (tmp_path / "output" / CATALOG_FILENAME).exists()


def test_version_one_catalog_is_explicitly_rejected(tmp_path: Path) -> None:
    output = tmp_path / "output"
    output.mkdir()
    (output / CATALOG_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_id": "train",
                "split": "train",
                "provenance": {},
                "sealed": False,
                "entries": [],
            }
        ),
        encoding="utf-8",
    )
    materializer = _materializer(output, tmp_path / "staging")

    with pytest.raises(ValueError, match="Unsupported materialization catalog"):
        materializer.open(dataset_factory=_fail_factory)


def test_reopened_epoch_sees_new_prefix_while_old_epoch_is_fixed(
    tmp_path: Path,
) -> None:
    source_state = _SourceState(3, sealed=False)
    provider_state = _ProviderState()
    source = _SourceFactory(source_state)
    provider = _ProviderFactory(provider_state)
    materializer = _materializer(tmp_path / "output", tmp_path / "staging")

    first = materializer.produce(
        dataset_factory=source,
        provider_factory=provider,
        max_new_samples=2,
    )
    assert first == MaterializationStatus(
        output_dir=tmp_path / "output",
        expected_samples=3,
        completed_samples=2,
        sealed=False,
    )
    epoch_zero = materializer.open(dataset_factory=_fail_factory)
    assert len(epoch_zero) == 2
    assert [_codes(epoch_zero[index]) for index in range(2)] == [10, 11]

    source_state.count = 5
    source_state.sealed = True
    second = materializer.produce(
        dataset_factory=source,
        provider_factory=provider,
        max_new_samples=2,
    )
    assert second.completed_samples == 4
    assert not second.sealed
    third = materializer.produce(
        dataset_factory=source,
        provider_factory=provider,
        max_new_samples=2,
    )
    assert third.completed_samples == 5
    assert third.sealed
    assert len(epoch_zero) == 2

    epoch_one = materializer.open(dataset_factory=_fail_factory)
    try:
        assert len(epoch_one) == 5
        assert [_codes(sample) for sample in epoch_one.__getitems__([4, 0, 3, 4])] == [
            14,
            10,
            13,
            14,
        ]
        assert [epoch_one.sample_id(index) for index in range(5)] == [
            f"source-{index}" for index in range(5)
        ]
    finally:
        epoch_zero.close()
        epoch_one.close()
    assert provider_state.factories == 3
    assert provider_state.samples == [0, 1, 2, 3, 4]


def test_packed_unsealed_root_resumes_through_materializer(tmp_path: Path) -> None:
    source_state = _SourceState(4, sealed=False)
    provider_state = _ProviderState()
    source = _SourceFactory(source_state)
    provider = _ProviderFactory(provider_state)
    staging = tmp_path / "staging"
    original = _materializer(tmp_path / "original", staging)

    first = original.produce(
        dataset_factory=source,
        provider_factory=provider,
        max_new_samples=2,
    )
    assert first.completed_samples == 2
    assert not first.sealed

    packed_root = pack_materialization_segments(
        original.output_dir,
        tmp_path / "packed",
        group_size=2,
    )
    resumed = _materializer(packed_root, staging)
    second = resumed.produce(
        dataset_factory=source,
        provider_factory=provider,
        max_new_samples=2,
    )
    assert second.completed_samples == 4
    assert not second.sealed
    assert provider_state.samples == [0, 1, 2, 3]

    source_state.sealed = True
    final = resumed.produce(
        dataset_factory=source,
        provider_factory=provider,
        max_new_samples=1,
    )
    assert final.completed_samples == 4
    assert final.sealed
    assert provider_state.samples == [0, 1, 2, 3]

    dataset = resumed.open(dataset_factory=_fail_factory)
    try:
        assert [_codes(dataset[index]) for index in range(4)] == [10, 11, 12, 13]
    finally:
        dataset.close()


def test_bounded_produce_does_not_close_external_provider_server(
    tmp_path: Path,
) -> None:
    address = Path("/tmp") / f"anydataset-provider-{os.getpid()}-{id(tmp_path)}.sock"
    close_calls = tmp_path / "provider-close.calls"
    server = ProviderServer(
        address=address,
        provider_factory=_ClosableProviderFactory(close_calls),
        device="cpu",
    )
    materializer = ViewMaterializer(
        tmp_path / "output",
        staging_dir=tmp_path / "staging",
        split="train",
        dataset_id="train",
        input_id="source-v1",
        provider_id="provider-v1",
        output=TextView.TEXT,
        schema=_TEXT_SCHEMA,
        fragment_samples=1,
        write_workers=0,
        runtime=Runtime(server_start_method=server.start_method),
    )
    source = _TextSourceFactory()
    remote = RemoteProviderFactory(TextView.TEXT, {"cpu": address})

    with server:
        first = materializer.produce(
            dataset_factory=source,
            provider_factory=remote,
            max_new_samples=1,
        )
        second = materializer.produce(
            dataset_factory=source,
            provider_factory=remote,
            max_new_samples=1,
        )
        assert first.completed_samples == 1
        assert second.completed_samples == 2
        assert second.sealed
        assert not close_calls.exists()

    assert close_calls.read_text(encoding="utf-8").splitlines() == ["close"]


def test_producer_logs_shared_worker_and_run_performance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ANYDATASET_HOME", str(home))
    source = _SourceFactory(_SourceState(3, sealed=False))
    provider = _ProviderFactory(_ProviderState())
    materializer = _materializer(tmp_path / "output", tmp_path / "staging")

    status = materializer.produce(
        dataset_factory=source,
        provider_factory=provider,
        max_new_samples=2,
    )
    events = [
        json.loads(line)
        for path in sorted((home / "logs").glob("*/events.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]

    assert status.completed_samples == 2
    worker = [
        entry["fields"]
        for entry in events
        if entry["event"] == "materializer_worker_summary"
    ][-1]
    assert worker["provider_load_seconds"] >= 0.0
    assert worker["provider_samples"] == 2
    assert worker["writer_samples"] == 2
    assert "ordered" not in worker

    run = [
        entry["fields"]
        for entry in events
        if entry["event"] == "materializer_run_summary"
    ][-1]
    assert run["operation"] == "produce"
    assert run["target_samples"] == 2
    assert run["provider_samples"] == 2
    assert run["commit_seconds"] >= 0.0
    assert "ordered" not in run
    report_path = Path(run["report_path"])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["schema_version"] == 1
    assert report["report"] == "run-summary"
    assert report["fields"]["operation"] == "produce"
    assert report["fields"]["target_samples"] == 2
    assert isinstance(report["fields"]["performance_warnings"], list)


def test_producer_logs_cost_aware_plan_performance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ANYDATASET_HOME", str(home))
    source = _SourceFactory(_SourceState(3, sealed=False))
    materializer = _materializer(
        tmp_path / "output",
        tmp_path / "staging",
        costs=CostValues((2, 3, 1)),
        cost_name="input_tokens",
        max_batch_memory=4,
        cost_batching=CostBatching(
            cost_aggregation="padded_max",
            planning_window=8,
            max_padding_ratio=0.5,
            ordered=True,
        ),
        work_metrics={"output_units": lambda _sample: 2.5},
    )

    materializer.produce(
        dataset_factory=source,
        provider_factory=_ProviderFactory(_ProviderState()),
        max_new_samples=2,
    )
    events = [
        json.loads(line)
        for path in sorted((home / "logs").glob("*/events.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    worker = [
        entry["fields"]
        for entry in events
        if entry["event"] == "materializer_worker_summary"
    ][-1]
    run = [
        entry["fields"]
        for entry in events
        if entry["event"] == "materializer_run_summary"
    ][-1]

    for fields in (worker, run):
        assert fields["cost_name"] == "input_tokens"
        assert fields["max_batch_memory"] == 4
        assert fields["cost_aggregation"] == "padded_max"
        assert fields["planning_window"] == 8
        assert fields["max_padding_ratio"] == 0.5
        assert fields["ordered"] is True
        assert fields["planned_batches"] == 2
        assert fields["planned_samples"] == 2
        assert fields["sample_cost_sum"] == 5
        assert fields["batch_cost_mean"] == 2.5
        assert fields["batch_budget_utilization_mean"] == 0.625
        assert fields["batch_budget_utilization_max"] == 0.75
        assert fields["work_units"]["output_units"]["count"] == 2
        assert fields["work_units"]["output_units"]["sum"] == 5.0
        assert fields["work_units"]["output_units"]["provider_units_per_second"] > 0.0
        assert fields["work_units"]["output_units"]["wall_clock_units_per_second"] > 0.0


def test_multi_device_producer_publishes_dense_segment_prefixes(
    tmp_path: Path,
) -> None:
    source = _SourceFactory(_SourceState(5))
    materializer = ViewMaterializer(
        tmp_path / "output",
        staging_dir=tmp_path / "staging",
        split="train",
        dataset_id="train",
        input_id="source-v1",
        provider_id="provider-v1",
        output=AudioView.LONGCAT,
        schema=_SCHEMA,
        fragment_samples=2,
        write_workers=0,
    )

    status = materializer.produce(
        dataset_factory=source,
        provider_factory=_ProviderFactory(_ProviderState()),
        device=("cpu:0", "cpu:1"),
        max_new_samples=5,
    )

    assert status == MaterializationStatus(
        output_dir=tmp_path / "output",
        expected_samples=5,
        completed_samples=5,
        sealed=True,
    )
    catalog = json.loads(
        (tmp_path / "output" / CATALOG_FILENAME).read_text(encoding="utf-8")
    )
    assert catalog["schema_version"] == CATALOG_SCHEMA_VERSION
    assert sum(entry["sample_count"] for entry in catalog["entries"]) == 5
    assert all(
        entry["store_path"].startswith(f"{SEGMENTS_DIRNAME}/")
        for entry in catalog["entries"]
    )
    dataset = materializer.open(dataset_factory=_fail_factory)
    try:
        assert [_codes(dataset[index]) for index in range(5)] == [10, 11, 12, 13, 14]
    finally:
        dataset.close()


def test_segment_catalog_explicit_permissions_follow_umask(
    tmp_path: Path,
) -> None:
    root = tmp_path / "output"
    fragments = tmp_path / "fragments"
    permissions = WritePermissions(file=0o664, directory=0o775)
    inherited = WritePermissions(file=0o600, directory=0o700)
    umask = 0o027
    previous_umask = os.umask(umask)
    try:
        with use_permissions(inherited):
            publisher = SegmentPublisher(
                root,
                fragments,
                dataset_id="train",
                split="train",
                provenance={"input_id": "source-v1"},
                schema=_SCHEMA,
                max_shard_samples=10,
                max_shard_bytes=None,
                completed=(),
                permissions=permissions,
            )
            publisher.seal()
            publisher.close()
    finally:
        os.umask(previous_umask)

    assert stat.S_IMODE(root.stat().st_mode) == permissions.directory & ~umask
    assert (
        stat.S_IMODE((root / CATALOG_FILENAME).stat().st_mode)
        == permissions.file & ~umask
    )
    assert json.loads((root / CATALOG_FILENAME).read_text())["sealed"] is True


def test_segment_catalog_inherits_active_permissions_when_unset(
    tmp_path: Path,
) -> None:
    root = tmp_path / "output"
    fragments = tmp_path / "fragments"
    provenance = {"input_id": "source-v1"}
    DatasetFragmentWriter(
        fragments / "first",
        dataset_id="train",
        split="train",
        fragment_id="first",
        max_shard_samples=10,
        max_shard_bytes=None,
        provenance=provenance,
    ).write(((0, "source-0", _materialized_sample(0)),))
    permissions = WritePermissions(file=0o664, directory=0o775)
    umask = 0o027
    previous_umask = os.umask(umask)
    try:
        with use_permissions(permissions):
            publisher = SegmentPublisher(
                root,
                fragments,
                dataset_id="train",
                split="train",
                provenance=provenance,
                schema=_SCHEMA,
                max_shard_samples=10,
                max_shard_bytes=None,
                completed=(),
            )
            publisher.record((0,))
            publisher.seal()
            publisher.close()
    finally:
        os.umask(previous_umask)

    for path in (root, *root.rglob("*")):
        requested = permissions.directory if path.is_dir() else permissions.file
        expected = requested & ~umask
        assert stat.S_IMODE(path.stat().st_mode) == expected, path
    assert json.loads((root / CATALOG_FILENAME).read_text())["sealed"] is True


def test_each_durable_fragment_publishes_its_dense_prefix(tmp_path: Path) -> None:
    output = tmp_path / "output"
    fragments = tmp_path / "staging" / "fragments"
    fragments.mkdir(parents=True)
    materializer = _materializer(output, tmp_path / "staging")
    provenance = materializer._provenance

    def write_fragment(name: str, indexes: tuple[int, ...]) -> None:
        DatasetFragmentWriter(
            fragments / name,
            dataset_id="train",
            split="train",
            fragment_id=name,
            max_shard_samples=10,
            max_shard_bytes=None,
            provenance=provenance,
        ).write(
            tuple(
                (index, f"source-{index}", _materialized_sample(index))
                for index in indexes
            )
        )

    write_fragment("even", (0, 2))
    publisher = SegmentPublisher(
        output,
        fragments,
        dataset_id="train",
        split="train",
        provenance=provenance,
        schema=_SCHEMA,
        max_shard_samples=10,
        max_shard_bytes=None,
        completed=(),
    )
    live = materializer.open_live(dataset_factory=_fail_factory, poll_interval=0.005)
    try:
        publisher.record((0, 2))
        publisher.publish()
        live.refresh()
        assert len(live) == 1
        assert _codes(live[0]) == 10
        # The fragment crosses the first segment boundary, so GC must retain
        # it until its suffix index is committed as well.
        assert (fragments / "even").is_dir()

        write_fragment("odd", (1, 3))
        publisher.record((1, 3))
        publisher.publish()
        live.refresh()
        assert len(live) == 4
        assert [_codes(live[index]) for index in range(4)] == [10, 11, 12, 13]
        assert not (fragments / "even").exists()
        assert not (fragments / "odd").exists()
    finally:
        live.close()
        publisher.close()


def test_fixed_prefix_is_retained_while_variable_delta_is_gc(
    tmp_path: Path,
) -> None:
    provenance = {"input_id": "source-v1"}
    source = tmp_path / "source-fragments"
    _write_materialized_fragment(
        source, "source", tuple(range(5)), provenance=provenance
    )
    packed = pack_materializer_fragments(
        source,
        tmp_path / "packed-fragments",
        layout="fixed",
        fragment_samples=2,
    )
    layout = json.loads((packed / "layout.json").read_text(encoding="utf-8"))
    fixed_paths = tuple(packed / name for name in layout["fixed_fragments"])

    publisher = SegmentPublisher(
        tmp_path / "output",
        packed,
        dataset_id="train",
        split="train",
        provenance=provenance,
        schema=_SCHEMA,
        max_shard_samples=10,
        max_shard_bytes=None,
        completed=(),
    )
    try:
        publisher.record(tuple(range(5)))
        publisher.publish()
        assert all(path.is_dir() for path in fixed_paths)

        _write_materialized_fragment(
            packed,
            "delta",
            (5, 6),
            provenance=provenance,
        )
        publisher.record((5, 6))
        publisher.publish()
        assert not (packed / "delta").exists()
        assert all(path.is_dir() for path in fixed_paths)
    finally:
        publisher.close()


def test_segment_publisher_links_immutable_fragment_payloads(
    tmp_path: Path,
) -> None:
    provenance = {"input_id": "source-v1"}
    fragments = tmp_path / "fragments"
    _write_materialized_fragment(fragments, "fragment-0", (0,), provenance=provenance)

    publisher = SegmentPublisher(
        tmp_path / "output",
        fragments,
        dataset_id="train",
        split="train",
        provenance=provenance,
        schema=_SCHEMA,
        max_shard_samples=10,
        max_shard_bytes=None,
        completed=(),
    )
    try:
        with mock.patch.object(
            store_parts.os,
            "link",
            wraps=os.link,
        ) as link:
            publisher.record((0,))
            publisher.publish()
        # The immutable fragment tar and its optional offset index are linked
        # into the segment; no payload bytes are copied on this filesystem.
        assert link.call_count >= 1
    finally:
        publisher.close()


def test_segment_gc_retries_leftovers_after_interrupted_cleanup(
    tmp_path: Path,
) -> None:
    output = tmp_path / "output"
    fragments = tmp_path / "staging" / "fragments"
    fragments.mkdir(parents=True)
    provenance = {"input_id": "source-v1"}
    _write_materialized_fragment(
        fragments,
        "first",
        (0,),
        provenance=provenance,
    )

    original_rmtree = segment_module.shutil.rmtree
    calls = 0

    def fail_once(path: Path) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("simulated interrupted cleanup")
        original_rmtree(path)

    publisher = SegmentPublisher(
        output,
        fragments,
        dataset_id="train",
        split="train",
        provenance=provenance,
        schema=_SCHEMA,
        max_shard_samples=10,
        max_shard_bytes=None,
        completed=(),
    )
    with mock.patch.object(segment_module.shutil, "rmtree", fail_once):
        publisher.record((0,))
        publisher.publish()
    publisher.close()
    assert (fragments / "first").is_dir()

    # A fresh publisher treats the catalog watermark as durable and retries
    # the leftover GC even though the old fragment is no longer needed.
    restarted = SegmentPublisher(
        output,
        fragments,
        dataset_id="train",
        split="train",
        provenance=provenance,
        schema=_SCHEMA,
        max_shard_samples=10,
        max_shard_bytes=None,
        completed=(),
    )
    try:
        assert restarted.sample_count == 1
        assert not (fragments / "first").exists()
    finally:
        restarted.close()


def test_segment_publisher_records_without_waiting_and_coalesces_watermark(
    tmp_path: Path,
) -> None:
    output = tmp_path / "output"
    fragments = tmp_path / "staging" / "fragments"
    fragments.mkdir(parents=True)
    provenance = {"input_id": "source-v1"}
    for name, indexes in (
        ("first", (0,)),
        ("second", (1,)),
        ("third", (2,)),
    ):
        _write_materialized_fragment(
            fragments,
            name,
            indexes,
            provenance=provenance,
        )
    publisher = SegmentPublisher(
        output,
        fragments,
        dataset_id="train",
        split="train",
        provenance=provenance,
        schema=_SCHEMA,
        max_shard_samples=10,
        max_shard_bytes=None,
        completed=(),
    )

    original_commit = segment_module.commit_store_fragments
    first_started = threading.Event()
    release_first = threading.Event()
    record_returned = threading.Event()
    publish_returned = threading.Event()
    record_errors: list[BaseException] = []
    publish_errors: list[BaseException] = []
    calls: list[tuple[int, int]] = []
    active = 0
    max_active = 0

    def gated_commit(*args: Any, **kwargs: Any) -> Path:
        nonlocal active, max_active
        calls.append((kwargs["sample_start"], kwargs["expected_sample_count"]))
        active += 1
        max_active = max(max_active, active)
        try:
            if len(calls) == 1:
                first_started.set()
                if not release_first.wait(timeout=5):
                    raise TimeoutError("test commit release timed out")
            return original_commit(*args, **kwargs)
        finally:
            active -= 1

    def record_first() -> None:
        try:
            publisher.record((0,))
        except BaseException as error:
            record_errors.append(error)
        finally:
            record_returned.set()

    def wait_for_publish() -> None:
        try:
            publisher.publish()
        except BaseException as error:
            publish_errors.append(error)
        finally:
            publish_returned.set()

    record_thread = threading.Thread(target=record_first)
    publish_thread: threading.Thread | None = None
    with mock.patch.object(segment_module, "commit_store_fragments", gated_commit):
        record_thread.start()
        try:
            assert first_started.wait(timeout=5)
            assert record_returned.wait(timeout=1)
            assert record_errors == []

            publisher.record((1,))
            publisher.record((2,))
            publish_thread = threading.Thread(target=wait_for_publish)
            publish_thread.start()
            assert not publish_returned.wait(timeout=0.05)

            release_first.set()
            assert publish_returned.wait(timeout=5)
        finally:
            release_first.set()
            record_thread.join(timeout=5)
            if publish_thread is not None:
                publish_thread.join(timeout=5)
            publisher.close()

    assert not record_thread.is_alive()
    assert publish_thread is not None and not publish_thread.is_alive()
    assert publish_errors == []
    assert calls == [(0, 1), (1, 2)]
    assert max_active == 1
    assert publisher.sample_count == 3


def test_segment_publisher_commit_failure_is_sticky(tmp_path: Path) -> None:
    output = tmp_path / "output"
    fragments = tmp_path / "staging" / "fragments"
    fragments.mkdir(parents=True)
    provenance = {"input_id": "source-v1"}
    _write_materialized_fragment(
        fragments,
        "first",
        (0,),
        provenance=provenance,
    )
    publisher = SegmentPublisher(
        output,
        fragments,
        dataset_id="train",
        split="train",
        provenance=provenance,
        schema=_SCHEMA,
        max_shard_samples=10,
        max_shard_bytes=None,
        completed=(),
    )
    failure = RuntimeError("commit failed")

    with mock.patch.object(
        segment_module,
        "commit_store_fragments",
        side_effect=failure,
    ):
        publisher.record((0,))
        for action in (
            publisher.publish,
            lambda: publisher.record((1,)),
            publisher.publish,
            publisher.seal,
            publisher.close,
        ):
            with pytest.raises(RuntimeError) as raised:
                action()
            assert raised.value is failure

    assert publisher._thread is not None
    assert not publisher._thread.is_alive()


def test_segment_publisher_close_drains_and_joins(tmp_path: Path) -> None:
    output = tmp_path / "output"
    fragments = tmp_path / "staging" / "fragments"
    fragments.mkdir(parents=True)
    provenance = {"input_id": "source-v1"}
    _write_materialized_fragment(
        fragments,
        "first",
        (0,),
        provenance=provenance,
    )
    publisher = SegmentPublisher(
        output,
        fragments,
        dataset_id="train",
        split="train",
        provenance=provenance,
        schema=_SCHEMA,
        max_shard_samples=10,
        max_shard_bytes=None,
        completed=(),
    )

    original_commit = segment_module.commit_store_fragments
    commit_started = threading.Event()
    release_commit = threading.Event()
    close_returned = threading.Event()
    close_errors: list[BaseException] = []

    def gated_commit(*args: Any, **kwargs: Any) -> Path:
        commit_started.set()
        if not release_commit.wait(timeout=5):
            raise TimeoutError("test commit release timed out")
        return original_commit(*args, **kwargs)

    def close() -> None:
        try:
            publisher.close()
        except BaseException as error:
            close_errors.append(error)
        finally:
            close_returned.set()

    close_thread = threading.Thread(target=close)
    with mock.patch.object(segment_module, "commit_store_fragments", gated_commit):
        publisher.record((0,))
        assert commit_started.wait(timeout=5)
        close_thread.start()
        try:
            assert not close_returned.wait(timeout=0.05)
            release_commit.set()
            assert close_returned.wait(timeout=5)
        finally:
            release_commit.set()
            close_thread.join(timeout=5)

    assert not close_thread.is_alive()
    assert close_errors == []
    assert publisher.sample_count == 1
    assert publisher._thread is not None
    assert not publisher._thread.is_alive()
    with pytest.raises(RuntimeError, match="closed"):
        publisher.record((1,))


def test_segment_publisher_passes_only_overlapping_fragments(
    tmp_path: Path,
) -> None:
    output = tmp_path / "output"
    fragments = tmp_path / "staging" / "fragments"
    fragments.mkdir(parents=True)
    provenance = {"input_id": "source-v1"}

    def write_fragment(name: str, indexes: tuple[int, ...]) -> None:
        DatasetFragmentWriter(
            fragments / name,
            dataset_id="train",
            split="train",
            fragment_id=name,
            max_shard_samples=10,
            max_shard_bytes=None,
            provenance=provenance,
        ).write(
            tuple(
                (index, f"source-{index}", _materialized_sample(index))
                for index in indexes
            )
        )

    write_fragment("first", (0, 1))
    write_fragment("middle", (2, 3))
    write_fragment("last", (4, 5))
    publisher = SegmentPublisher(
        output,
        fragments,
        dataset_id="train",
        split="train",
        provenance=provenance,
        schema=_SCHEMA,
        max_shard_samples=10,
        max_shard_bytes=None,
        completed=(),
    )

    original_commit = segment_module.commit_store_fragments
    calls: list[tuple[Path, ...]] = []

    def capture_commit(*args: Any, **kwargs: Any) -> Path:
        selected = kwargs.get("fragment_paths")
        assert selected is not None
        calls.append(tuple(Path(path) for path in selected))
        return original_commit(*args, **kwargs)

    try:
        with mock.patch.object(
            segment_module,
            "commit_store_fragments",
            capture_commit,
        ):
            publisher.record((0, 1, 2, 3))
            publisher.publish()
    finally:
        publisher.close()

    assert calls == [(fragments / "first", fragments / "middle")]
    assert publisher.sample_count == 4


def test_segment_publisher_replaces_completion_state_with_compact_snapshot(
    tmp_path: Path,
) -> None:
    output = tmp_path / "output"
    fragments = tmp_path / "staging" / "fragments"
    fragments.mkdir(parents=True)
    provenance = {"input_id": "source-v1"}

    for name, indexes in (("prefix", (0, 1)), ("suffix", (2, 3))):
        DatasetFragmentWriter(
            fragments / name,
            dataset_id="train",
            split="train",
            fragment_id=name,
            max_shard_samples=10,
            max_shard_bytes=None,
            provenance=provenance,
        ).write(
            tuple(
                (index, f"source-{index}", _materialized_sample(index))
                for index in indexes
            )
        )

    publisher = SegmentPublisher(
        output,
        fragments,
        dataset_id="train",
        split="train",
        provenance=provenance,
        schema=_SCHEMA,
        max_shard_samples=10,
        max_shard_bytes=None,
        completed=(),
    )
    try:
        publisher.record((2, 3))
        assert publisher._completed_new == {2, 3}

        snapshot = CompactIndexes(4, array("q", range(4)))
        publisher.record(snapshot)
        publisher.publish()

        assert publisher.sample_count == 4
        assert publisher._completed_new == set()
        assert publisher._completed_compact == [snapshot]
    finally:
        publisher.close()


def test_provider_failure_keeps_committed_prefix_readable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _SourceState(3)
    materializer = _materializer(tmp_path / "output", tmp_path / "staging")
    publishers: list[SegmentPublisher] = []

    class TrackingSegmentPublisher(SegmentPublisher):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            publishers.append(self)

    monkeypatch.setattr(
        materializer_module,
        "SegmentPublisher",
        TrackingSegmentPublisher,
    )

    with pytest.raises(RuntimeError, match="provider failed"):
        materializer.produce(
            dataset_factory=_SourceFactory(state),
            provider_factory=_ProviderFactory(_ProviderState(), fail_at=1),
            max_new_samples=2,
        )

    assert len(publishers) == 1
    publisher_thread = publishers[0]._thread
    assert publisher_thread is None or not publisher_thread.is_alive()
    dataset = materializer.open(dataset_factory=_fail_factory)
    try:
        assert len(dataset) == 1
        assert _codes(dataset[0]) == 10
    finally:
        dataset.close()


def test_resume_continues_after_the_committed_watermark(
    tmp_path: Path,
) -> None:
    source = _SourceFactory(_SourceState(3))
    materializer = _materializer(tmp_path / "output", tmp_path / "staging")
    failed_state = _ProviderState()
    with pytest.raises(RuntimeError, match="provider failed"):
        materializer.produce(
            dataset_factory=source,
            provider_factory=_ProviderFactory(failed_state, fail_at=1),
            max_new_samples=2,
        )
    assert failed_state.samples == [0]

    resumed_state = _ProviderState()
    resumed = materializer.produce(
        dataset_factory=source,
        provider_factory=_ProviderFactory(resumed_state),
        max_new_samples=2,
    )
    assert resumed.completed_samples == 3
    assert resumed_state.samples == [1, 2]

    unused = _ProviderState()
    materializer.produce(
        dataset_factory=source,
        provider_factory=_ProviderFactory(unused),
        max_new_samples=2,
    )
    assert unused.factories == 0


def test_segment_gc_removes_committed_fragments_and_resume_uses_catalog(
    tmp_path: Path,
) -> None:
    state = _SourceState(3, sealed=False)
    source = _SourceFactory(state)
    staging = tmp_path / "staging"
    materializer = _materializer(tmp_path / "output", staging)

    first_provider = _ProviderState()
    first = materializer.produce(
        dataset_factory=source,
        provider_factory=_ProviderFactory(first_provider),
        max_new_samples=1,
    )
    assert first.completed_samples == 1
    assert first_provider.samples == [0]
    assert not tuple(
        path for path in staging.iterdir() if path.name.startswith("batch-")
    )

    second_provider = _ProviderState()
    second = materializer.produce(
        dataset_factory=source,
        provider_factory=_ProviderFactory(second_provider),
        max_new_samples=1,
    )
    assert second.completed_samples == 2
    # The deleted [0, 1) fragment is represented by the catalog watermark,
    # so the resumed producer computes only the next sample.
    assert second_provider.samples == [1]
    assert not tuple(
        path for path in staging.iterdir() if path.name.startswith("batch-")
    )


def test_reopen_observes_commits_before_producer_returns(tmp_path: Path) -> None:
    materializer = _materializer(tmp_path / "output", tmp_path / "staging")
    state = _BlockingProviderState(threading.Event(), threading.Event())
    errors: list[BaseException] = []

    initial = materializer.open(dataset_factory=_fail_factory)

    def produce() -> None:
        try:
            materializer.produce(
                dataset_factory=_SourceFactory(_SourceState(2)),
                provider_factory=_BlockingProviderFactory(state),
                max_new_samples=2,
            )
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=produce)
    committed: MapStyleABC | None = None
    thread.start()
    try:
        assert state.second_started.wait(timeout=5)
        deadline = time.monotonic() + 5
        while materializer.status().completed_samples < 1:
            if errors or not thread.is_alive():
                pytest.fail(f"producer stopped before publishing: {errors!r}")
            if time.monotonic() >= deadline:
                pytest.fail("publisher did not commit while the provider was blocked")
            time.sleep(0.005)

        assert materializer.status().writer_active
        committed = materializer.open(dataset_factory=_fail_factory)
        assert len(initial) == 0
        assert len(committed) == 1
        assert _codes(committed[0]) == 10
    finally:
        state.release.set()
        thread.join(timeout=5)
        initial.close()
        if committed is not None:
            committed.close()

    assert not thread.is_alive()
    assert errors == []
    assert not materializer.status().writer_active
    complete = materializer.open(dataset_factory=_fail_factory)
    try:
        assert len(complete) == 2
    finally:
        complete.close()


def test_selection_projects_onto_committed_prefix(tmp_path: Path) -> None:
    state = _SourceState(3, sealed=False)
    materializer = _materializer(tmp_path / "output", tmp_path / "staging")
    materializer.produce(
        dataset_factory=_SourceFactory(state),
        provider_factory=_ProviderFactory(_ProviderState()),
        max_new_samples=2,
    )
    materializer.produce(
        dataset_factory=_SourceFactory(state),
        provider_factory=_ProviderFactory(_ProviderState()),
        max_new_samples=2,
    )

    def selection_factory() -> SelectionView:
        universe = DatasetUniverse(_Source(5, sealed=False))
        selected = DecisionSet(
            universe,
            (True, False, True, False, True),
        ).select(True)
        return SelectionView(universe, (selected,))

    dataset = materializer.open(
        dataset_factory=_fail_factory,
        selection_factory=selection_factory,
    )
    try:
        assert len(dataset) == 2
        assert [dataset.sample_id(index) for index in range(2)] == [
            "source-0",
            "source-2",
        ]
    finally:
        dataset.close()


def test_open_live_projects_selection_onto_growing_commits(tmp_path: Path) -> None:
    source_state = _SourceState(5, sealed=True)
    provider_state = _ProviderState()
    source = _SourceFactory(source_state)
    provider = _ProviderFactory(provider_state)
    materializer = _materializer(tmp_path / "output", tmp_path / "staging")
    materializer.produce(
        dataset_factory=source,
        provider_factory=provider,
        max_new_samples=2,
    )

    def selection_factory() -> SelectionView:
        universe = DatasetUniverse(_Source(5, sealed=True))
        selected = DecisionSet(
            universe,
            (True, False, True, False, True),
        ).select(True)
        return SelectionView(universe, (selected,))

    live = materializer.open_live(
        dataset_factory=_fail_factory,
        selection_factory=selection_factory,
        poll_interval=0.005,
    )
    try:
        assert [_codes(sample) for sample in live] == [10]
        assert not live.sealed

        materializer.produce(
            dataset_factory=source,
            provider_factory=provider,
            max_new_samples=2,
        )
        materializer.produce(
            dataset_factory=source,
            provider_factory=provider,
            max_new_samples=2,
        )

        live.refresh()
        assert [_codes(sample) for sample in live] == [10, 12, 14]
        assert live.sealed
        assert provider_state.samples == [0, 1, 2, 3, 4]
    finally:
        live.close()


def test_open_live_closes_identity_input_when_target_open_fails(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = _ClosableSource(1)
    materializer = ViewMaterializer(
        tmp_path / "output",
        staging_dir=tmp_path / "staging",
        split="train",
        dataset_id="train",
        input_id_factory=lambda dataset: "source-v1",
        provider_id="provider-v1",
        output=AudioView.LONGCAT,
        schema=_SCHEMA,
        fragment_samples=1,
        write_workers=0,
    )

    def fail_open(*args: Any, **kwargs: Any) -> MapStyleABC:
        del args, kwargs
        raise RuntimeError("target open failed")

    monkeypatch.setattr(
        "anydataset.store.materialize.materializer.open_live_segmented_dataset",
        fail_open,
    )

    with pytest.raises(RuntimeError, match="target open failed"):
        materializer.open_live(
            dataset_factory=lambda: source,
        )

    assert source.close_calls == 1


def test_shared_root_rejects_identity_mismatch(tmp_path: Path) -> None:
    output = tmp_path / "output"
    source = _SourceFactory(_SourceState(1))
    materializer = _materializer(output, tmp_path / "staging")
    materializer.produce(
        dataset_factory=source,
        provider_factory=_ProviderFactory(_ProviderState()),
    )

    mismatch = ViewMaterializer(
        output,
        staging_dir=tmp_path / "other-staging",
        split="train",
        dataset_id="train",
        input_id="different-source",
        provider_id="provider-v1",
        output=AudioView.LONGCAT,
        schema=_SCHEMA,
    )
    with pytest.raises(ValueError, match="provenance does not match"):
        mismatch.open(dataset_factory=_fail_factory)


def test_second_producer_is_rejected_by_call_scoped_lease(tmp_path: Path) -> None:
    output = tmp_path / "output"
    materializer = _materializer(output, tmp_path / "staging")
    with FileLock(producer_lock_path(output)):
        with pytest.raises(FileLockError, match="already held"):
            materializer.produce(
                dataset_factory=_SourceFactory(_SourceState(1)),
                provider_factory=_ProviderFactory(_ProviderState()),
            )


def test_producer_lock_explicit_permissions_follow_umask(tmp_path: Path) -> None:
    output = tmp_path / "output"
    permissions = WritePermissions(file=0o664, directory=0o775)
    materializer = ViewMaterializer(
        output,
        staging_dir=tmp_path / "staging",
        split="train",
        dataset_id="train",
        input_id="source-v1",
        provider_id="provider-v1",
        output=AudioView.LONGCAT,
        schema=_SCHEMA,
        fragment_samples=1,
        write_workers=0,
        permissions=permissions,
    )
    umask = 0o027
    previous_umask = os.umask(umask)
    try:
        materializer.produce(
            dataset_factory=_SourceFactory(_SourceState(1)),
            provider_factory=_ProviderFactory(_ProviderState()),
            max_new_samples=1,
        )
    finally:
        os.umask(previous_umask)

    assert (
        stat.S_IMODE(producer_lock_path(output).stat().st_mode)
        == permissions.file & ~umask
    )


def test_growing_input_may_not_shrink(tmp_path: Path) -> None:
    state = _SourceState(3, sealed=False)
    source = _SourceFactory(state)
    materializer = _materializer(tmp_path / "output", tmp_path / "staging")
    materializer.produce(
        dataset_factory=source,
        provider_factory=_ProviderFactory(_ProviderState()),
    )

    state.count = 2
    with pytest.raises(ValueError, match="growing-input staging state"):
        materializer.produce(
            dataset_factory=source,
            provider_factory=_ProviderFactory(_ProviderState()),
        )


def test_legacy_ready_store_remains_readable_without_factories(tmp_path: Path) -> None:
    output = tmp_path / "output"
    materializer = _materializer(output, tmp_path / "staging")
    output_id = materializer._output_id
    assert output_id is not None
    DatasetWriter(
        output,
        dataset_id="train",
        split="train",
        provenance={
            "input_id": "source-v1",
            "provider_id": "provider-v1",
            "output_id": output_id,
        },
    ).write(
        [
            {
                _REF: AudioItem(
                    views={AudioView.LONGCAT: {"semantic_codes": torch.tensor([[17]])}}
                )
            }
        ]
    )

    dataset = materializer.open(dataset_factory=_fail_factory)
    try:
        assert len(dataset) == 1
        assert _codes(dataset[0]) == 17
    finally:
        dataset.close()


def test_status_reads_only_committed_catalog(tmp_path: Path) -> None:
    materializer = _materializer(tmp_path / "output", tmp_path / "staging")
    empty = materializer.status()
    assert (empty.expected_samples, empty.completed_samples, empty.sealed) == (
        None,
        0,
        False,
    )

    source = _SourceFactory(_SourceState(2))
    provider = _ProviderFactory(_ProviderState())
    materializer.produce(dataset_factory=source, provider_factory=provider)
    committed = materializer.status()
    assert (
        committed.expected_samples,
        committed.completed_samples,
        committed.sealed,
    ) == (None, 1, False)
    partial = materializer.status(dataset_factory=source)
    assert (partial.expected_samples, partial.completed_samples, partial.sealed) == (
        2,
        1,
        False,
    )
    materializer.produce(dataset_factory=source, provider_factory=provider)
    committed = materializer.status()
    assert (
        committed.expected_samples,
        committed.completed_samples,
        committed.sealed,
    ) == (2, 2, True)
    ready = materializer.status(dataset_factory=source)
    assert (ready.expected_samples, ready.completed_samples, ready.sealed) == (
        2,
        2,
        True,
    )


def test_open_live_grows_with_producer_commits(tmp_path: Path) -> None:
    source_state = _SourceState(3, sealed=False)
    provider_state = _ProviderState()
    source = _SourceFactory(source_state)
    provider = _ProviderFactory(provider_state)
    materializer = _materializer(tmp_path / "output", tmp_path / "staging")

    live = materializer.open_live(dataset_factory=_fail_factory, poll_interval=0.005)
    try:
        assert isinstance(live, SegmentDataset)
        physical = live
        assert len(live) == 0
        assert physical.segments == ()
        materializer.produce(
            dataset_factory=source,
            provider_factory=provider,
            max_new_samples=2,
        )
        assert len(live) == 0
        live.refresh()
        assert len(live) == 2
        first_segment_ids = tuple(segment.segment_id for segment in physical.segments)
        assert sum(segment.sample_count for segment in physical.segments) == 2
        assert [_codes(live[index]) for index in range(2)] == [10, 11]

        source_state.count = 5
        source_state.sealed = True
        materializer.produce(
            dataset_factory=source,
            provider_factory=provider,
            max_new_samples=2,
        )
        materializer.produce(
            dataset_factory=source,
            provider_factory=provider,
            max_new_samples=2,
        )
        assert len(live) == 2
        live.refresh()
        assert len(live) == 5
        assert (
            tuple(
                segment.segment_id
                for segment in physical.segments[: len(first_segment_ids)]
            )
            == first_segment_ids
        )
        assert sum(segment.sample_count for segment in physical.segments) == 5
        assert [live.sample_id(index) for index in range(5)] == [
            f"source-{index}" for index in range(5)
        ]
        assert live.sealed
    finally:
        live.close()


def test_open_live_rejects_uncommitted_position_and_explicit_wait_times_out(
    tmp_path: Path,
) -> None:
    source_state = _SourceState(3, sealed=False)
    materializer = _materializer(tmp_path / "output", tmp_path / "staging")
    materializer.produce(
        dataset_factory=_SourceFactory(source_state),
        provider_factory=_ProviderFactory(_ProviderState()),
        max_new_samples=1,
    )

    live = materializer.open_live(
        dataset_factory=_fail_factory,
        timeout=0.2,
        poll_interval=0.01,
    )
    try:
        assert len(live) == 1
        with pytest.raises(IndexError):
            live[2]
        with pytest.raises(TimeoutError):
            live.wait_until(3, timeout=0.2)
    finally:
        live.close()


def test_open_live_explicitly_waits_until_commit(tmp_path: Path) -> None:
    blocking = _BlockingProviderState(
        second_started=threading.Event(),
        release=threading.Event(),
    )
    materializer = _materializer(tmp_path / "output", tmp_path / "staging")
    source = _SourceFactory(_SourceState(3, sealed=False))
    provider = _BlockingProviderFactory(blocking)

    live = materializer.open_live(dataset_factory=_fail_factory, poll_interval=0.005)

    def commit() -> None:
        materializer.produce(
            dataset_factory=source,
            provider_factory=provider,
            max_new_samples=3,
        )

    thread = threading.Thread(target=commit)
    thread.start()
    try:
        assert blocking.second_started.wait(timeout=5)

        def delayed_release() -> None:
            time.sleep(0.1)
            blocking.release.set()

        release_thread = threading.Thread(target=delayed_release)
        release_thread.start()
        live.wait_until(3, timeout=10)
        sample = live[2]
        assert _codes(sample) == 12
        release_thread.join()
    finally:
        blocking.release.set()
        thread.join()
        live.close()
