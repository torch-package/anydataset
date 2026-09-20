from __future__ import annotations

import json
import pickle
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
import anydataset.filter._catalog as catalog_module
import anydataset.filter.decision as decision_module
import anydataset.filter._selection as selection_module

from anydataset.dataset import (
    AnyDataset,
    DatasetSegment,
    DatasetUniverse,
    MapStyleABC,
    SampleIdentity,
    SegmentedDataset,
    SelectionView,
)
from anydataset.dataset.view import _LiveSelectionView
from anydataset.filter import (
    DecisionRecord,
    DecisionSource,
    DecisionView,
    FilterDecision,
    FilterRule,
)
from anydataset.filter.cache.generations import create_filter_generation
from anydataset.filter.cache.identity import filter_identity, filter_path, metadata
from anydataset.filter.cache.storage import PartitionWriter
from anydataset.store.jsonio import write_json
from anydataset.types import Modality, Role, Sample, Source, Spec, TextItem, TextView


class _Rows(MapStyleABC):
    def __init__(self, segment_id: str, values: Sequence[int]) -> None:
        self.segment_id = segment_id
        self.values = tuple(values)

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int) -> Sample:
        return cast(
            Sample,
            {
                (Role.DEFAULT, Modality.TEXT): TextItem(
                    views={TextView.TEXT: str(self.values[index])}
                )
            },
        )

    def sample_id(self, index: int) -> str:
        return f"sample-{self.values[index]}"

    def universe_id(self) -> str:
        return f"rows:{self.segment_id}"


def test_decision_source_describes_segment_catalog() -> None:
    source = DecisionSource.segment_catalog("catalog-v1")

    assert source.type == "segment-catalog"
    assert source.catalog_id == "catalog-v1"


class _ProjectionSource(_Rows):
    def __init__(
        self,
        values: Sequence[int],
        *,
        observable: bool,
        observations: list[str],
    ) -> None:
        self.observable = observable
        self.observations = observations
        super().__init__("projection-source", values)

    def _observe(self, name: str) -> None:
        if not self.observable:
            self.observations.append(name)
            raise AssertionError(f"projection must not call source {name}()")

    def __len__(self) -> int:
        self._observe("len")
        return super().__len__()

    def sample_id(self, index: int) -> str:
        self._observe("sample_id")
        return super().sample_id(index)

    def universe_id(self) -> str:
        self._observe("universe_id")
        return super().universe_id()

    def prepare(self) -> None:
        self._observe("prepare")


class _PhysicalRows(AnyDataset):
    def __init__(self, spec: Spec, values: Sequence[int]) -> None:
        super().__init__(spec)
        self.rows = _Rows("physical-source", values)

    def prepare(self) -> _Rows:
        return self.rows

    def universe_id(self) -> None:
        return None

    def sample_id(self, index: int) -> str:
        return f"unprepared:{index}"


class _CountingAnyDataset(AnyDataset):
    """Physical dataset that records accidental source preparation."""

    def __init__(self, values: Sequence[int]) -> None:
        super().__init__(Spec(Source.HF, "example/unprepared", split="train"))
        self.values = tuple(values)
        self.prepare_calls = 0

    def prepare(self) -> _Rows:
        self.prepare_calls += 1
        self._dataset = _Rows("unprepared", self.values)
        return self._dataset

    def universe_id(self) -> None:
        return None


def _projection_view(
    values: Sequence[int],
    observations: list[str],
) -> tuple[DecisionView, list[bool]]:
    observable = [True]

    def source() -> _ProjectionSource:
        return _ProjectionSource(
            values,
            observable=observable[0],
            observations=observations,
        )

    view = FilterRule("projection-parity", _rule_factory).bind(
        dataset_factory=source,
        input_id="projection-input-v1",
        max_new_samples=2,
        source=DecisionSource.dataset(
            _ProjectionSource,
            catalog_id="projection-input-v1",
        ),
    )
    return view, observable


def _produce_projection(view: DecisionView) -> None:
    while True:
        status = view.produce(device="cpu", write_workers=0)
        if status.completed_samples == status.total_samples:
            return


def _tree_snapshot(root: Path) -> tuple[tuple[str, int, int, int], ...]:
    return tuple(
        (
            str(path.relative_to(root)),
            path.stat().st_mode,
            path.stat().st_size,
            path.stat().st_mtime_ns,
        )
        for path in (root, *sorted(root.rglob("*")))
    )


def _rewrite_lineage(
    catalog: catalog_module._DecisionCatalog,
    entry: catalog_module._DecisionCatalogEntry,
    sample_ids: Sequence[str],
) -> Path:
    prefix = catalog_module._decision_lineage_prefix(catalog, entry)
    paths = tuple(prefix.parent.glob(f"{prefix.name}*.json"))
    if len(paths) != 1:
        raise AssertionError("expected one published lineage sidecar")
    paths[0].unlink()
    payload = catalog_module._lineage_payload(entry, sample_ids)
    path = catalog_module._decision_lineage_path(catalog, entry, payload)
    write_json(path, payload)
    catalog_module._scan_decision_lineage_sidecars.cache_clear()
    return path


@dataclass
class _GrowingSourceState:
    segments: list[tuple[str, tuple[int, ...]]]
    sealed: bool = False


class _GrowingRows(MapStyleABC):
    def __init__(self, state: _GrowingSourceState) -> None:
        self.state = state

    @property
    def follows_segment_growth(self) -> bool:
        return True

    @property
    def segments(self) -> tuple[DatasetSegment, ...]:
        output: list[DatasetSegment] = []
        start = 0
        for segment_id, values in self.state.segments:
            rows = _Rows(segment_id, values)
            output.append(DatasetSegment(segment_id, start, len(rows), rows))
            start += len(rows)
        return tuple(output)

    @property
    def sealed(self) -> bool:
        return self.state.sealed

    def __len__(self) -> int:
        return sum(len(values) for _segment_id, values in self.state.segments)

    def __getitem__(self, index: int) -> Sample:
        position = index
        if position < 0:
            position += len(self)
        for _segment_id, values in self.state.segments:
            if position < len(values):
                return _Rows("live", values)[position]
            position -= len(values)
        raise IndexError("growing rows index out of range")

    def sample_id(self, index: int) -> str:
        return f"sample-{_value(self[index])}"

    def universe_id(self) -> str:
        return "growing-rows"


class _LateCatalogRows(_GrowingRows):
    def segment_catalog_id(self) -> str | None:
        if not self.state.segments:
            return None
        return "late-physical-catalog"


def _source() -> SegmentedDataset:
    first = _Rows("first", (0, 1, 2))
    second = _Rows("second", (3, 4))
    return SegmentedDataset(
        (
            DatasetSegment("first", 0, len(first), first),
            DatasetSegment("second", len(first), len(second), second),
        ),
        sealed=False,
        universe_id="rows-prefix",
    )


def _value(sample: Sample) -> int:
    item = cast(TextItem, sample[Role.DEFAULT, Modality.TEXT])
    return int(cast(str, item.views[TextView.TEXT]))


def _rule_factory():
    return lambda sample: "accept" if _value(sample) % 2 == 0 else "review"


def _metric_rule_factory():
    return lambda sample: FilterDecision(
        label="accept" if _value(sample) % 2 == 0 else "review",
        metrics={"value": _value(sample)},
    )


def test_decisions_publish_one_internal_segment_per_call(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view = FilterRule("parity", _rule_factory).bind(dataset_factory=_source)

    assert view.status().completed_samples == 0
    first = view.produce(device="cpu")

    assert first.total_samples == 5
    assert first.completed_samples == 3
    assert first.counts == {"accept": 2, "review": 1}
    first_prefix = view.open()
    try:
        assert [_value(sample) for sample in first_prefix] == [0, 2]

        second = view.produce(device="cpu")

        assert second.completed_samples == second.total_samples
        assert second.completed_samples == 5
        assert second.counts == {"accept": 3, "review": 2}
        assert [_value(sample) for sample in first_prefix] == [0, 2]
        with view.open() as accepted:
            assert [_value(sample) for sample in accepted] == [0, 2, 4]
    finally:
        first_prefix.close()
    with view.select("review").open() as review:
        assert [_value(sample) for sample in review] == [1, 3]


def test_decision_view_starts_background_producer(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view = FilterRule("background-parity", _rule_factory).bind(dataset_factory=_source)

    assert view.status().completed_samples == 0
    handle = view.start(device="cpu", write_workers=0)
    try:
        status = handle.wait(timeout=30.0)
    finally:
        handle.close()

    assert status.total_samples == 5
    assert status.completed_samples == 3
    assert view.status() == status


def test_decision_production_reuses_one_predicate_across_segments(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    constructions = 0

    def factory():
        nonlocal constructions
        constructions += 1
        return lambda sample: _value(sample) % 2 == 0

    view = FilterRule("session-parity", factory).bind(dataset_factory=_source)

    assert view.produce(device="cpu", write_workers=0).completed_samples == 3
    status = view.produce(device="cpu", write_workers=0)
    assert status.completed_samples == status.total_samples
    assert constructions == 1


def test_decision_open_uses_catalog_without_generation_readiness_scans(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view = FilterRule("catalog-parity", _rule_factory).bind(dataset_factory=_source)
    view.produce(device="cpu", write_workers=0)
    view.produce(device="cpu", write_workers=0)

    def fail_readiness(*_args, **_kwargs):
        raise AssertionError("catalog readers must not scan filter generations")

    monkeypatch.setattr(catalog_module, "ready_filter_generation", fail_readiness)

    status = view.status()
    assert status.completed_samples == status.total_samples
    with view.open() as accepted:
        assert len(accepted) == 3
        assert [_value(sample) for sample in accepted] == [0, 2, 4]


def test_decision_catalog_loads_segment_indexes_only_on_access(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view = FilterRule("lazy-catalog-parity", _rule_factory).bind(
        dataset_factory=_source
    )
    view.produce(device="cpu", write_workers=0)
    view.produce(device="cpu", write_workers=0)
    reads = 0
    original = selection_module.read_partitions

    def counted(path):
        nonlocal reads
        reads += 1
        return original(path)

    monkeypatch.setattr(selection_module, "read_partitions", counted)
    accepted = view.open()
    try:
        assert len(accepted) == 3
        assert reads == 0
        assert _value(accepted[0]) == 0
        assert reads == 1
        assert _value(accepted[1]) == 2
        assert reads == 1
        assert _value(accepted[2]) == 4
        assert reads == 2
    finally:
        accepted.close()


def test_decision_mapping_is_source_free_and_clips_mid_window(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    observations: list[str] = []
    view, observable = _projection_view(range(6), observations)
    _produce_projection(view)
    observable[0] = False

    target = _Rows("projection-target", range(3))
    with view.map_selection(DatasetUniverse(target), follow=False) as selected:
        assert len(selected.universe) == 3
        assert selected.indices == (0, 2)
        assert [_value(sample) for sample in selected] == [0, 2]

    assert observations == []


def test_referenced_aligned_mapping_bounds_lineage_for_small_target(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """A small target must not force a complete source-catalog lineage read."""

    _ = tmp_path
    view, _observable = _projection_view(range(2), [])
    limit = selection_module._MAX_DECISION_ALIGNMENT_SCAN
    catalog_size = limit + 7
    entries: list[catalog_module._DecisionCatalogEntry] = []
    start = 0
    for revision in range(catalog_size):
        sample_count = 2 if revision == limit - 1 else 1
        entries.append(
            catalog_module._DecisionCatalogEntry(
                revision=revision,
                segment_id=f"segment-{revision}",
                start=start,
                sample_count=sample_count,
                identity_key="0" * 16,
                rule_key="1" * 16,
                generation=f"{revision:032x}",
                counts=(("reject", sample_count),),
            )
        )
        start += sample_count
    catalog = catalog_module._DecisionCatalog(
        Path("/synthetic/decision/catalog.json"),
        {},
        tuple(entries),
    )
    reads: list[int] = []

    monkeypatch.setattr(
        selection_module._ReferencedDecisionSelection,
        "_cached_catalog",
        lambda _self: catalog,
    )
    monkeypatch.setattr(
        selection_module,
        "_validate_referenced_catalog",
        lambda *_args, **_kwargs: None,
    )

    def read_lineage(_catalog, entry, *, allow_scan):
        _ = allow_scan
        reads.append(entry.revision)
        return tuple(
            f"sample-{entry.start + offset}" for offset in range(entry.sample_count)
        )

    monkeypatch.setattr(selection_module, "_read_lineage", read_lineage)
    monkeypatch.setattr(
        selection_module,
        "read_partitions",
        lambda _path: {"accept": ()},
    )
    # Keep this regression focused on lineage reads; the synthetic catalog has
    # no on-disk filter generations for the selection index to open.
    monkeypatch.setattr(
        selection_module._DecisionIndex,
        "_indices",
        lambda _self, _entry_index: (),
    )

    target = DatasetUniverse(_Rows("bounded-target", range(2)))
    bounded = selection_module._ReferencedDecisionSelection(
        universe=target,
        source={},
        rule=view.rule,
        labels=("accept",),
        metrics=False,
        max_new_samples=100_000,
        follow=False,
        timeout=None,
        poll_interval=0.01,
    )
    try:
        with pytest.raises(RuntimeError, match="oversized lineage sidecar"):
            len(bounded)
        # The final entry would cross the cap, so the bounded loader stops
        # before opening that sidecar rather than partially reading it.
        assert len(reads) == limit - 1
        assert max(reads) == limit - 2
    finally:
        bounded.close()

    reads.clear()
    complete = selection_module._ReferencedDecisionSelection(
        universe=target,
        source={},
        rule=view.rule,
        labels=("accept",),
        metrics=False,
        max_new_samples=100_000,
        follow=False,
        timeout=None,
        poll_interval=0.01,
        allow_scan=True,
    )
    try:
        assert len(complete) == 0
        assert len(reads) == catalog_size
    finally:
        complete.close()
        target.close()


def test_decision_mapping_rejects_complete_generation_without_lineage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ANYDATASET_HOME", str(home))
    spec = Spec(Source.HF, "example/physical", split="train")
    physical = _PhysicalRows(spec, range(6))
    rule = FilterRule("complete-generation", _rule_factory)
    identity = filter_identity(physical)
    root = filter_path(rule, identity)

    def write_generation(path: Path) -> None:
        write_json(path / "rule.json", metadata(identity, len(physical), rule))
        writer = PartitionWriter(path, max_shard_samples=2)
        writer.write_partitions({"accept": (0, 2, 4), "reject": (1, 3, 5)})
        writer.close()
        (path / ".ready").write_text("ready\n", encoding="utf-8")

    generation = create_filter_generation(root, write_generation, permissions=None)
    generation.lease.close()
    paths = (home, *home.rglob("*"))
    for path in reversed(paths):
        path.chmod(0o555 if path.is_dir() else 0o444)
    before = _tree_snapshot(home)
    try:
        decisions = rule.bind(
            dataset_factory=lambda: pytest.fail(
                "complete generation mapping must not open its source"
            ),
            input_id=spec.id,
            source=DecisionSource.dataset(
                _PhysicalRows,
                catalog_id=spec.id,
                spec=spec,
            ),
        )
        with pytest.raises(
            ValueError,
            match="no persisted sample_id lineage",
        ):
            decisions.map_selection(
                DatasetUniverse(_Rows("complete-target", range(4))),
                follow=False,
            )
        after = _tree_snapshot(home)
    finally:
        for path in paths:
            path.chmod(0o755 if path.is_dir() else 0o644)

    assert after == before


def test_fixed_decision_mapping_leaves_unpublished_target_suffix_unselected(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    observations: list[str] = []
    view, observable = _projection_view(range(6), observations)
    status = view.produce(device="cpu", write_workers=0)
    assert status.completed_samples == 2
    observable[0] = False

    target = _Rows("projection-target", range(5))
    with view.map_selection(DatasetUniverse(target), follow=False) as selected:
        assert len(selected.universe) == 5
        assert selected.indices == (0,)
        assert selected.contains(2) is False
        assert selected.contains(4) is False

    assert observations == []


def test_referenced_selection_pickle_migrates_fixed_target_count(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view, _observable = _projection_view(range(4), [])
    _produce_projection(view)
    selection = view.selection(
        DatasetUniverse(_Rows("projection-target", range(4))),
        follow=False,
    )
    restored = None
    migrated = None
    try:
        assert selection._fixed_target_count == 4
        restored = pickle.loads(pickle.dumps(selection))
        assert restored._fixed_target_count == 4
        assert restored.contains(0) is True
        assert restored.contains(1) is False

        legacy_state = selection.__getstate__()
        legacy_state.pop("_fixed_target_count")
        migrated = selection_module._ReferencedDecisionSelection.__new__(
            selection_module._ReferencedDecisionSelection
        )
        migrated.__setstate__(legacy_state)
        assert migrated._fixed_target_count == 4
        assert migrated.contains(0) is True
        assert migrated.contains(1) is False
    finally:
        selection.close()
        if restored is not None:
            restored.close()
        if migrated is not None:
            migrated.close()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("_fixed_target_count", 3, "Fixed decision selection pickle target count"),
        ("_covered", 3, "covered samples"),
        ("_mapping_mode", "mapped", "Mapped decision selection pickle"),
        ("_poll_interval", 0.0, "poll_interval"),
    ),
)
def test_referenced_selection_pickle_rejects_inconsistent_state(
    tmp_path: Path,
    monkeypatch,
    field: str,
    value: object,
    message: str,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view, _observable = _projection_view(range(4), [])
    _produce_projection(view)
    selection = view.selection(
        DatasetUniverse(_Rows("projection-target", range(4))),
        follow=False,
    )
    try:
        state = selection.__getstate__()
        state[field] = value
        restored = selection_module._ReferencedDecisionSelection.__new__(
            selection_module._ReferencedDecisionSelection
        )
        with pytest.raises((TypeError, ValueError), match=message):
            restored.__setstate__(state)
    finally:
        selection.close()


def test_referenced_selection_does_not_lazily_restore_missing_target_count(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view, _observable = _projection_view(range(2), [])
    _produce_projection(view)
    selection = view.selection(
        DatasetUniverse(_Rows("projection-target", range(2))),
        follow=False,
    )
    try:
        selection._fixed_target_count = None
        with pytest.raises(RuntimeError, match="fixed decision target count"):
            selection._target_count()
        assert selection._fixed_target_count is None
    finally:
        selection.close()


def test_decision_mapping_joins_sparse_reordered_target_by_sample_id(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    observations: list[str] = []
    view, observable = _projection_view(range(4), observations)
    _produce_projection(view)
    observable[0] = False
    target = _Rows("projection-target", (2, 99, 0))

    with view.map_selection(DatasetUniverse(target), follow=False) as selected:
        assert selected.indices == (0, 2)
        assert [_value(sample) for sample in selected] == [2, 0]
        assert tuple(selected.sample_id(index) for index in range(len(selected))) == (
            "sample-2",
            "sample-0",
        )

    assert observations == []


def test_decision_mapping_rejects_missing_lineage_sidecar(
    tmp_path: Path,
    monkeypatch,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ANYDATASET_HOME", str(home))
    observations: list[str] = []
    view, observable = _projection_view(range(4), observations)
    _produce_projection(view)
    lineage = next((home / "cache" / "decisions").glob("*/lineage/*.json"))
    lineage.rename(lineage.with_suffix(".missing"))
    observable[0] = False

    with pytest.raises(ValueError, match="no sample lineage sidecar"):
        view.map_selection(
            DatasetUniverse(_Rows("projection-target", (0, 2))),
            follow=False,
        )

    assert observations == []


def test_decision_mapping_rejects_tampered_lineage_content(
    tmp_path: Path,
    monkeypatch,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ANYDATASET_HOME", str(home))
    observations: list[str] = []
    view, observable = _projection_view(range(4), observations)
    _produce_projection(view)
    lineage = next((home / "cache" / "decisions").glob("*/lineage/*.json"))
    value = json.loads(lineage.read_text(encoding="utf-8"))
    value["sample_ids"][0] = "sample-tampered"
    lineage.write_text(json.dumps(value), encoding="utf-8")
    observable[0] = False

    with pytest.raises(ValueError, match="content digest does not match"):
        view.map_selection(
            DatasetUniverse(_Rows("projection-target", (0, 2))),
            follow=False,
        )

    assert observations == []


def test_decision_catalog_keeps_sample_ids_out_of_catalog_payload(
    tmp_path: Path,
    monkeypatch,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ANYDATASET_HOME", str(home))
    view, _observable = _projection_view(range(4), [])
    _produce_projection(view)

    catalog = next((home / "cache" / "decisions").glob("*/catalog.json"))
    value = json.loads(catalog.read_text(encoding="utf-8"))

    assert "sample_ids" not in json.dumps(value)
    assert len(tuple(catalog.parent.glob("lineage/*.json"))) == 2


def test_decision_catalog_rejects_duplicate_sample_ids_across_segments(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    state = _GrowingSourceState(
        [("first", (0, 1)), ("second", (1, 2))],
        sealed=True,
    )
    view = FilterRule("duplicate-lineage", _rule_factory).bind(
        dataset_factory=lambda: _GrowingRows(state),
        source=DecisionSource.dataset(
            _GrowingRows,
            catalog_id="duplicate-lineage-source",
        ),
    )

    first = view.produce(device="cpu", write_workers=0)
    assert first.completed_samples == 2
    with pytest.raises(ValueError, match="repeated ID.*sample-1"):
        view.produce(device="cpu", write_workers=0)


def test_repeated_status_does_not_rescan_published_lineage(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    observed: list[str] = []
    lineage_reads: list[int] = []
    resolve = decision_module._segment_sample_ids
    read = catalog_module._read_decision_lineage

    def observed_ids(segment: DatasetSegment) -> tuple[str, ...]:
        observed.append(segment.segment_id)
        return resolve(segment)

    def observed_lineage(catalog, entry):
        lineage_reads.append(entry.revision)
        return read(catalog, entry)

    monkeypatch.setattr(decision_module, "_segment_sample_ids", observed_ids)
    monkeypatch.setattr(catalog_module, "_read_decision_lineage", observed_lineage)
    view, _observable = _projection_view(range(6), [])
    _produce_projection(view)
    published = tuple(observed)

    view.status()
    view.status()

    assert tuple(observed) == published
    assert lineage_reads == [0, 1, 2]


def test_repeated_status_reuses_aggregated_counts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view, _observable = _projection_view(range(6), [])
    _produce_projection(view)
    calls = 0
    original = decision_module._decision_status

    def counted(total_samples, entries):
        nonlocal calls
        calls += 1
        return original(total_samples, entries)

    monkeypatch.setattr(decision_module, "_decision_status", counted)
    first = view.status()
    second = view.status()

    assert first == second
    assert calls == 1


def test_first_status_reuses_its_lineage_read_for_source_validation(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view, _observable = _projection_view(range(6), [])
    _produce_projection(view)
    reads: list[int] = []
    original = catalog_module._read_decision_lineage

    def counted(catalog, entry):
        reads.append(entry.revision)
        return original(catalog, entry)

    monkeypatch.setattr(catalog_module, "_read_decision_lineage", counted)
    fresh, _observable = _projection_view(range(6), [])

    assert fresh.status().completed_samples == 6
    assert reads == [0, 1, 2]


def test_default_status_uses_entry_refs_without_directory_scan(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view, _observable = _projection_view(range(4), [])
    _produce_projection(view)

    def fail_scan(*_args, **_kwargs):
        raise AssertionError("default lineage read must not scan the directory")

    monkeypatch.setattr(catalog_module, "_scan_decision_lineage_sidecars", fail_scan)
    fresh, _observable = _projection_view(range(4), [])

    assert fresh.status().completed_samples == 4


def test_allow_scan_reads_legacy_lineage_without_entry_refs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view, _observable = _projection_view(range(2), [])
    _produce_projection(view)
    lineage_dir = next((tmp_path / "home" / "cache" / "decisions").glob("*/lineage"))
    for ref in lineage_dir.glob("*-ref"):
        ref.unlink()

    fresh, _observable = _projection_view(range(2), [])
    assert fresh.status(allow_scan=True).completed_samples == 2


def test_aligned_source_free_mapping_keeps_a_positional_projection(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view, observable = _projection_view(range(6), [])
    _produce_projection(view)
    observable[0] = False

    selection = view.selection(
        DatasetUniverse(_Rows("aligned-target", range(6))),
        follow=True,
    )
    try:
        assert selection._mapping_mode == "aligned"
        assert selection._source_positions is None
        assert selection._target_ids is None
        assert tuple(
            selection.selected_index(index) for index in range(len(selection))
        ) == (0, 2, 4)
    finally:
        selection.close()


def test_aligned_source_free_mapping_rejects_duplicate_target_lineage(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view, observable = _projection_view(range(4), [])
    _produce_projection(view)
    observable[0] = False

    with pytest.raises(ValueError, match="target sample_ids must be unique"):
        view.selection(
            DatasetUniverse(_Rows("duplicate-target", (0, 1, 0, 3))),
            follow=True,
        )


def test_aligned_source_free_mapping_rejects_duplicate_decision_lineage(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view, observable = _projection_view(range(4), [])
    _produce_projection(view)
    source = view.source
    assert source is not None
    catalog = catalog_module._load_referenced_decision_catalog(
        source.contract(input_id=view.input_id),
        view.rule,
        metrics=view.metrics,
        max_new_samples=view.max_new_samples,
        missing_ok=False,
    )
    assert catalog is not None
    _rewrite_lineage(catalog, catalog.entries[1], ("sample-0", "sample-3"))
    observable[0] = False

    with pytest.raises(ValueError, match="duplicate decision sample_id 'sample-0'"):
        view.selection(
            DatasetUniverse(_Rows("aligned-target", range(4))),
            follow=True,
        )


def test_decision_lineage_sync_recovers_after_repaired_duplicate(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view, _observable = _projection_view(range(4), [])
    _produce_projection(view)
    source = view.source
    assert source is not None
    catalog = catalog_module._load_referenced_decision_catalog(
        source.contract(input_id=view.input_id),
        view.rule,
        metrics=view.metrics,
        max_new_samples=view.max_new_samples,
        missing_ok=False,
    )
    assert catalog is not None
    entry = catalog.entries[1]
    _rewrite_lineage(catalog, entry, ("sample-0", "sample-3"))
    fresh, _observable = _projection_view(range(4), [])

    with pytest.raises(ValueError, match="duplicate decision sample_id 'sample-0'"):
        fresh.status()

    _rewrite_lineage(catalog, entry, ("sample-2", "sample-3"))

    assert fresh.status().completed_samples == 4


def test_aligned_source_free_mapping_rejects_unresolved_target_shrink(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view, observable = _projection_view(range(4), [])
    assert view.produce(device="cpu", write_workers=0).completed_samples == 2
    observable[0] = False
    state = _GrowingSourceState([("target", (0, 1, 2, 3))])
    selection = view.selection(
        DatasetUniverse(_GrowingRows(state)),
        follow=True,
    )
    try:
        state.segments[0] = ("target", (0, 1, 2))

        with pytest.raises(ValueError, match="target sample universe shrank"):
            selection.refresh()
    finally:
        selection.close()


def test_live_mapping_reuses_partition_indexes_when_catalog_is_unchanged(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view, observable = _projection_view(range(6), [])
    _produce_projection(view)
    observable[0] = False
    reads = 0
    original = selection_module.read_partitions

    def counted(path):
        nonlocal reads
        reads += 1
        return original(path)

    monkeypatch.setattr(selection_module, "read_partitions", counted)
    selection = view.selection(
        DatasetUniverse(_Rows("stable-target", range(6))),
        follow=True,
    )
    try:
        first = len(selection)
        assert selection.selected_index(0) == 0
        reads_after_first = reads
        assert first == 3
        assert reads_after_first > 0
        assert selection.selected_index(1) == 2
        reads_after_second = reads
        assert reads_after_second > reads_after_first
        assert selection.selected_index(1) == 2
        assert reads == reads_after_second
    finally:
        selection.close()


def test_referenced_mapping_refresh_reuses_unchanged_catalog_entries(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """An unchanged catalog must not copy its complete entry prefix."""

    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view, _observable = _projection_view(range(6), [])
    _produce_projection(view)
    selection = view.selection(
        DatasetUniverse(_Rows("stable-target", range(6))),
        follow=True,
    )
    try:
        catalog = selection._catalog
        assert catalog is not None

        class _NoSliceEntries(tuple):
            def __getitem__(self, index):
                if isinstance(index, slice):
                    raise AssertionError("unchanged catalog entries were sliced")
                return super().__getitem__(index)

            def __iter__(self):
                raise AssertionError("unchanged catalog entries were iterated")

        entries = _NoSliceEntries(selection._entries)
        selection._entries = entries
        stable_catalog = catalog_module._DecisionCatalog(
            catalog.path,
            catalog.contract,
            entries,
        )
        monkeypatch.setattr(
            selection,
            "_cached_catalog",
            lambda: stable_catalog,
        )

        selection._refresh()
    finally:
        selection.close()


def test_decision_index_builds_fixed_partial_entry_before_loading_indexes(
    monkeypatch,
) -> None:
    entries = (
        catalog_module._DecisionCatalogEntry(
            revision=0,
            segment_id="segment-0",
            start=0,
            sample_count=4,
            identity_key="0" * 16,
            rule_key="1" * 16,
            generation="0" * 32,
            counts=(("accept", 2), ("reject", 2)),
        ),
        catalog_module._DecisionCatalogEntry(
            revision=1,
            segment_id="segment-1",
            start=4,
            sample_count=3,
            identity_key="0" * 16,
            rule_key="1" * 16,
            generation="1" * 32,
            counts=(("accept", 3),),
        ),
    )
    reads: list[int] = []

    def indexes(index: selection_module._DecisionIndex, entry_index: int):
        reads.append(entry_index)
        assert len(index._entries) == 2
        assert index._entries[entry_index] is entries[1]
        return (0, 1)

    monkeypatch.setattr(selection_module._DecisionIndex, "_indices", indexes)
    index = selection_module._DecisionIndex(
        entries,
        ("accept",),
        covered_samples=5,
    )

    assert index.covered_samples == 5
    assert len(index) == 3
    assert index.selected_count_before(5) == 3
    assert index.selected_index(2) == 4
    assert reads and set(reads) == {1}


def test_decision_index_append_reads_only_new_catalog_suffix() -> None:
    def entry(revision: int, start: int) -> catalog_module._DecisionCatalogEntry:
        return catalog_module._DecisionCatalogEntry(
            revision=revision,
            segment_id=f"segment-{revision}",
            start=start,
            sample_count=1,
            identity_key="0" * 16,
            rule_key="1" * 16,
            generation=f"{revision:032x}",
            counts=(("accept", 1),),
        )

    previous = tuple(entry(revision, revision) for revision in range(128))

    class _SuffixProbe(tuple):
        slices: list[int | None] = []
        integers: list[int] = []

        @classmethod
        def reset(cls) -> None:
            cls.slices = []
            cls.integers = []

        def __getitem__(self, index):
            if isinstance(index, slice):
                self.slices.append(index.start)
            else:
                self.integers.append(index)
                if index not in (-1, len(previous) - 1):
                    raise AssertionError("historical catalog entry was accessed")
            return super().__getitem__(index)

        def __iter__(self):
            raise AssertionError("historical catalog was iterated")

    _SuffixProbe.reset()
    current = _SuffixProbe((*previous, entry(len(previous), len(previous))))
    index = selection_module._DecisionIndex(previous, ("accept",))
    index.update(current)

    assert len(index) == len(previous) + 1
    assert index._catalog_snapshot is current
    assert _SuffixProbe.slices == [len(previous)]
    with pytest.raises(ValueError, match="catalog prefix changed"):
        index.update(previous)


def test_decision_index_rejects_catalog_shrink_without_scanning_history() -> None:
    entry = catalog_module._DecisionCatalogEntry(
        revision=0,
        segment_id="segment-0",
        start=0,
        sample_count=1,
        identity_key="0" * 16,
        rule_key="1" * 16,
        generation="0" * 32,
        counts=(("accept", 1),),
    )
    index = selection_module._DecisionIndex((entry,), ("accept",))

    with pytest.raises(ValueError, match="catalog prefix changed"):
        index.update(())


def test_referenced_mapping_refresh_rejects_same_length_catalog_replacement(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view, _observable = _projection_view(range(6), [])
    _produce_projection(view)
    selection = view.selection(
        DatasetUniverse(_Rows("mutable-target", range(6))),
        follow=True,
    )
    try:
        catalog = selection._catalog
        assert catalog is not None
        original = catalog.entries[0]
        mutated = catalog_module._DecisionCatalogEntry(
            revision=original.revision,
            segment_id="mutated-segment",
            start=original.start,
            sample_count=original.sample_count,
            identity_key=original.identity_key,
            rule_key=original.rule_key,
            generation=original.generation,
            counts=original.counts,
        )
        changed_catalog = catalog_module._DecisionCatalog(
            catalog.path,
            catalog.contract,
            (mutated, *catalog.entries[1:]),
        )
        monkeypatch.setattr(
            selection,
            "_cached_catalog",
            lambda: changed_catalog,
        )

        with pytest.raises(ValueError, match="catalog prefix changed"):
            selection._refresh()
    finally:
        selection.close()


def test_open_live_reuses_unchanged_catalog_snapshot(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view = FilterRule("live-catalog-cache", _rule_factory).bind(dataset_factory=_source)
    view.produce(device="cpu", write_workers=0)

    loads = 0
    original = selection_module._load_decision_catalog

    def counted(*args, **kwargs):
        nonlocal loads
        loads += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(selection_module, "_load_decision_catalog", counted)
    live = view.open_live(poll_interval=0.001)
    try:
        assert loads == 1
        for _ in range(5):
            assert len(live) == 2
            assert live.sealed is False
        assert loads == 1

        view.produce(device="cpu", write_workers=0)
        assert len(live) == 2
        live.refresh()
        assert len(live) == 3
        assert loads == 2
    finally:
        live.close()


def test_repeated_fixed_open_reuses_catalog_parse(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    producer = FilterRule("fixed-catalog-cache", _rule_factory).bind(
        dataset_factory=_source
    )
    producer.produce(device="cpu", write_workers=0)

    parses = 0
    original = catalog_module._read_decision_catalog

    def counted(*args, **kwargs):
        nonlocal parses
        parses += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(catalog_module, "_read_decision_catalog", counted)
    reader = FilterRule("fixed-catalog-cache", _rule_factory).bind(
        dataset_factory=_source
    )
    for _ in range(3):
        with reader.open() as accepted:
            assert [_value(sample) for sample in accepted] == [0, 2]
    assert parses == 1


def test_decision_status_reports_changed_sample_id_position(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    state = _GrowingSourceState([("first", (0, 1))], sealed=True)
    rule = FilterRule("changed-lineage", _rule_factory)
    source = DecisionSource.dataset(
        _GrowingRows,
        catalog_id="changed-lineage-source",
    )

    def factory() -> _GrowingRows:
        return _GrowingRows(state)

    view = rule.bind(dataset_factory=factory, source=source)
    view.produce(device="cpu", write_workers=0)
    state.segments[0] = ("first", (9, 1))

    with pytest.raises(
        ValueError,
        match=(
            "source position 0: catalog sample_id='sample-0', "
            "current sample_id='sample-9'"
        ),
    ):
        rule.bind(dataset_factory=factory, source=source).status()


def test_decision_mapping_validates_catalog_entry_rule_key(
    tmp_path: Path,
    monkeypatch,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ANYDATASET_HOME", str(home))
    observations: list[str] = []
    view, observable = _projection_view(range(4), observations)
    _produce_projection(view)
    catalog = next((home / "cache" / "decisions").glob("*/catalog.json"))
    value = json.loads(catalog.read_text(encoding="utf-8"))
    value["entries"][0]["rule_key"] = "0" * 16
    catalog.write_text(json.dumps(value), encoding="utf-8")
    observable[0] = False
    target = _Rows("projection-target", range(4))

    with pytest.raises(ValueError, match="rule key does not match"):
        view.map_selection(DatasetUniverse(target), follow=False)

    assert observations == []


def test_decision_mapping_validates_generation_readiness(
    tmp_path: Path,
    monkeypatch,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ANYDATASET_HOME", str(home))
    observations: list[str] = []
    view, observable = _projection_view(range(4), observations)
    view.produce(device="cpu", write_workers=0)
    generation = next((home / "cache" / "filters").glob("*/*/generations/*"))
    (generation / "rule.json").write_text("{}", encoding="utf-8")
    observable[0] = False
    target = _Rows("projection-target", range(2))

    with pytest.raises(ValueError, match="generation is not ready"):
        view.map_selection(DatasetUniverse(target), follow=False)

    assert observations == []


def test_fixed_mapping_freezes_while_live_mapping_follows_resumed_decisions(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    observations: list[str] = []
    view, observable = _projection_view(range(6), observations)

    first = view.produce(device="cpu", write_workers=0)
    assert first.completed_samples == 2
    observable[0] = False
    fixed = view.map_selection(
        DatasetUniverse(_Rows("fixed-target", (4, 0, 2))),
        follow=False,
    )
    live = view.map_selection(
        DatasetUniverse(_Rows("live-target", (4, 0, 2))),
        follow=True,
        poll_interval=0.005,
    )
    try:
        assert fixed.indices == (1,)
        assert live.indices == (1,)

        observable[0] = True
        second = view.produce(device="cpu", write_workers=0)
        assert second.completed_samples == 4
        observable[0] = False

        assert fixed.indices == (1,)
        live.refresh()
        assert live.indices == (1, 2)
    finally:
        fixed.close()
        live.close()

    assert observations == []


def test_fixed_aligned_mapping_rejects_target_growth_after_open(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view, observable = _projection_view(range(6), [])
    _produce_projection(view)
    observable[0] = False
    state = _GrowingSourceState([("target", (0, 1))])
    selection = view.map_selection(
        DatasetUniverse(_GrowingRows(state)),
        follow=False,
    )
    try:
        assert len(selection) == 1
        state.segments[0] = ("target", (0, 1, 2))

        with pytest.raises(
            ValueError,
            match="fixed decision target universe changed",
        ):
            selection.contains(2)
        with pytest.raises(
            ValueError,
            match="fixed decision target universe changed",
        ):
            len(selection)
    finally:
        selection.close()

    assert observable == [False]


def test_produce_explicitly_backfills_ready_generations_into_catalog(
    tmp_path: Path,
    monkeypatch,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ANYDATASET_HOME", str(home))
    constructions = 0

    def factory():
        nonlocal constructions
        constructions += 1
        return lambda sample: _value(sample) % 2 == 0

    view = FilterRule("catalog-backfill", factory).bind(dataset_factory=_source)
    view.produce(device="cpu", write_workers=0)
    view.produce(device="cpu", write_workers=0)
    assert constructions == 1
    catalog = next((home / "cache" / "decisions").glob("*/catalog.json"))
    catalog.unlink()

    assert view.status().completed_samples == 0
    status = view.produce(device="cpu", write_workers=0)
    assert status.completed_samples == status.total_samples
    assert constructions == 1
    assert catalog.is_file()


def test_produce_non_destructively_backfills_missing_lineage_sidecars(
    tmp_path: Path,
    monkeypatch,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ANYDATASET_HOME", str(home))
    view, _observable = _projection_view(range(4), [])
    _produce_projection(view)
    lineage_dir = next((home / "cache" / "decisions").glob("*/lineage"))
    sidecars = tuple(sorted(lineage_dir.glob("*.json")))
    generation_root = home / "cache" / "filters"
    generation_files = {
        str(path.relative_to(generation_root)): path.read_bytes()
        for path in generation_root.rglob("*")
        if path.is_file()
    }
    for path in sidecars:
        path.unlink()

    status = view.produce(device="cpu", write_workers=0)

    assert status.completed_samples == status.total_samples == 4
    assert len(tuple(lineage_dir.glob("*.json"))) == len(sidecars)
    assert {
        str(path.relative_to(generation_root)): path.read_bytes()
        for path in generation_root.rglob("*")
        if path.is_file()
    } == generation_files


def test_decision_catalog_rejects_unsupported_schema_version(
    tmp_path: Path,
    monkeypatch,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ANYDATASET_HOME", str(home))
    view = FilterRule("catalog-schema", _rule_factory).bind(dataset_factory=_source)
    view.produce(device="cpu", write_workers=0)
    catalog = next((home / "cache" / "decisions").glob("*/catalog.json"))
    value = json.loads(catalog.read_text(encoding="utf-8"))
    value["schema_version"] = 0
    catalog.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported decision catalog"):
        view.status()


def test_segment_id_separates_segments_with_the_same_universe_identity(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    first = _Rows("shared", (0, 1))
    second = _Rows("shared", (2, 3))

    def source() -> SegmentedDataset:
        return SegmentedDataset(
            (
                DatasetSegment("first", 0, len(first), first),
                DatasetSegment("second", len(first), len(second), second),
            ),
            sealed=True,
            universe_id="rows-prefix",
        )

    view = FilterRule("shared-parity", _rule_factory).bind(dataset_factory=source)

    first_status = view.produce(device="cpu", write_workers=0)
    second_status = view.produce(device="cpu", write_workers=0)

    assert first_status.completed_samples == 2
    assert second_status.completed_samples == second_status.total_samples
    with view.open() as accepted:
        assert [_value(sample) for sample in accepted] == [0, 2]


def test_decision_segment_completes_when_selected_partition_is_empty(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view = FilterRule("reject-all", lambda: lambda _sample: "reject").bind(
        dataset_factory=lambda: SegmentedDataset(
            (DatasetSegment("only", 0, 2, _Rows("only", (0, 1))),),
            sealed=True,
            universe_id="only-prefix",
        )
    )

    status = view.produce(device="cpu")

    assert status.completed_samples == status.total_samples
    assert status.completed_samples == 2
    with view.open() as accepted:
        assert len(accepted) == 0


def test_plain_map_dataset_is_one_logical_segment(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view = FilterRule("plain-parity", _rule_factory).bind(
        dataset_factory=lambda: _Rows("plain", (0, 1, 2)),
    )

    status = view.produce(device="cpu", write_workers=0)

    assert status.total_samples == 3
    assert status.completed_samples == 3
    with view.open() as accepted:
        assert [_value(sample) for sample in accepted] == [0, 2]


def test_decision_metrics_pin_prefix_and_ignore_selected_labels(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view = FilterRule("metric-parity", _metric_rule_factory).bind(
        dataset_factory=_source,
        labels="review",
        metrics=True,
        max_new_samples=2,
    )
    view.produce(device="cpu", write_workers=0)

    records = view.iter_metrics()
    first = next(records)
    view.produce(device="cpu", write_workers=0)

    assert first == DecisionRecord("sample-0", "accept", {"value": 0})
    assert list(records) == [DecisionRecord("sample-1", "review", {"value": 1})]

    while True:
        status = view.produce(device="cpu", write_workers=0)
        if status.completed_samples == status.total_samples:
            break
    assert list(view.iter_metrics()) == [
        DecisionRecord(
            f"sample-{value}",
            "accept" if value % 2 == 0 else "review",
            {"value": value},
        )
        for value in range(5)
    ]


def test_decision_metrics_require_metrics_binding() -> None:
    view = FilterRule("no-metrics", _rule_factory).bind(dataset_factory=_source)

    with pytest.raises(ValueError, match="not enabled"):
        view.iter_metrics()


def test_decision_status_counts_are_immutable(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view = FilterRule("immutable-counts", _rule_factory).bind(dataset_factory=_source)
    status = view.produce(device="cpu", write_workers=0)

    assert status.counts == {"accept": 2, "review": 1}
    with pytest.raises(TypeError):
        status.counts["accept"] = 0  # type: ignore[index]


def test_blocking_rule_apply_returns_complete_selection_view(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))

    selected = FilterRule("blocking-parity", _rule_factory).apply(
        dataset_factory=_source,
        labels="review",
        max_new_samples=2,
        device="cpu",
        write_workers=0,
    )
    try:
        assert isinstance(selected, SelectionView)
        assert [_value(sample) for sample in selected] == [1, 3]
    finally:
        selected.close()


def test_rule_apply_rejects_large_implicit_scan(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    calls = 0

    def source() -> _Rows:
        nonlocal calls
        calls += 1
        return _Rows("large-apply", range(4097))

    with pytest.raises(RuntimeError, match="allow_scan=True"):
        FilterRule("large-apply", _rule_factory).apply(
            dataset_factory=source,
            device="cpu",
            write_workers=0,
        )
    assert calls == 1


@pytest.mark.parametrize("operation", ("status", "open", "iter_metrics", "apply"))
def test_default_filter_readers_reject_unprepared_anydataset(
    operation: str,
) -> None:
    dataset = _CountingAnyDataset((0, 1))
    rule = FilterRule("unprepared-reader", _rule_factory)
    view = rule.bind(
        dataset_factory=lambda: dataset,
        metrics=operation == "iter_metrics",
    )

    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        if operation == "status":
            view.status()
        elif operation == "open":
            view.open()
        elif operation == "iter_metrics":
            list(view.iter_metrics())
        else:
            rule.apply(dataset_factory=lambda: dataset, device="cpu")

    assert dataset.prepare_calls == 0


def test_open_live_rejects_unprepared_anydataset() -> None:
    dataset = _CountingAnyDataset((0, 1))
    view = FilterRule("unprepared-live", _rule_factory).bind(
        dataset_factory=lambda: dataset,
    )

    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        view.open_live()

    assert dataset.prepare_calls == 0


def test_rule_apply_rejects_unprepared_dataset_universe() -> None:
    dataset = _CountingAnyDataset((0, 1))
    universe = DatasetUniverse(dataset)
    rule = FilterRule("unprepared-universe", _rule_factory)

    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        rule.apply(dataset_factory=lambda: universe, device="cpu")

    assert dataset.prepare_calls == 0


def test_rule_apply_allows_worker_reopened_prepared_dataset(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    dataset = _CountingAnyDataset((0, 1))
    dataset.prepare()
    reopened = pickle.loads(pickle.dumps(dataset))

    assert reopened._dataset is None
    assert reopened._prepared_before_pickle is True

    selected = FilterRule("reopened-apply", _rule_factory).apply(
        dataset_factory=lambda: reopened,
        labels="accept",
        device="cpu",
        num_workers=0,
        write_workers=0,
    )
    try:
        assert [_value(sample) for sample in selected] == [0]
    finally:
        selected.close()
    # The production path may ask the reopened wrapper for its dataset from
    # several stages; the marker's contract is that those prepares are allowed,
    # not that the source implementation memoizes every call.
    assert reopened.prepare_calls >= 1


def test_open_live_grows_with_publications(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view = FilterRule("parity", _rule_factory).bind(dataset_factory=_source)
    live = view.open_live(poll_interval=0.005)
    try:
        assert len(live) == 0
        view.produce(device="cpu")
        assert len(live) == 0
        live.refresh()
        assert len(live) == 2
        assert [_value(sample) for sample in live] == [0, 2]
        view.produce(device="cpu")
        assert len(live) == 2
        live.refresh()
        assert len(live) == 3
        assert _value(live[2]) == 4
        assert live.sealed
    finally:
        live.close()


def test_open_live_follows_new_source_segments(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    state = _GrowingSourceState([])
    view = FilterRule("growing-parity", _rule_factory).bind(
        dataset_factory=lambda: _GrowingRows(state)
    )
    live = view.open_live(poll_interval=0.005)
    try:
        assert len(live) == 0
        assert not live.sealed

        state.segments.append(("first", (0, 1, 2)))
        first = view.produce(device="cpu", write_workers=0)
        assert (first.total_samples, first.completed_samples) == (3, 3)
        live.refresh()
        assert [_value(sample) for sample in live] == [0, 2]
        assert not live.sealed

        state.segments.append(("second", (3, 4)))
        second = view.produce(device="cpu", write_workers=0)
        assert (second.total_samples, second.completed_samples) == (5, 5)
        live.refresh()
        assert [_value(sample) for sample in live] == [0, 2, 4]
        assert not live.sealed

        state.segments.append(("third", (5, 6)))
        state.sealed = True
        assert len(live) == 3
        assert not live.sealed

        final = view.produce(device="cpu", write_workers=0)
        assert final.completed_samples == final.total_samples
        assert (final.total_samples, final.completed_samples) == (7, 7)
        live.refresh()
        assert [_value(sample) for sample in live] == [0, 2, 4, 6]
        assert live.sealed
    finally:
        live.close()


def test_explicit_source_keeps_empty_to_published_catalog_binding_stable(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    state = _GrowingSourceState([])
    source = DecisionSource.dataset(
        _LateCatalogRows,
        catalog_id="stable-logical-source",
    )
    view = FilterRule("late-catalog-parity", _rule_factory).bind(
        dataset_factory=lambda: _LateCatalogRows(state),
        input_id="late-catalog-input",
        source=source,
    )
    live = view.open_live(poll_interval=0.005)
    try:
        initial = view.status()
        assert (initial.total_samples, initial.completed_samples) == (0, 0)
        assert len(live) == 0

        state.segments.append(("first", (0, 1, 2)))
        state.sealed = True
        published = view.produce(device="cpu", write_workers=0)

        assert (published.total_samples, published.completed_samples) == (3, 3)
        live.refresh()
        assert [_value(sample) for sample in live] == [0, 2]
        assert live.sealed
        catalogs = tuple((tmp_path / "home/cache/decisions").glob("*/catalog.json"))
        assert len(catalogs) == 1
        payload = json.loads(catalogs[0].read_text(encoding="utf-8"))
        assert payload["contract"]["source"] == source.contract(
            input_id="late-catalog-input"
        )
    finally:
        live.close()


def test_open_live_rejects_source_segment_prefix_mutation(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    state = _GrowingSourceState([("first", (0, 1))])
    view = FilterRule("mutable-prefix", _rule_factory).bind(
        dataset_factory=lambda: _GrowingRows(state)
    )
    live = view.open_live()
    try:
        state.segments[0] = ("replacement", (0, 1))
        with pytest.raises(ValueError, match="segment prefix changed"):
            live.refresh()
    finally:
        live.close()


def test_open_live_chains_growing_cross_stage_filters(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    translation_state = _GrowingSourceState([("translation-0", (0, 1, 2, 3))])
    speech_state = _GrowingSourceState([])
    translation = FilterRule("translation-even", _rule_factory).bind(
        dataset_factory=lambda: _GrowingRows(translation_state)
    )

    def selected_speech() -> _LiveSelectionView:
        return _LiveSelectionView.projected(
            translation.open_live(poll_interval=0.005),
            DatasetUniverse(_GrowingRows(speech_state)),
            poll_interval=0.005,
        )

    speech = FilterRule(
        "speech-at-least-two",
        lambda: lambda sample: _value(sample) >= 2,
    ).bind(dataset_factory=selected_speech)
    final = speech.open_live(poll_interval=0.005)
    try:
        assert len(final) == 0

        translation_first = translation.produce(device="cpu", write_workers=0)
        assert translation_first.completed_samples == 4
        speech_state.segments.append(("speech-0", (0, 1, 2, 3)))
        speech_first = speech.produce(device="cpu", write_workers=0)

        assert speech_first.completed_samples == 4
        final.refresh()
        assert [_value(sample) for sample in final] == [2]
        assert not final.sealed

        translation_state.segments.append(("translation-1", (4, 5)))
        translation_state.sealed = True
        translation_final = translation.produce(device="cpu", write_workers=0)
        assert translation_final.completed_samples == translation_final.total_samples
        speech_state.segments.append(("speech-1", (4, 5)))
        speech_state.sealed = True

        assert [_value(sample) for sample in final] == [2]
        assert not final.sealed

        speech_final = speech.produce(device="cpu", write_workers=0)
        assert speech_final.completed_samples == speech_final.total_samples
        assert speech_final.completed_samples == 6
        final.refresh()
        assert [_value(sample) for sample in final] == [2, 4]
        identity = cast(SampleIdentity, final)
        assert [identity.sample_id(index) for index in range(len(final))] == [
            "sample-2",
            "sample-4",
        ]
        assert final.sealed
    finally:
        final.close()


def test_open_live_rejects_unpublished_position_and_explicit_wait_times_out(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view = FilterRule("parity", _rule_factory).bind(dataset_factory=_source)
    view.produce(device="cpu")

    live = view.open_live(timeout=0.2, poll_interval=0.01)
    try:
        assert len(live) == 2
        with pytest.raises(IndexError):
            live[2]
        with pytest.raises(TimeoutError):
            live.wait_until(3, timeout=0.2)
    finally:
        live.close()


def test_open_live_explicitly_waits_until_publication(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view = FilterRule("parity", _rule_factory).bind(dataset_factory=_source)
    live = view.open_live(poll_interval=0.005)

    def publish() -> None:
        import time as _time

        _time.sleep(0.05)
        view.produce(device="cpu")
        view.produce(device="cpu")

    thread = threading.Thread(target=publish)
    thread.start()
    try:
        live.wait_until(3, timeout=10)
        sample = live[2]
        assert _value(sample) == 4
    finally:
        thread.join()
        live.close()


@pytest.mark.parametrize("fail", [False, True])
def test_status_observes_active_producer_and_released_lease(
    tmp_path, monkeypatch, fail
):
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    entered, release = threading.Event(), threading.Event()
    errors = []

    def decide(sample):
        entered.set()
        assert release.wait(10)
        if fail:
            raise ValueError("decision failed")
        return _value(sample) % 2 == 0

    view = FilterRule("observed-writer", lambda: decide).bind(dataset_factory=_source)
    initial = view.status()
    assert not initial.writer_active and not initial.sealed
    assert not (tmp_path / "home").exists()

    def produce():
        try:
            view.produce(device="cpu", num_workers=0, write_workers=0)
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=produce)
    thread.start()
    try:
        assert entered.wait(10)
        for _ in range(2):
            running = view.status()
            assert running.writer_active
            assert running.completed_samples == 0
            assert not running.sealed
            assert pickle.loads(pickle.dumps(running)) == running
    finally:
        release.set()
        thread.join(15)
    assert not thread.is_alive()
    stopped = view.status()
    assert not stopped.writer_active
    assert not stopped.sealed
    if fail:
        assert len(errors) == 1
        assert stopped.completed_samples == 0
    else:
        assert not errors
        assert stopped.completed_samples == 3
        view.produce(device="cpu", num_workers=0, write_workers=0)
        assert view.status().sealed


@pytest.mark.parametrize("selection_only", [False, True])
def test_wait_complete_accepts_already_published_seal_with_zero_timeout(
    tmp_path, monkeypatch, selection_only
):
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view = FilterRule("wait-seal", _rule_factory).bind(dataset_factory=_source)
    live = view.open_live(timeout=0)
    try:
        view.produce(device="cpu", num_workers=0, write_workers=0)
        view.produce(device="cpu", num_workers=0, write_workers=0)
        target = live.selections[0] if selection_only else live
        assert not target.sealed
        target.wait_complete()
        assert target.sealed
    finally:
        live.close()


def test_unsegmented_source_sealed_state_is_observed_without_new_decisions(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    sealed = False

    class Rows(_Rows):
        @property
        def sealed(self):
            return sealed

    view = FilterRule("unsealed-rows", _rule_factory).bind(
        dataset_factory=lambda: Rows("stable", range(2))
    )
    produced = view.produce(device="cpu", num_workers=0, write_workers=0)
    assert produced.completed_samples == produced.total_samples == 2
    assert not produced.sealed
    live = view.open_live()
    try:
        assert not live.sealed
        assert not view.status().sealed
        sealed = True
        assert not live.sealed
        live.refresh()
        assert live.sealed
        assert view.status().sealed
    finally:
        live.close()
