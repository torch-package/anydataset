from __future__ import annotations

import threading
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
import anydataset.filter.decision as decision_module

from anydataset.dataset import (
    DatasetSegment,
    DatasetUniverse,
    MapStyleABC,
    SegmentedDataset,
)
from anydataset.dataset.view import _LiveSelectionView
from anydataset.filter import FilterRule
from anydataset.types import Modality, Role, Sample, TextItem, TextView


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


def test_decisions_publish_one_internal_segment_per_call(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view = FilterRule("parity", _rule_factory).bind(dataset_factory=_source)

    assert view.status().completed_samples == 0
    first = view.produce(device="cpu")

    assert first.expected_samples == 5
    assert first.completed_samples == 3
    first_prefix = view.open()
    try:
        assert [_value(sample) for sample in first_prefix] == [0, 2]

        second = view.produce(device="cpu")

        assert second.complete
        assert second.completed_samples == 5
        assert [_value(sample) for sample in first_prefix] == [0, 2]
        with view.open() as accepted:
            assert [_value(sample) for sample in accepted] == [0, 2, 4]
    finally:
        first_prefix.close()
    with view.select("review").open() as review:
        assert [_value(sample) for sample in review] == [1, 3]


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
    assert view.produce(device="cpu", write_workers=0).complete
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

    monkeypatch.setattr(decision_module, "ready_filter_generation", fail_readiness)

    assert view.status().complete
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
    original = decision_module.read_partitions

    def counted(path):
        nonlocal reads
        reads += 1
        return original(path)

    monkeypatch.setattr(decision_module, "read_partitions", counted)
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
    assert view.produce(device="cpu", write_workers=0).complete
    assert constructions == 1
    assert catalog.is_file()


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
    assert second_status.complete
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

    assert status.complete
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

    assert status.expected_samples == 3
    assert status.completed_samples == 3
    with view.open() as accepted:
        assert [_value(sample) for sample in accepted] == [0, 2]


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
        assert len(live) == 2
        assert [_value(sample) for sample in live] == [0, 2]
        view.produce(device="cpu")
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
        assert (first.expected_samples, first.completed_samples) == (3, 3)
        assert [_value(sample) for sample in live] == [0, 2]
        assert not live.sealed

        state.segments.append(("second", (3, 4)))
        second = view.produce(device="cpu", write_workers=0)
        assert (second.expected_samples, second.completed_samples) == (5, 5)
        assert [_value(sample) for sample in live] == [0, 2, 4]
        assert not live.sealed

        state.segments.append(("third", (5, 6)))
        state.sealed = True
        assert len(live) == 3
        assert not live.sealed

        final = view.produce(device="cpu", write_workers=0)
        assert final.complete
        assert (final.expected_samples, final.completed_samples) == (7, 7)
        assert [_value(sample) for sample in live] == [0, 2, 4, 6]
        assert live.sealed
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
            len(live)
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
        assert [_value(sample) for sample in final] == [2]
        assert not final.sealed

        translation_state.segments.append(("translation-1", (4, 5)))
        translation_state.sealed = True
        translation_final = translation.produce(device="cpu", write_workers=0)
        assert translation_final.complete
        speech_state.segments.append(("speech-1", (4, 5)))
        speech_state.sealed = True

        assert [_value(sample) for sample in final] == [2]
        assert not final.sealed

        speech_final = speech.produce(device="cpu", write_workers=0)
        assert speech_final.complete
        assert speech_final.completed_samples == 6
        assert [_value(sample) for sample in final] == [2, 4]
        assert [final.sample_id(index) for index in range(len(final))] == [
            "sample-2",
            "sample-4",
        ]
        assert final.sealed
    finally:
        final.close()


def test_open_live_warns_and_times_out_on_unpublished_position(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    view = FilterRule("parity", _rule_factory).bind(dataset_factory=_source)
    view.produce(device="cpu")

    live = view.open_live(timeout=0.2, poll_interval=0.01)
    try:
        assert len(live) == 2
        with pytest.warns(RuntimeWarning, match="not published yet"):
            with pytest.raises(TimeoutError):
                live[2]
    finally:
        live.close()


def test_open_live_warns_and_waits_until_publication(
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
        with pytest.warns(RuntimeWarning, match="not published yet"):
            sample = live[2]
        assert _value(sample) == 4
    finally:
        thread.join()
        live.close()
