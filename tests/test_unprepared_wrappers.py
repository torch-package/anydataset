from __future__ import annotations

import pytest

from anydataset.dataset import (
    AudioWaveformView,
    DatasetSegment,
    DatasetUniverse,
    IndexSelection,
    NamespacedConcatDataset,
    SpeechGridView,
    select_sample_ids,
)
from anydataset.dataset.speaker import (
    SpeakerAssignment,
    SpeakerCartesianDataset,
    SpeakerIdDataset,
)
from anydataset.filter import FilterRule
from anydataset.filter._catalog import _segments
from anydataset.types import Modality, Role, Source, Spec, TextItem, TextView
from anydataset.dataset.abc import AnyDataset


class _UnpreparedDataset(AnyDataset):
    def __init__(self, count: int = 4) -> None:
        super().__init__(Spec(Source.HF, "example/unprepared-wrappers", split="train"))
        self.count = count
        self.prepare_calls = 0

    def prepare(self) -> list[dict[tuple[Role, Modality], TextItem]]:
        if self._dataset is not None:
            return self._dataset
        self.prepare_calls += 1
        self._dataset = [
            {
                (Role.DEFAULT, Modality.TEXT): TextItem(
                    views={TextView.TEXT: f"text-{index}"}
                )
            }
            for index in range(self.count)
        ]
        return self._dataset

    def sample_id(self, index: int) -> str:
        return f"sample-{index}"


def test_length_sensitive_wrappers_fail_before_preparing_source() -> None:
    source = _UnpreparedDataset()
    text_ref = (Role.DEFAULT, Modality.TEXT)

    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        SpeakerIdDataset(
            source,
            {text_ref: SpeakerAssignment(("speaker",) * source.count)},
        )
    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        SpeakerCartesianDataset(source, ("speaker",))
    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        NamespacedConcatDataset((("source", source),))
    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        DatasetSegment("source", 0, source.count, source)
    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        IndexSelection(DatasetUniverse(source), (0,))
    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        SpeechGridView(source, ("speaker",), tuple(f"text-{i}" for i in range(4)))

    assert source.prepare_calls == 0


def test_audio_waveform_metadata_fails_before_preparing_source() -> None:
    source = _UnpreparedDataset()
    view = AudioWaveformView(source, (Role.DEFAULT,))

    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        len(view)
    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        view._planning_length()
    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        view.sealed

    assert source.prepare_calls == 0


def test_filter_reader_detects_unprepared_nested_waveform_wrapper() -> None:
    source = _UnpreparedDataset()
    rule = FilterRule("nested-unprepared", lambda: lambda _sample: True)

    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        rule.apply(
            dataset_factory=lambda: AudioWaveformView(source, (Role.DEFAULT,)),
            device="cpu",
            num_workers=0,
            write_workers=0,
        )

    assert source.prepare_calls == 0


def test_explicit_allow_scan_keeps_legacy_wrapper_preparation_available() -> None:
    source = _UnpreparedDataset()
    text_ref = (Role.DEFAULT, Modality.TEXT)
    wrapped = SpeakerIdDataset(
        source,
        {text_ref: SpeakerAssignment(("speaker",) * source.count)},
        allow_scan=True,
    )

    assert len(wrapped) == source.count
    assert source.prepare_calls == 1


def test_explicit_allow_scan_propagates_through_segments() -> None:
    source = _UnpreparedDataset(count=2)
    segment = DatasetSegment(
        "source",
        0,
        source.count,
        source,
        allow_scan=True,
    )
    assert segment.sample_count == 2
    assert source.prepare_calls == 1

    source = _UnpreparedDataset(count=2)
    segments = _segments(
        source,
        input_id="segments-input",
        max_new_samples=2,
        allow_scan=True,
    )
    assert tuple(item.sample_count for item in segments) == (2,)
    assert source.prepare_calls == 1


def test_empty_sample_id_request_preserves_allow_scan() -> None:
    source = _UnpreparedDataset(count=1)

    view = select_sample_ids(source, (), allow_scan=True)

    assert view.universe_id() is None
    assert source.prepare_calls == 1
