from __future__ import annotations

from typing import Any, cast

import pytest

from anydataset import AnyDataset, Lang, Preset, Source
from anydataset.presets import CoVoST2
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    Modality,
    Role,
    Sample,
    TextItem,
    TextMeta,
    TextView,
)


def _row() -> dict[str, Any]:
    return {
        "audio": {"array": [0.0, 0.25], "sampling_rate": 16_000},
        "client_id": "speaker-7",
        "sentence": "你好",
        "translation": "Hello",
    }


def _audio(sample: Sample) -> AudioItem:
    return cast(AudioItem, sample[Role.SOURCE, Modality.AUDIO])


def _text(sample: Sample, role: Role) -> TextItem:
    return cast(TextItem, sample[role, Modality.TEXT])


def test_default_spec_owns_distribution_direction_and_split() -> None:
    spec = Preset.COVOST2.spec(revision="revision-1")

    assert spec.source is Source.HF
    assert spec.path == "fixie-ai/covost2"
    assert spec.split == "validation"
    assert spec.load_options == {
        "config_name": "zh-CN_en",
        "revision": "revision-1",
    }


def test_typed_repository_selects_a_compatible_distribution_mirror() -> None:
    spec = Preset.COVOST2.spec(repository="example/covost2-mirror")

    assert spec.path == "example/covost2-mirror"


def test_reverse_direction_normalizes_upstream_aliases() -> None:
    dataset = CoVoST2(source_lang="EN", target_lang="zh_CN")
    dataset._dataset = [_row()]

    sample = dataset[0]
    assert dataset.spec.load_options["config_name"] == "en_zh-CN"
    assert _text(sample, Role.SOURCE).meta[TextMeta.LANG] is Lang.EN
    assert _text(sample, Role.TARGET).meta[TextMeta.LANG] is Lang.ZH


def test_canonical_s2tt_row_contains_waveform_duration() -> None:
    dataset = AnyDataset.preset(Preset.COVOST2)
    dataset._dataset = [_row()]

    sample = dataset[0]
    audio = _audio(sample)
    source = _text(sample, Role.SOURCE)
    target = _text(sample, Role.TARGET)

    assert set(sample) == {
        (Role.SOURCE, Modality.AUDIO),
        (Role.SOURCE, Modality.TEXT),
        (Role.TARGET, Modality.TEXT),
    }
    assert audio.views[AudioView.WAVEFORM] == ([0.0, 0.25], 16_000)
    assert audio.meta == {
        AudioMeta.DURATION: 2 / 16_000,
        AudioMeta.SPEAKER_ID: "speaker-7",
    }
    assert source.views[TextView.TEXT] == "你好"
    assert source.meta[TextMeta.LANG] is Lang.ZH
    assert target.views[TextView.TEXT] == "Hello"
    assert target.meta[TextMeta.LANG] is Lang.EN


def test_rejects_nonexistent_and_unrepresentable_directions() -> None:
    with pytest.raises(ValueError, match="unsupported CoVoST2 language pair"):
        Preset.COVOST2.spec(source_lang=Lang.ZH, target_lang=Lang.DE)
    with pytest.raises(ValueError, match="cannot be represented"):
        Preset.COVOST2.spec(source_lang="cy", target_lang=Lang.EN)


@pytest.mark.parametrize("split", ["dev", "", 3])
def test_rejects_invalid_split(split: object) -> None:
    error = TypeError if not isinstance(split, str) else ValueError
    with pytest.raises(error, match="CoVoST2 split"):
        Preset.COVOST2.spec(split=split)  # type: ignore[arg-type]


@pytest.mark.parametrize("revision", ["", " ", 3])
def test_rejects_invalid_revision(revision: object) -> None:
    error = TypeError if not isinstance(revision, str) else ValueError
    with pytest.raises(error, match="CoVoST2 revision"):
        Preset.COVOST2.spec(revision=revision)


@pytest.mark.parametrize("repository", ["", " ", 3])
def test_rejects_invalid_repository(repository: object) -> None:
    error = TypeError if not isinstance(repository, str) else ValueError
    with pytest.raises(error, match="CoVoST2 repository"):
        Preset.COVOST2.spec(repository=repository)
