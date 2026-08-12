from __future__ import annotations

from typing import Any, cast

import pytest

from anydataset import AnyDataset, Lang, Preset, Source
from anydataset.presets import LibriTTS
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
        "audio": {"array": [0.0, -0.25], "sampling_rate": 24_000},
        "text_normalized": "How quickly he disappeared!",
        "text_original": "How quickly he disappeared!",
        "speaker_id": "3081",
        "path": "sample.wav",
        "chapter_id": "166546",
        "id": "3081_166546_000028_000002",
    }


def _audio(sample: Sample) -> AudioItem:
    return cast(AudioItem, sample[Role.DEFAULT, Modality.AUDIO])


def _text(sample: Sample) -> TextItem:
    return cast(TextItem, sample[Role.DEFAULT, Modality.TEXT])


def test_default_spec_owns_distribution_and_split_mapping() -> None:
    spec = Preset.LIBRITTS.spec(revision="revision-1")

    assert spec.source is Source.HF
    assert spec.path == "mythicinfinity/libritts"
    assert spec.split == "dev.clean"
    assert spec.load_options == {
        "config_name": "dev",
        "revision": "revision-1",
    }


def test_typed_repository_selects_a_compatible_distribution_mirror() -> None:
    spec = Preset.LIBRITTS.spec(repository="example/libritts-mirror")

    assert spec.path == "example/libritts-mirror"


@pytest.mark.parametrize(
    ("split", "hf_split", "config_name"),
    [
        ("dev-clean", "dev.clean", "dev"),
        ("dev-other", "dev.other", "other"),
        ("test-clean", "test.clean", "clean"),
        ("test-other", "test.other", "other"),
        ("train-clean-100", "train.clean.100", "clean"),
        ("train-clean-360", "train.clean.360", "clean"),
        ("train-other-500", "train.other.500", "other"),
    ],
)
def test_maps_every_official_split(
    split: str,
    hf_split: str,
    config_name: str,
) -> None:
    spec = Preset.LIBRITTS.spec(split=split)

    assert spec.split == hf_split
    assert spec.load_options["config_name"] == config_name


def test_canonical_tts_row_contains_only_stable_fields_and_duration() -> None:
    dataset = AnyDataset.preset(Preset.LIBRITTS)
    dataset._dataset = [_row()]

    sample = dataset[0]
    audio = _audio(sample)
    text = _text(sample)

    assert set(sample) == {
        (Role.DEFAULT, Modality.AUDIO),
        (Role.DEFAULT, Modality.TEXT),
    }
    assert audio.views[AudioView.WAVEFORM] == ([0.0, -0.25], 24_000)
    assert audio.meta == {
        AudioMeta.DURATION: 2 / 24_000,
        AudioMeta.SPEAKER_ID: "3081",
    }
    assert text.views == {TextView.TEXT: "How quickly he disappeared!"}
    assert text.meta == {TextMeta.LANG: Lang.EN}


def test_concrete_preset_is_map_style() -> None:
    assert isinstance(LibriTTS(), AnyDataset)


@pytest.mark.parametrize("split", ["dev.clean", "train", "", 3])
def test_rejects_invalid_split(split: object) -> None:
    error = TypeError if not isinstance(split, str) else ValueError
    with pytest.raises(error, match="LibriTTS split"):
        Preset.LIBRITTS.spec(split=split)  # type: ignore[arg-type]


@pytest.mark.parametrize("revision", ["", " ", 3])
def test_rejects_invalid_revision(revision: object) -> None:
    error = TypeError if not isinstance(revision, str) else ValueError
    with pytest.raises(error, match="LibriTTS revision"):
        Preset.LIBRITTS.spec(revision=revision)


@pytest.mark.parametrize("repository", ["", " ", 3])
def test_rejects_invalid_repository(repository: object) -> None:
    error = TypeError if not isinstance(repository, str) else ValueError
    with pytest.raises(error, match="LibriTTS repository"):
        Preset.LIBRITTS.spec(repository=repository)
