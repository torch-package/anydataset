from __future__ import annotations

from typing import Any, cast

import pytest

from anydataset import AnyDataset, Lang, Preset, Source
from anydataset.presets import SeedTTS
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


def _row(*, target_audio: bool = False) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": "test-0001",
        "prompt_audio": {"array": [0.0, 0.25], "sampling_rate": 16_000},
        "prompt_text": "你好。",
        "target_text": "世界。",
    }
    if target_audio:
        row["target_audio"] = {"array": [0.0, -0.25, 0.5], "sampling_rate": 16_000}
    return row


def _audio(sample: Sample, role: Role) -> AudioItem:
    return cast(AudioItem, sample[role, Modality.AUDIO])


def _text(sample: Sample, role: Role) -> TextItem:
    return cast(TextItem, sample[role, Modality.TEXT])


def test_default_spec_owns_seed_tts_distribution_and_split() -> None:
    spec = Preset.SEED_TTS.spec(revision="revision-1")

    assert spec.source is Source.HF
    assert spec.path == "yuekai/seed_tts"
    assert spec.split == "wenetspeech4tts"
    assert spec.load_options == {
        "trust_remote_code": True,
        "revision": "revision-1",
    }


@pytest.mark.parametrize(
    ("split", "language"),
    [
        ("wenetspeech4tts", Lang.ZH),
        ("test_zh", Lang.ZH),
        ("test_en", Lang.EN),
        ("test_hard", Lang.ZH),
    ],
)
def test_split_maps_to_text_language(split: str, language: Lang) -> None:
    dataset = SeedTTS(split=split)
    dataset._dataset = [_row()]

    sample = dataset[0]

    assert _text(sample, Role.SOURCE).views == {TextView.TEXT: "你好。"}
    assert _text(sample, Role.SOURCE).meta == {TextMeta.LANG: language}
    assert _text(sample, Role.TARGET).views == {TextView.TEXT: "世界。"}
    assert _text(sample, Role.TARGET).meta == {TextMeta.LANG: language}
    assert set(sample) == {
        (Role.SOURCE, Modality.AUDIO),
        (Role.SOURCE, Modality.TEXT),
        (Role.TARGET, Modality.TEXT),
    }


def test_optional_ground_truth_audio_is_preserved() -> None:
    dataset = SeedTTS()
    dataset._dataset = [_row(target_audio=True)]

    sample = dataset[0]
    assert _audio(sample, Role.SOURCE).views[AudioView.WAVEFORM] == (
        [0.0, 0.25],
        16_000,
    )
    assert _audio(sample, Role.SOURCE).meta == {AudioMeta.DURATION: 2 / 16_000}
    assert _audio(sample, Role.TARGET).views[AudioView.WAVEFORM] == (
        [0.0, -0.25, 0.5],
        16_000,
    )


def test_audio_paths_use_file_views_without_eager_decoding() -> None:
    row = _row()
    row["prompt_audio"] = "prompt.wav"
    dataset = SeedTTS()
    dataset._dataset = [row]

    audio = _audio(dataset[0], Role.SOURCE)
    assert audio.views == {AudioView.FILE: "prompt.wav"}
    assert audio.meta == {}


def test_concrete_preset_is_map_style() -> None:
    assert isinstance(SeedTTS(), AnyDataset)


@pytest.mark.parametrize("split", ["train", "", 3])
def test_rejects_invalid_split(split: object) -> None:
    error = TypeError if not isinstance(split, str) else ValueError
    with pytest.raises(error, match="Seed-TTS split"):
        Preset.SEED_TTS.spec(split=split)  # type: ignore[arg-type]


@pytest.mark.parametrize("revision", ["", " ", 3])
def test_rejects_invalid_revision(revision: object) -> None:
    error = TypeError if not isinstance(revision, str) else ValueError
    with pytest.raises(error, match="Seed-TTS revision"):
        Preset.SEED_TTS.spec(revision=revision)


@pytest.mark.parametrize("repository", ["", " ", 3])
def test_rejects_invalid_repository(repository: object) -> None:
    error = TypeError if not isinstance(repository, str) else ValueError
    with pytest.raises(error, match="Seed-TTS repository"):
        Preset.SEED_TTS.spec(repository=repository)


def test_rejects_reserved_options_and_invalid_rows() -> None:
    with pytest.raises(ValueError, match="reserve config_name"):
        Preset.SEED_TTS.spec(config_name="default")
    with pytest.raises(TypeError, match="target_text must be a string"):
        SeedTTS().parse_fn({**_row(), "target_text": None})
