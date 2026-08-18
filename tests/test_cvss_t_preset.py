from __future__ import annotations

from typing import Any, cast

import pytest

from anydataset import AnyDataset, Lang, Preset, Source
from anydataset.presets import CVSST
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
        "text": "Hello there.",
    }


def _audio(sample: Sample) -> AudioItem:
    return cast(AudioItem, sample[Role.TARGET, Modality.AUDIO])


def _text(sample: Sample) -> TextItem:
    return cast(TextItem, sample[Role.TARGET, Modality.TEXT])


def test_default_spec_owns_distribution_and_source_language() -> None:
    spec = Preset.CVSS_T.spec(revision="revision-1")

    assert spec.source is Source.HF
    assert spec.path == "google/cvss"
    assert spec.split == "train"
    assert spec.load_options == {
        "config_name": "cvss_t",
        "languages": ("zh",),
        "revision": "revision-1",
    }


def test_explicit_split_language_and_repository_are_physical_options() -> None:
    spec = Preset.CVSS_T.spec(
        split="validation",
        source_lang="de",
        repository="example/cvss",
    )

    assert spec.path == "example/cvss"
    assert spec.split == "validation"
    assert spec.load_options == {
        "config_name": "cvss_t",
        "languages": ("de",),
    }


def test_canonical_target_row_contains_audio_duration_and_english_text() -> None:
    dataset = AnyDataset.preset(Preset.CVSS_T)
    dataset._dataset = [_row()]

    sample = dataset[0]
    audio = _audio(sample)
    text = _text(sample)

    assert set(sample) == {
        (Role.TARGET, Modality.AUDIO),
        (Role.TARGET, Modality.TEXT),
    }
    assert audio.views == {
        AudioView.WAVEFORM: ([0.0, 0.25], 16_000),
    }
    assert audio.meta == {AudioMeta.DURATION: 2 / 16_000}
    assert text.views == {TextView.TEXT: "Hello there."}
    assert text.meta == {TextMeta.LANG: Lang.EN}


def test_concrete_preset_is_map_style() -> None:
    assert isinstance(CVSST(), AnyDataset)


@pytest.mark.parametrize("split", ["dev", "", 3])
def test_rejects_invalid_split(split: object) -> None:
    error = TypeError if not isinstance(split, str) else ValueError
    with pytest.raises(error, match="CVSS-T split"):
        Preset.CVSS_T.spec(split=split)  # type: ignore[arg-type]


@pytest.mark.parametrize("revision", ["", " ", 3])
def test_rejects_invalid_revision(revision: object) -> None:
    error = TypeError if not isinstance(revision, str) else ValueError
    with pytest.raises(error, match="CVSS-T revision"):
        Preset.CVSS_T.spec(revision=revision)


@pytest.mark.parametrize("repository", ["", " ", 3])
def test_rejects_invalid_repository(repository: object) -> None:
    error = TypeError if not isinstance(repository, str) else ValueError
    with pytest.raises(error, match="CVSS-T repository"):
        Preset.CVSS_T.spec(repository=repository)


def test_rejects_reserved_and_conflicting_language_options() -> None:
    for option in ("config_name", "name"):
        with pytest.raises(ValueError, match=f"reserve {option}"):
            Preset.CVSS_T.spec(**{option: "override"})
    with pytest.raises(ValueError, match="either source_lang or languages"):
        Preset.CVSS_T.spec(source_lang="de", languages=("zh",))


@pytest.mark.parametrize(
    ("languages", "error", "message"),
    [
        ((), ValueError, "must not be empty"),
        (("zh", "zh"), ValueError, "Duplicate"),
        (("xx",), ValueError, "unsupported"),
        (("zh", 1), TypeError, "contain only strings"),
    ],
)
def test_rejects_invalid_source_languages(
    languages: object,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        Preset.CVSS_T.spec(languages=languages)  # type: ignore[arg-type]
