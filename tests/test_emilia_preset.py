from __future__ import annotations

from copy import deepcopy
from typing import Any, cast

import pytest

from anydataset import AnyDataset, IterableAnyDataset, Lang, Preset, Source
from anydataset.presets import Emilia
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


def _row(*, language: str = "en") -> dict[str, Any]:
    return {
        "__key__": "EN_B00000_S00000_W000000",
        "__url__": "Emilia/EN/EN-B00000.tar",
        "mp3": {
            "path": "EN_B00000_S00000_W000000.mp3",
            "array": [0.0, 0.25],
            "sampling_rate": 24_000,
        },
        "json": {
            "id": "EN_B00000_S00000_W000000",
            "wav": "EN_B00000/mp3/EN_B00000_S00000_W000000.mp3",
            "text": "The railroad is not finished yet.",
            "duration": 6.264,
            "speaker": "EN_B00000_S00000",
            "language": language,
            "dnsmos": 3.2927,
        },
    }


def _audio(sample: Sample) -> AudioItem:
    return cast(AudioItem, sample[Role.DEFAULT, Modality.AUDIO])


def _text(sample: Sample) -> TextItem:
    return cast(TextItem, sample[Role.DEFAULT, Modality.TEXT])


def test_default_spec_owns_official_distribution_and_split() -> None:
    spec = Preset.EMILIA.spec(revision="revision-1")

    assert spec.source is Source.HF
    assert spec.path == "amphion/Emilia-Dataset"
    assert spec.split == "train"
    assert spec.load_options == {"revision": "revision-1"}


def test_explicit_repository_split_and_shards_are_preserved() -> None:
    data_files = {"de": ("Emilia/DE/*.tar",)}
    spec = Preset.EMILIA.spec(
        split="de",
        repository="example/emilia",
        data_files=data_files,
    )

    assert spec.path == "example/emilia"
    assert spec.split == "de"
    assert spec.load_options == {"data_files": data_files}


def test_language_selection_builds_official_shard_patterns() -> None:
    spec = Preset.EMILIA.spec(language=Lang.DE)

    assert spec.split == "train"
    assert spec.load_options == {
        "data_files": {
            "train": (
                "Emilia/DE/*.tar",
                "Emilia-YODAS/DE/*.tar",
            )
        }
    }


def test_subset_selection_can_exclude_yodas() -> None:
    spec = Preset.EMILIA.spec(subset="emilia", languages=("en", "zh"))

    assert spec.load_options == {
        "data_files": {"train": ("Emilia/EN/*.tar", "Emilia/ZH/*.tar")}
    }


def test_language_selection_rejects_conflicts_and_invalid_values() -> None:
    with pytest.raises(ValueError, match="either language or languages"):
        Preset.EMILIA.spec(language="en", languages=("de",))
    with pytest.raises(ValueError, match="Duplicate Emilia language"):
        Preset.EMILIA.spec(languages=("en", "EN"))
    with pytest.raises(ValueError, match="conflicts with data_files"):
        Preset.EMILIA.spec(language="en", data_files={"train": "custom/*.tar"})
    with pytest.raises(ValueError, match="Emilia subset"):
        Preset.EMILIA.spec(subset="unknown")


@pytest.mark.parametrize("option", ["config_name", "name"])
def test_rejects_reserved_huggingface_options(option: str) -> None:
    with pytest.raises(ValueError, match=f"reserve {option}"):
        Preset.EMILIA.spec(**{option: "override"})


def test_canonical_row_contains_official_audio_and_text_metadata() -> None:
    dataset = AnyDataset.preset(Preset.EMILIA)
    dataset._dataset = [_row()]

    sample = dataset[0]
    audio = _audio(sample)
    text = _text(sample)

    assert set(sample) == {
        (Role.DEFAULT, Modality.AUDIO),
        (Role.DEFAULT, Modality.TEXT),
    }
    assert audio.views == {
        AudioView.WAVEFORM: ([0.0, 0.25], 24_000),
    }
    assert audio.meta == {
        AudioMeta.DURATION: 6.264,
        AudioMeta.SPEAKER_ID: "EN_B00000_S00000",
    }
    assert text.views == {TextView.TEXT: "The railroad is not finished yet."}
    assert text.meta == {TextMeta.LANG: Lang.EN}


@pytest.mark.parametrize(
    ("label", "language"),
    [
        ("de", Lang.DE),
        ("en", Lang.EN),
        ("fr", Lang.FR),
        ("ja", Lang.JA),
        ("ko", Lang.KO),
        ("zh", Lang.ZH),
    ],
)
def test_maps_every_official_language(label: str, language: Lang) -> None:
    dataset = Emilia()
    dataset._dataset = [_row(language=label.upper())]

    assert _text(dataset[0]).meta[TextMeta.LANG] is language


def test_concrete_preset_is_map_style() -> None:
    assert isinstance(Emilia(), AnyDataset)


def test_streaming_view_preserves_physical_spec_and_parser() -> None:
    dataset = Emilia(language="en", subset="emilia", revision="r1").streaming()

    assert isinstance(dataset, IterableAnyDataset)
    assert dataset.spec.source is Source.HF
    assert dataset.spec.load_options["streaming"] is True
    assert dataset.spec.load_options["revision"] == "r1"
    assert dataset.spec.load_options["data_files"] == {"train": ("Emilia/EN/*.tar",)}


@pytest.mark.parametrize("split", ["", " ", 3])
def test_rejects_invalid_split(split: object) -> None:
    error = TypeError if not isinstance(split, str) else ValueError
    with pytest.raises(error, match="Emilia split"):
        Preset.EMILIA.spec(split=split)  # type: ignore[arg-type]


@pytest.mark.parametrize("revision", ["", " ", 3])
def test_rejects_invalid_revision(revision: object) -> None:
    error = TypeError if not isinstance(revision, str) else ValueError
    with pytest.raises(error, match="Emilia revision"):
        Preset.EMILIA.spec(revision=revision)


@pytest.mark.parametrize("repository", ["", " ", 3])
def test_rejects_invalid_repository(repository: object) -> None:
    error = TypeError if not isinstance(repository, str) else ValueError
    with pytest.raises(error, match="Emilia repository"):
        Preset.EMILIA.spec(repository=repository)


@pytest.mark.parametrize(
    ("field", "value", "error", "message"),
    [
        ("json", [], TypeError, "json metadata"),
        ("mp3", None, ValueError, "sample_rate"),
        ("duration", -1.0, ValueError, "duration"),
        ("speaker", None, TypeError, "speaker"),
        ("text", 1, TypeError, "text"),
        ("language", "es", ValueError, "unsupported Emilia language"),
    ],
)
def test_rejects_invalid_official_row_fields(
    field: str,
    value: object,
    error: type[Exception],
    message: str,
) -> None:
    row = deepcopy(_row())
    if field in {"json", "mp3"}:
        row[field] = value
    else:
        row["json"][field] = value
    dataset = Emilia()
    dataset._dataset = [row]

    with pytest.raises(error, match=message):
        dataset[0]


def test_rejects_non_mapping_rows_and_missing_audio() -> None:
    dataset = Emilia()
    dataset._dataset = [[]]
    with pytest.raises(TypeError, match="rows must be mappings"):
        dataset[0]

    row = _row()
    del row["mp3"]
    dataset._dataset = [row]
    with pytest.raises(KeyError, match="mp3"):
        dataset[0]
