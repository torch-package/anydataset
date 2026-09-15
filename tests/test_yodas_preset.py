from __future__ import annotations

from typing import Any, cast

import pytest

from anydataset import AnyDataset, Preset, Source
from anydataset.presets import YODAS
from anydataset.types import AudioItem, AudioMeta, AudioView, Modality, Role, Sample


def _waveform() -> dict[str, Any]:
    return {"array": [0.0, 0.25], "sampling_rate": 16_000}


def _audio(sample: Sample) -> AudioItem:
    return cast(AudioItem, sample[Role.DEFAULT, Modality.AUDIO])


def test_default_spec_selects_all_yodas_audio_shards() -> None:
    spec = Preset.YODAS.spec(revision="revision-1")

    assert spec.source is Source.HF
    assert spec.path == "webdataset"
    assert spec.split == "train"
    assert spec.load_options == {
        "data_files": {
            "train": (
                "hf://datasets/espnet/yodas@revision-1/data/*/audio/*.tar.gz",
            )
        },
        "revision": "revision-1",
    }


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            {"language": "en", "caption": "manual"},
            ("hf://datasets/espnet/yodas/data/en0??/audio/*.tar.gz",),
        ),
        (
            {"languages": ("en", "zh"), "caption": "automatic"},
            (
                "hf://datasets/espnet/yodas/data/en1??/audio/*.tar.gz",
                "hf://datasets/espnet/yodas/data/zh1??/audio/*.tar.gz",
            ),
        ),
        (
            {"subset": ("en000", "de000")},
            (
                "hf://datasets/espnet/yodas/data/en000/audio/*.tar.gz",
                "hf://datasets/espnet/yodas/data/de000/audio/*.tar.gz",
            ),
        ),
        (
            {"subset": "manual"},
            ("hf://datasets/espnet/yodas/data/*0??/audio/*.tar.gz",),
        ),
    ],
)
def test_spec_builds_deterministic_shard_patterns(
    kwargs: dict[str, Any], expected: tuple[str, ...]
) -> None:
    spec = Preset.YODAS.spec(**kwargs)

    assert spec.load_options["data_files"] == {"train": expected}


def test_yodas_rows_are_audio_only_and_keep_archive_labels() -> None:
    dataset = YODAS()
    dataset._dataset = [
        {
            "wav": _waveform(),
            "__key__": "./00000000/utt-00000",
            "__url__": "data/en000/audio/00000000.tar.gz",
        }
    ]

    sample = dataset[0]
    assert set(sample) == {(Role.DEFAULT, Modality.AUDIO)}
    audio = _audio(sample)
    assert audio.views == {AudioView.WAVEFORM: ([0.0, 0.25], 16_000)}
    assert audio.meta[AudioMeta.DURATION] == pytest.approx(2 / 16_000)
    assert audio.meta[AudioMeta.LABELS] == {
        "yodas_key": "./00000000/utt-00000",
        "yodas_archive": "data/en000/audio/00000000.tar.gz",
    }


def test_yodas_is_map_style_and_registered() -> None:
    dataset = AnyDataset.preset(Preset.YODAS)

    assert isinstance(dataset, YODAS)
    assert isinstance(dataset, AnyDataset)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"language": "EN"},
        {"language": "e"},
        {"languages": ()},
        {"languages": ("en", "en")},
        {"language": "en", "languages": ("de",)},
        {"subset": "en00"},
        {"subset": ("en000", "en000")},
        {"subset": ("en000",), "caption": "manual"},
        {"subset": ("en000",), "language": "en"},
        {"caption": "unknown"},
    ],
)
def test_yodas_rejects_ambiguous_or_invalid_selection(kwargs: dict[str, Any]) -> None:
    with pytest.raises((TypeError, ValueError)):
        Preset.YODAS.spec(**kwargs)


def test_yodas_rejects_reserved_loader_options() -> None:
    with pytest.raises(ValueError, match="reserve data_files"):
        Preset.YODAS.spec(data_files={"train": "other.tar"})
