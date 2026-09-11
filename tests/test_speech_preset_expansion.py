from __future__ import annotations

from typing import Any, cast

import pytest

from anydataset import AnyDataset, Lang, Preset, Source
from anydataset.presets import (
    AIShell1,
    AIShell3,
    GigaSpeech,
    HiFiTTS2,
    LJSpeech,
    TEDLIUM,
    VCTK,
    VoxPopuli,
    WenetSpeech,
    WenetSpeech4TTS,
)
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


def _waveform() -> dict[str, Any]:
    return {"array": [0.0, 0.25], "sampling_rate": 16_000}


def _audio(sample: Sample) -> AudioItem:
    return cast(AudioItem, sample[Role.DEFAULT, Modality.AUDIO])


def _text(sample: Sample) -> TextItem:
    return cast(TextItem, sample[Role.DEFAULT, Modality.TEXT])


@pytest.mark.parametrize(
    ("preset", "kwargs", "source", "path", "split", "options"),
    [
        (
            Preset.AISHELL_1,
            {"revision": "rev-1"},
            Source.HF,
            "urarik/AISHELL-1-processed",
            "train",
            {"revision": "rev-1"},
        ),
        (
            Preset.AISHELL_3,
            {"revision": "rev-1"},
            Source.HF,
            "MatrixStudio/AISHELL-3",
            "train",
            {"revision": "rev-1"},
        ),
        (
            Preset.GIGASPEECH,
            {"subset": "s", "split": "dev", "revision": "rev-1"},
            Source.HF,
            "speechcolab/gigaspeech",
            "dev",
            {"config_name": "s", "revision": "rev-1"},
        ),
        (
            Preset.HIFITTS2,
            {"rate": "44khz", "revision": "rev-1"},
            Source.HF,
            "nvidia/hifitts-2",
            "train",
            {"data_files": {"train": "44khz/manifest_44khz.json"}, "revision": "rev-1"},
        ),
        (
            Preset.LJ_SPEECH,
            {"revision": "rev-1"},
            Source.HF,
            "MikhailT/lj-speech",
            "full",
            {"revision": "rev-1"},
        ),
        (
            Preset.TEDLIUM,
            {"split": "validation", "revision": "rev-1"},
            Source.HF,
            "sanchit-gandhi/tedlium-data",
            "validation",
            {"revision": "rev-1"},
        ),
        (
            Preset.VCTK,
            {"revision": "rev-1"},
            Source.HF,
            "badayvedat/VCTK",
            "train",
            {"revision": "rev-1"},
        ),
        (
            Preset.VOXPOPULI,
            {"language": "fr", "revision": "rev-1"},
            Source.HF,
            "facebook/voxpopuli",
            "train",
            {"config_name": "fr", "revision": "rev-1"},
        ),
        (
            Preset.WENETSPEECH,
            {"revision": "rev-1"},
            Source.HF,
            "zxsddcs/wenetspeech",
            "train",
            {"revision": "rev-1"},
        ),
        (
            Preset.WENETSPEECH4TTS,
            {"split": "basic", "revision": "rev-1"},
            Source.HF,
            "ICTNLP/WenetSpeech4TTS_manifest",
            "basic",
            {"data_files": {"basic": "Basic.json"}, "revision": "rev-1"},
        ),
    ],
)
def test_new_preset_specs(
    preset: Preset,
    kwargs: dict[str, Any],
    source: Source,
    path: str,
    split: str,
    options: dict[str, Any],
) -> None:
    spec = preset.spec(**kwargs)

    assert spec.source is source
    assert spec.path == path
    assert spec.split == split
    assert spec.load_options == options
    assert spec.version is None


@pytest.mark.parametrize(
    ("preset", "dataset_type"),
    [
        (Preset.AISHELL_1, AIShell1),
        (Preset.AISHELL_3, AIShell3),
        (Preset.GIGASPEECH, GigaSpeech),
        (Preset.HIFITTS2, HiFiTTS2),
        (Preset.LJ_SPEECH, LJSpeech),
        (Preset.TEDLIUM, TEDLIUM),
        (Preset.VCTK, VCTK),
        (Preset.VOXPOPULI, VoxPopuli),
        (Preset.WENETSPEECH, WenetSpeech),
        (Preset.WENETSPEECH4TTS, WenetSpeech4TTS),
    ],
)
def test_new_presets_are_map_style(preset: Preset, dataset_type: type[Any]) -> None:
    dataset = AnyDataset.preset(preset)

    assert isinstance(dataset, AnyDataset)
    assert isinstance(dataset, dataset_type)


@pytest.mark.parametrize(
    ("dataset", "row", "language", "speaker"),
    [
        (
            AIShell1(),
            {"audio": _waveform(), "sentence": "北京欢迎你。"},
            Lang.ZH,
            None,
        ),
        (
            AIShell3(),
            {
                "audio": {**_waveform(), "path": "SSB00050027.wav"},
                "text": "北京欢迎你。",
                "pinyin": "bei3 jing1 huan1 ying2 ni3",
            },
            Lang.ZH,
            "SSB0005",
        ),
        (
            GigaSpeech(),
            {
                "audio": _waveform(),
                "text": "a clean utterance",
                "speaker": "speaker-a",
                "segment_id": "seg-1",
            },
            Lang.EN,
            "speaker-a",
        ),
        (
            LJSpeech(),
            {
                "audio": {**_waveform(), "sampling_rate": 22_050},
                "normalized_text": "A clean sentence.",
                "spoken_text": "A clean sentence",
                "file": "lj-001-0001.wav",
            },
            Lang.EN,
            None,
        ),
        (
            TEDLIUM(),
            {
                "audio": _waveform(),
                "text": "a public talk transcript",
                "speaker_id": "ted-speaker",
                "gender": "-1",
            },
            Lang.EN,
            "ted-speaker",
        ),
        (
            VCTK(),
            {
                "flac": _waveform(),
                "txt": "Please call Stella.",
                "speaker_id": "p225",
                "accent": "English",
            },
            Lang.EN,
            "p225",
        ),
        (
            VoxPopuli(),
            {
                "audio": _waveform(),
                "normalized_text": "European parliament speech.",
                "speaker_id": "vox-speaker",
                "is_gold_transcript": True,
            },
            Lang.EN,
            "vox-speaker",
        ),
        (
            WenetSpeech(),
            {
                "audio": _waveform(),
                "text": "中文识别文本。",
                "audio_path": "/data/wenetspeech/L/train/utt.wav",
            },
            Lang.ZH,
            None,
        ),
    ],
)
def test_hf_speech_rows_map_to_canonical_samples(
    dataset: AnyDataset,
    row: dict[str, Any],
    language: Lang,
    speaker: str | None,
) -> None:
    dataset._dataset = [row]

    sample = dataset[0]
    audio = _audio(sample)
    text = _text(sample)

    assert set(sample) == {
        (Role.DEFAULT, Modality.AUDIO),
        (Role.DEFAULT, Modality.TEXT),
    }
    rate = (row["audio"] if "audio" in row else row["flac"])["sampling_rate"]
    assert audio.views[AudioView.WAVEFORM] == ([0.0, 0.25], rate)
    assert audio.meta[AudioMeta.DURATION] == 2 / rate
    if speaker is None:
        assert AudioMeta.SPEAKER_ID not in audio.meta
    else:
        assert audio.meta[AudioMeta.SPEAKER_ID] == speaker
    assert text.meta == {TextMeta.LANG: language}
    assert isinstance(text.views[TextView.TEXT], str)


def test_aishell3_without_utterance_path_has_no_speaker() -> None:
    dataset = AIShell3()
    dataset._dataset = [{"audio": _waveform(), "text": "没有路径。"}]

    audio = _audio(dataset[0])

    assert AudioMeta.SPEAKER_ID not in audio.meta


@pytest.mark.parametrize(
    ("dataset", "row", "language", "speaker", "duration"),
    [
        (
            HiFiTTS2(),
            {
                "audio_filepath": "14/1503/14_1503_chapter_0_mee_0.flac",
                "normalized_text": "Knit one, knit, two together.",
                "text": "knit one knit two together",
                "speaker": "14",
                "duration": 11.94,
                "set": "train",
            },
            Lang.EN,
            "14",
            11.94,
        ),
        (
            WenetSpeech4TTS(),
            {
                "utt_id": "X0000015306_83500032_S00110-S00112",
                "audio_path": "/WenetSpeech4TTS/Premium/utt.wav",
                "text": "母亲来宁波后，没生过一次病。",
            },
            Lang.ZH,
            None,
            None,
        ),
    ],
)
def test_manifest_rows_preserve_file_views_and_duration(
    dataset: AnyDataset,
    row: dict[str, Any],
    language: Lang,
    speaker: str | None,
    duration: float | None,
) -> None:
    dataset._dataset = [row]

    sample = dataset[0]
    audio = _audio(sample)
    text = _text(sample)

    assert AudioView.FILE in audio.views
    assert AudioView.WAVEFORM not in audio.views
    if speaker is None:
        assert AudioMeta.SPEAKER_ID not in audio.meta
    else:
        assert audio.meta[AudioMeta.SPEAKER_ID] == speaker
    if duration is None:
        assert AudioMeta.DURATION not in audio.meta
    else:
        assert audio.meta[AudioMeta.DURATION] == duration
    assert text.meta == {TextMeta.LANG: language}


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: Preset.AISHELL_1.spec(split="validation"), "AISHELL-1 split"),
        (lambda: Preset.GIGASPEECH.spec(subset="tiny"), "GigaSpeech subset"),
        (lambda: Preset.GIGASPEECH.spec(split="validate"), "GigaSpeech split"),
        (lambda: Preset.HIFITTS2.spec(rate="16khz"), "HiFiTTS-2 rate"),
        (
            lambda: Preset.HIFITTS2.spec(data_files={"train": "other.json"}),
            "HiFiTTS-2 load options reserve data_files",
        ),
        (lambda: Preset.LJ_SPEECH.spec(split="train"), "LJ Speech split"),
        (lambda: Preset.TEDLIUM.spec(split="dev"), "TED-LIUM split"),
        (lambda: Preset.VOXPOPULI.spec(language="zh"), "VoxPopuli language"),
        (lambda: Preset.WENETSPEECH.spec(split="train_s"), "WenetSpeech split"),
        (
            lambda: Preset.WENETSPEECH4TTS.spec(split="rest"),
            "WenetSpeech4TTS split",
        ),
    ],
)
def test_new_presets_reject_invalid_inputs(call: Any, message: str) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        call()
