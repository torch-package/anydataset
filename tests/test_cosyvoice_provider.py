import sys
import types
import unittest
from typing import Any, ClassVar, cast

import torch
import torchaudio

from anydataset.dataset.collate import collate_fn
from anydataset.provider.cosyvoice_tts import (
    CosyVoiceTTSProvider,
    PairedCosyVoiceTTSProvider,
)
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    Modality,
    Role,
    Sample,
    TextItem,
    TextReq,
    TextView,
)
from anytrain.tts import TTSOptions, WaveformReference

_V3_PROMPT_PREFIX = "You are a helpful assistant.<|endofprompt|>"


class CosyVoiceProviderTest(unittest.TestCase):
    def test_provider_preserves_base_prompt_options_without_default_override(self):
        with _fake_cosyvoice():
            provider = CosyVoiceTTSProvider(
                options=TTSOptions(prompt_text="base prompt"),
                default_reference_audio=WaveformReference(torch.ones(1, 16), 16_000),
            )

        provider({TextView.TEXT: "hello"})

        self.assertEqual(
            FakeCosyVoiceModel.loaded.calls[0][1:3],
            ("hello", f"{_V3_PROMPT_PREFIX}base prompt"),
        )

    def test_provider_maps_default_prompt_to_audio_item(self):
        with _fake_cosyvoice():
            provider = CosyVoiceTTSProvider(
                "fake-cosyvoice3",
                default_reference_audio=WaveformReference(torch.ones(1, 16), 16_000),
                default_prompt_text="prompt",
                device="auto",
            )

        output = provider({TextView.TEXT: "hello"})

        waveform, sample_rate = output.views[AudioView.WAVEFORM]
        self.assertTrue(torch.equal(waveform, torch.tensor([[0.5, 0.5]])))
        self.assertEqual(sample_rate, 16_000)
        self.assertEqual(output.meta[AudioMeta.DURATION], 2 / 16_000)
        self.assertEqual(
            FakeCosyVoiceModel.loaded.calls[0][1:3],
            ("hello", f"{_V3_PROMPT_PREFIX}prompt"),
        )

    def test_provider_call_batch_preserves_text_roles(self):
        with _fake_cosyvoice():
            provider = CosyVoiceTTSProvider(
                default_reference_audio=WaveformReference(torch.ones(1, 16), 16_000),
                default_prompt_text="prompt",
            )
        batch = collate_fn(
            {
                (Role.SOURCE, Modality.TEXT): TextReq(views=frozenset({TextView.TEXT})),
                (Role.TARGET, Modality.TEXT): TextReq(views=frozenset({TextView.TEXT})),
            }
        )(
            [
                _sample("source-1", "target-1"),
                _sample("source-2", "target-2"),
            ]
        )

        outputs = provider.call_batch(batch)

        self.assertIsInstance(outputs, dict)
        resolved = cast(dict[tuple[Role, Modality], list[AudioItem]], outputs)
        self.assertEqual(len(resolved[Role.SOURCE, Modality.TEXT]), 2)
        self.assertEqual(len(resolved[Role.TARGET, Modality.TEXT]), 2)

    def test_paired_provider_uses_generated_source_as_pair_local_target_prompt(self):
        with _fake_cosyvoice():
            base = CosyVoiceTTSProvider(device="auto")
        provider = PairedCosyVoiceTTSProvider(
            base,
            prompt_audio=WaveformReference(torch.full((1, 16), 9.0), 16_000),
            prompt_text="seed",
            reference_seconds=0.5,
        )

        outputs = provider.call_batch(
            (
                _sample("source-1", "target-1"),
                _sample("source-2", "target-2"),
            )
        )

        source_markers = [
            int(
                cast(AudioItem, sample[Role.SOURCE, Modality.AUDIO])
                .views[AudioView.WAVEFORM][0][0, 0]
                .item()
                * 10
            )
            for sample in outputs
        ]
        target_markers = [
            int(
                cast(AudioItem, sample[Role.TARGET, Modality.AUDIO])
                .views[AudioView.WAVEFORM][0][0, 0]
                .item()
                * 10
            )
            for sample in outputs
        ]
        self.assertEqual(source_markers, [1, 2])
        self.assertEqual(target_markers, [11, 12])
        target_calls = FakeCosyVoiceModel.loaded.calls[2:]
        self.assertEqual(
            [call[2] for call in target_calls],
            [
                f"{_V3_PROMPT_PREFIX}source-1",
                f"{_V3_PROMPT_PREFIX}source-2",
            ],
        )
        self.assertEqual([call[3] for call in target_calls], [1, 2])


def _sample(source: str, target: str) -> Sample:
    return {
        (Role.SOURCE, Modality.TEXT): TextItem(views={TextView.TEXT: source}),
        (Role.TARGET, Modality.TEXT): TextItem(views={TextView.TEXT: target}),
    }


class FakeCosyVoiceModel:
    loaded: ClassVar[Any] = None

    def __init__(self, kwargs: dict[str, object]) -> None:
        self.kwargs = kwargs
        self.sample_rate = 16_000
        self.calls: list[tuple[str, str, str, int]] = []
        type(self).loaded = self

    def list_avaliable_spks(self):
        return []

    def inference_zero_shot(
        self,
        text,
        prompt_text,
        prompt_speech,
        zero_shot_spk_id="",
        **kwargs,
    ):
        del zero_shot_spk_id, kwargs
        if not isinstance(prompt_speech, str):
            raise TypeError("CosyVoice prompt speech must be a WAV path.")
        waveform, _sample_rate = torchaudio.load(prompt_speech)
        reference_marker = round(waveform.mean().item() * 10)
        self.calls.append(("zero_shot", text, prompt_text, reference_marker))
        if text.startswith("source-"):
            marker = int(text.removeprefix("source-"))
        elif text.startswith("target-"):
            marker = reference_marker + 10
        else:
            marker = 5
        yield {"tts_speech": torch.full((1, 2), float(marker) / 10)}


class _fake_cosyvoice:
    def __init__(self) -> None:
        self.previous: dict[str, Any] = {}

    def __enter__(self):
        root = types.ModuleType("cosyvoice")
        cli = types.ModuleType("cosyvoice.cli")
        module = types.ModuleType("cosyvoice.cli.cosyvoice")
        module.__dict__["AutoModel"] = lambda **kwargs: FakeCosyVoiceModel(kwargs)
        self.previous = {
            name: sys.modules.get(name)
            for name in ("cosyvoice", "cosyvoice.cli", "cosyvoice.cli.cosyvoice")
        }
        sys.modules["cosyvoice"] = root
        sys.modules["cosyvoice.cli"] = cli
        sys.modules["cosyvoice.cli.cosyvoice"] = module
        return self

    def __exit__(self, exc_type, exc, tb):
        for name, previous in self.previous.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


if __name__ == "__main__":
    unittest.main()
