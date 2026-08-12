from __future__ import annotations

from types import ModuleType
from unittest.mock import patch

import torch
from anytrain.audio.codec import AudioCodeSpec, AudioCodeStreamSpec

from anydataset.provider.bicodec import BiCodecProvider
from anydataset.types import AudioView


class _Tokenizer:
    code_spec = AudioCodeSpec(
        sample_rate=16_000,
        streams=(
            AudioCodeStreamSpec("semantic", 8192, frame_rate=50.0),
            AudioCodeStreamSpec("global", 4096, fixed_units=3),
        ),
    )

    def tokenize(
        self, audio: torch.Tensor, sample_rate: int
    ) -> dict[str, torch.Tensor]:
        assert tuple(audio.shape) == (1, 1, 3)
        assert sample_rate == 16_000
        return {
            "semantic": torch.tensor([[1, 2]]),
            "global": torch.tensor([[3, 4, 5]]),
        }


def test_bicodec_provider_loads_named_audio_tokenizer() -> None:
    calls: list[tuple[str, object]] = []
    module = ModuleType("anytrain.audio.tokenizer")

    def load_audio_tokenizer(name: str, *, device: object) -> _Tokenizer:
        calls.append((name, device))
        return _Tokenizer()

    module.load_audio_tokenizer = load_audio_tokenizer  # type: ignore[attr-defined]
    with patch.dict("sys.modules", {"anytrain.audio.tokenizer": module}):
        provider = BiCodecProvider(device="cpu")

    output = provider({AudioView.WAVEFORM: (torch.tensor([1.0, 2.0, 3.0]), 16_000)})

    assert calls == [("bicodec", "cpu")]
    assert provider.output is AudioView.BICODEC
    assert torch.equal(output["semantic"], torch.tensor([[1], [2]]))
    assert torch.equal(output["global"], torch.tensor([[3], [4], [5]]))
