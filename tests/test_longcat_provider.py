from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType
from unittest.mock import patch

import torch

from anydataset.provider.longcat import LongCatProvider
from anydataset.types import AudioView


@dataclass(frozen=True)
class _Spec:
    names: tuple[str, ...] = ("semantic", "rvq_0", "rvq_1")
    vocab_sizes: tuple[int, ...] = (8192, 8100, 8100)
    sample_rate: int = 16_000
    frame_rates: tuple[float, ...] = (50.0, 50.0, 50.0)


class _Tokenizer:
    code_spec = _Spec()

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[int, ...], int]] = []

    def tokenize(self, audio: torch.Tensor, sample_rate: int) -> dict[str, torch.Tensor]:
        self.calls.append((tuple(audio.shape), sample_rate))
        units = audio[:, 0].to(torch.int64)
        return {
            "semantic": units,
            "rvq_0": units + 10,
            "rvq_1": units + 20,
        }


def test_longcat_provider_loads_named_audio_tokenizer() -> None:
    tokenizer = _Tokenizer()
    calls: list[tuple[str, object]] = []
    module = ModuleType("anytrain.audio.tokenizer")

    def load_audio_tokenizer(name: str, *, device: object) -> _Tokenizer:
        calls.append((name, device))
        return tokenizer

    module.load_audio_tokenizer = load_audio_tokenizer  # type: ignore[attr-defined]
    with patch.dict("sys.modules", {"anytrain.audio.tokenizer": module}):
        provider = LongCatProvider(device="cpu")

    output = provider(
        {AudioView.WAVEFORM: (torch.tensor([1.0, 2.0, 3.0]), 16_000)}
    )

    assert calls == [("longcat", "cpu")]
    assert tokenizer.calls == [((1, 1, 3), 16_000)]
    assert torch.equal(output["semantic"], torch.tensor([[1], [2], [3]]))
    assert torch.equal(output["acoustic"], torch.tensor([[11, 21], [12, 22], [13, 23]]))


def test_longcat_provider_reports_missing_anytrain() -> None:
    with patch.dict("sys.modules", {"anytrain.audio.tokenizer": None}):
        try:
            LongCatProvider()
        except ImportError as error:
            assert "requires AnyTrain" in str(error)
        else:
            raise AssertionError("missing AnyTrain must fail explicitly")
