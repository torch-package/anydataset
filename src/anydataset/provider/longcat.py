from __future__ import annotations

import torch

from ..types.item import AudioView
from .audio_tokenizer import AudioTokenizerProvider


class LongCatProvider(AudioTokenizerProvider):
    output = AudioView.LONGCAT

    def __init__(self, *, device: str | torch.device | None = None) -> None:
        try:
            from anytrain.audio.tokenizer import load_audio_tokenizer
        except ImportError as exc:
            raise ImportError(
                "LongCatProvider requires AnyTrain with its LongCat dependencies."
            ) from exc
        super().__init__(load_audio_tokenizer("longcat", device=device), self.output)


__all__ = ["LongCatProvider"]
