"""Online BiCodec audio-token materialization."""

from __future__ import annotations

import torch

from ..types import AudioView
from .audio_tokenizer import AudioTokenizerProvider


class BiCodecProvider(AudioTokenizerProvider):
    """Materialize ``AudioView.BICODEC`` through AnyTrain's tokenizer API."""

    output = AudioView.BICODEC

    def __init__(self, *, device: str | torch.device | None = None) -> None:
        try:
            from anytrain.audio.tokenizer import load_audio_tokenizer
        except ImportError as exc:
            raise ImportError(
                "BiCodecProvider requires AnyTrain with its BiCodec dependencies."
            ) from exc
        super().__init__(load_audio_tokenizer("bicodec", device=device), self.output)


__all__ = ["BiCodecProvider"]
