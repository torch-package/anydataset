from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from ..dataset.collate import SchemaBatch
from ..types.item import AudioView, Modality, Role, TextView
from .abc import AudioProvider


class WhisperASRProvider(AudioProvider):
    output = TextView.TEXT

    def __init__(
        self,
        *,
        decode_options: Mapping[str, Any] | None = None,
        **load_options: Any,
    ) -> None:
        try:
            from anytrain.evaluator.speech import WhisperASREvaluator
        except ImportError as exc:
            raise ImportError(
                "WhisperASRProvider requires `anytrain[speech]`."
            ) from exc
        self.asr = WhisperASREvaluator(
            decode_options=decode_options,
            **load_options,
        )

    def __call__(self, views: Mapping[AudioView, Any]) -> Any:
        waveform, sample_rate = self._batch(views)
        outputs = _text_outputs(self.asr.transcribe(waveform, sample_rate))
        if len(outputs) != 1:
            raise ValueError(
                "WhisperASRProvider transcribe must return one output per input "
                "waveform."
            )
        return outputs[0]

    def call_batch(
        self,
        batch: SchemaBatch,
    ) -> Sequence[str] | Mapping[tuple[Role, Modality], Sequence[str]]:
        refs = _audio_refs(batch)
        outputs = {ref: self._transcribe_ref_batch(batch, ref) for ref in refs}
        if len(refs) == 1:
            return outputs[refs[0]]
        return outputs

    def _transcribe_ref_batch(
        self,
        batch: SchemaBatch,
        ref: tuple[Role, Modality],
    ) -> Sequence[str]:
        waveform, sample_rates, lengths = self._waveform_batch(batch, ref)
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(1)
        sample_rate = _single_sample_rate(sample_rates)
        texts: dict[int, str] = {}
        for length, indexes in self._length_groups(lengths):
            clipped = waveform[list(indexes), ..., :length].contiguous()
            outputs = _text_outputs(self.asr.transcribe(clipped, sample_rate))
            if len(outputs) != len(indexes):
                raise ValueError(
                    "WhisperASRProvider batch transcribe must return one output "
                    "per input waveform."
                )
            texts.update(zip(indexes, outputs))
        return [texts[index] for index in range(len(lengths))]


def _audio_refs(batch: SchemaBatch) -> tuple[tuple[Role, Modality], ...]:
    refs: list[tuple[Role, Modality]] = []
    for ref, item in batch.sample.items():
        if ref[1] is not Modality.AUDIO:
            continue
        if AudioView.FILE in item.views:
            raise ValueError(
                "WhisperASRProvider rejects AudioView.FILE; decode file views before "
                "provider execution and pass AudioView.WAVEFORM."
            )
        if AudioView.WAVEFORM in item.views:
            refs.append(ref)
    if not refs:
        raise ValueError(
            "WhisperASRProvider.call_batch expects at least one audio waveform input."
        )
    return tuple(refs)


def _single_sample_rate(sample_rates: torch.Tensor) -> int:
    if sample_rates.ndim != 1:
        raise ValueError("Batched waveform sample rates must have shape [batch].")
    if sample_rates.numel() == 0:
        raise ValueError("Batched waveform sample rates must not be empty.")
    first = sample_rates[0].item()
    if not torch.equal(sample_rates, sample_rates.new_full(sample_rates.shape, first)):
        raise ValueError(
            "WhisperASRProvider.call_batch requires one sample rate per batch."
        )
    return int(first)


def _text_outputs(output: Any) -> Sequence[str]:
    if isinstance(output, str):
        return [output]
    if not isinstance(output, Sequence):
        raise TypeError(
            "WhisperASRProvider batch transcribe output must be a string sequence."
        )
    texts = list(output)
    if any(not isinstance(text, str) for text in texts):
        raise TypeError(
            "WhisperASRProvider batch transcribe output must contain strings."
        )
    return texts
