"""AnyDataset providers for unified CosyVoice 2/3 synthesis.

``CosyVoiceTTSProvider`` maps canonical text batches onto AnyTrain's waveform
backend. ``PairedCosyVoiceTTSProvider`` adds the reusable source-then-target
recipe where the generated source waveform and source text condition the target.
Neither provider owns dataset paths, materialized stores or model scheduling.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from ..dataset.collate import SchemaBatch
from ..types.item import (
    AudioItem,
    AudioMeta,
    AudioView,
    Modality,
    Role,
    TextItem,
    TextView,
)
from .source_reference_tts import SourceReferenceTTSProvider

_MISSING = object()


class CosyVoiceTTSProvider:
    """Map canonical text inputs onto one lazy AnyTrain CosyVoice backend."""

    output = AudioView.WAVEFORM

    def __init__(
        self,
        model: str | Path | None = None,
        *,
        version: str = "v3",
        options: Any | None = None,
        default_reference_audio: Any | None = None,
        default_prompt_text: str | None = None,
        default_instruction: str | None = None,
        device: str = "auto",
        runtime_kwargs: Mapping[str, object] | None = None,
        **load_options: Any,
    ) -> None:
        try:
            from anytrain.tts import TTSOptions, WaveformReference
            from anytrain.tts.cosyvoice import CosyVoiceTTS
        except ImportError as exc:
            raise ImportError(
                "CosyVoiceTTSProvider requires AnyTrain's CosyVoice backend "
                "and the official CosyVoice source package."
            ) from exc
        kwargs = {
            "version": version,
            "device": device,
            "runtime_kwargs": runtime_kwargs,
            **load_options,
        }
        if model is None:
            self.tts = CosyVoiceTTS.from_pretrained(**kwargs)
        else:
            self.tts = CosyVoiceTTS.from_pretrained(model, **kwargs)
        if options is not None and not isinstance(options, TTSOptions):
            raise TypeError("options must be an anytrain.tts.TTSOptions or None.")
        self.options = TTSOptions() if options is None else options
        self.default_reference_audio = default_reference_audio
        self.default_prompt_text = _optional_text(
            "default_prompt_text", default_prompt_text
        )
        self.default_instruction = _optional_text(
            "default_instruction", default_instruction
        )
        if (
            self.default_prompt_text is not None
            and self.default_instruction is not None
        ):
            raise ValueError(
                "default_prompt_text and default_instruction are mutually exclusive."
            )
        self._tts_options = TTSOptions
        self._waveform_reference = WaveformReference

    def __call__(self, views: Mapping[Any, Any]) -> AudioItem:
        text = views[TextView.TEXT]
        if not isinstance(text, str):
            raise TypeError(
                "CosyVoiceTTSProvider expects a string TextView.TEXT input."
            )
        return self.synthesize(
            text,
            reference_audio=self.default_reference_audio,
            prompt_text=(
                _MISSING
                if self.default_prompt_text is None
                else self.default_prompt_text
            ),
            instruction=(
                _MISSING
                if self.default_instruction is None
                else self.default_instruction
            ),
        )

    def call_batch(
        self,
        batch: SchemaBatch,
    ) -> Sequence[AudioItem] | Mapping[tuple[Role, Modality], Sequence[AudioItem]]:
        refs = _text_refs(batch)
        outputs: dict[tuple[Role, Modality], list[AudioItem]] = {}
        for ref in refs:
            texts = _text_batch(batch.sample[ref])
            outputs[ref] = self.synthesize_batch(
                texts,
                reference_audios=(
                    None
                    if self.default_reference_audio is None
                    else [self.default_reference_audio] * len(texts)
                ),
                prompt_texts=(
                    _MISSING
                    if self.default_prompt_text is None
                    else self.default_prompt_text
                ),
                instructions=(
                    _MISSING
                    if self.default_instruction is None
                    else self.default_instruction
                ),
            )
        if len(refs) == 1:
            return outputs[refs[0]]
        return outputs

    def synthesize(
        self,
        text: str,
        *,
        reference_audio: Any | None = None,
        prompt_text: str | None | object = _MISSING,
        instruction: str | None | object = _MISSING,
    ) -> AudioItem:
        """Synthesize one text with explicit optional prompt overrides."""

        output = self.tts.synthesize(
            text,
            self._options(prompt_text=prompt_text, instruction=instruction),
            reference_audio=reference_audio,
        )
        return _audio_item(output)

    def synthesize_batch(
        self,
        texts: Sequence[str],
        *,
        reference_audios: Sequence[Any] | None = None,
        prompt_texts: str | Sequence[str] | None | object = _MISSING,
        instructions: str | Sequence[str] | None | object = _MISSING,
    ) -> list[AudioItem]:
        """Synthesize one aligned variable-length waveform batch."""

        values = _strings("texts", texts)
        outputs = self.tts.synthesize(
            values,
            self._options(prompt_text=prompt_texts, instruction=instructions),
            reference_audios=reference_audios,
        )
        if isinstance(outputs, (str, bytes)) or not isinstance(outputs, Sequence):
            raise TypeError("CosyVoice batch synthesize output must be a sequence.")
        if len(outputs) != len(values):
            raise ValueError("CosyVoice batch output size must match text batch size.")
        return [_audio_item(output) for output in outputs]

    def waveform_reference(
        self,
        item: AudioItem,
        *,
        seconds: float | None = None,
    ) -> Any:
        """Convert one canonical waveform item into an AnyTrain audio reference."""

        waveform, sample_rate = _waveform(item)
        tensor = torch.as_tensor(waveform)
        if seconds is not None:
            _positive_float("seconds", seconds)
            sample_count = max(1, int(round(seconds * sample_rate)))
            tensor = tensor[..., :sample_count]
        return self._waveform_reference(tensor, sample_rate)

    def _options(
        self,
        *,
        prompt_text: object,
        instruction: object,
    ) -> Any:
        values: dict[str, Any] = {}
        if prompt_text is not _MISSING:
            values["prompt_text"] = prompt_text
        if instruction is not _MISSING:
            values["instruction"] = instruction
        return self.options.merged(self._tts_options(**values))


class _CosyVoiceSourceReferenceBackend:
    def __init__(
        self,
        provider: CosyVoiceTTSProvider,
        *,
        prompt_audio: Any,
        prompt_text: str,
        reference_seconds: float | None,
    ) -> None:
        self.provider = provider
        self.prompt_audio = prompt_audio
        self.prompt_text = prompt_text
        self.reference_seconds = reference_seconds

    def synthesize_source_batch(
        self,
        texts: Sequence[str],
    ) -> Sequence[AudioItem]:
        return self.provider.synthesize_batch(
            texts,
            reference_audios=[self.prompt_audio] * len(texts),
            prompt_texts=[self.prompt_text] * len(texts),
            instructions=None,
        )

    def synthesize_target_batch(
        self,
        texts: Sequence[str],
        *,
        source_texts: Sequence[str],
        source_audio: Sequence[AudioItem],
    ) -> Sequence[AudioItem]:
        return self.provider.synthesize_batch(
            texts,
            reference_audios=[
                self.provider.waveform_reference(
                    item,
                    seconds=self.reference_seconds,
                )
                for item in source_audio
            ],
            prompt_texts=source_texts,
            instructions=None,
        )


class PairedCosyVoiceTTSProvider(SourceReferenceTTSProvider):
    """Generate source speech, then use it as the target's zero-shot prompt."""

    def __init__(
        self,
        provider: CosyVoiceTTSProvider,
        *,
        prompt_audio: Any,
        prompt_text: str,
        reference_seconds: float | None = None,
        source_role: Role = Role.SOURCE,
        target_role: Role = Role.TARGET,
    ) -> None:
        if not isinstance(provider, CosyVoiceTTSProvider):
            raise TypeError("provider must be a CosyVoiceTTSProvider.")
        if prompt_audio is None:
            raise ValueError("paired CosyVoice synthesis requires prompt_audio.")
        self.provider = provider
        self.prompt_audio = prompt_audio
        self.prompt_text = _required_text("prompt_text", prompt_text)
        _positive_float("reference_seconds", reference_seconds)
        self.reference_seconds = reference_seconds
        super().__init__(
            backend=_CosyVoiceSourceReferenceBackend(
                provider,
                prompt_audio=prompt_audio,
                prompt_text=self.prompt_text,
                reference_seconds=reference_seconds,
            ),
            source_role=source_role,
            target_role=target_role,
        )


def _text_refs(batch: SchemaBatch) -> tuple[tuple[Role, Modality], ...]:
    refs = tuple(
        ref
        for ref, item in batch.sample.items()
        if ref[1] is Modality.TEXT
        and isinstance(item, TextItem)
        and TextView.TEXT in item.views
    )
    if not refs:
        raise ValueError(
            "CosyVoiceTTSProvider.call_batch expects at least one text input."
        )
    return refs


def _text_batch(item: Any) -> list[str]:
    if not isinstance(item, TextItem):
        raise TypeError("CosyVoice batch text input must be a collated TextItem.")
    return _strings("text batch", item.views[TextView.TEXT])


def _strings(name: str, value: Any) -> list[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence of strings.")
    values = list(value)
    if not values:
        raise ValueError(f"{name} must not be empty.")
    for index, item in enumerate(values):
        _required_text(f"{name}[{index}]", item)
    return values


def _audio_item(output: Any) -> AudioItem:
    waveform = getattr(output, "waveform", None)
    sample_rate = getattr(output, "sample_rate", None)
    duration = getattr(output, "duration", None)
    if not isinstance(waveform, torch.Tensor):
        raise TypeError("CosyVoice backend output waveform must be a torch.Tensor.")
    if (
        isinstance(sample_rate, bool)
        or not isinstance(sample_rate, int)
        or sample_rate <= 0
    ):
        raise ValueError("CosyVoice backend output sample_rate must be positive.")
    if (
        isinstance(duration, bool)
        or not isinstance(duration, (int, float))
        or duration <= 0
    ):
        duration = float(waveform.shape[-1]) / float(sample_rate)
    meta: dict[Any, Any] = {AudioMeta.DURATION: float(duration)}
    backend_meta = getattr(output, "meta", None)
    if isinstance(backend_meta, Mapping):
        speaker = backend_meta.get("speaker")
        if isinstance(speaker, str) and speaker:
            meta[AudioMeta.SPEAKER_ID] = speaker
    return AudioItem(
        views={AudioView.WAVEFORM: (waveform, sample_rate)},
        meta=meta,
    )


def _waveform(item: AudioItem) -> tuple[Any, int]:
    try:
        value = item.views[AudioView.WAVEFORM]
    except KeyError as exc:
        raise ValueError(
            "CosyVoice reference audio is missing waveform audio."
        ) from exc
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError(
            "CosyVoice waveform view must be a (waveform, sample_rate) tuple."
        )
    waveform, sample_rate = value
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
        raise TypeError("CosyVoice waveform sample rate must be an integer.")
    if sample_rate <= 0:
        raise ValueError("CosyVoice waveform sample rate must be positive.")
    return waveform, sample_rate


def _optional_text(name: str, value: str | None) -> str | None:
    return None if value is None else _required_text(name, value)


def _required_text(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    if not value.strip():
        raise ValueError(f"{name} must be non-empty.")
    return value


def _positive_float(name: str, value: float | None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number when set.")
    if value <= 0:
        raise ValueError(f"{name} must be positive when set.")


__all__ = ["CosyVoiceTTSProvider", "PairedCosyVoiceTTSProvider"]
