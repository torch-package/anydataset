"""Spark-TTS provider conditioned by explicit reference audio and transcript.

The AnyTrain backend currently executes sequence inputs serially. This provider
is therefore for smoke tests and short probes, not long-running materialization.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from ..dataset.collate import FieldGroup, FieldRef, SchemaBatch
from ..types.item import (
    AudioItem,
    AudioMeta,
    AudioView,
    FileBytes,
    Modality,
    Role,
    TextItem,
    TextView,
)


class SparkTTSProvider:
    """Synthesize target text using one aligned reference role."""

    output = AudioView.WAVEFORM
    batch_only = True

    def __init__(
        self,
        model: str | Path | None = None,
        *,
        options: Any | None = None,
        reference_role: Role | None = None,
        target_role: Role | None = None,
        prompt_text: str | None = None,
        runtime_kwargs: Mapping[str, object] | None = None,
        **load_options: Any,
    ) -> None:
        try:
            from anytrain.tts import (
                EncodedAudioReference,
                TTSOptions,
                WaveformReference,
            )
            from anytrain.tts.spark import SparkTTS
        except ImportError as exc:
            raise ImportError("SparkTTSProvider requires anytrain[spark-tts].") from exc
        kwargs = {"runtime_kwargs": runtime_kwargs, **load_options}
        if model is None:
            self.tts = SparkTTS.from_pretrained(**kwargs)
        else:
            self.tts = SparkTTS.from_pretrained(model, **kwargs)
        if options is not None and not isinstance(options, TTSOptions):
            raise TypeError("options must be an anytrain.tts.TTSOptions or None.")
        self.options = TTSOptions() if options is None else options
        self.reference_role = reference_role
        self.target_role = target_role
        self.prompt_text = prompt_text
        self._encoded_audio_reference = EncodedAudioReference
        self._waveform_reference = WaveformReference
        self._tts_options = TTSOptions

    def __call__(self, views: Mapping[Any, Any]) -> AudioItem:
        if self.prompt_text is None:
            raise ValueError("SparkTTSProvider direct calls require prompt_text.")
        return self.synthesize(views, prompt_text=self.prompt_text)

    def synthesize(
        self,
        views: Mapping[Any, Any],
        *,
        prompt_text: str,
    ) -> AudioItem:
        """Synthesize one item with an explicit immutable prompt transcript."""

        text = views[TextView.TEXT]
        if not isinstance(text, str):
            raise TypeError("SparkTTSProvider expects a string TextView.TEXT input.")
        if not isinstance(prompt_text, str):
            raise TypeError("SparkTTSProvider prompt_text must be a string.")
        if not prompt_text.strip():
            raise ValueError("SparkTTSProvider prompt_text must not be empty.")
        output = self.tts.synthesize(
            text,
            self._options(prompt_text=prompt_text),
            reference_audio=self._reference(views),
        )
        return _audio_item(output)

    def call_batch(
        self,
        batch: SchemaBatch,
    ) -> Sequence[AudioItem] | Mapping[tuple[Role, Modality], Sequence[AudioItem]]:
        refs = _target_text_refs(
            batch,
            reference_role=self.reference_role,
            target_role=self.target_role,
        )
        outputs = {ref: self._synthesize_ref_batch(batch, ref) for ref in refs}
        if len(refs) == 1:
            return outputs[refs[0]]
        return outputs

    def _synthesize_ref_batch(
        self,
        batch: SchemaBatch,
        ref: tuple[Role, Modality],
    ) -> Sequence[AudioItem]:
        if self.reference_role is None:
            raise ValueError("SparkTTSProvider batch calls require reference_role.")
        text_item = batch.sample[ref]
        if not isinstance(text_item, TextItem):
            raise TypeError(f"{ref!r} requires a collated TextItem.")
        texts = _text_batch(text_item.views[TextView.TEXT])
        prompt_texts = _prompt_texts(batch, self.reference_role, len(texts))
        outputs = self.tts.synthesize(
            texts,
            self._options(prompt_text=prompt_texts),
            reference_audios=self._references(batch, len(texts)),
        )
        if not isinstance(outputs, Sequence):
            raise TypeError("Spark TTS batch synthesize output must be a sequence.")
        if len(outputs) != len(texts):
            raise ValueError("Spark TTS batch output size must match text batch size.")
        return [_audio_item(output) for output in outputs]

    def _reference(self, views: Mapping[Any, Any]) -> Any:
        if AudioView.FILE in views:
            return self._file_reference(views[AudioView.FILE])
        if AudioView.WAVEFORM in views:
            waveform, sample_rate = views[AudioView.WAVEFORM]
            return self._waveform_reference(
                torch.as_tensor(waveform),
                int(sample_rate),
            )
        raise ValueError(
            "SparkTTSProvider reference input requires AudioView.FILE or "
            "AudioView.WAVEFORM."
        )

    def _references(self, batch: SchemaBatch, count: int) -> Sequence[Any]:
        if self.reference_role is None:
            raise ValueError("SparkTTSProvider requires reference_role.")
        ref = (self.reference_role, Modality.AUDIO)
        item = batch.sample[ref]
        if not isinstance(item, AudioItem):
            raise TypeError(f"{ref!r} requires a collated AudioItem.")
        views = item.views
        if AudioView.FILE in views:
            values = _file_batch(views[AudioView.FILE])
            if len(values) != count:
                raise ValueError(
                    "reference file batch size must match text batch size."
                )
            return [self._file_reference(value) for value in values]
        if AudioView.WAVEFORM in views:
            waveform, sample_rates = views[AudioView.WAVEFORM]
            lengths = batch.lengths(FieldRef(ref, FieldGroup.VIEWS, AudioView.WAVEFORM))
            if waveform.shape[0] != count:
                raise ValueError(
                    "reference audio batch size must match text batch size."
                )
            return [
                self._waveform_reference(
                    waveform[index, :, : int(length.item())],
                    int(sample_rates[index].item()),
                )
                for index, length in enumerate(lengths)
            ]
        raise ValueError(
            "SparkTTSProvider reference batch requires AudioView.FILE or "
            "AudioView.WAVEFORM."
        )

    def _file_reference(self, value: Any) -> Any:
        if isinstance(value, (str, Path)):
            return str(Path(value).expanduser())
        if isinstance(value, FileBytes):
            return self._encoded_audio_reference(value.data, value.suffix)
        if isinstance(value, bytes):
            return self._encoded_audio_reference(value, ".wav")
        raise TypeError("reference file view must be a path, FileBytes, or bytes.")

    def _options(
        self,
        *,
        prompt_text: str | Sequence[str],
    ) -> Any:
        return self.options.merged(self._tts_options(prompt_text=prompt_text))

    def close(self) -> None:
        close = getattr(self.tts, "close", None)
        if callable(close):
            close()


def _target_text_refs(
    batch: SchemaBatch,
    *,
    reference_role: Role | None,
    target_role: Role | None,
) -> tuple[tuple[Role, Modality], ...]:
    refs = tuple(
        ref
        for ref in batch.sample
        if ref[1] is Modality.TEXT
        and TextView.TEXT in batch.sample[ref].views
        and (reference_role is None or ref[0] is not reference_role)
        and (target_role is None or ref[0] is target_role)
    )
    if not refs:
        raise ValueError("SparkTTSProvider.call_batch expects target text inputs.")
    return refs


def _prompt_texts(batch: SchemaBatch, role: Role, count: int) -> list[str]:
    ref = (role, Modality.TEXT)
    item = batch.sample[ref]
    if not isinstance(item, TextItem):
        raise TypeError(f"{ref!r} requires a collated TextItem.")
    values = _text_batch(item.views[TextView.TEXT])
    if len(values) != count:
        raise ValueError("prompt text batch size must match target text batch size.")
    return values


def _text_batch(value: Any) -> list[str]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise TypeError("SparkTTSProvider.call_batch expects a text sequence.")
    texts = list(value)
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise TypeError(
            "SparkTTSProvider.call_batch expects non-empty string text inputs."
        )
    return texts


def _file_batch(value: Any) -> list[Any]:
    if isinstance(value, (str, Path, bytes, FileBytes)):
        return [value]
    if not isinstance(value, Sequence):
        raise TypeError("batched reference file view must be a sequence.")
    return list(value)


def _audio_item(output: Any) -> AudioItem:
    return AudioItem(
        views={AudioView.WAVEFORM: (output.waveform, output.sample_rate)},
        meta={AudioMeta.DURATION: output.duration},
    )
