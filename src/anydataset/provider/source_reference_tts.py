"""Compose source-first, source-referenced target speech synthesis.

SourceReferenceTTSProvider adapts a backend with two batch hooks into an
AnyDataset complete-sample provider. The wrapper owns canonical source/target
text extraction, ordered pair alignment and output validation. Backends retain
all model-specific prompt, reference conversion and inference behavior.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from ..types.item import (
    AudioItem,
    AudioView,
    Modality,
    Role,
    Sample,
    TextItem,
    TextView,
)


class SourceReferenceTTSBackend(Protocol):
    """Synthesize source speech, then targets conditioned by aligned sources."""

    def synthesize_source_batch(
        self,
        texts: Sequence[str],
    ) -> Sequence[AudioItem]: ...

    def synthesize_target_batch(
        self,
        texts: Sequence[str],
        *,
        source_texts: Sequence[str],
        source_audio: Sequence[AudioItem],
    ) -> Sequence[AudioItem]: ...


@dataclass
class SourceReferenceTTSProvider:
    """Generate paired source and source-referenced target waveforms."""

    backend: SourceReferenceTTSBackend
    source_role: Role = Role.SOURCE
    target_role: Role = Role.TARGET

    output = AudioView.WAVEFORM

    def __post_init__(self) -> None:
        _roles(self.source_role, self.target_role)
        for name in ("synthesize_source_batch", "synthesize_target_batch"):
            if not callable(getattr(self.backend, name, None)):
                raise TypeError(
                    f"source-reference TTS backend must define callable {name}()."
                )

    def __call__(self, sample: Sample) -> Sample:
        return self.call_batch((sample,))[0]

    def call_batch(self, samples: Sequence[Sample]) -> tuple[Sample, ...]:
        """Run one aligned source batch followed by one referenced target batch."""

        if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence):
            raise TypeError(
                "SourceReferenceTTSProvider.call_batch expects a sample sequence."
            )
        if not samples:
            return ()
        source_texts = tuple(_text(sample, self.source_role) for sample in samples)
        target_texts = tuple(_text(sample, self.target_role) for sample in samples)
        source_audio = _audio_batch(
            "source",
            self.backend.synthesize_source_batch(source_texts),
            len(samples),
        )
        target_audio = _audio_batch(
            "target",
            self.backend.synthesize_target_batch(
                target_texts,
                source_texts=source_texts,
                source_audio=source_audio,
            ),
            len(samples),
        )
        return tuple(
            {
                (self.source_role, Modality.AUDIO): source,
                (self.target_role, Modality.AUDIO): target,
            }
            for source, target in zip(source_audio, target_audio, strict=True)
        )


def _text(sample: Sample, role: Role) -> str:
    ref = (role, Modality.TEXT)
    try:
        item = sample[ref]
    except KeyError as exc:
        raise ValueError(
            f"source-reference TTS sample is missing {role.value!r} text."
        ) from exc
    if not isinstance(item, TextItem):
        raise TypeError(f"source-reference TTS {role.value} text must be a TextItem.")
    try:
        text = item.views[TextView.TEXT]
    except KeyError as exc:
        raise ValueError(
            f"source-reference TTS {role.value} text is missing TextView.TEXT."
        ) from exc
    if not isinstance(text, str):
        raise TypeError(
            f"source-reference TTS {role.value} text view must be a string."
        )
    return text


def _audio_batch(
    stage: str,
    outputs: Sequence[AudioItem],
    expected: int,
) -> tuple[AudioItem, ...]:
    if isinstance(outputs, (str, bytes)) or not isinstance(outputs, Sequence):
        raise TypeError(
            f"source-reference TTS {stage} backend must return an audio sequence."
        )
    if len(outputs) != expected:
        raise ValueError(
            f"source-reference TTS {stage} backend returned {len(outputs)} "
            f"outputs for {expected} inputs."
        )
    values: list[AudioItem] = []
    for output in outputs:
        if not isinstance(output, AudioItem):
            raise TypeError(
                f"source-reference TTS {stage} backend must return AudioItem values."
            )
        if AudioView.WAVEFORM not in output.views:
            raise ValueError(
                f"source-reference TTS {stage} output is missing waveform audio."
            )
        values.append(output)
    return tuple(values)


def _roles(source_role: Role, target_role: Role) -> None:
    if not isinstance(source_role, Role) or not isinstance(target_role, Role):
        raise TypeError("source_role and target_role must be Role values.")
    if source_role is target_role:
        raise ValueError("source_role and target_role must differ.")


__all__ = ["SourceReferenceTTSBackend", "SourceReferenceTTSProvider"]
