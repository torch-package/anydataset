"""Pinned, model-free audio-tokenizer descriptors and provider factories."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

from ..types import AudioView
from .audio_tokenizer import AudioTokenizerProvider, audio_view_for_tokenizer

_ADAPTER_ID = (
    "anytrain-audio-tokenizer-v1+anydataset-audio-tokenizer-provider-v1"
)


@dataclass(frozen=True)
class AudioTokenizerStreamSpec:
    """Pinned static vocabulary and time-axis contract for one token stream."""

    name: str
    vocab_size: int
    frame_rate: float | None = None
    fixed_units: int | None = None

    def __post_init__(self) -> None:
        _non_empty_string("stream name", self.name)
        _positive_int("stream vocab_size", self.vocab_size)
        if self.frame_rate is not None:
            _positive_float("stream frame_rate", self.frame_rate)
        if self.fixed_units is not None:
            _positive_int("stream fixed_units", self.fixed_units)
        if (self.frame_rate is None) == (self.fixed_units is None):
            raise ValueError(
                "audio tokenizer streams require exactly one of frame_rate or "
                "fixed_units."
            )


@dataclass(frozen=True)
class AudioTokenizerSpec:
    """Pinned structured code spec that does not import the model runtime."""

    sample_rate: int
    streams: tuple[AudioTokenizerStreamSpec, ...]

    def __post_init__(self) -> None:
        _positive_int("sample_rate", self.sample_rate)
        if not isinstance(self.streams, tuple) or not self.streams:
            raise ValueError("audio tokenizer streams must be a non-empty tuple.")
        if any(
            not isinstance(stream, AudioTokenizerStreamSpec)
            for stream in self.streams
        ):
            raise TypeError(
                "audio tokenizer streams must contain AudioTokenizerStreamSpec "
                "values."
            )
        names = tuple(stream.name for stream in self.streams)
        if len(set(names)) != len(names):
            raise ValueError("audio tokenizer stream names must be unique.")

    @classmethod
    def from_code_spec(cls, value: object) -> AudioTokenizerSpec:
        """Copy an AnyTrain-compatible structured spec without importing its type."""

        sample_rate = getattr(value, "sample_rate", None)
        streams = getattr(value, "streams", None)
        if not isinstance(streams, tuple):
            raise TypeError("audio tokenizer code spec streams must be a tuple.")
        return cls(
            sample_rate=_positive_int("sample_rate", sample_rate),
            streams=tuple(_stream(stream) for stream in streams),
        )

    def legacy_v1_payload(self, output: AudioView) -> dict[str, object]:
        """Return the byte-compatible payload used by published v1 identities."""

        if not isinstance(output, AudioView):
            raise TypeError("audio tokenizer output must be an AudioView.")
        return {
            "view": output.value,
            "names": tuple(stream.name for stream in self.streams),
            "vocab_sizes": tuple(stream.vocab_size for stream in self.streams),
            "sample_rate": self.sample_rate,
            "frame_rates": tuple(stream.frame_rate for stream in self.streams),
        }


@dataclass(frozen=True)
class PinnedAudioTokenizerFactory:
    """Validate one pinned AnyTrain registry entry and lazily load its provider."""

    preset: str
    artifact: str | None
    revision: str | None
    spec: AudioTokenizerSpec
    output: AudioView
    implementation_id: str | None = None

    def __post_init__(self) -> None:
        _non_empty_string("preset", self.preset)
        if self.artifact is not None:
            _non_empty_string("artifact", self.artifact)
        if self.revision is not None:
            _non_empty_string("revision", self.revision)
        if self.implementation_id is not None:
            _non_empty_string("implementation_id", self.implementation_id)
        if not isinstance(self.spec, AudioTokenizerSpec):
            raise TypeError("spec must be an AudioTokenizerSpec.")
        if not isinstance(self.output, AudioView):
            raise TypeError("output must be an AudioView.")
        expected = audio_view_for_tokenizer(self.preset)
        if self.output is not expected:
            raise ValueError(
                f"audio tokenizer preset {self.preset!r} is bound to "
                f"{expected.value!r}, not {self.output.value!r}."
            )

    @property
    def provider_id(self) -> str:
        """Return published v1 provenance without importing AnyTrain or a model."""

        payload: dict[str, object] = {
            "adapter": _ADAPTER_ID,
            "identity": {
                "preset": self.preset,
                "artifact": self.artifact,
                "revision": self.revision,
            },
            "spec": self.spec.legacy_v1_payload(self.output),
        }
        if self.implementation_id is not None:
            payload["implementation"] = self.implementation_id
        encoded = json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return f"audio-tokenizer-v1:{hashlib.sha256(encoded).hexdigest()}"

    def __call__(self, device: str) -> AudioTokenizerProvider:
        """Load only after the registry identity and structured spec still match."""

        _non_empty_string("device", device)
        try:
            from anytrain.audio.codec import (
                audio_backend_identity,
                audio_spec,
                load_audio_tokenizer,
            )
        except ImportError as exc:
            raise ImportError(
                f"Producing {self.preset!r} audio tokens requires AnyTrain's "
                "audio tokenizer runtime."
            ) from exc

        identity = audio_backend_identity(self.preset)
        observed_identity = (
            identity.preset,
            identity.artifact,
            identity.revision,
        )
        expected_identity = (self.preset, self.artifact, self.revision)
        if observed_identity != expected_identity:
            raise RuntimeError(
                f"Registered {self.preset!r} audio tokenizer identity does not "
                f"match the pinned contract: expected {expected_identity!r}, "
                f"got {observed_identity!r}."
            )
        observed_spec = AudioTokenizerSpec.from_code_spec(audio_spec(self.preset))
        if observed_spec != self.spec:
            raise RuntimeError(
                f"Registered {self.preset!r} audio tokenizer spec does not match "
                f"the pinned contract: expected {self.spec!r}, got "
                f"{observed_spec!r}."
            )
        tokenizer = load_audio_tokenizer(self.preset, device=device)
        return AudioTokenizerProvider(tokenizer, self.output)


def _stream(value: object) -> AudioTokenizerStreamSpec:
    return AudioTokenizerStreamSpec(
        name=_non_empty_string("stream name", getattr(value, "name", None)),
        vocab_size=_positive_int(
            "stream vocab_size",
            getattr(value, "vocab_size", None),
        ),
        frame_rate=getattr(value, "frame_rate", None),
        fixed_units=getattr(value, "fixed_units", None),
    )


def _non_empty_string(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"audio tokenizer {name} must be a string.")
    if not value:
        raise ValueError(f"audio tokenizer {name} must not be empty.")
    return value


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"audio tokenizer {name} must be an integer.")
    if value <= 0:
        raise ValueError(f"audio tokenizer {name} must be positive.")
    return value


def _positive_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"audio tokenizer {name} must be a number.")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"audio tokenizer {name} must be finite and positive.")
    return result


__all__ = [
    "AudioTokenizerSpec",
    "AudioTokenizerStreamSpec",
    "PinnedAudioTokenizerFactory",
]
