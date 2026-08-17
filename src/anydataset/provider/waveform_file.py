"""Compose waveform-producing providers with deterministic file encoders."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Protocol

from ..types import (
    AudioItem,
    AudioMeta,
    AudioView,
    FileBytes,
    ImageItem,
    TextItem,
)


class WaveformFileEncoder(Protocol):
    """Encode one canonical waveform value into an in-memory file payload."""

    def __call__(self, waveform: Any, sample_rate: int) -> FileBytes: ...


@dataclass(frozen=True)
class OpusEncoder:
    """Encode mono or stereo waveforms as Ogg/Opus with pinned parameters."""

    sample_rate: int = 48_000
    bit_rate: int = 64_000
    vbr: str = "on"

    def __post_init__(self) -> None:
        _positive_int("sample_rate", self.sample_rate)
        if self.sample_rate not in {8_000, 12_000, 16_000, 24_000, 48_000}:
            raise ValueError(
                "sample_rate must be supported by Opus: 8000, 12000, 16000, "
                "24000, or 48000."
            )
        _positive_int("bit_rate", self.bit_rate)
        if self.vbr not in {"off", "on", "constrained"}:
            raise ValueError("vbr must be 'off', 'on', or 'constrained'.")

    def __call__(self, waveform: Any, sample_rate: int) -> FileBytes:
        source_rate = _positive_int("waveform sample_rate", sample_rate)
        try:
            import torch
        except ImportError as exc:
            raise ImportError("OpusEncoder requires torch.") from exc

        audio = (
            waveform
            if isinstance(waveform, torch.Tensor)
            else torch.as_tensor(waveform)
        )
        if audio.ndim == 1:
            audio = audio.unsqueeze(0)
        if audio.ndim != 2:
            raise ValueError("waveform must have shape [channel, time].")
        channels, frames = (int(value) for value in audio.shape)
        if channels not in {1, 2}:
            raise ValueError("OpusEncoder supports one or two waveform channels.")
        if frames <= 0:
            raise ValueError("waveform must contain at least one frame.")
        audio = (
            audio.detach()
            .to(device="cpu", dtype=torch.float32)
            .clamp(-1.0, 1.0)
            .contiguous()
        )
        if not bool(torch.isfinite(audio).all()):
            raise ValueError("waveform must contain only finite values.")

        av = _av()
        layout = "mono" if channels == 1 else "stereo"
        frame = av.AudioFrame.from_ndarray(
            audio.numpy(),
            format="fltp",
            layout=layout,
        )
        frame.sample_rate = source_rate
        resampler = av.AudioResampler(
            format="fltp",
            layout=layout,
            rate=self.sample_rate,
        )
        output = BytesIO()
        with av.open(output, mode="w", format="ogg") as container:
            stream = container.add_stream("libopus", rate=self.sample_rate)
            stream.layout = layout
            stream.bit_rate = self.bit_rate
            stream.options = {**stream.options, "vbr": self.vbr}
            for resampled in resampler.resample(frame):
                for packet in stream.encode(resampled):
                    container.mux(packet)
            for resampled in resampler.resample(None):
                for packet in stream.encode(resampled):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        payload = output.getvalue()
        if not payload:
            raise RuntimeError("OpusEncoder produced an empty payload.")
        return FileBytes(payload, ".opus")


@dataclass
class WaveformToFileProvider:
    """Encode waveform outputs from item or complete-sample providers."""

    provider: Any
    encoder: WaveformFileEncoder

    output = AudioView.FILE

    def __post_init__(self) -> None:
        if not callable(self.provider):
            raise TypeError("provider must be callable.")
        if not callable(self.encoder):
            raise TypeError("encoder must be callable.")

    @property
    def batch_only(self) -> bool:
        return bool(getattr(self.provider, "batch_only", False))

    def __call__(self, value: Any) -> Any:
        return _encoded_output(self.provider(value), self.encoder)

    def call_batch(self, value: Any) -> Any:
        call_batch = getattr(self.provider, "call_batch", None)
        if not callable(call_batch):
            raise TypeError("wrapped provider does not define call_batch().")
        return _encoded_output(call_batch(value), self.encoder)

    def close(self) -> None:
        close = getattr(self.provider, "close", None)
        if callable(close):
            close()


def _encoded_output(value: object, encoder: WaveformFileEncoder) -> object:
    if isinstance(value, AudioItem):
        return _encoded_item(value, encoder)
    if isinstance(value, Mapping):
        if not value:
            raise ValueError("waveform provider output mapping must not be empty.")
        if all(
            isinstance(item, (AudioItem, ImageItem, TextItem))
            for item in value.values()
        ):
            return {
                ref: _encoded_item(item, encoder)
                if isinstance(item, AudioItem)
                else item
                for ref, item in value.items()
            }
        return {
            ref: _encoded_sequence(outputs, encoder) for ref, outputs in value.items()
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(_encoded_output(item, encoder) for item in value)
    raise TypeError(
        "waveform provider must return AudioItem, Sample, or a batch of those values."
    )


def _encoded_sequence(
    value: object, encoder: WaveformFileEncoder
) -> tuple[object, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError("batched waveform provider outputs must be sequences.")
    return tuple(_encoded_output(item, encoder) for item in value)


def _encoded_item(item: AudioItem, encoder: WaveformFileEncoder) -> AudioItem:
    try:
        waveform = item.views[AudioView.WAVEFORM]
    except KeyError as exc:
        raise ValueError(
            "waveform provider output is missing AudioView.WAVEFORM."
        ) from exc
    if not isinstance(waveform, tuple) or len(waveform) != 2:
        raise TypeError("AudioView.WAVEFORM must be a (waveform, sample_rate) tuple.")
    values, sample_rate = waveform
    rate = _positive_int("waveform sample_rate", sample_rate)
    payload = encoder(values, rate)
    if not isinstance(payload, FileBytes):
        raise TypeError("waveform file encoder must return FileBytes.")

    metadata = dict(item.meta)
    duration = metadata.get(AudioMeta.DURATION)
    if duration is None:
        metadata[AudioMeta.DURATION] = _duration(values, rate)
    else:
        _positive_float("AudioMeta.DURATION", duration)
    return AudioItem(
        views={AudioView.FILE: payload},
        meta=metadata,
    )


def _duration(waveform: object, sample_rate: int) -> float:
    shape = getattr(waveform, "shape", None)
    if shape is None or len(shape) < 1:
        raise ValueError("waveform must expose a time-axis shape.")
    frames = _positive_int("waveform frame count", shape[-1])
    return float(frames) / float(sample_rate)


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _positive_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number.")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return result


def _av() -> Any:
    try:
        import av
    except ImportError as exc:
        raise ImportError("OpusEncoder requires PyAV with libopus support.") from exc
    return av


__all__ = [
    "OpusEncoder",
    "WaveformFileEncoder",
    "WaveformToFileProvider",
]
