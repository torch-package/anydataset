"""Materialize AnyTrain named audio-token streams from waveform inputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum, auto
from typing import TYPE_CHECKING, Any, Union, cast

import torch
from torch import nn

from ..dataset.collate import SchemaBatch
from ..types.item import (
    AudioView,
    Modality,
    Role,
    SemanticAcousticView,
    SemanticGlobalView,
)
from .abc import AudioProvider

if TYPE_CHECKING:
    from typing import Any, Protocol

    from anytrain.audio.codec import AudioCodeSpec, AudioCodeStreamSpec
    from anytrain.audio.tokenizer import AudioTokenizer

    class _PaddedTokenizer(Protocol):
        """Optional padded-batch capability of an AnyTrain audio tokenizer."""

        code_spec: AudioCodeSpec

        def tokenize_padded(
            self,
            audio: torch.Tensor,
            sample_rate: int,
            lengths: torch.Tensor,
        ) -> Any: ...


_TokenView = Union[torch.Tensor, SemanticAcousticView, SemanticGlobalView]
_SIGNED_INTEGER_DTYPES = frozenset({torch.int8, torch.int16, torch.int32, torch.int64})


class _TokenLayout(StrEnum):
    FRAME = auto()
    SEMANTIC_ACOUSTIC = auto()
    SEMANTIC_GLOBAL = auto()


_TOKENIZER_AUDIO_VIEWS: Mapping[str, AudioView] = {
    "bicodec": AudioView.BICODEC,
    "dac": AudioView.DAC,
    "glm4": AudioView.GLM4,
    "longcat": AudioView.LONGCAT,
    "stable_codec": AudioView.STABLE,
    "unicodec": AudioView.UNICODEC,
}
_OUTPUT_LAYOUTS: Mapping[AudioView, _TokenLayout] = {
    AudioView.BICODEC: _TokenLayout.SEMANTIC_GLOBAL,
    AudioView.DAC: _TokenLayout.FRAME,
    AudioView.GLM4: _TokenLayout.FRAME,
    AudioView.LONGCAT: _TokenLayout.SEMANTIC_ACOUSTIC,
    AudioView.STABLE: _TokenLayout.FRAME,
    AudioView.UNICODEC: _TokenLayout.FRAME,
}


def audio_view_for_tokenizer(preset: str) -> AudioView:
    """Return the canonical output view bound to a built-in tokenizer preset."""
    if not isinstance(preset, str):
        raise TypeError("audio tokenizer preset must be a string.")
    if not preset:
        raise ValueError("audio tokenizer preset must not be empty.")
    try:
        return _TOKENIZER_AUDIO_VIEWS[preset]
    except KeyError as error:
        available = ", ".join(sorted(_TOKENIZER_AUDIO_VIEWS))
        raise ValueError(
            f"audio tokenizer preset {preset!r} has no AudioView; available: {available}."
        ) from error


class AudioTokenizerProvider(nn.Module, AudioProvider):
    """Adapt one named-stream tokenizer to a canonical audio view."""

    def __init__(self, tokenizer: AudioTokenizer, output: AudioView) -> None:
        super().__init__()
        code_spec = tokenizer.code_spec
        layout = _output_layout(code_spec, output)
        self.output = output
        self.tokenizer = tokenizer
        self.code_spec = code_spec
        self._layout = layout
        if isinstance(tokenizer, nn.Module):
            tokenizer.eval()
        backend = getattr(tokenizer, "backend", None)
        if isinstance(backend, nn.Module):
            backend.eval()

    @torch.inference_mode()
    def forward(self, views: Mapping[AudioView, Any]) -> _TokenView:
        waveform, sample_rate = self._audio_batch(views)
        values = self._batch_values(waveform, sample_rate)
        if len(values) != 1:
            raise ValueError(
                "Audio tokenizer must return one output per input waveform."
            )
        return values[0]

    @torch.inference_mode()
    def call_batch(
        self,
        batch: SchemaBatch,
    ) -> Sequence[_TokenView] | Mapping[tuple[Role, Modality], Sequence[_TokenView]]:
        refs = _audio_refs(batch)
        outputs = {ref: self._encode_ref_batch(batch, ref) for ref in refs}
        if len(refs) == 1:
            return outputs[refs[0]]
        return outputs

    def _encode_ref_batch(
        self,
        batch: SchemaBatch,
        ref: tuple[Role, Modality],
    ) -> Sequence[_TokenView]:
        waveform, sample_rates, lengths = self._waveform_batch(batch, ref)
        waveform = _batched_waveform(waveform)
        padded = _padded_tokenizer(self.tokenizer)
        if padded is not None:
            return self._encode_padded_ref_batch(
                padded,
                waveform,
                sample_rates,
                lengths,
            )
        outputs: dict[int, _TokenView] = {}
        for sample_rate, length, indexes in _rate_length_groups(sample_rates, lengths):
            clipped = waveform[list(indexes), ..., :length].contiguous()
            values = self._batch_values(clipped, sample_rate)
            if len(values) != len(indexes):
                raise ValueError(
                    "Audio tokenizer must return one output per input waveform."
                )
            outputs.update(zip(indexes, values))
        return [outputs[index] for index in range(len(lengths))]

    def _encode_padded_ref_batch(
        self,
        tokenizer: _PaddedTokenizer,
        waveform: torch.Tensor,
        sample_rates: torch.Tensor,
        lengths: torch.Tensor,
    ) -> Sequence[_TokenView]:
        outputs: dict[int, _TokenView] = {}
        for sample_rate, indexes in _rate_groups(sample_rates, lengths):
            positions = list(indexes)
            group_lengths = lengths[positions]
            maximum = int(group_lengths.max().item())
            clipped = waveform[positions, ..., :maximum].contiguous()
            encoded = tokenizer.tokenize_padded(
                clipped,
                sample_rate,
                group_lengths,
            )
            streams = _streams(
                encoded.codes,
                self.code_spec,
                batch_size=len(indexes),
            )
            values = _trimmed_token_views(
                streams,
                self.code_spec,
                self._layout,
                encoded.lengths,
            )
            if len(values) != len(indexes):
                raise ValueError(
                    "Audio tokenizer must return one output per input waveform."
                )
            outputs.update(zip(indexes, values))
        return [outputs[index] for index in range(len(lengths))]

    def _audio_batch(self, views: Mapping[AudioView, Any]) -> tuple[torch.Tensor, int]:
        waveform, sample_rate = self._waveform(views)
        waveform = (
            waveform
            if isinstance(waveform, torch.Tensor)
            else torch.as_tensor(waveform)
        )
        if waveform.is_floating_point():
            waveform = waveform.float()
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.ndim != 2:
            raise ValueError(
                "Single audio waveform must have shape [time] or [channel, time]."
            )
        return waveform.unsqueeze(0), _sample_rate(sample_rate)

    def _waveform(self, views: Mapping[AudioView, Any]) -> tuple[torch.Tensor, int]:
        _require_waveform_view(views)
        return cast(tuple[torch.Tensor, int], views[AudioView.WAVEFORM])

    def _waveform_batch(
        self,
        batch: SchemaBatch,
        ref: tuple[Role, Modality],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _require_waveform_view(batch.sample[ref].views)
        return super()._waveform_batch(batch, ref)

    def _batch_values(
        self, audio: torch.Tensor, sample_rate: int
    ) -> tuple[_TokenView, ...]:
        codes = self.tokenizer.tokenize(audio, sample_rate)
        streams = _streams(codes, self.code_spec, batch_size=audio.size(0))
        return _token_views(streams, self.code_spec, self._layout)


def _audio_refs(batch: SchemaBatch) -> tuple[tuple[Role, Modality], ...]:
    audio_refs = tuple(
        ref
        for ref in batch.sample
        if ref[1] is Modality.AUDIO
    )
    for ref in audio_refs:
        _require_waveform_view(batch.sample[ref].views)
    refs = tuple(
        ref for ref in audio_refs if AudioView.WAVEFORM in batch.sample[ref].views
    )
    if not refs:
        raise ValueError(
            "Audio token provider call_batch expects at least one audio input."
        )
    return refs


def _require_waveform_view(views: Mapping[AudioView, Any]) -> None:
    if AudioView.WAVEFORM in views:
        return
    if AudioView.FILE in views:
        raise ValueError(
            "Audio tokenizer provider requires AudioView.WAVEFORM; "
            "the dataset parser must decode AudioView.FILE first."
        )
    raise ValueError("Audio tokenizer provider expects an audio waveform input view.")


def _batched_waveform(waveform: torch.Tensor) -> torch.Tensor:
    if waveform.is_floating_point():
        waveform = waveform.float()
    if waveform.ndim == 2:
        waveform = waveform.unsqueeze(1)
    if waveform.ndim != 3:
        raise ValueError(
            "Batched audio waveform must have shape [batch, time] or [batch, channel, time]."
        )
    return waveform


def _sample_rate(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("Audio waveform sample rate must be an integer.")
    if value <= 0:
        raise ValueError("Audio waveform sample rate must be positive.")
    return value


def _batch_axes(
    sample_rates: torch.Tensor,
    lengths: torch.Tensor,
) -> tuple[list[int], list[int]]:
    if sample_rates.ndim != 1 or lengths.ndim != 1:
        raise ValueError("Batched waveform sample rates and lengths must be vectors.")
    if sample_rates.numel() == 0 or sample_rates.shape != lengths.shape:
        raise ValueError(
            "Batched waveform sample rates and lengths must be non-empty and align."
        )
    rates = [int(value) for value in sample_rates.tolist()]
    sizes = [int(value) for value in lengths.tolist()]
    if any(value <= 0 for value in rates + sizes):
        raise ValueError("Batched waveform sample rates and lengths must be positive.")
    return rates, sizes


def _rate_length_groups(
    sample_rates: torch.Tensor,
    lengths: torch.Tensor,
) -> tuple[tuple[int, int, tuple[int, ...]], ...]:
    rates, sizes = _batch_axes(sample_rates, lengths)
    groups: dict[tuple[int, int], list[int]] = {}
    for index, key in enumerate(zip(rates, sizes)):
        groups.setdefault(key, []).append(index)
    return tuple(
        (sample_rate, length, tuple(indexes))
        for (sample_rate, length), indexes in groups.items()
    )


def _rate_groups(
    sample_rates: torch.Tensor,
    lengths: torch.Tensor,
) -> tuple[tuple[int, tuple[int, ...]], ...]:
    rates, _ = _batch_axes(sample_rates, lengths)
    groups: dict[int, list[int]] = {}
    for index, sample_rate in enumerate(rates):
        groups.setdefault(sample_rate, []).append(index)
    return tuple(
        (sample_rate, tuple(indexes)) for sample_rate, indexes in groups.items()
    )


def _padded_tokenizer(tokenizer: AudioTokenizer) -> _PaddedTokenizer | None:
    if not callable(getattr(tokenizer, "tokenize_padded", None)):
        return None
    return cast("_PaddedTokenizer", tokenizer)


def _output_layout(spec: AudioCodeSpec, output: AudioView) -> _TokenLayout:
    if not isinstance(output, AudioView):
        raise TypeError("audio tokenizer output must be an AudioView.")
    expected = _OUTPUT_LAYOUTS.get(output)
    if expected is None:
        raise ValueError(f"{output!r} is not an audio-tokenizer output view.")
    actual = _spec_layout(spec)
    if actual is not expected:
        raise ValueError(
            f"{output!r} requires {expected.value!r} audio code layout, "
            f"but code_spec has {actual.value!r}."
        )
    return actual


def _spec_layout(spec: AudioCodeSpec) -> _TokenLayout:
    streams = spec.streams
    names = tuple(stream.name for stream in streams)
    if names == ("semantic", "global"):
        semantic, global_stream = streams
        if semantic.frame_rate is None or global_stream.fixed_units is None:
            raise ValueError(
                "Semantic/global code_spec requires a frame-rate semantic stream "
                "and a fixed-units global stream."
            )
        return _TokenLayout.SEMANTIC_GLOBAL

    if names[0] == "semantic" and len(streams) > 1:
        semantic = streams[0]
        if semantic.frame_rate is None:
            raise ValueError(
                "Semantic/acoustic code_spec requires a frame-rate semantic stream."
            )
        acoustic = streams[1:]
        _shared_axis(acoustic, name="acoustic")
        if (
            acoustic[0].frame_rate is not None
            and acoustic[0].frame_rate != semantic.frame_rate
        ):
            raise ValueError(
                "Frame-rate semantic and acoustic streams must share one frame rate."
            )
        return _TokenLayout.SEMANTIC_ACOUSTIC

    _shared_axis(streams, name="frame")
    return _TokenLayout.FRAME


def _shared_axis(
    streams: tuple[AudioCodeStreamSpec, ...],
    *,
    name: str,
) -> None:
    first = streams[0]
    if first.frame_rate is not None:
        if any(stream.frame_rate != first.frame_rate for stream in streams[1:]):
            raise ValueError(
                f"Audio tokenizer {name} streams must share one frame rate."
            )
        return
    if any(stream.fixed_units != first.fixed_units for stream in streams[1:]):
        raise ValueError(
            f"Audio tokenizer {name} streams must share one fixed unit extent."
        )


def _streams(
    codes: object,
    spec: AudioCodeSpec,
    *,
    batch_size: int,
) -> dict[str, torch.Tensor]:
    if not isinstance(codes, Mapping):
        raise TypeError("Audio tokenizer must return a mapping of named streams.")
    expected = {stream.name for stream in spec.streams}
    if set(codes) != expected:
        raise ValueError(
            "Audio tokenizer streams must exactly match code_spec streams."
        )
    return {
        stream.name: _stream_tensor(
            codes[stream.name],
            stream=stream,
            batch_size=batch_size,
        )
        for stream in spec.streams
    }


def _stream_tensor(
    value: object,
    *,
    stream: AudioCodeStreamSpec,
    batch_size: int,
) -> torch.Tensor:
    name = stream.name
    if not isinstance(value, torch.Tensor) or value.ndim != 2:
        raise ValueError(
            f"Audio tokenizer stream {name!r} must have shape [batch, unit]."
        )
    if value.size(0) != batch_size:
        raise ValueError(
            f"Audio tokenizer stream {name!r} must align with the input batch."
        )
    if value.dtype not in _SIGNED_INTEGER_DTYPES:
        raise TypeError(
            f"Audio tokenizer stream {name!r} must contain signed integer ids."
        )
    if value.numel() == 0:
        raise ValueError(f"Audio tokenizer stream {name!r} must not be empty.")
    if bool((value < 0).any()) or bool((value >= stream.vocab_size).any()):
        raise ValueError(
            f"Audio tokenizer stream {name!r} contains an invalid code id."
        )
    if stream.fixed_units is not None and value.size(1) != stream.fixed_units:
        raise ValueError(
            f"Audio tokenizer stream {name!r} must contain exactly "
            f"{stream.fixed_units} fixed units."
        )
    return value


def _token_views(
    streams: Mapping[str, torch.Tensor],
    spec: AudioCodeSpec,
    layout: _TokenLayout,
) -> tuple[_TokenView, ...]:
    names = tuple(stream.name for stream in spec.streams)
    first = streams[names[0]]
    batch_size = first.size(0)
    if layout is _TokenLayout.SEMANTIC_GLOBAL:
        return tuple(
            {
                "semantic": _cpu(first[index]).unsqueeze(-1),
                "global": _cpu(streams["global"][index]).unsqueeze(-1),
            }
            for index in range(batch_size)
        )
    if layout is _TokenLayout.SEMANTIC_ACOUSTIC:
        acoustic = _stack(streams, names[1:], name="acoustic")
        acoustic_spec = spec.streams[1]
        if acoustic_spec.frame_rate is not None and acoustic.shape[:2] != first.shape:
            raise ValueError(
                "Semantic and acoustic streams must align on batch and time."
            )
        return tuple(
            {
                "semantic": _cpu(first[index]).unsqueeze(-1),
                "acoustic": _cpu(acoustic[index]),
            }
            for index in range(batch_size)
        )
    frames = _stack(streams, names, name="frame")
    return tuple(_cpu(frames[index]) for index in range(batch_size))


def _trimmed_token_views(
    streams: Mapping[str, torch.Tensor],
    spec: AudioCodeSpec,
    layout: _TokenLayout,
    lengths: object,
) -> tuple[_TokenView, ...]:
    batch_size = streams[spec.streams[0].name].size(0)
    stream_lengths = _stream_lengths(
        lengths,
        specs=spec.streams,
        streams=streams,
        batch_size=batch_size,
    )
    outputs: list[_TokenView] = []
    for index in range(batch_size):
        sample_streams = {
            name: stream[index : index + 1, : stream_lengths[name][index]].contiguous()
            for name, stream in streams.items()
        }
        values = _token_views(sample_streams, spec, layout)
        if len(values) != 1:
            raise ValueError(
                "Padded audio tokenizer must return one output per sample."
            )
        outputs.append(values[0])
    return tuple(outputs)


def _stream_lengths(
    value: object,
    *,
    specs: tuple[AudioCodeStreamSpec, ...],
    streams: Mapping[str, torch.Tensor],
    batch_size: int,
) -> dict[str, tuple[int, ...]]:
    if not isinstance(value, Mapping):
        raise TypeError("Padded audio code lengths must map code_spec stream names.")
    expected = {stream.name for stream in specs}
    if set(value) != expected:
        raise ValueError("Padded audio code lengths must match code_spec streams.")
    return {
        stream.name: _code_lengths(
            value[stream.name],
            batch_size=batch_size,
            maximum=streams[stream.name].size(1),
            fixed_units=stream.fixed_units,
            name=stream.name,
        )
        for stream in specs
    }


def _code_lengths(
    value: object,
    *,
    batch_size: int,
    maximum: int,
    fixed_units: int | None,
    name: str,
) -> tuple[int, ...]:
    if not isinstance(value, torch.Tensor) or value.ndim != 1:
        raise ValueError(
            f"Padded audio code lengths for {name!r} must have shape [batch]."
        )
    if value.numel() != batch_size:
        raise ValueError(
            f"Padded audio code lengths for {name!r} must align with the code batch."
        )
    if value.dtype not in _SIGNED_INTEGER_DTYPES:
        raise TypeError(
            f"Padded audio code lengths for {name!r} must contain signed integers."
        )
    lengths = tuple(int(length) for length in value.detach().cpu().tolist())
    if any(length <= 0 or length > maximum for length in lengths):
        raise ValueError(
            f"Padded audio code lengths for {name!r} exceed the code stream extent."
        )
    if fixed_units is not None and any(length != fixed_units for length in lengths):
        raise ValueError(
            f"Padded audio code lengths for {name!r} must equal its "
            f"fixed_units={fixed_units}."
        )
    return lengths


def _stack(
    streams: Mapping[str, torch.Tensor],
    names: tuple[str, ...],
    *,
    name: str,
) -> torch.Tensor:
    shape = streams[names[0]].shape
    if any(streams[stream].shape != shape for stream in names[1:]):
        raise ValueError(
            f"Audio tokenizer {name} streams must align on batch and time."
        )
    return torch.stack(tuple(streams[stream] for stream in names), dim=-1)


def _cpu(value: torch.Tensor) -> torch.Tensor:
    return value.detach().cpu().contiguous()


__all__ = ["AudioTokenizerProvider", "audio_view_for_tokenizer"]
