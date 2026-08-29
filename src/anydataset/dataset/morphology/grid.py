from __future__ import annotations

from collections.abc import Mapping, Sequence
from operator import index as integer_index
from typing import Protocol, cast

import torch
from torch import Tensor

from ...types import AudioItem, AudioMeta, AudioView, Modality, Role, Sample
from .._guards import require_prepared
from .types import SpeechGridBatch


class _MapDataset(Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> Sample: ...


class SpeechGridView:
    """Read a text-major flat cell dataset as a speaker-first speech grid."""

    def __init__(
        self,
        cells: _MapDataset,
        speaker_ids: Sequence[str],
        texts: Sequence[str],
        audio_ref: tuple[Role, Modality] = (Role.DEFAULT, Modality.AUDIO),
        *,
        allow_scan: bool = False,
    ) -> None:
        if type(allow_scan) is not bool:
            raise TypeError("allow_scan must be a boolean.")
        require_prepared(cells, "SpeechGridView", allow_scan=allow_scan)
        self._cells = cells
        self._allow_scan = allow_scan
        self._speaker_ids = _labels(speaker_ids, name="speaker_ids", unique=True)
        self._texts = _labels(texts, name="texts", unique=False)
        self._audio_ref = _audio_ref(audio_ref)
        expected = len(self._speaker_ids) * len(self._texts)
        actual = len(cells)
        if actual != expected:
            raise ValueError(
                f"cells contains {actual} samples; expected {expected} from "
                "speaker_ids x texts."
            )

    @property
    def cells(self) -> _MapDataset:
        return self._cells

    @property
    def speaker_ids(self) -> tuple[str, ...]:
        return self._speaker_ids

    @property
    def texts(self) -> tuple[str, ...]:
        return self._texts

    @property
    def audio_ref(self) -> tuple[Role, Modality]:
        return self._audio_ref

    @property
    def shape(self) -> tuple[int, int]:
        """Return ``(n_speaker, n_text)`` for this single grid sample."""

        return len(self.speaker_ids), len(self.texts)

    def full(self) -> SpeechGridBatch:
        """Materialize the full rectangle as a batch of size 1."""

        return self._load(
            tuple(range(len(self.texts))),
            tuple(range(len(self.speaker_ids))),
        )

    def by_speaker(self, speaker: str) -> SpeechGridBatch:
        """Materialize one speaker row as a batch of size 1."""

        return self._load(
            tuple(range(len(self.texts))),
            (self._speaker_index(speaker),),
        )

    def by_text(self, text: int) -> SpeechGridBatch:
        """Materialize one text column as a batch of size 1."""

        return self._load(
            (_text_index(text, len(self.texts)),),
            tuple(range(len(self.speaker_ids))),
        )

    def cell(self, *, text: int, speaker: str) -> SpeechGridBatch:
        """Materialize one cell as a batch of size 1."""

        return self._load(
            (_text_index(text, len(self.texts)),),
            (self._speaker_index(speaker),),
        )

    def pairs(
        self,
        *,
        text: int,
        speakers: Sequence[str],
    ) -> tuple[SpeechGridBatch, ...]:
        """Materialize one cell per speaker for the same text row."""

        if isinstance(speakers, str) or not isinstance(speakers, Sequence):
            raise TypeError("speakers must be a sequence of speaker ids.")
        selected = tuple(speakers)
        if len(selected) < 2:
            raise ValueError("pairs requires at least two speakers.")
        return tuple(self.cell(text=text, speaker=speaker) for speaker in selected)

    def _speaker_index(self, value: object) -> int:
        speaker = _label(value, name="speaker id")
        try:
            return self.speaker_ids.index(speaker)
        except ValueError as exc:
            raise ValueError(
                f"speaker id {speaker!r} is not present in the grid."
            ) from exc

    def _load(
        self,
        text_indices: tuple[int, ...],
        speaker_indices: tuple[int, ...],
    ) -> SpeechGridBatch:
        require_prepared(
            self._cells,
            "SpeechGridView",
            allow_scan=getattr(self, "_allow_scan", False),
        )
        flat_indices = tuple(
            text_index * len(self.speaker_ids) + speaker_index
            for text_index in text_indices
            for speaker_index in speaker_indices
        )
        samples = _read_cells(self.cells, flat_indices)
        waveforms: list[Tensor] = []
        sample_rate: int | None = None
        channels: int | None = None
        dtype: torch.dtype | None = None
        device: torch.device | None = None
        for offset, (flat_index, sample) in enumerate(
            zip(flat_indices, samples, strict=True)
        ):
            speaker_index = speaker_indices[offset % len(speaker_indices)]
            waveform, current_rate = _cell_waveform(
                sample,
                ref=self.audio_ref,
                speaker_id=self.speaker_ids[speaker_index],
                index=flat_index,
            )
            if sample_rate is None:
                sample_rate = current_rate
                channels = int(waveform.shape[0])
                dtype = waveform.dtype
                device = waveform.device
            elif current_rate != sample_rate:
                raise ValueError("speech grid waveforms must share one sample rate.")
            if int(waveform.shape[0]) != channels:
                raise ValueError("speech grid waveforms must share one channel count.")
            if waveform.dtype != dtype:
                raise TypeError("speech grid waveforms must share one dtype.")
            if waveform.device != device:
                raise ValueError("speech grid waveforms must share one device.")
            waveforms.append(waveform)

        if sample_rate is None or channels is None:
            raise RuntimeError("speech grid selection unexpectedly produced no cells.")
        max_time = max(int(waveform.shape[-1]) for waveform in waveforms)
        output = waveforms[0].new_zeros(
            (1, len(speaker_indices), len(text_indices), channels, max_time)
        )
        lengths = torch.zeros(
            (1, len(speaker_indices), len(text_indices)),
            dtype=torch.int64,
            device=waveforms[0].device,
        )
        offset = 0
        for text_position in range(len(text_indices)):
            for speaker_position in range(len(speaker_indices)):
                waveform = waveforms[offset]
                length = int(waveform.shape[-1])
                output[0, speaker_position, text_position, :, :length] = waveform
                lengths[0, speaker_position, text_position] = length
                offset += 1
        return SpeechGridBatch(
            waveforms=output,
            lengths=lengths,
            sample_rate=sample_rate,
            speaker_ids=(tuple(self.speaker_ids[index] for index in speaker_indices),),
            texts=(tuple(self.texts[index] for index in text_indices),),
        )


def speech_grid_collate(samples: Sequence[SpeechGridBatch]) -> SpeechGridBatch:
    """Pad independent grid samples into one ``SpeechGridBatch``.

    Each input may already be batched; samples are expanded along the batch axis.
    Speaker and text axes are padded independently per sample using length 0.
    Axis labels may contain ``None`` (unknown); correspondence is preserved.
    """

    if not samples:
        raise ValueError("speech_grid_collate requires at least one sample.")

    speaker_ids: list[tuple[str | None, ...]] = []
    texts: list[tuple[str | None, ...]] = []
    pieces: list[tuple[Tensor, Tensor]] = []
    sample_rate: int | None = None
    channels: int | None = None
    waveform_dtype: torch.dtype | None = None
    waveform_device: torch.device | None = None
    lengths_device: torch.device | None = None
    for sample in samples:
        if not isinstance(sample, SpeechGridBatch):
            raise TypeError("speech_grid_collate expects SpeechGridBatch samples.")
        if sample_rate is None:
            sample_rate = sample.sample_rate
            channels = int(sample.waveforms.shape[3])
            waveform_dtype = sample.waveforms.dtype
            waveform_device = sample.waveforms.device
            lengths_device = sample.lengths.device
        elif sample.sample_rate != sample_rate:
            raise ValueError("speech_grid_collate requires a uniform sample_rate.")
        if int(sample.waveforms.shape[3]) != channels:
            raise ValueError("speech_grid_collate requires uniform channel counts.")
        if sample.waveforms.dtype != waveform_dtype:
            raise TypeError("speech_grid_collate requires uniform waveform dtypes.")
        if sample.waveforms.device != waveform_device:
            raise ValueError("speech_grid_collate requires uniform waveform devices.")
        if sample.lengths.device != lengths_device:
            raise ValueError("speech_grid_collate requires uniform lengths devices.")
        for batch_index, (speakers, sample_texts) in enumerate(
            zip(sample.speaker_ids, sample.texts, strict=True)
        ):
            n_speaker = len(speakers)
            n_text = len(sample_texts)
            pieces.append(
                (
                    sample.waveforms[batch_index, :n_speaker, :n_text],
                    sample.lengths[batch_index, :n_speaker, :n_text],
                )
            )
            speaker_ids.append(speakers)
            texts.append(sample_texts)

    max_speakers = max(waveform.shape[0] for waveform, _ in pieces)
    max_texts = max(waveform.shape[1] for waveform, _ in pieces)
    if sample_rate is None or channels is None:
        raise RuntimeError("speech_grid_collate failed to resolve audio metadata.")
    max_time = max(waveform.shape[-1] for waveform, _ in pieces)
    batch_size = len(pieces)
    device = pieces[0][0].device
    dtype = pieces[0][0].dtype
    waveforms = torch.zeros(
        (batch_size, max_speakers, max_texts, channels, max_time),
        device=device,
        dtype=dtype,
    )
    lengths = torch.zeros(
        (batch_size, max_speakers, max_texts),
        device=device,
        dtype=pieces[0][1].dtype,
    )
    for index, (waveform, sample_lengths) in enumerate(pieces):
        n_speaker, n_text, _, time = waveform.shape
        waveforms[index, :n_speaker, :n_text, :, :time] = waveform
        lengths[index, :n_speaker, :n_text] = sample_lengths
    return SpeechGridBatch(
        waveforms=waveforms,
        lengths=lengths,
        sample_rate=sample_rate,
        speaker_ids=tuple(speaker_ids),
        texts=tuple(texts),
    )


def _labels(value: object, *, name: str, unique: bool) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence of strings.")
    labels = tuple(_label(item, name=f"{name} entry") for item in value)
    if not labels:
        raise ValueError(f"{name} must not be empty.")
    if unique and len(set(labels)) != len(labels):
        raise ValueError(f"{name} must not contain duplicates.")
    return labels


def _label(value: object, *, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    if not value:
        raise ValueError(f"{name} must not be empty.")
    return value


def _audio_ref(value: object) -> tuple[Role, Modality]:
    if not isinstance(value, tuple):
        raise TypeError("audio_ref must be a (Role, Modality.AUDIO) tuple.")
    ref = cast(tuple[object, ...], value)
    if len(ref) != 2 or not isinstance(ref[0], Role) or ref[1] is not Modality.AUDIO:
        raise TypeError("audio_ref must be a (Role, Modality.AUDIO) tuple.")
    return cast(tuple[Role, Modality], ref)


def _text_index(value: int, length: int) -> int:
    if isinstance(value, bool):
        raise TypeError("text must be a text row index.")
    try:
        index = integer_index(value)
    except TypeError as exc:
        raise TypeError("text must be a text row index.") from exc
    if index < 0:
        index += length
    if index < 0 or index >= length:
        raise IndexError("text row index out of range.")
    return index


def _read_cells(cells: _MapDataset, indices: tuple[int, ...]) -> list[Sample]:
    getitems = getattr(cells, "__getitems__", None)
    if callable(getitems):
        values = getitems(indices)
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
            raise TypeError("speech grid cell batch must return a sequence.")
        samples = list(cast(Sequence[Sample], values))
        if len(samples) != len(indices):
            raise ValueError("speech grid cell batch returned the wrong sample count.")
    else:
        samples = [cells[index] for index in indices]
    if any(not isinstance(sample, Mapping) for sample in samples):
        raise TypeError("speech grid cells must be canonical sample mappings.")
    return samples


def _cell_waveform(
    sample: Sample,
    *,
    ref: tuple[Role, Modality],
    speaker_id: str,
    index: int,
) -> tuple[Tensor, int]:
    item = sample.get(ref)
    if not isinstance(item, AudioItem):
        raise TypeError(f"speech grid cell {index} {ref!r} must contain an AudioItem.")
    actual_speaker = item.meta.get(AudioMeta.SPEAKER_ID)
    if actual_speaker is not None:
        if not isinstance(actual_speaker, str):
            raise TypeError("AudioMeta.SPEAKER_ID must be a string when present.")
        if actual_speaker != speaker_id:
            raise ValueError(
                f"speech grid cell {index} has audio speaker {actual_speaker!r}; "
                f"expected {speaker_id!r}."
            )
    value = item.views.get(AudioView.WAVEFORM)
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError("AudioView.WAVEFORM must be a (waveform, sample_rate) tuple.")
    waveform, sample_rate = value
    if not isinstance(waveform, Tensor):
        raise TypeError("AudioView.WAVEFORM waveform must be a Tensor.")
    if waveform.ndim != 2:
        raise ValueError("AudioView.WAVEFORM waveform must have shape [channel, time].")
    if any(size <= 0 for size in waveform.shape):
        raise ValueError("AudioView.WAVEFORM waveform axes must be non-empty.")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
        raise TypeError("AudioView.WAVEFORM sample rate must be an integer.")
    if sample_rate <= 0:
        raise ValueError("AudioView.WAVEFORM sample rate must be positive.")
    return waveform, sample_rate
