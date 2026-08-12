from __future__ import annotations

import pickle
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from anydataset.provider import OpusEncoder, WaveformToFileProvider
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    FileBytes,
    Modality,
    Role,
    Sample,
)


@dataclass(frozen=True)
class _Encoder:
    suffix: str = ".bin"

    def __call__(self, waveform: Any, sample_rate: int) -> FileBytes:
        frames = int(torch.as_tensor(waveform).shape[-1])
        return FileBytes(f"{frames}:{sample_rate}".encode(), self.suffix)


class _Provider:
    batch_only = True

    def __init__(self) -> None:
        self.closed = False

    def __call__(self, _views: Mapping[Any, Any]) -> AudioItem:
        return _item(frames=4, duration=None)

    def call_batch(
        self,
        _batch: object,
    ) -> Sequence[AudioItem] | Mapping[tuple[Role, Modality], Sequence[AudioItem]]:
        return {
            (Role.SOURCE, Modality.AUDIO): (_item(frames=4, duration=1.0),),
            (Role.TARGET, Modality.AUDIO): (_item(frames=8, duration=2.0),),
        }

    def close(self) -> None:
        self.closed = True


class _SampleProvider:
    def __call__(self, _sample: Sample) -> Sample:
        return {
            (Role.SOURCE, Modality.AUDIO): _item(frames=4, duration=1.0),
            (Role.TARGET, Modality.AUDIO): _item(frames=8, duration=2.0),
        }

    def call_batch(self, samples: Sequence[Sample]) -> Sequence[Sample]:
        return tuple(self(sample) for sample in samples)


def test_waveform_to_file_provider_encodes_item_and_derives_duration() -> None:
    provider = WaveformToFileProvider(_Provider(), _Encoder())

    output = provider({})

    assert isinstance(output, AudioItem)
    assert output.views == {AudioView.FILE: FileBytes(b"4:4", ".bin")}
    assert output.meta[AudioMeta.DURATION] == 1.0
    assert provider.batch_only


def test_waveform_to_file_provider_preserves_batched_ref_shape_and_metadata() -> None:
    provider = WaveformToFileProvider(_Provider(), _Encoder())

    outputs = provider.call_batch(object())

    assert isinstance(outputs, Mapping)
    source = outputs[Role.SOURCE, Modality.AUDIO]
    target = outputs[Role.TARGET, Modality.AUDIO]
    assert source[0].views[AudioView.FILE] == FileBytes(b"4:4", ".bin")
    assert target[0].views[AudioView.FILE] == FileBytes(b"8:4", ".bin")
    assert source[0].meta[AudioMeta.DURATION] == 1.0
    assert target[0].meta[AudioMeta.DURATION] == 2.0


def test_waveform_to_file_provider_composes_complete_sample_provider() -> None:
    provider = WaveformToFileProvider(_SampleProvider(), _Encoder())
    sample: Sample = {}

    output = provider(sample)
    batch = provider.call_batch((sample, sample))

    assert isinstance(output, Mapping)
    assert output[Role.SOURCE, Modality.AUDIO].views == {
        AudioView.FILE: FileBytes(b"4:4", ".bin")
    }
    assert len(batch) == 2
    assert batch[0][Role.TARGET, Modality.AUDIO].views == {
        AudioView.FILE: FileBytes(b"8:4", ".bin")
    }


def test_waveform_to_file_provider_is_picklable_and_closes_wrapped_provider() -> None:
    provider = pickle.loads(
        pickle.dumps(WaveformToFileProvider(_Provider(), _Encoder()))
    )

    provider.close()

    assert provider.provider.closed


def test_opus_encoder_writes_canonical_filebytes() -> None:
    pytest.importorskip("av")
    encoder = OpusEncoder(sample_rate=24_000, bit_rate=32_000, vbr="constrained")

    payload = encoder(torch.zeros((1, 4_000)), 16_000)

    assert payload.suffix == ".opus"
    assert payload.data.startswith(b"OggS")
    assert b"OpusHead" in payload.data[:128]


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"sample_rate": 0}, "sample_rate"),
        ({"bit_rate": 0}, "bit_rate"),
        ({"sample_rate": 44_100}, "supported by Opus"),
    ],
)
def test_opus_encoder_rejects_invalid_options(
    options: dict[str, int],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        OpusEncoder(**options)


def test_opus_encoder_rejects_invalid_vbr() -> None:
    with pytest.raises(ValueError, match="vbr"):
        OpusEncoder(vbr="sometimes")


def _item(*, frames: int, duration: float | None) -> AudioItem:
    metadata = {} if duration is None else {AudioMeta.DURATION: duration}
    return AudioItem(
        views={AudioView.WAVEFORM: (torch.zeros((1, frames)), 4)},
        meta=metadata,
    )
