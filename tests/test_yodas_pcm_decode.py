from __future__ import annotations

import io
import struct
import wave
from unittest import mock

import pytest
import torch
from torchcodec.decoders import AudioDecoder

from anydataset.presets import YODAS
from anydataset.presets import yodas
from anydataset.types import Modality, Role
from scripts.experiment_scoped_yodas import compare_pcm16


def wav(values, channels=1, width=2):
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(width)
        writer.setframerate(16000)
        writer.writeframes(values)
    return output.getvalue()


def decode(payload):
    dataset = YODAS(archive="aa000/00000000", revision="a" * 40)
    dataset._dataset = [
        {
            "wav": {"bytes": payload},
            "__key__": "a",
            "__url__": "data/aa000/audio/00000000.tar.gz",
        }
    ]
    return dataset[0][Role.DEFAULT, Modality.AUDIO].waveform()


@pytest.mark.parametrize("channels", [1, 2, 6])
def test_exact_native_parity_all_s16_values(channels):
    values = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16)
    values = values.repeat(channels).reshape(-1, channels)
    payload = wav(values.numpy().tobytes(), channels)
    expected = AudioDecoder(payload).get_all_samples()
    with mock.patch(
        "torchcodec.decoders.AudioDecoder",
        side_effect=AssertionError("native decoder used"),
    ):
        actual, rate = decode(payload)
    assert rate == expected.sample_rate
    assert actual.dtype == torch.float32 and actual.is_contiguous()
    assert torch.equal(actual, expected.data)
    assert actual.numpy().tobytes() == expected.data.numpy().tobytes()


@pytest.mark.parametrize("placement", ["before", "after", "data-first"])
def test_unknown_chunks_and_data_order_keep_exact_values(placement):
    payload = wav(struct.pack("<hhhhhh", -32768, 32767, -1, 0, 1, 1000), 2)
    fmt, data = payload[12:36], payload[36:]
    junk = b"JUNK" + struct.pack("<I", 3) + b"abc\0"
    chunks = {
        "before": junk + fmt + data,
        "after": fmt + data + junk,
        "data-first": data + fmt,
    }[placement]
    payload = b"RIFF" + struct.pack("<I", len(chunks) + 4) + b"WAVE" + chunks
    expected = AudioDecoder(payload).get_all_samples()
    actual, rate = decode(payload)
    assert rate == expected.sample_rate and torch.equal(actual, expected.data)


@pytest.mark.parametrize("width", [1, 3, 4])
def test_other_pcm_widths_still_use_native(width):
    payload = wav(bytes(range(1, 121)), width=width)
    with mock.patch("torchcodec.decoders.AudioDecoder", wraps=AudioDecoder) as native:
        actual, _ = decode(payload)
    native.assert_called_once()
    assert torch.equal(actual, AudioDecoder(payload).get_all_samples().data)


def test_empty_evidence_schema_unchanged():
    info, _ = yodas._pcm_info(wav(b""))
    assert set(info) == {
        "frames",
        "data_bytes",
        "channels",
        "sample_rate",
        "bits_per_sample",
        "file_bytes",
    }


def test_full_probe_comparison_uses_same_raw_rows():
    dataset = YODAS(archive="aa000/00000000", revision="a" * 40)
    dataset._dataset = [
        {"wav": {"bytes": wav(struct.pack("<hhhh", -32768, 0, 1, 32767))}}
    ] * 3
    report = compare_pcm16(dataset)
    assert report["rows"] == report["pcm16_rows"] == 3
    assert report["preset_parse_seconds"] > 0 and report["native_decode_seconds"] > 0
