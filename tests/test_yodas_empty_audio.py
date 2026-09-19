from __future__ import annotations

import hashlib
import io
import struct
import wave

import pytest

from anydataset.presets import YODAS
from anydataset.presets.yodas import EmptyAudio
from anydataset.types import AudioMeta, Modality, Role


def pcm(frames: int) -> bytes:
    result = io.BytesIO()
    with wave.open(result, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        writer.writeframes(b"\0\0" * frames)
    return result.getvalue()


def dataset(payload: bytes) -> YODAS:
    result = YODAS(archive="aa000/00000000", revision="a" * 40)
    result._dataset = [
        {
            "wav": {"bytes": payload, "path": "member.wav"},
            "__key__": "./00000000/member",
            "__url__": "data/aa000/audio/00000000.tar.gz",
        }
    ]
    return result


def test_empty_pcm_has_structured_evidence_and_no_canonical_sample() -> None:
    payload = pcm(0)
    with pytest.raises(EmptyAudio) as caught:
        dataset(payload)[0]
    error = caught.value
    assert error.key == "./00000000/member"
    assert error.archive == "data/aa000/audio/00000000.tar.gz"
    assert error.sha256 == hashlib.sha256(payload).hexdigest()
    assert error.reason == "empty_pcm_v1"
    assert error.evidence["frames"] == error.evidence["data_bytes"] == 0


@pytest.mark.parametrize("frames", [1, 860, 7196, 32000])
def test_nonempty_silence_short_audio_and_duplicates_are_not_rejected(
    frames: int,
) -> None:
    payload = pcm(frames)
    for _ in range(2):
        item = dataset(payload)[0][Role.DEFAULT, Modality.AUDIO]
        waveform, rate = item.waveform()
        assert waveform.shape[-1] == frames and rate == 16000
        assert (
            item.meta[AudioMeta.LABELS]["yodas_sha256"]
            == hashlib.sha256(payload).hexdigest()
        )


@pytest.mark.parametrize(
    "damage", ["truncate", "duplicate-data", "duplicate-fmt", "extra-empty", "partial"]
)
def test_invalid_or_ambiguous_pcm_is_not_classified_as_empty(damage: str) -> None:
    payload = pcm(0 if damage == "extra-empty" else 16)
    if damage == "truncate":
        payload = payload[:-2]
    else:
        if damage == "duplicate-data":
            payload += b"data" + struct.pack("<I", 0)
        elif damage == "duplicate-fmt":
            payload += payload[12:36]
        elif damage == "extra-empty":
            payload += b"JUNK" + struct.pack("<I", 0)
        else:
            payload = payload[:40] + struct.pack("<I", 31) + payload[44:]
        payload = payload[:4] + struct.pack("<I", len(payload) - 8) + payload[8:]
    with pytest.raises(ValueError) as caught:
        dataset(payload)[0]
    assert not isinstance(caught.value, EmptyAudio)


def test_unknown_decode_failure_is_not_empty() -> None:
    with pytest.raises((RuntimeError, ValueError)) as caught:
        dataset(b"not audio")[0]
    assert not isinstance(caught.value, EmptyAudio)


def test_path_only_member_is_unknown_not_empty() -> None:
    source = dataset(pcm(0))
    source._dataset[0]["wav"] = {"bytes": None, "path": "relative.wav"}
    with pytest.raises(ValueError, match="embedded bytes") as caught:
        source[0]
    assert not isinstance(caught.value, EmptyAudio)
