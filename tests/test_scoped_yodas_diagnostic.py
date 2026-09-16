from __future__ import annotations

import io
import wave

import pytest

from scripts.experiment_scoped_yodas import inspect_wav


def _wav(frames: int) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        writer.writeframes(b"\0\0" * frames)
    return output.getvalue()


@pytest.mark.parametrize("frames", [0, 160])
def test_diagnostic_reports_empty_and_nonempty_pcm(frames: int) -> None:
    report = inspect_wav(_wav(frames))
    assert report["wave"]["declared_frames"] == frames
    assert report["wave"]["actual_frames"] == frames
    assert report["riff_chunks"][-1]["declared_bytes"] == frames * 2
    if "error" not in report["ffmpeg"]:
        assert report["ffmpeg"]["frames_16khz_mono"] == frames
    if frames == 0:
        assert ("error" in report["torchcodec"]
                or report["torchcodec"]["frames"] == 0)


def test_diagnostic_does_not_confuse_declared_and_actual_frames() -> None:
    report = inspect_wav(_wav(160)[:-160])
    assert report["wave"]["declared_frames"] == 160
    assert report["wave"]["actual_frames"] == 80
    assert report["riff_chunks"][-1]["available_bytes"] == 160
    assert report["riff_chunks"][-1]["declared_bytes"] == 320


def test_diagnostic_reports_non_wave_errors_without_repair() -> None:
    report = inspect_wav(b"not a wave")
    assert "error" in report["wave"]
    assert "riff_chunks" not in report
    assert report["bytes"] == 10
