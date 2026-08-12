from __future__ import annotations

import pytest

from anydataset.provider import audio_view_for_tokenizer
from anydataset.types import AudioView


@pytest.mark.parametrize(
    ("preset", "view"),
    [
        ("bicodec", AudioView.BICODEC),
        ("dac", AudioView.DAC),
        ("glm4", AudioView.GLM4),
        ("longcat", AudioView.LONGCAT),
        ("stable_codec", AudioView.STABLE),
        ("unicodec", AudioView.UNICODEC),
    ],
)
def test_audio_view_for_tokenizer_maps_builtin_storage_views(
    preset: str,
    view: AudioView,
) -> None:
    assert audio_view_for_tokenizer(preset) is view


def test_audio_view_for_tokenizer_rejects_unknown_preset() -> None:
    with pytest.raises(ValueError, match="has no AudioView"):
        audio_view_for_tokenizer("unknown")


@pytest.mark.parametrize("preset", [None, 1])
def test_audio_view_for_tokenizer_rejects_non_string_preset(preset: object) -> None:
    with pytest.raises(TypeError, match="must be a string"):
        audio_view_for_tokenizer(preset)  # type: ignore[arg-type]


def test_audio_view_for_tokenizer_rejects_empty_preset() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        audio_view_for_tokenizer("")
