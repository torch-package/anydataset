from __future__ import annotations

import pytest
import torch

from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    Lang,
    TextItem,
    TextMeta,
    TextView,
)


def test_audio_payload_validation_is_lazy() -> None:
    item = AudioItem(
        views={AudioView.WAVEFORM: "not-a-waveform"},
        meta={AudioMeta.DURATION: float("nan")},
    )

    with pytest.raises(TypeError, match="waveform, sample_rate"):
        item.waveform()
    with pytest.raises(ValueError, match="finite and non-negative"):
        item.duration()


def test_waveform_returns_tensor_and_positive_sample_rate() -> None:
    waveform = torch.tensor([0.0, 0.5])
    item = AudioItem(views={AudioView.WAVEFORM: (waveform, 16_000)})

    actual_waveform, sample_rate = item.waveform()

    assert actual_waveform is waveform
    assert sample_rate == 16_000


@pytest.mark.parametrize("sample_rate", [True, 16_000.0, "16000"])
def test_waveform_rejects_non_integer_sample_rate(sample_rate: object) -> None:
    item = AudioItem(
        views={AudioView.WAVEFORM: (torch.zeros(1), sample_rate)},
    )

    with pytest.raises(TypeError, match="sample rate must be an integer"):
        item.waveform()


@pytest.mark.parametrize("sample_rate", [0, -1])
def test_waveform_rejects_non_positive_sample_rate(sample_rate: int) -> None:
    item = AudioItem(
        views={AudioView.WAVEFORM: (torch.zeros(1), sample_rate)},
    )

    with pytest.raises(ValueError, match="sample rate must be positive"):
        item.waveform()


def test_frame_codes_returns_non_empty_integer_matrix() -> None:
    codes = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    item = AudioItem(views={AudioView.GLM4: codes})

    assert item.frame_codes(AudioView.GLM4) is codes


@pytest.mark.parametrize(
    ("codes", "error", "message"),
    [
        (torch.tensor([1, 2]), ValueError, "shape.*frame, codebook"),
        (torch.empty((0, 1), dtype=torch.int64), ValueError, "must not be empty"),
        (torch.ones((1, 1), dtype=torch.bool), TypeError, "integer code ids"),
        (torch.ones((1, 1)), TypeError, "integer code ids"),
        (torch.tensor([[-1]]), ValueError, "non-negative code ids"),
    ],
)
def test_frame_codes_rejects_invalid_payload(
    codes: torch.Tensor,
    error: type[Exception],
    message: str,
) -> None:
    item = AudioItem(views={AudioView.STABLE: codes})

    with pytest.raises(error, match=message):
        item.frame_codes(AudioView.STABLE)


def test_frame_codes_rejects_non_frame_view() -> None:
    item = AudioItem(views={AudioView.BICODEC: torch.ones((1, 1))})

    with pytest.raises(ValueError, match="not a frame-code view"):
        item.frame_codes(AudioView.BICODEC)


def test_semantic_acoustic_validates_exact_fields_and_optional_alignment() -> None:
    semantic = torch.tensor([[1], [2], [3]])
    acoustic = torch.tensor([[4, 5], [6, 7]])
    item = AudioItem(
        views={
            AudioView.LONGCAT: {
                "semantic": semantic,
                "acoustic": acoustic,
            }
        }
    )

    value = item.semantic_acoustic()

    assert value["semantic"] is semantic
    assert value["acoustic"] is acoustic
    with pytest.raises(ValueError, match="align on frames"):
        item.semantic_acoustic(frame_aligned=True)


def test_semantic_acoustic_accepts_frame_aligned_codes() -> None:
    item = AudioItem(
        views={
            AudioView.LONGCAT: {
                "semantic": torch.tensor([[1], [2]]),
                "acoustic": torch.tensor([[3, 4], [5, 6]]),
            }
        }
    )

    value = item.semantic_acoustic(frame_aligned=True)

    assert value["semantic"].shape[0] == value["acoustic"].shape[0]


def test_semantic_acoustic_rejects_non_canonical_fields() -> None:
    item = AudioItem(
        views={
            AudioView.LONGCAT: {
                "semantic": torch.tensor([[1]]),
                "acoustic_codes": torch.tensor([[2]]),
            }
        }
    )

    with pytest.raises(ValueError, match="exactly 'semantic' and 'acoustic'"):
        item.semantic_acoustic()


def test_semantic_global_keeps_semantic_and_global_axes_independent() -> None:
    semantic = torch.tensor([[1], [2], [3]])
    global_codes = torch.tensor([[4], [5]])
    item = AudioItem(
        views={
            AudioView.BICODEC: {
                "semantic": semantic,
                "global": global_codes,
            }
        }
    )

    value = item.semantic_global()

    assert value["semantic"] is semantic
    assert value["global"] is global_codes


def test_semantic_global_requires_exact_fields() -> None:
    item = AudioItem(
        views={
            AudioView.BICODEC: {
                "semantic": torch.tensor([[1]]),
                "global": torch.tensor([[2]]),
                "acoustic": torch.tensor([[3]]),
            }
        }
    )

    with pytest.raises(ValueError, match="exactly 'semantic' and 'global'"):
        item.semantic_global()


def test_tokenizer_codes_resolves_flat_and_structured_variants() -> None:
    flat = torch.tensor([[1, 2]])
    structured = {
        "semantic": torch.tensor([[3]]),
        "acoustic": torch.tensor([[4, 5]]),
    }

    assert (
        AudioItem(views={AudioView.LONGCAT: flat}).tokenizer_codes(
            AudioView.LONGCAT
        )
        is flat
    )
    resolved = AudioItem(
        views={AudioView.LONGCAT: structured}
    ).tokenizer_codes(AudioView.LONGCAT, frame_aligned=True)
    assert not isinstance(resolved, torch.Tensor)
    assert resolved["semantic"] is structured["semantic"]
    assert resolved["acoustic"] is structured["acoustic"]


def test_tokenizer_codes_resolves_semantic_global_without_axis_alignment() -> None:
    structured = {
        "semantic": torch.tensor([[1], [2]]),
        "global": torch.tensor([[3]]),
    }

    resolved = AudioItem(views={AudioView.BICODEC: structured}).tokenizer_codes(
        AudioView.BICODEC
    )
    assert not isinstance(resolved, torch.Tensor)
    assert resolved["semantic"] is structured["semantic"]
    assert resolved["global"] is structured["global"]


@pytest.mark.parametrize("duration", [0, 1, 1.25])
def test_duration_returns_finite_non_negative_seconds(duration: int | float) -> None:
    item = AudioItem(meta={AudioMeta.DURATION: duration})

    assert item.duration() == float(duration)


@pytest.mark.parametrize("duration", [-1, float("nan"), float("inf"), 10**400])
def test_duration_rejects_invalid_number(duration: object) -> None:
    item = AudioItem(meta={AudioMeta.DURATION: duration})

    with pytest.raises(ValueError, match="finite and non-negative"):
        item.duration()


@pytest.mark.parametrize("duration", [True, "1.0", None])
def test_duration_rejects_non_number(duration: object) -> None:
    item = AudioItem(meta={AudioMeta.DURATION: duration})

    with pytest.raises(TypeError, match="must be a number"):
        item.duration()


def test_text_accessors_return_scalar_canonical_values() -> None:
    item = TextItem(
        views={TextView.TEXT: ""},
        meta={TextMeta.LANG: Lang.EN},
    )

    assert item.text() == ""
    assert item.language() is Lang.EN


def test_text_validation_is_lazy() -> None:
    item = TextItem(views={TextView.TEXT: ["not", "scalar"]})

    with pytest.raises(TypeError, match="TextView.TEXT must be a string"):
        item.text()


def test_language_rejects_collated_sequence() -> None:
    item = TextItem(meta={TextMeta.LANG: (Lang.EN, Lang.ZH)})

    with pytest.raises(TypeError, match="scalar Lang"):
        item.language()
