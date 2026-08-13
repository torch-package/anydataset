from __future__ import annotations

import json
import pickle
from enum import StrEnum

import pytest

from anydataset.dataset import FieldGroup
from anydataset.quality import (
    QualityLabel,
    RejectDisposition,
    ReviewAuthority,
    TextFinding,
    TranslationFinding,
)
from anydataset.types import AudioView, Lang, Modality, Preset, Role, Source


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (Source.HF_FILES, "hf-files"),
        (Preset.LIBRITTS, "libritts"),
        (Lang.ZH, "zh"),
        (AudioView.WAVEFORM, "waveform"),
        (Role.SOURCE, "source"),
        (Modality.TEXT, "text"),
        (FieldGroup.VIEWS, "views"),
        (QualityLabel.ACCEPT, "accept"),
        (RejectDisposition.FINAL, "final"),
        (ReviewAuthority.ACCEPT_OR_REVIEW, "accept_or_review"),
        (TextFinding.INVALID_TEXT, "invalid_text"),
        (TranslationFinding.INVALID_PAIR_TEXT, "invalid_pair_text"),
    ],
)
def test_public_string_enums_keep_stdlib_runtime_contract(
    value: object,
    expected: str,
) -> None:
    assert isinstance(value, StrEnum)
    assert type(value).__mro__[1] is StrEnum
    assert value.value == expected
    assert str(value) == expected
    assert format(value) == expected
    assert json.dumps(value) == f'"{expected}"'
    assert pickle.loads(pickle.dumps(value)) is value
