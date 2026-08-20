from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from anydataset import AnyDataset, Lang, Preset, Source
from anydataset.dataset.source import huggingface as hf_source
from anydataset.presets import UniST
from anydataset.types import (
    AudioItem,
    AudioView,
    Modality,
    Role,
    Sample,
    TextItem,
    TextMeta,
    TextView,
)


def _row() -> dict[str, Any]:
    return {
        "source_glm": [1, 2, 3],
        "target_glm": [4, 5],
        "source_bicodec": [11, 12],
        "target_bicodec": [13, 14, 15],
        "bicodec_global": [21, 22],
        "src_lang": "eng",
        "tgt_lang": "cmn",
        "transcription": "Hello.",
        "translation": "你好。",
    }


def _audio(sample: Sample, role: Role) -> AudioItem:
    return cast(AudioItem, sample[role, Modality.AUDIO])


def _text(sample: Sample, role: Role) -> TextItem:
    return cast(TextItem, sample[role, Modality.TEXT])


def test_default_spec_owns_distribution_and_split() -> None:
    spec = Preset.UNIST.spec(revision="revision-1")

    assert spec.source is Source.HF
    assert spec.path == "cmots/UniST"
    assert spec.split == "train"
    assert spec.load_options == {"revision": "revision-1"}


@pytest.mark.parametrize("split", ["validation", "test"])
def test_explicit_split_and_repository_are_preserved(split: str) -> None:
    spec = Preset.UNIST.spec(
        split=split,
        repository="example/unist",
        revision="revision-2",
    )

    assert spec.path == "example/unist"
    assert spec.split == split
    assert spec.load_options == {"revision": "revision-2"}


def test_canonical_row_contains_paired_audio_and_text_items() -> None:
    dataset = AnyDataset.preset(Preset.UNIST)
    dataset._dataset = [_row()]

    sample = dataset[0]

    assert set(sample) == {
        (Role.SOURCE, Modality.AUDIO),
        (Role.SOURCE, Modality.TEXT),
        (Role.TARGET, Modality.AUDIO),
        (Role.TARGET, Modality.TEXT),
    }
    assert _text(sample, Role.SOURCE).views == {TextView.TEXT: "Hello."}
    assert _text(sample, Role.SOURCE).meta == {TextMeta.LANG: Lang.EN}
    assert _text(sample, Role.TARGET).views == {TextView.TEXT: "你好。"}
    assert _text(sample, Role.TARGET).meta == {TextMeta.LANG: Lang.ZH}


def test_audio_tokens_are_long_column_vectors_for_each_role() -> None:
    dataset = UniST()
    dataset._dataset = [_row()]
    sample = dataset[0]

    source = _audio(sample, Role.SOURCE)
    target = _audio(sample, Role.TARGET)

    assert source.views[AudioView.GLM4].shape == (3, 1)
    assert target.views[AudioView.GLM4].shape == (2, 1)
    assert source.views[AudioView.GLM4].dtype is torch.long
    assert target.views[AudioView.GLM4].dtype is torch.long
    assert torch.equal(
        source.tokenizer_codes(AudioView.GLM4),
        torch.tensor([[1], [2], [3]], dtype=torch.long),
    )
    assert torch.equal(
        target.tokenizer_codes(AudioView.GLM4),
        torch.tensor([[4], [5]], dtype=torch.long),
    )


def test_bicodec_semantic_and_global_tokens_are_long_column_vectors() -> None:
    dataset = UniST()
    dataset._dataset = [_row()]
    sample = dataset[0]
    source = _audio(sample, Role.SOURCE)
    target = _audio(sample, Role.TARGET)

    source_codes = source.tokenizer_codes(AudioView.BICODEC)
    target_codes = target.tokenizer_codes(AudioView.BICODEC)

    assert source_codes["semantic"].shape == (2, 1)
    assert target_codes["semantic"].shape == (3, 1)
    assert source_codes["global"].shape == (2, 1)
    assert target_codes["global"].shape == (2, 1)
    assert source_codes["semantic"].dtype is torch.long
    assert source_codes["global"].dtype is torch.long
    assert torch.equal(
        source_codes["semantic"],
        torch.tensor([[11], [12]], dtype=torch.long),
    )
    assert torch.equal(
        target_codes["semantic"],
        torch.tensor([[13], [14], [15]], dtype=torch.long),
    )
    assert torch.equal(
        source_codes["global"],
        torch.tensor([[21], [22]], dtype=torch.long),
    )
    assert torch.equal(target_codes["global"], source_codes["global"])


def test_concrete_preset_is_map_style() -> None:
    assert isinstance(UniST(), AnyDataset)


def test_prepare_filters_rows_with_empty_target_bicodec(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    invalid = _row()
    invalid["target_bicodec"] = []
    missing = _row()
    missing["target_bicodec"] = None

    monkeypatch.setattr(
        hf_source,
        "_prepare_hf",
        lambda _spec, _cache: [_row(), invalid, missing],
    )
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path))
    dataset = UniST()

    assert len(dataset) == 1
    assert dataset[0][(Role.TARGET, Modality.TEXT)].views[TextView.TEXT] == "你好。"


@pytest.mark.parametrize("split", ["dev", "clean_test", "", 3])
def test_rejects_invalid_split(split: object) -> None:
    error = TypeError if not isinstance(split, str) else ValueError
    with pytest.raises(error, match="UniST split"):
        Preset.UNIST.spec(split=split)  # type: ignore[arg-type]


@pytest.mark.parametrize("revision", ["", " ", 3])
def test_rejects_invalid_revision(revision: object) -> None:
    error = TypeError if not isinstance(revision, str) else ValueError
    with pytest.raises(error, match="UniST revision"):
        Preset.UNIST.spec(revision=revision)


@pytest.mark.parametrize("repository", ["", " ", 3])
def test_rejects_invalid_repository(repository: object) -> None:
    error = TypeError if not isinstance(repository, str) else ValueError
    with pytest.raises(error, match="UniST repository"):
        Preset.UNIST.spec(repository=repository)


@pytest.mark.parametrize("option", ["config_name", "name"])
def test_rejects_reserved_huggingface_options(option: str) -> None:
    with pytest.raises(ValueError, match=f"reserve {option}"):
        Preset.UNIST.spec(**{option: "override"})


@pytest.mark.parametrize(
    ("field", "value", "error", "message"),
    [
        ("source_glm", [[1, 2]], ValueError, "one-dimensional"),
        ("source_glm", [1.5], TypeError, "integer token ids"),
        ("source_glm", [-1], ValueError, "non-negative"),
        ("source_glm", [1, 2], ValueError, "source_glm_len"),
        ("src_lang", "deu", ValueError, "src_lang"),
        ("src_lang", Lang.DE, ValueError, "src_lang"),
        ("transcription", 1, TypeError, "transcription"),
    ],
)
def test_rejects_invalid_row_fields(
    field: str,
    value: object,
    error: type[Exception],
    message: str,
) -> None:
    row = deepcopy(_row())
    row[field] = value
    if field == "source_glm":
        row["source_glm_len"] = 3

    dataset = UniST()
    dataset._dataset = [row]
    with pytest.raises(error, match=message):
        dataset[0]


def test_rejects_mismatched_explicit_token_length() -> None:
    row = _row()
    row["target_glm_len"] = 3
    dataset = UniST()
    dataset._dataset = [row]

    with pytest.raises(ValueError, match="target_glm length"):
        dataset[0]
