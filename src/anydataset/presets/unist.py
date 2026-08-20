from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from ..dataset.abc import AnyDataset
from ..permissions import WritePermissions
from ..types import (
    AudioItem,
    AudioView,
    Lang,
    Modality,
    Role,
    Source,
    Spec,
    TextItem,
    TextMeta,
    TextView,
)
from ..types.item import Sample, Transforms


_DEFAULT_REPOSITORY = "cmots/UniST"
_SPLITS = frozenset({"train", "validation", "test"})
_LANGUAGES = {"eng": Lang.EN, "cmn": Lang.ZH}


class UniST(AnyDataset):
    """Map UniST codec-token rows to paired source and target samples."""

    def __init__(
        self,
        split: str | None = None,
        *,
        repository: str = _DEFAULT_REPOSITORY,
        revision: str | None = None,
        transforms: Transforms | None = None,
        cache_permissions: WritePermissions | None = None,
        **load_options: Any,
    ) -> None:
        super().__init__(
            spec=create_spec(
                split=split,
                repository=repository,
                revision=revision,
                **load_options,
            ),
            parse_fn=_parse_unist_row,
            transforms=transforms,
            cache_permissions=cache_permissions,
        )

    def prepare(self) -> Any:
        """Prepare the source and remove rows with empty target BiCodec codes."""

        if self._dataset is not None:
            return self._dataset
        dataset = super().prepare()
        self._dataset = _filter_empty_target_bicodec(dataset)
        return self._dataset


def create_spec(
    split: str | None = None,
    *,
    repository: str = _DEFAULT_REPOSITORY,
    revision: str | None = None,
    **load_options: Any,
) -> Spec:
    options = dict(load_options)
    for name in ("config_name", "name"):
        if name in options:
            raise ValueError(f"UniST load options reserve {name}.")
    if revision is not None:
        options["revision"] = _revision(revision)
    return Spec(
        source=Source.HF,
        path=_repository(repository),
        split=_split(split),
        load_options=options,
    )


def _split(value: str | None) -> str:
    resolved = "train" if value is None else value
    if not isinstance(resolved, str):
        raise TypeError("UniST split must be a string.")
    if resolved not in _SPLITS:
        valid = ", ".join(sorted(_SPLITS))
        raise ValueError(f"UniST split must be one of: {valid}.")
    return resolved


def _parse_unist_row(row: Mapping[str, Any]) -> Sample:
    if not isinstance(row, Mapping):
        raise TypeError("UniST rows must be mappings.")

    source_glm = _codes(row, "source_glm")
    target_glm = _codes(row, "target_glm")
    source_bicodec = _codes(row, "source_bicodec")
    target_bicodec = _codes(row, "target_bicodec")
    global_codes = _codes(row, "bicodec_global")

    source_lang = _language("src_lang", row.get("src_lang"))
    target_lang = _language("tgt_lang", row.get("tgt_lang"))
    source_text = _text(row, "transcription")
    target_text = _text(row, "translation")

    return {
        (Role.SOURCE, Modality.AUDIO): _audio_item(
            glm=source_glm,
            semantic=source_bicodec,
            global_codes=global_codes,
        ),
        (Role.SOURCE, Modality.TEXT): TextItem(
            views={TextView.TEXT: source_text},
            meta={TextMeta.LANG: source_lang},
        ),
        (Role.TARGET, Modality.AUDIO): _audio_item(
            glm=target_glm,
            semantic=target_bicodec,
            global_codes=global_codes,
        ),
        (Role.TARGET, Modality.TEXT): TextItem(
            views={TextView.TEXT: target_text},
            meta={TextMeta.LANG: target_lang},
        ),
    }


def _filter_empty_target_bicodec(dataset: Any) -> Any:
    """Drop null/empty ``target_bicodec`` rows before canonical parsing."""

    filter_method = getattr(dataset, "filter", None)
    if callable(filter_method):
        # HuggingFace Dataset.filter creates a fingerprinted Arrow view and
        # reuses it on later opens without modifying the source cache.
        return filter_method(
            _has_target_bicodec,
            desc="filter empty UniST target_bicodec",
        )
    if isinstance(dataset, Sequence) and not isinstance(
        dataset, (str, bytes, bytearray)
    ):
        return [row for row in dataset if _has_target_bicodec(row)]
    raise TypeError("UniST source must provide a filterable map-style dataset.")


def _has_target_bicodec(row: Any) -> bool:
    if not isinstance(row, Mapping):
        return True
    value = row.get("target_bicodec")
    if value is None:
        return False
    try:
        return len(value) > 0
    except TypeError:
        # Preserve malformed non-sequence values for the canonical parser to
        # report with its normal field-specific error.
        return True


def _audio_item(
    *,
    glm: torch.Tensor,
    semantic: torch.Tensor,
    global_codes: torch.Tensor,
) -> AudioItem:
    return AudioItem(
        views={
            AudioView.GLM4: glm,
            AudioView.BICODEC: {
                "semantic": semantic,
                "global": global_codes,
            },
        }
    )


def _codes(row: Mapping[str, Any], name: str) -> torch.Tensor:
    value = row.get(name)
    tensor: torch.Tensor
    if isinstance(value, torch.Tensor):
        tensor = value
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        try:
            tensor = torch.as_tensor(value)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise TypeError(
                f"UniST {name} must be a one-dimensional integer sequence."
            ) from exc
    else:
        raise TypeError(f"UniST {name} must be a one-dimensional integer sequence.")

    if tensor.ndim != 1:
        raise ValueError(f"UniST {name} must be one-dimensional.")
    if tensor.numel() == 0:
        raise ValueError(f"UniST {name} must not be empty.")
    if tensor.dtype == torch.bool or tensor.is_floating_point() or tensor.is_complex():
        raise TypeError(f"UniST {name} must contain integer token ids.")
    if bool((tensor < 0).any().item()):
        raise ValueError(f"UniST {name} must contain non-negative token ids.")

    length_name = f"{name}_len"
    expected_length = row.get(length_name)
    if expected_length is not None:
        if isinstance(expected_length, bool) or not isinstance(expected_length, int):
            raise TypeError(f"UniST {length_name} must be an integer.")
        if expected_length != tensor.shape[0]:
            raise ValueError(
                f"UniST {name} length does not match {length_name}: "
                f"{tensor.shape[0]} != {expected_length}."
            )
    return tensor.to(dtype=torch.long).reshape(-1, 1)


def _language(name: str, value: Any) -> Lang:
    if isinstance(value, Lang):
        if value not in _LANGUAGES.values():
            raise ValueError(f"UniST {name} must be 'eng' or 'cmn'.")
        return value
    if not isinstance(value, str):
        raise TypeError(f"UniST {name} must be 'eng' or 'cmn'.")
    try:
        return _LANGUAGES[value.strip().lower()]
    except KeyError as exc:
        raise ValueError(
            f"UniST {name} must be 'eng' or 'cmn', got {value!r}."
        ) from exc


def _text(row: Mapping[str, Any], name: str) -> str:
    value = row.get(name)
    if not isinstance(value, str):
        raise TypeError(f"UniST {name} must be a string.")
    return value


def _revision(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("UniST revision must be a string.")
    if not value or value.strip() != value:
        raise ValueError("UniST revision must be a non-empty string.")
    return value


def _repository(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("UniST repository must be a string.")
    if not value or value.strip() != value:
        raise ValueError("UniST repository must be a non-empty string.")
    return value
