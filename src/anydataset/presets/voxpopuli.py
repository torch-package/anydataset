from __future__ import annotations

from functools import partial
from typing import Any

from ..dataset.abc import AnyDataset
from ..permissions import WritePermissions
from ..types import Lang, Source, Spec, remap_lang
from ..types.item import Transforms
from ._speech import (
    reject_options,
    repository as _repository,
    revision as _revision,
    speech_sample,
    split as _split,
)


_DATASET = "VoxPopuli"
_DEFAULT_REPOSITORY = "facebook/voxpopuli"
_LANGUAGES = frozenset(
    {
        "bg",
        "cs",
        "da",
        "de",
        "en",
        "es",
        "et",
        "fi",
        "fr",
        "hr",
        "hu",
        "it",
        "nl",
        "pl",
        "pt",
        "ro",
        "sk",
        "sl",
        "sv",
    }
)
_SPLITS = frozenset({"train", "validation", "test"})


class VoxPopuli(AnyDataset):
    """Map VoxPopuli ASR rows to canonical speech samples."""

    def __init__(
        self,
        split: str | None = None,
        *,
        language: Lang | str = Lang.EN,
        repository: str = _DEFAULT_REPOSITORY,
        revision: str | None = None,
        transforms: Transforms | None = None,
        cache_permissions: WritePermissions | None = None,
        **load_options: Any,
    ) -> None:
        canonical_language, _config_name = _language(language)
        super().__init__(
            spec=create_spec(
                split=split,
                language=language,
                repository=repository,
                revision=revision,
                **load_options,
            ),
            parse_fn=partial(
                speech_sample,
                dataset=_DATASET,
                audio_fields=("audio", "speech"),
                file_fields=("audio_path", "path"),
                text_fields=(
                    "normalized_text",
                    "raw_text",
                    "text",
                    "sentence",
                    "transcription",
                ),
                language=canonical_language,
                speaker_fields=("speaker_id", "speaker"),
                label_fields=("audio_id", "gender", "accent", "is_gold_transcript"),
            ),
            transforms=transforms,
            cache_permissions=cache_permissions,
        )


def create_spec(
    split: str | None = None,
    *,
    language: Lang | str = Lang.EN,
    repository: str = _DEFAULT_REPOSITORY,
    revision: str | None = None,
    **load_options: Any,
) -> Spec:
    _canonical_language, config_name = _language(language)
    options = dict(load_options)
    reject_options(options, {"config_name", "name"}, _DATASET)
    options["config_name"] = config_name
    if revision is not None:
        options["revision"] = _revision(revision, dataset=_DATASET)
    return Spec(
        source=Source.HF,
        path=_repository(repository, dataset=_DATASET),
        split=_split(split, default="train", dataset=_DATASET, valid=_SPLITS),
        load_options=options,
    )


def _language(value: Lang | str) -> tuple[Lang, str]:
    canonical = remap_lang(value)
    token = canonical.value
    if token not in _LANGUAGES:
        choices = ", ".join(sorted(_LANGUAGES))
        raise ValueError(f"{_DATASET} language must be one of: {choices}.")
    return canonical, token
