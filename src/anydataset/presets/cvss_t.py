from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import Any

from ..dataset.abc import AnyDataset
from ..permissions import WritePermissions
from ..rowmap import audio_map, sample_from_row, text_map
from ..types import (
    AudioView,
    Lang,
    Modality,
    Role,
    Source,
    Spec,
    TextMeta,
    TextView,
)
from ..types.item import Transforms


_DEFAULT_REPOSITORY = "google/cvss"
_DEFAULT_SOURCE_LANGUAGE = "zh"
_SPLITS = frozenset({"train", "validation", "test"})
_LANGUAGES = frozenset(
    {
        "ar",
        "ca",
        "cy",
        "de",
        "es",
        "et",
        "fa",
        "fr",
        "id",
        "it",
        "ja",
        "lv",
        "mn",
        "nl",
        "pt",
        "ru",
        "sl",
        "sv",
        "ta",
        "tr",
        "zh",
    }
)
_LANGUAGE_ALIASES = {
    "zh-cn": "zh",
    "sv-se": "sv",
}

Languages = str | Sequence[str]


class CVSST(AnyDataset):
    """Map the target-side audio and text exposed by the CVSS-T dataset."""

    def __init__(
        self,
        split: str | None = None,
        *,
        source_lang: Lang | str | None = None,
        languages: Languages | None = None,
        repository: str = _DEFAULT_REPOSITORY,
        revision: str | None = None,
        transforms: Transforms | None = None,
        cache_permissions: WritePermissions | None = None,
        **load_options: Any,
    ) -> None:
        super().__init__(
            spec=create_spec(
                split=split,
                source_lang=source_lang,
                languages=languages,
                repository=repository,
                revision=revision,
                **load_options,
            ),
            parse_fn=partial(
                sample_from_row,
                items={
                    (Role.TARGET, Modality.AUDIO): audio_map(
                        {"audio": AudioView.WAVEFORM}
                    ),
                    (Role.TARGET, Modality.TEXT): text_map(
                        {"text": TextView.TEXT},
                        values={TextMeta.LANG: Lang.EN},
                    ),
                },
            ),
            transforms=transforms,
            cache_permissions=cache_permissions,
        )


def create_spec(
    split: str | None = None,
    *,
    source_lang: Lang | str | None = None,
    languages: Languages | None = None,
    repository: str = _DEFAULT_REPOSITORY,
    revision: str | None = None,
    **load_options: Any,
) -> Spec:
    options = dict(load_options)
    for name in ("config_name", "name"):
        if name in options:
            raise ValueError(f"CVSS-T load options reserve {name}.")
    options["config_name"] = "cvss_t"
    options["languages"] = _languages(source_lang, languages)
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
        raise TypeError("CVSS-T split must be a string.")
    if resolved not in _SPLITS:
        valid = ", ".join(sorted(_SPLITS))
        raise ValueError(f"CVSS-T split must be one of: {valid}.")
    return resolved


def _languages(
    source_lang: Lang | str | None,
    languages: Languages | None,
) -> tuple[str, ...]:
    if source_lang is not None and languages is not None:
        raise ValueError("CVSS-T accepts either source_lang or languages, not both.")
    if source_lang is not None:
        values: Languages = (
            source_lang.value if isinstance(source_lang, Lang) else source_lang,
        )
    elif languages is None:
        values = (_DEFAULT_SOURCE_LANGUAGE,)
    else:
        values = languages

    if isinstance(values, str):
        raw_values = (values,)
    elif isinstance(values, Sequence) and not isinstance(values, (bytes, bytearray)):
        raw_values = tuple(values)
    else:
        raise TypeError("CVSS-T languages must be a string or a sequence of strings.")

    resolved: list[str] = []
    for value in raw_values:
        if not isinstance(value, str):
            raise TypeError("CVSS-T languages must contain only strings.")
        token = value.strip().lower().replace("_", "-")
        if not token:
            raise ValueError("CVSS-T languages must not contain empty strings.")
        token = _LANGUAGE_ALIASES.get(token, token)
        if token not in _LANGUAGES:
            valid = ", ".join(sorted(_LANGUAGES))
            raise ValueError(
                f"unsupported CVSS-T source language {token!r}; valid: {valid}."
            )
        if token in resolved:
            raise ValueError(f"Duplicate CVSS-T source language: {token!r}.")
        resolved.append(token)
    if not resolved:
        raise ValueError("CVSS-T languages must not be empty.")
    return tuple(resolved)


def _revision(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("CVSS-T revision must be a string.")
    if not value or value.strip() != value:
        raise ValueError("CVSS-T revision must be a non-empty string.")
    return value


def _repository(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("CVSS-T repository must be a string.")
    if not value or value.strip() != value:
        raise ValueError("CVSS-T repository must be a non-empty string.")
    return value
