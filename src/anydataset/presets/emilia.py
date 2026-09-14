from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any

from ..dataset.abc import AnyDataset, IterableAnyDataset
from ..permissions import WritePermissions
from ..rowmap import load_audio
from ..types import (
    AudioItem,
    AudioMeta,
    AudioView,
    Lang,
    Modality,
    Role,
    Source,
    Spec,
    TextItem,
    TextMeta,
    TextView,
    remap_lang,
)
from ..types.item import Sample, Transforms


_DEFAULT_REPOSITORY = "amphion/Emilia-Dataset"
_LANGUAGES = frozenset({Lang.DE, Lang.EN, Lang.FR, Lang.JA, Lang.KO, Lang.ZH})
_EDITIONS = {
    "all": ("Emilia", "Emilia-YODAS"),
    "emilia": ("Emilia",),
    "emilia-yodas": ("Emilia-YODAS",),
}

Language = Lang | str
Languages = Language | Sequence[Language]


class Emilia(AnyDataset):
    """Map official Emilia WebDataset rows to canonical speech samples."""

    def __init__(
        self,
        split: str | None = None,
        *,
        language: Language | None = None,
        languages: Languages | None = None,
        subset: str = "all",
        repository: str = _DEFAULT_REPOSITORY,
        revision: str | None = None,
        transforms: Transforms | None = None,
        cache_permissions: WritePermissions | None = None,
        **load_options: Any,
    ) -> None:
        super().__init__(
            spec=create_spec(
                split=split,
                language=language,
                languages=languages,
                subset=subset,
                repository=repository,
                revision=revision,
                **load_options,
            ),
            parse_fn=_parse_emilia_row,
            transforms=transforms,
            cache_permissions=cache_permissions,
        )

    def streaming(self) -> IterableAnyDataset:
        """Return an iterable Emilia view backed by HF streaming mode.

        The default :class:`Emilia` instance remains map-style for backwards
        compatibility.  This explicit opt-in preserves the same physical
        source selection, parser and transforms while asking Hugging Face to
        iterate shards lazily.
        """

        options = dict(self.spec.load_options)
        options["streaming"] = True
        return IterableAnyDataset(
            Spec(
                source=Source.HF,
                path=self.spec.path,
                split=self.spec.split,
                version=self.spec.version,
                load_options=options,
            ),
            parse_fn=_parse_emilia_row,
            transforms=self.transforms,
            cache_permissions=self.cache_permissions,
        )


def create_spec(
    split: str | None = None,
    *,
    language: Language | None = None,
    languages: Languages | None = None,
    subset: str = "all",
    repository: str = _DEFAULT_REPOSITORY,
    revision: str | None = None,
    **load_options: Any,
) -> Spec:
    options = dict(load_options)
    for name in ("config_name", "name"):
        if name in options:
            raise ValueError(f"Emilia load options reserve {name}.")
    resolved_split = _split(split)
    edition_paths = _subset(subset)
    selected_languages = _languages(language, languages)
    if (
        selected_languages or edition_paths != _EDITIONS["all"]
    ) and "data_files" in options:
        raise ValueError("Emilia language/subset selection conflicts with data_files.")
    if selected_languages or edition_paths != _EDITIONS["all"]:
        options["data_files"] = {
            resolved_split: _data_file_patterns(edition_paths, selected_languages)
        }
    if revision is not None:
        options["revision"] = _revision(revision)
    return Spec(
        source=Source.HF,
        path=_repository(repository),
        split=resolved_split,
        load_options=options,
    )


def _parse_emilia_row(row: Mapping[str, Any]) -> Sample:
    if not isinstance(row, Mapping):
        raise TypeError("Emilia rows must be mappings.")
    metadata = row.get("json")
    if not isinstance(metadata, Mapping):
        raise TypeError("Emilia json metadata must be a mapping.")
    if "mp3" not in row:
        raise KeyError("Emilia rows require an mp3 field.")

    decoded_audio = load_audio(row, {"mp3": AudioView.WAVEFORM})
    audio = AudioItem(
        views=decoded_audio.views,
        meta={
            AudioMeta.DURATION: _duration(_field(metadata, "duration")),
            AudioMeta.SPEAKER_ID: _string(metadata, "speaker"),
        },
    )
    text = TextItem(
        views={TextView.TEXT: _string(metadata, "text")},
        meta={TextMeta.LANG: _language(_field(metadata, "language"))},
    )
    return {
        (Role.DEFAULT, Modality.AUDIO): audio,
        (Role.DEFAULT, Modality.TEXT): text,
    }


def _field(metadata: Mapping[str, Any], name: str) -> Any:
    try:
        return metadata[name]
    except KeyError as exc:
        raise KeyError(f"Emilia json metadata requires {name!r}.") from exc


def _string(metadata: Mapping[str, Any], name: str) -> str:
    value = _field(metadata, name)
    if not isinstance(value, str):
        raise TypeError(f"Emilia json {name} must be a string.")
    if not value:
        raise ValueError(f"Emilia json {name} must not be empty.")
    return value


def _duration(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("Emilia json duration must be a number.")
    try:
        duration = float(value)
    except OverflowError as exc:
        raise ValueError("Emilia json duration must be finite and positive.") from exc
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError("Emilia json duration must be finite and positive.")
    return duration


def _language(value: Any) -> Lang:
    try:
        language = remap_lang(value)
    except TypeError as exc:
        raise TypeError(f"Emilia json language is invalid: {value!r}.") from exc
    except ValueError as exc:
        raise ValueError(f"Emilia json language is invalid: {value!r}.") from exc
    if language not in _LANGUAGES:
        valid = ", ".join(sorted(item.value for item in _LANGUAGES))
        raise ValueError(
            f"unsupported Emilia language {language.value!r}; valid: {valid}."
        )
    return language


def _languages(
    language: Language | None,
    languages: Languages | None,
) -> tuple[str, ...]:
    if language is not None and languages is not None:
        raise ValueError("Emilia accepts either language or languages, not both.")
    selected: Languages | None = language if language is not None else languages
    if selected is None:
        return ()
    if isinstance(selected, (Lang, str)):
        values: Sequence[Language] = (selected,)
    elif isinstance(selected, Sequence):
        values = selected
    else:
        raise TypeError("Emilia languages must be a language or a sequence.")

    resolved: list[str] = []
    for value in values:
        code = _language(value).value
        if code in resolved:
            raise ValueError(f"Duplicate Emilia language: {code!r}.")
        resolved.append(code)
    if not resolved:
        raise ValueError("Emilia languages must not be empty.")
    return tuple(resolved)


def _subset(value: str) -> tuple[str, ...]:
    if not isinstance(value, str):
        raise TypeError("Emilia subset must be a string.")
    normalized = value.strip().lower().replace("_", "-")
    if normalized == "yodas":
        normalized = "emilia-yodas"
    try:
        return _EDITIONS[normalized]
    except KeyError as exc:
        valid = ", ".join(sorted(_EDITIONS))
        raise ValueError(f"Emilia subset must be one of: {valid}.") from exc


def _data_file_patterns(
    editions: tuple[str, ...],
    languages: tuple[str, ...],
) -> tuple[str, ...]:
    if languages:
        return tuple(
            f"{edition}/{language.upper()}/*.tar"
            for edition in editions
            for language in languages
        )
    return tuple(f"{edition}/**/*.tar" for edition in editions)


def _split(value: str | None) -> str:
    resolved = "train" if value is None else value
    if not isinstance(resolved, str):
        raise TypeError("Emilia split must be a string.")
    if not resolved or resolved.strip() != resolved:
        raise ValueError("Emilia split must be a non-empty string.")
    return resolved


def _revision(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("Emilia revision must be a string.")
    if not value or value.strip() != value:
        raise ValueError("Emilia revision must be a non-empty string.")
    return value


def _repository(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("Emilia repository must be a string.")
    if not value or value.strip() != value:
        raise ValueError("Emilia repository must be a non-empty string.")
    return value
