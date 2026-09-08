from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from os import PathLike, fspath
from typing import Any

from ..dataset.abc import AnyDataset
from ..permissions import WritePermissions
from ..rowmap import load_audio
from ..types import (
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
from ..types.item import AudioItem, Sample, Transforms


_DEFAULT_REPOSITORY = "yuekai/seed_tts"
_SPLIT_LANGUAGES: dict[str, Lang] = {
    "wenetspeech4tts": Lang.ZH,
    "test_zh": Lang.ZH,
    "test_en": Lang.EN,
    "test_hard": Lang.ZH,
}
_SPLITS = frozenset(_SPLIT_LANGUAGES)


class SeedTTS(AnyDataset):
    """Map the public Seed-TTS zero-shot evaluation rows to speech samples."""

    def __init__(
        self,
        split: str | None = None,
        *,
        repository: str = _DEFAULT_REPOSITORY,
        revision: str | None = None,
        trust_remote_code: bool = True,
        transforms: Transforms | None = None,
        cache_permissions: WritePermissions | None = None,
        **load_options: Any,
    ) -> None:
        dataset_spec = create_spec(
            split=split,
            repository=repository,
            revision=revision,
            trust_remote_code=trust_remote_code,
            **load_options,
        )
        super().__init__(
            spec=dataset_spec,
            parse_fn=partial(
                _parse_seed_tts_row,
                language=_SPLIT_LANGUAGES[dataset_spec.split or ""],
            ),
            transforms=transforms,
            cache_permissions=cache_permissions,
        )


def create_spec(
    split: str | None = None,
    *,
    repository: str = _DEFAULT_REPOSITORY,
    revision: str | None = None,
    trust_remote_code: bool = True,
    **load_options: Any,
) -> Spec:
    options = dict(load_options)
    for name in ("config_name", "name"):
        if name in options:
            raise ValueError(f"Seed-TTS load options reserve {name}.")
    if not isinstance(trust_remote_code, bool):
        raise TypeError("Seed-TTS trust_remote_code must be a boolean.")
    options["trust_remote_code"] = trust_remote_code
    if revision is not None:
        options["revision"] = _revision(revision)
    return Spec(
        source=Source.HF,
        path=_repository(repository),
        split=_split(split),
        load_options=options,
    )


def _parse_seed_tts_row(row: Mapping[str, Any], *, language: Lang) -> Sample:
    if not isinstance(row, Mapping):
        raise TypeError("Seed-TTS rows must be mappings.")

    prompt_text = _text(row, "prompt_text")
    target_text = _text(row, "target_text")
    prompt_audio = _audio(row, "prompt_audio")
    source_text = TextItem(
        views={TextView.TEXT: prompt_text},
        meta={TextMeta.LANG: language},
    )
    target_text_item = TextItem(
        views={TextView.TEXT: target_text},
        meta={TextMeta.LANG: language},
    )
    sample: dict[tuple[Role, Modality], Any] = {
        (Role.SOURCE, Modality.AUDIO): prompt_audio,
        (Role.SOURCE, Modality.TEXT): source_text,
        (Role.TARGET, Modality.TEXT): target_text_item,
    }
    if "target_audio" in row and row["target_audio"] is not None:
        sample[(Role.TARGET, Modality.AUDIO)] = _audio(row, "target_audio")
    return sample


def _audio(row: Mapping[str, Any], field: str) -> AudioItem:
    try:
        value = row[field]
    except KeyError as exc:
        raise KeyError(f"Seed-TTS rows require {field!r} audio.") from exc
    if isinstance(value, (str, PathLike)):
        if not value:
            raise ValueError(f"Seed-TTS {field} audio path must not be empty.")
        return AudioItem(views={AudioView.FILE: fspath(value)})
    if isinstance(value, Mapping):
        path = value.get("path")
        if value.get("array") is None and isinstance(path, (str, PathLike)):
            return AudioItem(views={AudioView.FILE: fspath(path)})
    try:
        return load_audio(row, {field: AudioView.WAVEFORM})
    except KeyError as exc:
        raise KeyError(f"Seed-TTS rows require {field!r} audio.") from exc


def _text(row: Mapping[str, Any], field: str) -> str:
    try:
        value = row[field]
    except KeyError as exc:
        raise KeyError(f"Seed-TTS rows require {field!r}.") from exc
    if not isinstance(value, str):
        raise TypeError(f"Seed-TTS {field} must be a string.")
    return value


def _split(value: str | None) -> str:
    resolved = "wenetspeech4tts" if value is None else value
    if not isinstance(resolved, str):
        raise TypeError("Seed-TTS split must be a string.")
    if resolved not in _SPLITS:
        valid = ", ".join(sorted(_SPLITS))
        raise ValueError(f"Seed-TTS split must be one of: {valid}.")
    return resolved


def _revision(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("Seed-TTS revision must be a string.")
    if not value or value.strip() != value:
        raise ValueError("Seed-TTS revision must be a non-empty string.")
    return value


def _repository(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("Seed-TTS repository must be a string.")
    if not value or value.strip() != value:
        raise ValueError("Seed-TTS repository must be a non-empty string.")
    return value
