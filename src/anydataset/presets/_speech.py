from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from numbers import Real
from os import PathLike, fspath
from typing import Any

from ..rowmap import load_audio
from ..types import (
    AudioItem,
    AudioMeta,
    AudioView,
    Lang,
    Modality,
    Role,
    TextItem,
    TextMeta,
    TextView,
    remap_lang,
)
from ..types.item import Sample

FieldPath = str | tuple[str, ...]
Language = Lang | str


def repository(value: str, *, dataset: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{dataset} repository must be a string.")
    if not value or value.strip() != value:
        raise ValueError(f"{dataset} repository must be a non-empty string.")
    return value


def revision(value: str, *, dataset: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{dataset} revision must be a string.")
    if not value or value.strip() != value:
        raise ValueError(f"{dataset} revision must be a non-empty string.")
    return value


def split(
    value: str | None,
    *,
    default: str,
    dataset: str,
    valid: Collection[str] | None = None,
) -> str:
    resolved = default if value is None else value
    if not isinstance(resolved, str):
        raise TypeError(f"{dataset} split must be a string.")
    if not resolved or resolved.strip() != resolved:
        raise ValueError(f"{dataset} split must be a non-empty string.")
    if valid is not None and resolved not in valid:
        choices = ", ".join(sorted(valid))
        raise ValueError(f"{dataset} split must be one of: {choices}.")
    return resolved


def bool_option(value: bool, *, dataset: str, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{dataset} {name} must be a boolean.")
    return value


def reject_options(
    options: Mapping[str, Any],
    names: Collection[str],
    dataset: str,
) -> None:
    for name in names:
        if name in options:
            raise ValueError(f"{dataset} load options reserve {name}.")


def speech_sample(
    row: Mapping[str, Any],
    *,
    dataset: str,
    audio_fields: Sequence[FieldPath] = ("audio",),
    file_fields: Sequence[FieldPath] = (),
    text_fields: Sequence[FieldPath] = ("text",),
    language: Language,
    speaker_fields: Sequence[FieldPath] = (),
    duration_fields: Sequence[FieldPath] = (),
    label_fields: Sequence[FieldPath] = (),
) -> Sample:
    """Map one raw row to a canonical speech sample."""

    if not isinstance(row, Mapping):
        raise TypeError(f"{dataset} rows must be mappings.")
    audio = audio_item(
        row,
        dataset=dataset,
        audio_fields=audio_fields,
        file_fields=file_fields,
        speaker_fields=speaker_fields,
        duration_fields=duration_fields,
        label_fields=label_fields,
    )
    text = text_item(
        row,
        dataset=dataset,
        text_fields=text_fields,
        language=language,
    )
    return {
        (Role.DEFAULT, Modality.AUDIO): audio,
        (Role.DEFAULT, Modality.TEXT): text,
    }


def audio_item(
    row: Mapping[str, Any],
    *,
    dataset: str,
    audio_fields: Sequence[FieldPath] = ("audio",),
    file_fields: Sequence[FieldPath] = (),
    speaker_fields: Sequence[FieldPath] = (),
    duration_fields: Sequence[FieldPath] = (),
    label_fields: Sequence[FieldPath] = (),
) -> AudioItem:
    if not isinstance(row, Mapping):
        raise TypeError(f"{dataset} rows must be mappings.")

    metadata = audio_metadata(
        row,
        speaker_fields=speaker_fields,
        label_fields=label_fields,
    )
    for field in audio_fields:
        try:
            value = field_value(row, field)
        except KeyError:
            continue
        if value is None:
            continue
        item = add_audio_metadata(_audio_from_value(value), metadata)
        return add_optional_duration(
            item,
            optional_duration(row, duration_fields, dataset=dataset),
        )

    for field in file_fields:
        try:
            value = field_value(row, field)
        except KeyError:
            continue
        path = file_path(value)
        if path is not None:
            item = add_audio_metadata(AudioItem(views={AudioView.FILE: path}), metadata)
            return add_optional_duration(
                item,
                optional_duration(row, duration_fields, dataset=dataset),
            )

    expected = ", ".join(field_name(field) for field in (*audio_fields, *file_fields))
    raise KeyError(f"{dataset} rows require one audio field: {expected}.")


def text_item(
    row: Mapping[str, Any],
    *,
    dataset: str,
    text_fields: Sequence[FieldPath] = ("text",),
    language: Language,
) -> TextItem:
    if not isinstance(row, Mapping):
        raise TypeError(f"{dataset} rows must be mappings.")

    text = optional_text(row, text_fields, dataset=dataset)
    if text is None:
        expected = ", ".join(field_name(field) for field in text_fields)
        raise KeyError(f"{dataset} rows require one text field: {expected}.")
    return TextItem(
        views={TextView.TEXT: text},
        meta={TextMeta.LANG: remap_lang(language)},
    )


def optional_text(
    row: Mapping[str, Any],
    fields: Sequence[FieldPath],
    *,
    dataset: str,
) -> str | None:
    for field in fields:
        try:
            value = field_value(row, field)
        except KeyError:
            continue
        if value is None:
            continue
        if not isinstance(value, str):
            raise TypeError(f"{dataset} {field_name(field)} must be a string.")
        if value == "":
            raise ValueError(f"{dataset} {field_name(field)} must not be empty.")
        return value
    return None


def optional_duration(
    row: Mapping[str, Any],
    fields: Sequence[FieldPath],
    *,
    dataset: str,
) -> float | None:
    for field in fields:
        try:
            value = field_value(row, field)
        except KeyError:
            continue
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{dataset} {field_name(field)} must be a number.")
        duration = float(value)
        if not math.isfinite(duration) or duration <= 0.0:
            raise ValueError(
                f"{dataset} {field_name(field)} must be finite and positive."
            )
        return duration
    return None


def audio_metadata(
    row: Mapping[str, Any],
    *,
    speaker_fields: Sequence[FieldPath] = (),
    label_fields: Sequence[FieldPath] = (),
) -> Mapping[AudioMeta, Any]:
    meta: dict[AudioMeta, Any] = {}
    speaker = optional_metadata_text(row, speaker_fields)
    if speaker is not None:
        meta[AudioMeta.SPEAKER_ID] = speaker

    labels: dict[str, Any] = {}
    for field in label_fields:
        try:
            value = field_value(row, field)
        except KeyError:
            continue
        if value is not None:
            labels[field_name(field)] = value
    if labels:
        meta[AudioMeta.LABELS] = labels
    return meta


def add_optional_duration(item: AudioItem, duration: float | None) -> AudioItem:
    if duration is None or AudioMeta.DURATION in item.meta:
        return item
    return add_audio_metadata(item, {AudioMeta.DURATION: duration})


def optional_metadata_text(
    row: Mapping[str, Any],
    fields: Sequence[FieldPath],
) -> str | None:
    for field in fields:
        try:
            value = field_value(row, field)
        except KeyError:
            continue
        if value is None or value == "":
            continue
        if isinstance(value, (str, int)):
            return str(value)
        raise TypeError(f"{field_name(field)} must be a string or integer.")
    return None


def add_audio_metadata(item: AudioItem, metadata: Mapping[AudioMeta, Any]) -> AudioItem:
    if not metadata:
        return item
    merged = dict(item.meta)
    for key, value in metadata.items():
        if key in merged:
            raise ValueError(f"Duplicate audio metadata target: {key!r}.")
        merged[key] = value
    return AudioItem(views=item.views, meta=merged)


def field_value(row: Mapping[str, Any], field: FieldPath) -> Any:
    if isinstance(field, str):
        try:
            return row[field]
        except KeyError as exc:
            raise KeyError(field) from exc
    if not field:
        raise ValueError("field path must not be empty.")

    value: Any = row
    for key in field:
        if not isinstance(value, Mapping):
            raise TypeError(f"{field_name(field)} traverses a non-mapping value.")
        try:
            value = value[key]
        except KeyError as exc:
            raise KeyError(field_name(field)) from exc
    return value


def field_name(field: FieldPath) -> str:
    if isinstance(field, str):
        return field
    return ".".join(field)


def file_path(value: Any) -> str | None:
    if isinstance(value, (str, PathLike)):
        path = fspath(value)
        if not path:
            raise ValueError("audio file path must not be empty.")
        return path
    if isinstance(value, Mapping):
        path = value.get("path")
        if value.get("array") is None and isinstance(path, (str, PathLike)):
            resolved = fspath(path)
            if not resolved:
                raise ValueError("audio file path must not be empty.")
            return resolved
    return None


def _audio_from_value(value: Any) -> AudioItem:
    path = file_path(value)
    if path is not None:
        return AudioItem(views={AudioView.FILE: path})
    return load_audio({"audio": value}, {"audio": AudioView.WAVEFORM})
