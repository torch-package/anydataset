from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any, Literal
from urllib.parse import quote

from ..dataset.abc import AnyDataset
from ..permissions import WritePermissions
from ..types import Modality, Role, Source, Spec
from ..types.item import Transforms
from ._speech import (
    audio_item,
    reject_options,
    repository as _repository,
    revision as _revision,
    split as _split,
)


_DATASET = "YODAS"
_DEFAULT_REPOSITORY = "espnet/yodas"
_SPLITS = frozenset({"train"})
_CAPTIONS = frozenset({"all", "manual", "automatic"})
_LANGUAGE_PATTERN = re.compile(r"^[a-z]{2,3}$")
_SHARD_PATTERN = re.compile(r"^[a-z]{2,3}[0-9]{3}$")

Caption = Literal["all", "manual", "automatic"]
Subset = str | Sequence[str]


class YODAS(AnyDataset):
    """Map YODAS WebDataset audio shards to canonical audio samples.

    YODAS contains about 369,510 hours across 149 languages.  The public
    repository stores WebDataset audio archives under ``data/<subset>/audio``;
    this preset uses the generic ``webdataset`` builder rather than the
    deprecated YODAS loading script.  It intentionally exposes audio only:
    acoustic pretraining does not require captions, while CTC callers should
    join the separately published text sidecars with an explicit inventory.

    ``subset`` may be ``"all"``, ``"manual"``, ``"automatic"``, one explicit
    shard such as ``"en000"``, or a sequence of explicit shard names.  Use
    ``language``/``languages`` with ``caption`` to select all matching shards
    without enumerating the inventory in application code.
    """

    def __init__(
        self,
        split: str | None = None,
        *,
        language: str | None = None,
        languages: Sequence[str] | None = None,
        subset: Subset = "all",
        caption: Caption = "all",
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
                caption=caption,
                repository=repository,
                revision=revision,
                **load_options,
            ),
            parse_fn=partial(_parse_yodas_row, dataset=_DATASET),
            transforms=transforms,
            cache_permissions=cache_permissions,
        )


def create_spec(
    split: str | None = None,
    *,
    language: str | None = None,
    languages: Sequence[str] | None = None,
    subset: Subset = "all",
    caption: Caption = "all",
    repository: str = _DEFAULT_REPOSITORY,
    revision: str | None = None,
    **load_options: Any,
) -> Spec:
    options = dict(load_options)
    reject_options(options, {"config_name", "name", "data_files"}, _DATASET)
    resolved_split = _split(split, default="train", dataset=_DATASET, valid=_SPLITS)
    resolved_caption = _caption(caption)
    patterns = _patterns(
        repository=_repository(repository, dataset=_DATASET),
        revision=None if revision is None else _revision(revision, dataset=_DATASET),
        language=language,
        languages=languages,
        subset=subset,
        caption=resolved_caption,
    )
    options["data_files"] = {resolved_split: patterns}
    if revision is not None:
        options["revision"] = _revision(revision, dataset=_DATASET)
    return Spec(
        source=Source.HF,
        path="webdataset",
        split=resolved_split,
        load_options=options,
    )


def _parse_yodas_row(row: Any, *, dataset: str) -> dict[tuple[Role, Modality], Any]:
    """Map a WebDataset row while retaining stable archive labels."""

    if not isinstance(row, Mapping):
        raise TypeError(f"{dataset} rows must be mappings.")
    stable_row = dict(row)
    if "__key__" in row:
        stable_row["yodas_key"] = row["__key__"]
    if "__url__" in row:
        archive = _archive_label(row["__url__"])
        if archive is not None:
            stable_row["yodas_archive"] = archive
    audio = audio_item(
        stable_row,
        dataset=dataset,
        audio_fields=("wav", "audio"),
        file_fields=("wav_path", "audio_path"),
        label_fields=("yodas_key", "yodas_archive"),
    )
    return {(Role.DEFAULT, Modality.AUDIO): audio}


def _archive_label(value: Any) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    marker = "/data/"
    if marker in value:
        return f"data/{value.split(marker, 1)[1]}"
    if value.startswith("data/"):
        return value
    return value.rsplit("/", 1)[-1]


def _patterns(
    *,
    repository: str,
    revision: str | None,
    language: str | None,
    languages: Sequence[str] | None,
    subset: Subset,
    caption: Caption,
) -> tuple[str, ...]:
    selected_languages = _languages(language, languages)
    subset_mode = _subset_mode(subset)
    if subset_mode != "all":
        if caption != "all" and caption != subset_mode:
            raise ValueError("YODAS subset and caption selections conflict.")
        caption = subset_mode  # type: ignore[assignment]
    explicit_subsets = _subsets(subset)
    if explicit_subsets is not None:
        if selected_languages:
            raise ValueError("YODAS subset selection conflicts with language(s).")
        if caption != "all":
            raise ValueError("YODAS explicit subset selection conflicts with caption.")
        selectors = explicit_subsets
    else:
        suffix = _caption_glob(caption)
        if selected_languages:
            selectors = tuple(f"{prefix}{suffix}" for prefix in selected_languages)
        else:
            selectors = (suffix if suffix == "*" else f"*{suffix}",)

    root = f"hf://datasets/{quote(repository, safe='/')}"
    if revision is not None:
        root += f"@{quote(revision, safe='')}"
    return tuple(f"{root}/data/{selector}/audio/*.tar.gz" for selector in selectors)


def _subset_mode(value: Subset) -> Caption:
    if not isinstance(value, str):
        return "all"
    normalized = value.strip().lower()
    if normalized not in _CAPTIONS:
        return "all"
    return normalized  # type: ignore[return-value]


def _languages(
    language: str | None,
    languages: Sequence[str] | None,
) -> tuple[str, ...]:
    if language is not None and languages is not None:
        raise ValueError("YODAS accepts either language or languages, not both.")
    selected: Sequence[str] | None
    if language is not None:
        selected = (language,)
    else:
        selected = languages
    if selected is None:
        return ()
    if isinstance(selected, (str, bytes)):
        raise TypeError("YODAS languages must be a language or sequence of languages.")
    resolved: list[str] = []
    for value in selected:
        if not isinstance(value, str) or not _LANGUAGE_PATTERN.fullmatch(value):
            raise ValueError("YODAS language must contain two or three lowercase letters.")
        if value in resolved:
            raise ValueError(f"Duplicate YODAS language: {value!r}.")
        resolved.append(value)
    if not resolved:
        raise ValueError("YODAS languages must not be empty.")
    return tuple(resolved)


def _subsets(value: Subset) -> tuple[str, ...] | None:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"all", "manual", "automatic"}:
            return None
        values: Sequence[str] = (normalized,)
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, str)):
        values = value
    else:
        raise TypeError("YODAS subset must be a name or sequence of names.")
    resolved: list[str] = []
    for item in values:
        if not isinstance(item, str) or not _SHARD_PATTERN.fullmatch(item):
            raise ValueError("YODAS subset names must match <language><three digits>.")
        if item in resolved:
            raise ValueError(f"Duplicate YODAS subset: {item!r}.")
        resolved.append(item)
    if not resolved:
        raise ValueError("YODAS subset sequence must not be empty.")
    return tuple(resolved)


def _caption(value: str) -> Caption:
    if not isinstance(value, str):
        raise TypeError("YODAS caption must be a string.")
    normalized = value.strip().lower()
    if normalized not in _CAPTIONS:
        choices = ", ".join(sorted(_CAPTIONS))
        raise ValueError(f"YODAS caption must be one of: {choices}.")
    return normalized  # type: ignore[return-value]


def _caption_glob(caption: Caption) -> str:
    if caption == "all":
        return "*"
    return "0??" if caption == "manual" else "1??"


__all__ = ["YODAS"]
