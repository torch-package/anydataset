from __future__ import annotations

import re
from functools import partial
from typing import Any

from ..dataset.abc import AnyDataset
from ..permissions import WritePermissions
from ..rowmap import sample_from_row, text_map
from ..types import Lang, Modality, Role, Source, Spec, TextMeta, TextView
from ..types.item import Transforms


class WMT19(AnyDataset):
    def __init__(
        self,
        split: str | None = None,
        *,
        source_lang: Lang | str | None = None,
        target_lang: Lang | str | None = None,
        transforms: Transforms | None = None,
        cache_permissions: WritePermissions | None = None,
        **load_options: Any,
    ) -> None:
        options, source, target = _options(
            load_options,
            source_lang=source_lang,
            target_lang=target_lang,
        )
        super().__init__(
            spec=_spec(split, options),
            parse_fn=partial(
                sample_from_row,
                items={
                    (Role.SOURCE, Modality.TEXT): text_map(
                        {("translation", source): TextView.TEXT},
                        values={TextMeta.LANG: source},
                    ),
                    (Role.TARGET, Modality.TEXT): text_map(
                        {("translation", target): TextView.TEXT},
                        values={TextMeta.LANG: target},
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
    target_lang: Lang | str | None = None,
    **load_options: Any,
) -> Spec:
    options, _source, _target = _options(
        load_options,
        source_lang=source_lang,
        target_lang=target_lang,
    )
    return _spec(split, options)


def _spec(split: str | None, load_options: dict[str, Any]) -> Spec:
    return Spec(
        source=Source.HF,
        path="wmt/wmt19",
        split="train" if split is None else split,
        load_options=load_options,
    )


def _options(
    load_options: dict[str, Any],
    *,
    source_lang: Lang | str | None,
    target_lang: Lang | str | None,
) -> tuple[dict[str, Any], str, str]:
    options = dict(load_options)
    if "config_name" in options:
        raise ValueError("WMT19 load options reserve config_name.")
    source, target = _langs(source_lang=source_lang, target_lang=target_lang)
    options["config_name"] = f"{source}-{target}"
    return options, source, target


def _langs(
    *,
    source_lang: Lang | str | None,
    target_lang: Lang | str | None,
) -> tuple[str, str]:
    source = _optional_lang("source_lang", source_lang)
    target = _optional_lang("target_lang", target_lang)
    return source or "cs", target or "en"


def _optional_lang(name: str, value: Lang | str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, Lang):
        return _language_code(name, value.value)
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a Lang or string.")
    return _language_code(name, value)


def _language_code(name: str, value: str) -> str:
    if not value or value.strip() != value:
        raise ValueError(f"{name} must be a non-empty language code.")
    normalized = value.lower()
    if re.fullmatch(r"[a-z][a-z0-9_]*", normalized) is None:
        raise ValueError(f"{name} must contain one unambiguous ASCII language code.")
    return normalized
