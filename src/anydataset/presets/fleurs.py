from __future__ import annotations

from functools import partial
from typing import Any

from ..dataset.abc import AnyDataset
from ..permissions import WritePermissions
from ..rowmap import sample_from_row
from ..types import AudioView, Source, Spec, TextMeta, TextView
from ..types.item import Transforms


class Fleurs(AnyDataset):
    def __init__(
        self,
        split: str | None = None,
        *,
        locale: str = "en_us",
        transforms: Transforms | None = None,
        cache_permissions: WritePermissions | None = None,
        **load_options: Any,
    ) -> None:
        options, lang = _options(locale, load_options)
        super().__init__(
            spec=_spec(split, options),
            parse_fn=partial(
                sample_from_row,
                audio={"audio": AudioView.WAVEFORM},
                text={"transcription": TextView.TEXT},
                text_values={TextMeta.LANG: lang},
            ),
            transforms=transforms,
            cache_permissions=cache_permissions,
        )


def create_spec(
    split: str | None = None,
    *,
    locale: str = "en_us",
    **load_options: Any,
) -> Spec:
    options, _lang = _options(locale, load_options)
    return _spec(split, options)


def _spec(split: str | None, load_options: dict[str, Any]) -> Spec:
    return Spec(
        source=Source.HF,
        path="google/fleurs",
        split="train" if split is None else split,
        load_options=load_options,
    )


def _options(locale: str, load_options: dict[str, Any]) -> tuple[dict[str, Any], str]:
    options = dict(load_options)
    if "config_name" in options:
        raise ValueError("FLEURS load options reserve config_name.")
    if type(locale) is not str:
        raise TypeError("FLEURS locale must be a string.")
    if not locale or locale.strip() != locale:
        raise ValueError("FLEURS locale must be a non-empty string.")
    options["config_name"] = locale
    return options, locale
