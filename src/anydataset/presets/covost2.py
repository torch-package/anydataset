from __future__ import annotations

from functools import partial

from ..dataset.abc import AnyDataset
from ..permissions import WritePermissions
from ..rowmap import audio_map, sample_from_row, text_map
from ..types import (
    AudioMeta,
    AudioView,
    Lang,
    Modality,
    Role,
    Source,
    Spec,
    TextMeta,
    TextView,
    remap_lang,
)
from ..types.item import Transforms


_DEFAULT_REPOSITORY = "fixie-ai/covost2"
_SPLITS = frozenset({"train", "validation", "test"})
_XX_EN = frozenset(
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
        "sv-SE",
        "ta",
        "tr",
        "zh-CN",
    }
)
_EN_XX = frozenset(
    {
        "ar",
        "ca",
        "cy",
        "de",
        "et",
        "fa",
        "id",
        "ja",
        "lv",
        "mn",
        "sl",
        "sv-SE",
        "ta",
        "tr",
        "zh-CN",
    }
)
_CONFIGS = frozenset(
    {f"{language}_en" for language in _XX_EN}
    | {f"en_{language}" for language in _EN_XX}
)


class CoVoST2(AnyDataset):
    def __init__(
        self,
        split: str | None = None,
        *,
        source_lang: Lang | str = Lang.ZH,
        target_lang: Lang | str = Lang.EN,
        repository: str = _DEFAULT_REPOSITORY,
        revision: str | None = None,
        transforms: Transforms | None = None,
        cache_permissions: WritePermissions | None = None,
    ) -> None:
        source, target, config_name = _language_pair(source_lang, target_lang)
        super().__init__(
            spec=_spec(
                split,
                config_name=config_name,
                repository=repository,
                revision=revision,
            ),
            parse_fn=partial(
                sample_from_row,
                items={
                    (Role.SOURCE, Modality.AUDIO): audio_map(
                        {
                            "audio": AudioView.WAVEFORM,
                            "client_id": AudioMeta.SPEAKER_ID,
                        }
                    ),
                    (Role.SOURCE, Modality.TEXT): text_map(
                        {"sentence": TextView.TEXT},
                        values={TextMeta.LANG: source},
                    ),
                    (Role.TARGET, Modality.TEXT): text_map(
                        {"translation": TextView.TEXT},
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
    source_lang: Lang | str = Lang.ZH,
    target_lang: Lang | str = Lang.EN,
    repository: str = _DEFAULT_REPOSITORY,
    revision: str | None = None,
) -> Spec:
    _source, _target, config_name = _language_pair(source_lang, target_lang)
    return _spec(
        split,
        config_name=config_name,
        repository=repository,
        revision=revision,
    )


def _spec(
    split: str | None,
    *,
    config_name: str,
    repository: str,
    revision: str | None,
) -> Spec:
    options = {"config_name": config_name}
    if revision is not None:
        options["revision"] = _revision(revision)
    return Spec(
        source=Source.HF,
        path=_repository(repository, dataset="CoVoST2"),
        split=_split(split),
        load_options=options,
    )


def _split(value: str | None) -> str:
    resolved = "validation" if value is None else value
    if not isinstance(resolved, str):
        raise TypeError("CoVoST2 split must be a string.")
    if resolved not in _SPLITS:
        valid = ", ".join(sorted(_SPLITS))
        raise ValueError(f"CoVoST2 split must be one of: {valid}.")
    return resolved


def _language_pair(
    source_lang: Lang | str,
    target_lang: Lang | str,
) -> tuple[Lang, Lang, str]:
    source_token = _language_token("source_lang", source_lang)
    target_token = _language_token("target_lang", target_lang)
    config_name = f"{source_token}_{target_token}"
    if config_name not in _CONFIGS:
        raise ValueError(
            "unsupported CoVoST2 language pair: "
            f"{source_token!r} -> {target_token!r}."
        )
    return (
        _canonical_lang("source_lang", source_token),
        _canonical_lang("target_lang", target_token),
        config_name,
    )


def _language_token(name: str, value: Lang | str) -> str:
    if isinstance(value, Lang):
        token = value.value
    elif isinstance(value, str):
        token = value.strip().lower().replace("_", "-")
        if not token:
            raise ValueError(f"CoVoST2 {name} must not be empty.")
    else:
        raise TypeError(f"CoVoST2 {name} must be a Lang or string.")
    if token in {"zh", "zh-cn"}:
        return "zh-CN"
    if token in {"sv", "sv-se"}:
        return "sv-SE"
    return token


def _canonical_lang(name: str, token: str) -> Lang:
    try:
        return remap_lang(token)
    except ValueError as exc:
        raise ValueError(
            f"CoVoST2 {name} {token!r} exists upstream but cannot be represented "
            "by the current anydataset Lang enum."
        ) from exc


def _revision(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("CoVoST2 revision must be a string.")
    if not value or value.strip() != value:
        raise ValueError("CoVoST2 revision must be a non-empty string.")
    return value


def _repository(value: str, *, dataset: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{dataset} repository must be a string.")
    if not value or value.strip() != value:
        raise ValueError(f"{dataset} repository must be a non-empty string.")
    return value
