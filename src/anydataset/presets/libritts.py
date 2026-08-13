from __future__ import annotations

from functools import partial

from ..dataset.abc import AnyDataset
from ..permissions import WritePermissions
from ..rowmap import sample_from_row
from ..types import AudioMeta, AudioView, Lang, Source, Spec, TextMeta, TextView
from ..types.item import Transforms


_DEFAULT_REPOSITORY = "mythicinfinity/libritts"
_SPLITS = {
    "dev-clean": ("dev.clean", "dev"),
    "dev-other": ("dev.other", "other"),
    "test-clean": ("test.clean", "clean"),
    "test-other": ("test.other", "other"),
    "train-clean-100": ("train.clean.100", "clean"),
    "train-clean-360": ("train.clean.360", "clean"),
    "train-other-500": ("train.other.500", "other"),
}


class LibriTTS(AnyDataset):
    def __init__(
        self,
        split: str | None = None,
        *,
        repository: str = _DEFAULT_REPOSITORY,
        revision: str | None = None,
        transforms: Transforms | None = None,
        cache_permissions: WritePermissions | None = None,
    ) -> None:
        super().__init__(
            spec=create_spec(
                split=split,
                repository=repository,
                revision=revision,
            ),
            parse_fn=partial(
                sample_from_row,
                audio={
                    "audio": AudioView.WAVEFORM,
                    "speaker_id": AudioMeta.SPEAKER_ID,
                },
                text={"text_normalized": TextView.TEXT},
                text_values={TextMeta.LANG: Lang.EN},
            ),
            transforms=transforms,
            cache_permissions=cache_permissions,
        )


def create_spec(
    split: str | None = None,
    *,
    repository: str = _DEFAULT_REPOSITORY,
    revision: str | None = None,
) -> Spec:
    hf_split, config_name = _split(split)
    options = {"config_name": config_name}
    if revision is not None:
        options["revision"] = _revision(revision)
    return Spec(
        source=Source.HF,
        path=_repository(repository),
        split=hf_split,
        load_options=options,
    )


def _split(value: str | None) -> tuple[str, str]:
    resolved = "dev-clean" if value is None else value
    if not isinstance(resolved, str):
        raise TypeError("LibriTTS split must be a string.")
    try:
        return _SPLITS[resolved]
    except KeyError as exc:
        valid = ", ".join(sorted(_SPLITS))
        raise ValueError(f"LibriTTS split must be one of: {valid}.") from exc


def _revision(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("LibriTTS revision must be a string.")
    if not value or value.strip() != value:
        raise ValueError("LibriTTS revision must be a non-empty string.")
    return value


def _repository(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("LibriTTS repository must be a string.")
    if not value or value.strip() != value:
        raise ValueError("LibriTTS repository must be a non-empty string.")
    return value
