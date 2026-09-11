from __future__ import annotations

from functools import partial
from typing import Any

from ..dataset.abc import AnyDataset
from ..permissions import WritePermissions
from ..types import Lang, Source, Spec
from ..types.item import Transforms
from ._speech import (
    reject_options,
    repository as _repository,
    revision as _revision,
    speech_sample,
    split as _split,
)


_DATASET = "GigaSpeech"
_DEFAULT_REPOSITORY = "speechcolab/gigaspeech"
_SUBSETS = frozenset({"xs", "s", "m", "l", "xl"})
_SPLITS = frozenset({"train", "dev", "test"})


class GigaSpeech(AnyDataset):
    """Map GigaSpeech rows to English ASR samples.

    ``subset`` selects the official ``xs``/``s``/``m``/``l``/``xl`` training
    configs.  The default repository is gated (research-only) and currently
    distributes raw audio chunk archives plus per-chunk metadata CSVs instead
    of loadable rows, so loading it with current ``datasets`` releases
    requires access and may fail until a row-level distribution is used;
    pass ``repository=`` to point at a Parquet mirror exposing ``audio``,
    ``text``, and ``speaker`` columns.
    """

    def __init__(
        self,
        split: str | None = None,
        *,
        subset: str = "xs",
        repository: str = _DEFAULT_REPOSITORY,
        revision: str | None = None,
        transforms: Transforms | None = None,
        cache_permissions: WritePermissions | None = None,
        **load_options: Any,
    ) -> None:
        super().__init__(
            spec=create_spec(
                split=split,
                subset=subset,
                repository=repository,
                revision=revision,
                **load_options,
            ),
            parse_fn=partial(
                speech_sample,
                dataset=_DATASET,
                audio_fields=("audio", "speech"),
                file_fields=("audio_path", "path"),
                text_fields=("text", "sentence", "transcription", "normalized_text"),
                language=Lang.EN,
                speaker_fields=("speaker", "speaker_id"),
                label_fields=(
                    "segment_id",
                    "audio_id",
                    "begin_time",
                    "end_time",
                    "source",
                    "category",
                    "title",
                ),
            ),
            transforms=transforms,
            cache_permissions=cache_permissions,
        )


def create_spec(
    split: str | None = None,
    *,
    subset: str = "xs",
    repository: str = _DEFAULT_REPOSITORY,
    revision: str | None = None,
    **load_options: Any,
) -> Spec:
    options = dict(load_options)
    reject_options(options, {"config_name", "name"}, _DATASET)
    options["config_name"] = _subset(subset)
    if revision is not None:
        options["revision"] = _revision(revision, dataset=_DATASET)
    return Spec(
        source=Source.HF,
        path=_repository(repository, dataset=_DATASET),
        split=_split(split, default="train", dataset=_DATASET, valid=_SPLITS),
        load_options=options,
    )


def _subset(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{_DATASET} subset must be a string.")
    token = value.strip().lower()
    if token not in _SUBSETS:
        choices = ", ".join(sorted(_SUBSETS))
        raise ValueError(f"{_DATASET} subset must be one of: {choices}.")
    return token
