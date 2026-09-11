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


_DATASET = "LJ Speech"
_DEFAULT_REPOSITORY = "MikhailT/lj-speech"
_SPLITS = frozenset({"full"})


class LJSpeech(AnyDataset):
    """Map LJ Speech rows to single-speaker English TTS samples.

    The default repository is a row-level Parquet mirror of the 22.05 kHz
    single-speaker corpus: ``audio``, ``spoken_text``, ``normalized_text``,
    and ``file``.  Pass ``repository=`` to read another mirror with the same
    columns; the official ``keithito/lj_speech`` repo still ships a loading
    script that current ``datasets`` releases cannot run.
    """

    def __init__(
        self,
        split: str | None = None,
        *,
        repository: str = _DEFAULT_REPOSITORY,
        revision: str | None = None,
        transforms: Transforms | None = None,
        cache_permissions: WritePermissions | None = None,
        **load_options: Any,
    ) -> None:
        super().__init__(
            spec=create_spec(
                split=split,
                repository=repository,
                revision=revision,
                **load_options,
            ),
            parse_fn=partial(
                speech_sample,
                dataset=_DATASET,
                audio_fields=("audio",),
                file_fields=("file", "audio_path", "path"),
                text_fields=("normalized_text", "spoken_text", "text"),
                language=Lang.EN,
                label_fields=("file", "id"),
            ),
            transforms=transforms,
            cache_permissions=cache_permissions,
        )


def create_spec(
    split: str | None = None,
    *,
    repository: str = _DEFAULT_REPOSITORY,
    revision: str | None = None,
    **load_options: Any,
) -> Spec:
    options = dict(load_options)
    reject_options(options, {"config_name", "name"}, _DATASET)
    if revision is not None:
        options["revision"] = _revision(revision, dataset=_DATASET)
    return Spec(
        source=Source.HF,
        path=_repository(repository, dataset=_DATASET),
        split=_split(split, default="full", dataset=_DATASET, valid=_SPLITS),
        load_options=options,
    )
