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


_DATASET = "AISHELL-1"
_DEFAULT_REPOSITORY = "urarik/AISHELL-1-processed"
_SPLITS = frozenset({"train", "test"})


class AIShell1(AnyDataset):
    """Map AISHELL-1 rows to Mandarin ASR samples.

    The default repository is a row-level Parquet mirror of the 178-hour
    corpus exposing decoded 16 kHz ``audio`` and ``sentence`` columns.  The
    upstream distribution packages per-speaker tar.gz archives instead;
    pass ``repository=`` to read any other mirror that keeps an ``audio``
    plus text column layout.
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
                file_fields=("audio_path", "WavPath", "path"),
                text_fields=("sentence", "text", "transcription"),
                language=Lang.ZH,
                speaker_fields=("speaker_id", "speaker", "spk_id"),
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
        split=_split(split, default="train", dataset=_DATASET, valid=_SPLITS),
        load_options=options,
    )
