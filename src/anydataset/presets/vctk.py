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


_DATASET = "VCTK"
_DEFAULT_REPOSITORY = "badayvedat/VCTK"
_SPLITS = frozenset({"train", "validation"})


class VCTK(AnyDataset):
    """Map VCTK rows to English multi-speaker speech samples.

    The default repository is a WebDataset mirror of the 48 kHz multi-accent
    corpus: each row carries the utterance audio in ``flac``, its prompt
    transcript in ``txt``, plus ``speaker_id``/``accent``/``gender``/``age``/
    ``region`` metadata.  The official ``CSTR-Edinburgh/vctk`` repo still
    ships a loading script that current ``datasets`` releases cannot run.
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
                audio_fields=("flac", "audio", "speech"),
                file_fields=("audio_path", "path", "wav_path"),
                text_fields=("txt", "text", "sentence", "transcription"),
                language=Lang.EN,
                speaker_fields=("speaker_id", "speaker", "client_id"),
                label_fields=("accent", "gender", "age", "region"),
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
