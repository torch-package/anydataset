from __future__ import annotations

import re
from collections.abc import Mapping
from functools import partial
from typing import Any, cast

from ..dataset.abc import AnyDataset
from ..permissions import WritePermissions
from ..types import (
    AudioItem,
    AudioMeta,
    Lang,
    Modality,
    Role,
    Source,
    Spec,
)
from ..types.item import Sample, Transforms
from ._speech import (
    add_audio_metadata,
    reject_options,
    repository as _repository,
    revision as _revision,
    speech_sample,
    split as _split,
)


_DATASET = "AISHELL-3"
_DEFAULT_REPOSITORY = "MatrixStudio/AISHELL-3"
_UTTERANCE_ID = re.compile(r"SSB\d{8}")
_SPEAKER_ID_LENGTH = 7


class AIShell3(AnyDataset):
    """Map AISHELL-3 rows to Mandarin multi-speaker TTS samples.

    The default repository is a row-level Parquet mirror of the 218-speaker
    corpus exposing ``audio``, ``text``, and ``pinyin``.  The mirror has no
    speaker column, so the speaker id is recovered from the AISHELL-3
    utterance id (``SSB00050027`` -> ``SSB0005``) carried by the audio path;
    rows without such a path simply carry no speaker metadata.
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
                _sample,
                dataset=_DATASET,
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
        split=_split(split, default="train", dataset=_DATASET),
        load_options=options,
    )


def _sample(row: Mapping[str, Any], *, dataset: str) -> Sample:
    sample = speech_sample(
        row,
        dataset=dataset,
        audio_fields=("audio",),
        file_fields=("audio_path", "wav_path", "path"),
        text_fields=("text", "transcription", "sentence"),
        language=Lang.ZH,
        speaker_fields=("speaker_id", "speaker", "spk_id"),
        label_fields=("pinyin",),
    )
    audio = cast(AudioItem, sample[Role.DEFAULT, Modality.AUDIO])
    if AudioMeta.SPEAKER_ID not in audio.meta:
        speaker = _speaker_from_row(row)
        if speaker is not None:
            sample = {
                **sample,
                (Role.DEFAULT, Modality.AUDIO): add_audio_metadata(
                    audio,
                    {AudioMeta.SPEAKER_ID: speaker},
                ),
            }
    return sample


def _speaker_from_row(row: Mapping[str, Any]) -> str | None:
    for field in ("audio", "wav", "speech", "audio_path", "wav_path", "path"):
        value = row.get(field)
        path = value.get("path") if isinstance(value, Mapping) else value
        speaker = _speaker_from_path(path)
        if speaker is not None:
            return speaker
    return None


def _speaker_from_path(path: Any) -> str | None:
    if not isinstance(path, str):
        return None
    name = path.rsplit("/", 1)[-1]
    match = _UTTERANCE_ID.search(name)
    if match is None:
        return None
    return match.group()[:_SPEAKER_ID_LENGTH]
