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


_DATASET = "WenetSpeech"
_DEFAULT_REPOSITORY = "zxsddcs/wenetspeech"
_SPLITS = frozenset({"train", "validation", "test"})


class WenetSpeech(AnyDataset):
    """Map WenetSpeech rows to Mandarin ASR samples.

    The default repository is a row-level Parquet mirror exposing decoded
    ``audio``, ``text``, and the original ``audio_path`` (whose values
    reference the official L-subset distribution).  The official
    ``wenet-e2e/wenetspeech`` repo is gated and distributes lhotse cut
    manifests plus audio archives rather than loadable rows; pass
    ``repository=`` to read any other mirror with these columns.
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
                audio_fields=("audio", "speech"),
                file_fields=("audio_path", "wav_path", "path"),
                text_fields=("text", "sentence", "transcription", "txt"),
                language=Lang.ZH,
                speaker_fields=("speaker_id", "speaker", "spk_id"),
                label_fields=("audio_path", "utt_id", "subsets"),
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
