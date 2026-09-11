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


_DATASET = "WenetSpeech4TTS"
_DEFAULT_REPOSITORY = "ICTNLP/WenetSpeech4TTS_manifest"
_MANIFESTS = {
    "premium": "Premium.json",
    "standard": "Standard.json",
    "basic": "Basic.json",
    "eval": "Eval.json",
}


class WenetSpeech4TTS(AnyDataset):
    """Map WenetSpeech4TTS manifest rows to Mandarin TTS samples.

    WenetSpeech4TTS grades its ~12,800 hours into Premium / Standard / Basic
    quality tiers plus an eval set; the split selects the tier.  The default
    repository exposes one JSON manifest per tier whose rows carry ``utt_id``,
    ``audio_path``, and ``text`` — audio is *not* hosted there: each path
    points into the official gated ``Wenetspeech4TTS/WenetSpeech4TTS`` tar
    layout, so samples expose an ``AudioView.FILE`` view and callers fetch or
    extract the audio themselves.  The manifests carry no speaker column.
    Pass ``repository=`` to read another mirror with these columns.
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
                file_fields=("audio_path", "path", "wav_path"),
                text_fields=("text", "transcription", "sentence"),
                language=Lang.ZH,
                label_fields=("utt_id",),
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
    resolved_split = _split(
        split,
        default="premium",
        dataset=_DATASET,
        valid=_MANIFESTS,
    )
    options = dict(load_options)
    reject_options(options, {"config_name", "name", "data_files"}, _DATASET)
    options["data_files"] = {resolved_split: _MANIFESTS[resolved_split]}
    if revision is not None:
        options["revision"] = _revision(revision, dataset=_DATASET)
    return Spec(
        source=Source.HF,
        path=_repository(repository, dataset=_DATASET),
        split=resolved_split,
        load_options=options,
    )
