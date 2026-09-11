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


_DATASET = "HiFiTTS-2"
_DEFAULT_REPOSITORY = "nvidia/hifitts-2"
_RATES = frozenset({"22khz", "44khz"})
_SPLITS = frozenset({"train"})


class HiFiTTS2(AnyDataset):
    """Map HiFiTTS-2 manifest rows to English TTS samples.

    ``nvidia/hifitts-2`` publishes JSON metadata only: ``rate`` selects the
    ``22khz`` or ``44khz`` manifest, whose rows carry ``audio_filepath``,
    ``text``/``normalized_text``, ``speaker``, ``duration``, and quality
    fields (``wer``/``cer``/``bandwidth``).  The audio itself is *not* hosted
    on the Hub — paths reference LibriVox chapters that the NeMo recipe
    downloads and splits — so samples expose an ``AudioView.FILE`` view with
    ``AudioMeta.DURATION`` set, and callers prepare the audio themselves.
    Rows from both bandwidths are interleaved in one manifest; ``set`` is
    kept as a label.
    """

    def __init__(
        self,
        split: str | None = None,
        *,
        rate: str = "22khz",
        repository: str = _DEFAULT_REPOSITORY,
        revision: str | None = None,
        transforms: Transforms | None = None,
        cache_permissions: WritePermissions | None = None,
        **load_options: Any,
    ) -> None:
        super().__init__(
            spec=create_spec(
                split=split,
                rate=rate,
                repository=repository,
                revision=revision,
                **load_options,
            ),
            parse_fn=partial(
                speech_sample,
                dataset=_DATASET,
                file_fields=("audio_filepath", "audio_path", "path"),
                text_fields=("normalized_text", "text", "sentence"),
                language=Lang.EN,
                speaker_fields=("speaker", "speaker_id"),
                duration_fields=("duration",),
                label_fields=(
                    "set",
                    "bandwidth",
                    "speaker_count",
                    "wer",
                    "cer",
                    "text_source",
                ),
            ),
            transforms=transforms,
            cache_permissions=cache_permissions,
        )


def create_spec(
    split: str | None = None,
    *,
    rate: str = "22khz",
    repository: str = _DEFAULT_REPOSITORY,
    revision: str | None = None,
    **load_options: Any,
) -> Spec:
    resolved_rate = _rate(rate)
    resolved_split = _split(split, default="train", dataset=_DATASET, valid=_SPLITS)
    options = dict(load_options)
    reject_options(options, {"config_name", "name", "data_files"}, _DATASET)
    options["data_files"] = {"train": f"{resolved_rate}/manifest_{resolved_rate}.json"}
    if revision is not None:
        options["revision"] = _revision(revision, dataset=_DATASET)
    return Spec(
        source=Source.HF,
        path=_repository(repository, dataset=_DATASET),
        split=resolved_split,
        load_options=options,
    )


def _rate(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{_DATASET} rate must be a string.")
    token = value.strip().lower()
    if token not in _RATES:
        choices = ", ".join(sorted(_RATES))
        raise ValueError(f"{_DATASET} rate must be one of: {choices}.")
    return token
