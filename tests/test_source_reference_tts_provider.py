from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import cast

import pytest
import torch

from anydataset.provider import SourceReferenceTTSProvider
from anydataset.types import (
    AudioItem,
    AudioView,
    Modality,
    Role,
    Sample,
    TextItem,
    TextView,
)


@dataclass
class _Backend:
    calls: list[tuple[str, tuple[str, ...], tuple[int, ...] | None]] = field(
        default_factory=list
    )

    def synthesize_source_batch(
        self,
        texts: Sequence[str],
    ) -> Sequence[AudioItem]:
        values = tuple(texts)
        self.calls.append(("source", values, None))
        return tuple(_audio(int(text.removeprefix("source-"))) for text in values)

    def synthesize_target_batch(
        self,
        texts: Sequence[str],
        *,
        source_texts: Sequence[str],
        source_audio: Sequence[AudioItem],
    ) -> Sequence[AudioItem]:
        values = tuple(texts)
        markers = tuple(_marker(item) for item in source_audio)
        assert tuple(source_texts) == tuple(f"source-{marker}" for marker in markers)
        self.calls.append(("target", values, markers))
        return tuple(_audio(marker + 10) for marker in markers)


def test_source_reference_provider_preserves_pair_local_alignment() -> None:
    backend = _Backend()
    provider = SourceReferenceTTSProvider(backend)

    outputs = provider.call_batch(
        (
            _sample("source-1", "target-1"),
            _sample("source-2", "target-2"),
        )
    )

    assert backend.calls == [
        ("source", ("source-1", "source-2"), None),
        ("target", ("target-1", "target-2"), (1, 2)),
    ]
    assert [
        _marker(cast(AudioItem, sample[Role.TARGET, Modality.AUDIO]))
        for sample in outputs
    ] == [11, 12]


def test_source_reference_scalar_call_uses_the_batch_recipe() -> None:
    backend = _Backend()
    provider = SourceReferenceTTSProvider(
        backend,
        source_role=Role.TARGET,
        target_role=Role.SOURCE,
    )

    output = provider(_sample("target-3", "source-3"))

    assert backend.calls == [
        ("source", ("source-3",), None),
        ("target", ("target-3",), (3,)),
    ]
    assert _marker(cast(AudioItem, output[Role.SOURCE, Modality.AUDIO])) == 13


def test_source_reference_provider_rejects_misaligned_backend_output() -> None:
    class ShortBackend(_Backend):
        def synthesize_source_batch(
            self,
            texts: Sequence[str],
        ) -> Sequence[AudioItem]:
            del texts
            return ()

    provider = SourceReferenceTTSProvider(ShortBackend())

    with pytest.raises(ValueError, match="returned 0 outputs for 1 inputs"):
        provider(_sample("source-1", "target-1"))


def _sample(source: str, target: str) -> Sample:
    return {
        (Role.SOURCE, Modality.TEXT): TextItem(views={TextView.TEXT: source}),
        (Role.TARGET, Modality.TEXT): TextItem(views={TextView.TEXT: target}),
    }


def _audio(marker: int) -> AudioItem:
    return AudioItem(views={AudioView.WAVEFORM: (torch.full((1, 4), marker), 16_000)})


def _marker(item: AudioItem) -> int:
    return int(item.views[AudioView.WAVEFORM][0][0, 0].item())
