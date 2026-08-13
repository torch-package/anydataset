from __future__ import annotations

from collections.abc import Iterator, Sequence

import pytest
import torch

from anydataset.dataset import AudioWaveformView, NamespacedConcatDataset
from anydataset.dataset.abc import DatasetGrowth, MapStyleABC
from anydataset.dataset.morphology.utterance import AudioSource
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    FileBytes,
    Modality,
    Role,
    Sample,
)


class _Dataset(MapStyleABC):
    def __init__(
        self,
        sample_ids: Sequence[str],
        *,
        sealed: bool = True,
    ) -> None:
        self.sample_ids = tuple(sample_ids)
        self._sealed = sealed
        self.batch_reads: list[tuple[int, ...]] = []
        self.close_calls = 0

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, index: int) -> Sample:
        return {
            (Role.SOURCE, Modality.AUDIO): AudioItem(
                views={AudioView.FILE: FileBytes(str(index).encode(), ".wav")},
                meta={AudioMeta.DURATION: 0.25},
            )
        }

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        positions = tuple(indexes)
        self.batch_reads.append(positions)
        return [self[index] for index in positions]

    def sample_id(self, index: int) -> str:
        return self.sample_ids[index]

    def global_index(self, index: int) -> int:
        return 100 + index

    def universe_id(self) -> str:
        return "source-v1"

    def cost_row(self, index: int) -> tuple[str, int]:
        return "cost", index

    def _planning_length(self) -> int:
        return max(0, len(self) - 1)

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        del shuffle, seed, epoch, num_replicas, rank
        yield tuple(reversed(range(len(self))))

    @property
    def sealed(self) -> bool:
        return self._sealed

    def close(self) -> None:
        self.close_calls += 1


class _GrowingDataset(_Dataset):
    def refresh(self) -> DatasetGrowth:
        return DatasetGrowth(1, 2)

    def wait_until(self, count: int, *, timeout: float | None = None) -> None:
        self.waited = (count, timeout)


def test_namespaced_concat_routes_payload_batch_identity_cost_and_close() -> None:
    left = _Dataset(("same", "left-1"))
    right = _Dataset(("same",), sealed=False)
    dataset = NamespacedConcatDataset((('left', left), ('right', right)))

    assert len(dataset) == 3
    assert dataset.sample_id(0) == "left:same"
    assert dataset.sample_id(-1) == "right:same"
    assert dataset.global_index(-1) == 2
    assert dataset.cost_row(2) == ("cost", 0)
    assert not dataset.sealed
    assert dataset.__getitems__((2, 0, 1, 2)) == [right[0], left[0], left[1], right[0]]
    assert left.batch_reads == [(0, 1)]
    assert right.batch_reads == [(0, 0)]

    dataset.close()
    dataset.close()
    assert left.close_calls == 1
    assert right.close_calls == 1
    with pytest.raises(RuntimeError, match="closed"):
        len(dataset)


def test_namespaced_concat_requires_unique_safe_namespaces_and_identity() -> None:
    source = _Dataset(("row",))

    with pytest.raises(ValueError, match="at least one"):
        NamespacedConcatDataset(())
    with pytest.raises(ValueError, match="must not contain"):
        NamespacedConcatDataset((("bad:name", source),))
    with pytest.raises(ValueError, match="repeated"):
        NamespacedConcatDataset((("same", source), ("same", source)))
    with pytest.raises(TypeError, match=r"provide sample_id\(\)"):
        NamespacedConcatDataset((("plain", _NoIdentityDataset()),))


class _NoIdentityDataset(MapStyleABC):
    def __len__(self) -> int:
        return 0

    def __getitem__(self, index: int) -> Sample:
        raise IndexError(index)


def test_audio_waveform_view_decodes_selected_roles_and_preserves_contracts() -> None:
    source = _GrowingDataset(("row-0", "row-1"), sealed=False)
    payloads: list[FileBytes] = []

    def load(payload: AudioSource) -> tuple[torch.Tensor, int]:
        assert isinstance(payload, FileBytes)
        payloads.append(payload)
        return torch.arange(8, dtype=torch.float32).reshape(1, 8), 16

    dataset = AudioWaveformView(
        source,
        (Role.SOURCE,),
        sample_rate=16,
        channels=1,
        trim_to_duration=True,
        audio_loader=load,
    )

    sample = dataset[0]
    audio = sample[Role.SOURCE, Modality.AUDIO]
    assert isinstance(audio, AudioItem)
    waveform, sample_rate = audio.waveform()
    assert waveform.tolist() == [[0.0, 1.0, 2.0, 3.0]]
    assert sample_rate == 16
    assert AudioView.FILE not in audio.views
    assert audio.meta[AudioMeta.DURATION] == 0.25
    assert payloads == [FileBytes(b"0", ".wav")]

    assert dataset.sample_id(1) == "row-1"
    assert dataset.global_index(1) == 101
    assert dataset.universe_id() == "source-v1"
    assert dataset.cost_row(1) == ("cost", 1)
    assert dataset._planning_length() == 1
    assert tuple(dataset._shuffle(
        shuffle=True,
        seed=0,
        epoch=0,
        num_replicas=1,
        rank=0,
    )) == ((1, 0),)
    assert dataset.refresh() == DatasetGrowth(1, 2)
    dataset.wait_until(2, timeout=1.5)
    assert source.waited == (2, 1.5)
    assert not dataset.sealed

    dataset.close()
    dataset.close()
    assert source.close_calls == 1


def test_audio_waveform_view_batch_reads_and_keeps_existing_waveform() -> None:
    waveform = torch.tensor([[1.0, 2.0]])

    class ExistingWaveformDataset(_Dataset):
        def __getitem__(self, index: int) -> Sample:
            return {
                (Role.SOURCE, Modality.AUDIO): AudioItem(
                    views={AudioView.WAVEFORM: (waveform, 24_000)}
                )
            }

    source = ExistingWaveformDataset(("row-0", "row-1"))
    dataset = AudioWaveformView(
        source,
        (Role.SOURCE,),
        audio_loader=lambda _payload: pytest.fail("existing waveform was decoded"),
    )

    samples = dataset.__getitems__((1, 0, 1))

    assert source.batch_reads == [(1, 0, 1)]
    for sample in samples:
        audio = sample[Role.SOURCE, Modality.AUDIO]
        assert isinstance(audio, AudioItem)
        assert audio.waveform() == (waveform, 24_000)


def test_audio_waveform_view_validates_missing_audio_and_duration() -> None:
    class InvalidDataset(_Dataset):
        def __getitem__(self, index: int) -> Sample:
            if index == 0:
                return {}
            return {
                (Role.SOURCE, Modality.AUDIO): AudioItem(
                    views={AudioView.FILE: FileBytes(b"audio", ".wav")}
                )
            }

    dataset = AudioWaveformView(
        InvalidDataset(("missing", "duration")),
        (Role.SOURCE,),
        trim_to_duration=True,
        audio_loader=lambda _payload: (torch.zeros(1, 4), 16),
    )

    with pytest.raises(TypeError, match="missing AudioItem"):
        dataset[0]
    with pytest.raises(ValueError, match="invalid duration metadata"):
        dataset[1]
