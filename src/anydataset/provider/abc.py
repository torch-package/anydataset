from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from torch import Tensor

from ..dataset.collate import FieldGroup, FieldRef, SchemaBatch
from ..types import AudioItem, AudioView
from ..types.item import Modality, Role


class AudioProvider(ABC):
    @abstractmethod
    def __call__(self, views: Mapping[AudioView, Any]) -> Any: ...

    def _waveform(self, views: Mapping[AudioView, Any]) -> tuple[Tensor, int]:
        _reject_file_view(views)
        if AudioView.WAVEFORM in views:
            return views[AudioView.WAVEFORM]
        raise ValueError("AudioProvider expects an AudioView.WAVEFORM input view.")

    def _batch(self, views: Mapping[AudioView, Any]) -> tuple[Tensor, int]:
        waveform, sample_rate = self._waveform(views)
        return waveform.unsqueeze(0), sample_rate

    def _waveform_batch(
        self,
        batch: SchemaBatch,
        ref: tuple[Role, Modality],
    ) -> tuple[Tensor, Tensor, Tensor]:
        item = batch.sample[ref]
        if not isinstance(item, AudioItem):
            raise TypeError(f"{ref!r} requires a collated AudioItem.")
        views = item.views
        _reject_file_view(views)
        if AudioView.WAVEFORM in views:
            value = views[AudioView.WAVEFORM]
            if not isinstance(value, tuple) or len(value) != 2:
                raise TypeError("collated waveform view must be a pair.")
            waveform, sample_rates = value
            if not isinstance(waveform, Tensor) or not isinstance(sample_rates, Tensor):
                raise TypeError("collated waveform view must contain tensors.")
            lengths = batch.lengths(FieldRef(ref, FieldGroup.VIEWS, AudioView.WAVEFORM))
            return waveform, sample_rates, lengths
        raise ValueError("AudioProvider expects an AudioView.WAVEFORM input view.")

    @staticmethod
    def _tensor(input: Tensor) -> Tensor:
        return input.detach().cpu().contiguous()

    @staticmethod
    def _length_groups(
        lengths: Tensor,
    ) -> tuple[tuple[int, tuple[int, ...]], ...]:
        groups: dict[int, list[int]] = {}
        for index, value in enumerate(lengths.tolist()):
            groups.setdefault(int(value), []).append(index)
        return tuple((length, tuple(indexes)) for length, indexes in groups.items())


def _reject_file_view(views: Mapping[AudioView, Any]) -> None:
    if AudioView.FILE in views:
        raise ValueError(
            "Audio providers reject AudioView.FILE; decode file views before "
            "provider execution and pass AudioView.WAVEFORM."
        )
