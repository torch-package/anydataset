"""Identity-safe dataset composition and lazy canonical audio views.

``NamespacedConcatDataset`` joins fixed map-style branches without allowing
their sample identities to collide. ``AudioWaveformView`` decodes selected
canonical audio items only when samples are read while preserving dataset
lineage, cost rows, ordering, and lifecycle.
"""

from __future__ import annotations

import operator
from bisect import bisect_right
from collections.abc import Iterator, Sequence
from math import isfinite
from numbers import Real
from types import TracebackType
from typing import Any, cast

from ..types import AudioItem, AudioMeta, AudioView, Modality, Role, Sample
from ._identity import SampleIdentity, resolve_sample_ids
from ._segment import DatasetSegment, GrowingSegmentPartitioned, SegmentPartitioned
from .abc import DatasetGrowth, MapStyleABC
from ._guards import require_prepared
from .morphology import AudioLoader, load_audio_file, prepare_audio


class NamespacedConcatDataset(MapStyleABC):
    """Concatenate fixed branches and qualify every branch sample identity."""

    def __init__(
        self,
        branches: Sequence[tuple[str, MapStyleABC]],
        *,
        allow_scan: bool = False,
    ) -> None:
        if isinstance(branches, (str, bytes, bytearray)) or not isinstance(
            branches, Sequence
        ):
            raise TypeError(
                "branches must be a sequence of (namespace, dataset) pairs."
            )
        if not branches:
            raise ValueError("branches must contain at least one dataset.")
        if type(allow_scan) is not bool:
            raise TypeError("allow_scan must be a boolean.")

        values: list[tuple[str, MapStyleABC]] = []
        stops: list[int] = []
        namespaces: set[str] = set()
        sample_count = 0
        for position, branch in enumerate(branches):
            if not isinstance(branch, tuple) or len(branch) != 2:
                raise TypeError(
                    f"branches[{position}] must be a (namespace, dataset) tuple."
                )
            namespace, dataset = branch
            if not isinstance(namespace, str) or not namespace:
                raise ValueError(
                    f"branches[{position}] namespace must be a non-empty string."
                )
            if ":" in namespace:
                raise ValueError(
                    f"branches[{position}] namespace must not contain ':'."
                )
            if namespace in namespaces:
                raise ValueError(f"branch namespace {namespace!r} is repeated.")
            if not isinstance(dataset, MapStyleABC):
                raise TypeError(f"branches[{position}] dataset must be a MapStyleABC.")
            if not isinstance(dataset, SampleIdentity):
                raise TypeError(
                    f"branches[{position}] dataset must provide sample_id()."
                )
            require_prepared(
                dataset,
                "NamespacedConcatDataset",
                allow_scan=allow_scan,
            )
            sample_count += len(dataset)
            values.append((namespace, dataset))
            stops.append(sample_count)
            namespaces.add(namespace)

        self._branches = tuple(values)
        self._stops = tuple(stops)
        self._sample_count = sample_count
        self._allow_scan = allow_scan
        self._closed = False

    @property
    def branches(self) -> tuple[tuple[str, MapStyleABC], ...]:
        self._ensure_open()
        return self._branches

    def __len__(self) -> int:
        self._ensure_open()
        self._require_ready()
        return self._sample_count

    def __getitem__(self, index: int) -> Sample:
        self._require_ready()
        _namespace, dataset, local_index = self._locate(index)
        return dataset[local_index]

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        self._ensure_open()
        self._require_ready()
        positions = tuple(_position(index, self._sample_count) for index in indexes)
        requests: dict[int, list[tuple[int, int]]] = {}
        for output_index, index in enumerate(positions):
            branch_index = bisect_right(self._stops, index)
            start = 0 if branch_index == 0 else self._stops[branch_index - 1]
            requests.setdefault(branch_index, []).append((output_index, index - start))

        output: list[Sample | None] = [None] * len(positions)
        for branch_index, selected in requests.items():
            dataset = self._branches[branch_index][1]
            local_indexes = tuple(index for _output, index in selected)
            getitems = getattr(dataset, "__getitems__", None)
            if callable(getitems):
                values = getitems(local_indexes)
                if not isinstance(values, Sequence):
                    raise TypeError("branch batch read must return a sequence.")
                samples = list(cast(Sequence[Sample], values))
            else:
                samples = [dataset[index] for index in local_indexes]
            if len(samples) != len(local_indexes):
                raise ValueError("branch batch read returned the wrong sample count.")
            for (output_index, _local_index), sample in zip(
                selected, samples, strict=True
            ):
                output[output_index] = sample
        if any(sample is None for sample in output):
            raise AssertionError("namespaced batch routing left an unresolved sample.")
        return cast(list[Sample], output)

    def sample_id(self, index: int) -> str:
        self._require_ready()
        namespace, dataset, local_index = self._locate(index)
        value = cast(SampleIdentity, dataset).sample_id(local_index)
        if not isinstance(value, str) or not value:
            raise ValueError("branch sample_id() must return a non-empty string.")
        return f"{namespace}:{value}"

    def sample_ids(self, indexes: Sequence[int]) -> tuple[str, ...]:
        self._require_ready()
        positions = tuple(_position(index, self._sample_count) for index in indexes)
        requests: dict[int, list[tuple[int, int]]] = {}
        for output_index, index in enumerate(positions):
            branch_index = bisect_right(self._stops, index)
            start = 0 if branch_index == 0 else self._stops[branch_index - 1]
            requests.setdefault(branch_index, []).append((output_index, index - start))
        output: list[str | None] = [None] * len(positions)
        for branch_index, selected in requests.items():
            namespace, dataset = self._branches[branch_index]
            local_indexes = tuple(index for _output, index in selected)
            values = resolve_sample_ids(cast(SampleIdentity, dataset), local_indexes)
            for (output_index, _local), value in zip(selected, values, strict=True):
                output[output_index] = f"{namespace}:{value}"
        if any(value is None for value in output):
            raise AssertionError(
                "namespaced identity routing left an unresolved sample."
            )
        return cast(tuple[str, ...], tuple(output))

    def global_index(self, index: int) -> int:
        self._require_ready()
        return _position(index, len(self))

    def cost_row(self, index: int) -> Any:
        self._require_ready()
        _namespace, dataset, local_index = self._locate(index)
        return dataset.cost_row(local_index)

    @property
    def sealed(self) -> bool:
        self._ensure_open()
        self._require_ready()
        for _namespace, dataset in self._branches:
            value = getattr(dataset, "sealed", True)
            if type(value) is not bool:
                raise TypeError("branch dataset sealed must be a boolean.")
            if not value:
                return False
        return True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        error: BaseException | None = None
        for _namespace, dataset in reversed(self._branches):
            close = getattr(dataset, "close", None)
            if not callable(close):
                continue
            try:
                close()
            except BaseException as exc:
                if error is None:
                    error = exc
        if error is not None:
            raise error

    def __enter__(self) -> NamespacedConcatDataset:
        self._ensure_open()
        self._require_ready()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _locate(self, index: int) -> tuple[str, MapStyleABC, int]:
        self._ensure_open()
        position = _position(index, self._sample_count)
        branch_index = bisect_right(self._stops, position)
        start = 0 if branch_index == 0 else self._stops[branch_index - 1]
        namespace, dataset = self._branches[branch_index]
        return namespace, dataset, position - start

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("NamespacedConcatDataset is closed.")

    def _require_ready(self) -> None:
        require_prepared(
            self,
            "NamespacedConcatDataset",
            allow_scan=getattr(self, "_allow_scan", False),
        )


class AudioWaveformView(MapStyleABC):
    """Lazily replace selected audio FILE views with canonical waveforms."""

    def __new__(
        cls,
        dataset: MapStyleABC,
        roles: Sequence[Role],
        **kwargs: Any,
    ) -> AudioWaveformView:
        del roles, kwargs
        resolved = cls
        if cls is AudioWaveformView:
            if isinstance(dataset, GrowingSegmentPartitioned):
                resolved = _GrowingAudioWaveformView
            elif isinstance(dataset, SegmentPartitioned):
                resolved = _SegmentedAudioWaveformView
        return object.__new__(resolved)

    def __init__(
        self,
        dataset: MapStyleABC,
        roles: Sequence[Role],
        *,
        sample_rate: int | None = None,
        channels: int | None = None,
        trim_to_duration: bool = False,
        audio_loader: AudioLoader = load_audio_file,
        allow_scan: bool = False,
    ) -> None:
        if not isinstance(dataset, MapStyleABC):
            raise TypeError("dataset must be a MapStyleABC.")
        if not isinstance(dataset, SampleIdentity):
            raise TypeError("dataset must provide sample_id().")
        if isinstance(roles, (str, bytes, bytearray)) or not isinstance(
            roles, Sequence
        ):
            raise TypeError("roles must be a sequence of Role values.")
        values = tuple(roles)
        if not values:
            raise ValueError("roles must contain at least one Role.")
        if any(not isinstance(role, Role) for role in values):
            raise TypeError("roles must contain Role values.")
        if len(set(values)) != len(values):
            raise ValueError("roles must be unique.")
        _optional_positive_int("sample_rate", sample_rate)
        _optional_positive_int("channels", channels)
        if type(trim_to_duration) is not bool:
            raise TypeError("trim_to_duration must be a boolean.")
        if not callable(audio_loader):
            raise TypeError("audio_loader must be callable.")
        if type(allow_scan) is not bool:
            raise TypeError("allow_scan must be a boolean.")

        self._dataset = dataset
        self._roles = values
        self._sample_rate = sample_rate
        self._channels = channels
        self._trim_to_duration = trim_to_duration
        self._audio_loader = audio_loader
        self._allow_scan = allow_scan
        self._closed = False

    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[MapStyleABC, tuple[Role, ...]], dict[str, Any]]:
        """Recreate the dynamic view subtype when workers unpickle this view."""

        return (
            (self._dataset, self._roles),
            {
                "sample_rate": self._sample_rate,
                "channels": self._channels,
                "trim_to_duration": self._trim_to_duration,
                "audio_loader": self._audio_loader,
                "allow_scan": getattr(self, "_allow_scan", False),
            },
        )

    @property
    def dataset(self) -> MapStyleABC:
        self._ensure_open()
        return self._dataset

    def __len__(self) -> int:
        self._require_ready()
        return len(self.dataset)

    def __getitem__(self, index: int) -> Sample:
        self._require_ready()
        position = _position(index, len(self))
        return self._transform(self.dataset[position])

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        self._require_ready()
        positions = tuple(_position(index, len(self)) for index in indexes)
        getitems = getattr(self.dataset, "__getitems__", None)
        if callable(getitems):
            values = getitems(positions)
            if not isinstance(values, Sequence):
                raise TypeError("dataset batch read must return a sequence.")
            samples = list(cast(Sequence[Sample], values))
        else:
            samples = [self.dataset[index] for index in positions]
        if len(samples) != len(positions):
            raise ValueError("dataset batch read returned the wrong sample count.")
        return [self._transform(sample) for sample in samples]

    def sample_id(self, index: int) -> str:
        self._require_ready()
        position = _position(index, len(self))
        value = cast(SampleIdentity, self.dataset).sample_id(position)
        if not isinstance(value, str) or not value:
            raise ValueError("sample_id() must return a non-empty string.")
        return value

    def sample_ids(self, indexes: Sequence[int]) -> tuple[str, ...]:
        self._require_ready()
        positions = tuple(_position(index, len(self)) for index in indexes)
        return resolve_sample_ids(cast(SampleIdentity, self.dataset), positions)

    def global_index(self, index: int) -> int:
        self._require_ready()
        position = _position(index, len(self))
        method = getattr(self.dataset, "global_index", None)
        if not callable(method):
            return position
        value = method(position)
        if type(value) is not int:
            raise TypeError("global_index() must return an integer.")
        return value

    def universe_id(self) -> str | None:
        self._require_ready()
        method = getattr(self.dataset, "universe_id", None)
        if not callable(method):
            return None
        value = method()
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError("universe_id() must return a non-empty string or None.")
        return value

    def cost_row(self, index: int) -> Any:
        self._require_ready()
        return self.dataset.cost_row(_position(index, len(self)))

    def refresh(self) -> DatasetGrowth | None:
        self._ensure_open()
        self._require_ready()
        return self._dataset.refresh()

    def _planning_length(self) -> int:
        self._ensure_open()
        self._require_ready()
        return self._dataset._planning_length()

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        self._require_ready()
        yield from self.dataset._shuffle(
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            num_replicas=num_replicas,
            rank=rank,
        )

    @property
    def sealed(self) -> bool:
        self._require_ready()
        value = getattr(self.dataset, "sealed", True)
        if type(value) is not bool:
            raise TypeError("dataset sealed must be a boolean.")
        return value

    def wait_until(self, count: int, *, timeout: float | None = None) -> None:
        self._require_ready()
        method = getattr(self.dataset, "wait_until", None)
        if not callable(method):
            raise TypeError("dataset does not provide wait_until().")
        method(count, timeout=timeout)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self._dataset, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> AudioWaveformView:
        self._ensure_open()
        self._require_ready()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _transform(self, sample: Sample) -> Sample:
        result = dict(sample)
        for role in self._roles:
            ref = (role, Modality.AUDIO)
            item = result.get(ref)
            if not isinstance(item, AudioItem):
                raise TypeError(f"sample is missing AudioItem at {ref!r}.")
            if AudioView.WAVEFORM in item.views:
                continue
            payload = item.views.get(AudioView.FILE)
            if payload is None:
                raise ValueError(f"audio item at {ref!r} has no FILE view.")
            waveform, source_rate = self._audio_loader(payload)
            target_rate = (
                source_rate if self._sample_rate is None else self._sample_rate
            )
            target_channels = (
                _waveform_channels(waveform)
                if self._channels is None
                else self._channels
            )
            waveform, target_rate = prepare_audio(
                (waveform, source_rate),
                sample_rate=target_rate,
                channels=target_channels,
            )
            if self._trim_to_duration:
                waveform = _trim_duration(waveform, target_rate, item, ref)
            result[ref] = AudioItem(
                views={AudioView.WAVEFORM: (waveform, target_rate)},
                meta=item.meta,
            )
        return result

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("AudioWaveformView is closed.")

    def _require_ready(self) -> None:
        require_prepared(
            self._dataset,
            "AudioWaveformView",
            allow_scan=getattr(self, "_allow_scan", False),
        )


class _SegmentedAudioWaveformView(AudioWaveformView):
    """Preserve immutable source segments through waveform decoding."""

    @property
    def segments(self) -> tuple[DatasetSegment, ...]:
        self._require_ready()
        source = cast(SegmentPartitioned, self.dataset)
        return tuple(
            DatasetSegment(
                segment_id=segment.segment_id,
                start=segment.start,
                sample_count=segment.sample_count,
                dataset=_AudioWaveformSegment(self, segment.dataset),
            )
            for segment in source.segments
        )

    def segment_catalog_id(self) -> str | None:
        self._require_ready()
        identity = getattr(self.dataset, "segment_catalog_id", None)
        if not callable(identity):
            return None
        value = identity()
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError(
                "segment_catalog_id() must return a non-empty string or None."
            )
        return value


class _GrowingAudioWaveformView(_SegmentedAudioWaveformView):
    """Preserve an append-only source catalog through waveform decoding."""

    @property
    def follows_segment_growth(self) -> bool:
        self._require_ready()
        source = cast(GrowingSegmentPartitioned, self.dataset)
        value = source.follows_segment_growth
        if type(value) is not bool:
            raise TypeError("dataset follows_segment_growth must be a boolean.")
        return value


class _AudioWaveformSegment(MapStyleABC):
    """One non-owning decoded view over an immutable source segment."""

    def __init__(
        self,
        view: AudioWaveformView,
        dataset: MapStyleABC,
    ) -> None:
        if not isinstance(view, AudioWaveformView):
            raise TypeError("waveform segment view must be an AudioWaveformView.")
        if not isinstance(dataset, MapStyleABC):
            raise TypeError("waveform segment dataset must be a MapStyleABC.")
        if not isinstance(dataset, SampleIdentity):
            raise TypeError("waveform segment dataset must provide sample_id().")
        self._view = view
        self._dataset = dataset

    def __len__(self) -> int:
        self._view._ensure_open()
        self._view._require_ready()
        return len(self._dataset)

    def __getitem__(self, index: int) -> Sample:
        self._view._ensure_open()
        self._view._require_ready()
        return self._view._transform(self._dataset[_position(index, len(self))])

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        self._view._ensure_open()
        self._view._require_ready()
        positions = tuple(_position(index, len(self)) for index in indexes)
        getitems = getattr(self._dataset, "__getitems__", None)
        if callable(getitems):
            values = getitems(positions)
            if not isinstance(values, Sequence):
                raise TypeError("segment dataset batch read must return a sequence.")
            samples = list(cast(Sequence[Sample], values))
        else:
            samples = [self._dataset[index] for index in positions]
        if len(samples) != len(positions):
            raise ValueError(
                "segment dataset batch read returned the wrong sample count."
            )
        return [self._view._transform(sample) for sample in samples]

    def sample_id(self, index: int) -> str:
        self._view._ensure_open()
        self._view._require_ready()
        value = cast(SampleIdentity, self._dataset).sample_id(
            _position(index, len(self))
        )
        if not isinstance(value, str) or not value:
            raise ValueError("segment sample_id() must return a non-empty string.")
        return value

    def sample_ids(self, indexes: Sequence[int]) -> tuple[str, ...]:
        self._view._ensure_open()
        self._view._require_ready()
        positions = tuple(_position(index, len(self)) for index in indexes)
        return resolve_sample_ids(cast(SampleIdentity, self._dataset), positions)

    def global_index(self, index: int) -> int:
        self._view._ensure_open()
        self._view._require_ready()
        return _position(index, len(self))

    def cost_row(self, index: int) -> Any:
        self._view._ensure_open()
        self._view._require_ready()
        return self._dataset.cost_row(_position(index, len(self)))


def _waveform_channels(waveform: Any) -> int:
    ndim = getattr(waveform, "ndim", None)
    if ndim == 1:
        return 1
    if ndim == 2:
        return int(waveform.shape[0])
    raise ValueError("loaded waveform must have shape [channels, time].")


def _trim_duration(
    waveform: Any,
    sample_rate: int,
    item: AudioItem,
    ref: tuple[Role, Modality],
) -> Any:
    duration = item.meta.get(AudioMeta.DURATION)
    if (
        isinstance(duration, bool)
        or not isinstance(duration, Real)
        or not isfinite(float(duration))
        or duration < 0
    ):
        raise ValueError(f"audio item at {ref!r} has invalid duration metadata.")
    expected_samples = round(float(duration) * sample_rate)
    if waveform.shape[-1] < expected_samples:
        raise ValueError(
            f"audio item at {ref!r} is shorter than its duration metadata."
        )
    return waveform[..., :expected_samples]


def _optional_positive_int(name: str, value: int | None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer or None.")
    if value <= 0:
        raise ValueError(f"{name} must be positive when set.")


def _position(index: int, length: int) -> int:
    position = operator.index(index)
    if position < 0:
        position += length
    if position < 0 or position >= length:
        raise IndexError("dataset index out of range")
    return position


__all__ = ["AudioWaveformView", "NamespacedConcatDataset"]
