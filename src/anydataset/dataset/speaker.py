from __future__ import annotations

from types import TracebackType

import hashlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import Literal, Protocol, cast

from ..types import Modality, Role, Sample, TextItem, TextMeta, TextView
from .abc import DatasetGrowth, MapStyleABC
from ._guards import require_prepared
from .metadata import Metadata

SpeakerMode = Literal["aligned", "cycle", "random"]
TextRef = tuple[Role, Modality]


class _MapDataset(Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> Sample: ...


class SpeakerAssignment:
    """Assign one speaker id sequence to a text reference."""

    def __init__(
        self,
        speaker_ids: Sequence[str],
        mode: SpeakerMode = "aligned",
        *,
        seed: int = 0,
    ) -> None:
        self._mode: SpeakerMode = _speaker_mode(mode)
        self._speaker_ids: tuple[str, ...] = _speaker_ids(
            speaker_ids,
            allow_empty=self._mode == "aligned",
        )
        self._seed = _integer(seed, "seed")

    @property
    def speaker_ids(self) -> tuple[str, ...]:
        return self._speaker_ids

    @property
    def mode(self) -> SpeakerMode:
        return self._mode

    @property
    def seed(self) -> int:
        return self._seed


class SpeakerIdDataset(MapStyleABC):
    """Add speaker views to one or more text items without changing length."""

    def __init__(
        self,
        dataset: _MapDataset,
        assignments: Mapping[TextRef, SpeakerAssignment],
        *,
        allow_scan: bool = False,
    ) -> None:
        if type(allow_scan) is not bool:
            raise TypeError("allow_scan must be a boolean.")
        require_prepared(dataset, "SpeakerIdDataset", allow_scan=allow_scan)
        self._dataset: _MapDataset = dataset
        self._allow_scan = allow_scan
        self._assignments: dict[TextRef, SpeakerAssignment] = _assignments(
            assignments,
            dataset_length=len(dataset),
        )
        self._closed = False

    @property
    def dataset(self) -> _MapDataset:
        return self._dataset

    @property
    def assignments(self) -> Mapping[TextRef, SpeakerAssignment]:
        return MappingProxyType(self._assignments)

    @property
    def metadata(self) -> Metadata:
        self._ensure_open()
        self._require_ready()
        if not isinstance(self.dataset, MapStyleABC):
            raise NotImplementedError(
                "Speaker input has no explicit metadata capability."
            )
        metadata = self.dataset.metadata
        if any(
            field.key[:2] in self._assignments and field.key[2] == TextView.SPEAKERS
            for field in metadata.fields
        ):
            raise NotImplementedError(
                "Assigned speaker views require new metadata facts."
            )
        return metadata

    def __len__(self) -> int:
        self._ensure_open()
        self._require_ready()
        return len(self.dataset)

    def __getitem__(self, index: int) -> Sample:
        self._ensure_open()
        self._require_ready()
        return self._assign(index, self.dataset[index])

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        self._ensure_open()
        self._require_ready()
        positions = tuple(indexes)
        getitems = getattr(self.dataset, "__getitems__", None)
        if callable(getitems):
            values = getitems(positions)
            if not isinstance(values, Sequence):
                raise TypeError("speaker input batch must return a sequence.")
            samples = list(cast(Sequence[Sample], values))
            if len(samples) != len(positions):
                raise ValueError("speaker input batch returned the wrong sample count.")
        else:
            samples = [self.dataset[index] for index in positions]
        return [
            self._assign(index, sample)
            for index, sample in zip(positions, samples, strict=True)
        ]

    def refresh(self) -> DatasetGrowth | None:
        self._require_ready()
        method = getattr(self.dataset, "refresh", None)
        if not callable(method):
            return None
        return cast(DatasetGrowth | None, method())

    def _planning_length(self) -> int:
        self._require_ready()
        method = getattr(self.dataset, "_planning_length", None)
        if callable(method):
            value = method()
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    "speaker input _planning_length() must return an integer."
                )
            if value < 0:
                raise ValueError(
                    "speaker input _planning_length() must be non-negative."
                )
            return value
        return len(self.dataset)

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
        method = getattr(self.dataset, "_shuffle", None)
        if callable(method):
            shuffle_method = cast(
                Callable[..., Iterable[Sequence[int]]],
                method,
            )
            yield from shuffle_method(
                shuffle=shuffle,
                seed=seed,
                epoch=epoch,
                num_replicas=num_replicas,
                rank=rank,
            )
            return
        yield from super()._shuffle(
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            num_replicas=num_replicas,
            rank=rank,
        )

    def wait_until(self, count: int, *, timeout: float | None = None) -> None:
        self._require_ready()
        method = getattr(self.dataset, "wait_until", None)
        if not callable(method):
            raise TypeError("speaker input does not provide wait_until().")
        if timeout is None:
            method(count)
        else:
            method(count, timeout=timeout)

    @property
    def sealed(self) -> bool:
        self._ensure_open()
        self._require_ready()
        value = getattr(self.dataset, "sealed", True)
        if type(value) is not bool:
            raise TypeError("speaker input sealed must be a boolean when provided.")
        return value

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self._dataset, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> SpeakerIdDataset:
        self._ensure_open()
        self._require_ready()
        enter = getattr(self.dataset, "__enter__", None)
        if callable(enter):
            enter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _assign(self, index: int, value: Sample) -> Sample:
        sample = dict(value)
        for text_ref, assignment in self._assignments.items():
            speaker_id = _speaker_for_index(
                index,
                assignment.speaker_ids,
                assignment.mode,
                assignment.seed,
            )
            item = sample.get(text_ref)
            if not isinstance(item, TextItem):
                raise TypeError(f"{text_ref!r} must contain a TextItem.")
            existing = item.views.get(TextView.SPEAKERS)
            if existing is not None and existing != speaker_id:
                raise ValueError(
                    f"sample {index} already has speaker id {existing!r} at "
                    f"{text_ref!r}, but assignment selected {speaker_id!r}."
                )
            sample[text_ref] = TextItem(
                views={**item.views, TextView.SPEAKERS: speaker_id},
                meta=item.meta,
            )
        return sample

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("SpeakerIdDataset is closed.")

    def _require_ready(self) -> None:
        require_prepared(
            self._dataset,
            "SpeakerIdDataset",
            allow_scan=getattr(self, "_allow_scan", False),
        )


class SpeakerCartesianDataset:
    """Expand one text reference over every configured speaker id."""

    def __init__(
        self,
        dataset: _MapDataset,
        speaker_ids: Sequence[str],
        text_ref: TextRef = (Role.DEFAULT, Modality.TEXT),
        *,
        allow_scan: bool = False,
    ) -> None:
        if type(allow_scan) is not bool:
            raise TypeError("allow_scan must be a boolean.")
        require_prepared(dataset, "SpeakerCartesianDataset", allow_scan=allow_scan)
        self._dataset: _MapDataset = dataset
        self._allow_scan = allow_scan
        self._speaker_ids: tuple[str, ...] = _speaker_ids(speaker_ids)
        self._text_ref: TextRef = _text_ref(text_ref)

    @property
    def dataset(self) -> _MapDataset:
        return self._dataset

    @property
    def speaker_ids(self) -> tuple[str, ...]:
        return self._speaker_ids

    @property
    def text_ref(self) -> TextRef:
        return self._text_ref

    def __len__(self) -> int:
        self._require_ready()
        return len(self.dataset) * len(self.speaker_ids)

    def __getitem__(self, index: int) -> Sample:
        self._require_ready()
        source_index, speaker_index = speaker_cartesian_indexes(
            index,
            len(self.speaker_ids),
        )
        sample = dict(self.dataset[source_index])
        speaker_id = self.speaker_ids[speaker_index]
        item = sample.get(self.text_ref)
        if not isinstance(item, TextItem):
            raise TypeError(f"{self.text_ref!r} must contain a TextItem.")
        existing = item.views.get(TextView.SPEAKERS)
        if existing is not None and existing != speaker_id:
            raise ValueError(
                f"source sample {source_index} already has speaker id "
                f"{existing!r}, but assignment selected {speaker_id!r}."
            )
        sample[self.text_ref] = TextItem(
            views={**item.views, TextView.SPEAKERS: speaker_id},
            meta={
                **item.meta,
                TextMeta.SOURCE_INDEX: source_index,
            },
        )
        return sample

    def _require_ready(self) -> None:
        require_prepared(
            self._dataset,
            "SpeakerCartesianDataset",
            allow_scan=getattr(self, "_allow_scan", False),
        )


def speaker_for_index(
    index: object,
    speaker_ids: Sequence[str],
    mode: SpeakerMode,
    *,
    seed: int = 0,
) -> str:
    resolved_mode = _speaker_mode(mode)
    return _speaker_for_index(
        index,
        _speaker_ids(speaker_ids, allow_empty=resolved_mode == "aligned"),
        resolved_mode,
        _integer(seed, "seed"),
    )


def _speaker_for_index(
    index: object,
    speaker_ids: tuple[str, ...],
    mode: SpeakerMode,
    seed: int,
) -> str:
    resolved_index = _integer(index, "index")
    if mode == "aligned":
        if resolved_index >= len(speaker_ids):
            raise IndexError("speaker index exceeds aligned speaker list.")
        return speaker_ids[resolved_index]
    if mode == "cycle":
        return speaker_ids[resolved_index % len(speaker_ids)]
    payload = f"anydataset-speaker-v1:{seed}:{resolved_index}".encode("ascii")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return speaker_ids[int.from_bytes(digest, "big") % len(speaker_ids)]


def speaker_cartesian_indexes(index: object, speaker_count: object) -> tuple[int, int]:
    resolved_index = _integer(index, "index")
    resolved_count = _integer(speaker_count, "speaker_count")
    if resolved_count <= 0:
        raise ValueError("speaker_count must be positive.")
    return divmod(resolved_index, resolved_count)


def _assignments(
    value: object,
    *,
    dataset_length: int,
) -> dict[TextRef, SpeakerAssignment]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError("assignments must be a non-empty mapping.")
    raw_assignments = cast(Mapping[object, object], value)
    assignments: dict[TextRef, SpeakerAssignment] = {}
    for ref, assignment in raw_assignments.items():
        text_ref = _text_ref(ref)
        if not isinstance(assignment, SpeakerAssignment):
            raise TypeError("assignment values must be SpeakerAssignment instances.")
        if (
            assignment.mode == "aligned"
            and len(assignment.speaker_ids) != dataset_length
        ):
            raise ValueError(
                f"aligned speaker ids for {text_ref!r} must match dataset length."
            )
        assignments[text_ref] = assignment
    return assignments


def _speaker_ids(value: object, *, allow_empty: bool = False) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise TypeError("speaker_ids must be a sequence of strings.")
    speakers = tuple(_speaker_id(item) for item in value)
    if not speakers and not allow_empty:
        raise ValueError("speaker_ids must not be empty.")
    return speakers


def _speaker_id(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("speaker ids must be non-empty strings.")
    return value


def _speaker_mode(value: object) -> SpeakerMode:
    if value == "aligned":
        return "aligned"
    if value == "cycle":
        return "cycle"
    if value == "random":
        return "random"
    raise ValueError("mode must be 'aligned', 'cycle', or 'random'.")


def _text_ref(value: object) -> TextRef:
    if not isinstance(value, tuple):
        raise TypeError("text references must be (Role, Modality.TEXT) tuples.")
    ref = cast(tuple[object, ...], value)
    if len(ref) != 2 or not isinstance(ref[0], Role) or ref[1] is not Modality.TEXT:
        raise TypeError("text references must be (Role, Modality.TEXT) tuples.")
    return cast(TextRef, ref)


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < 0:
        raise ValueError(f"{name} must be non-negative.")
    return value
