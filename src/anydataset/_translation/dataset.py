"""Replayable dataset adapters for machine translation branches."""

from __future__ import annotations

import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from ..dataset import DatasetUniverse, SelectionView
from ..dataset._guards import require_prepared
from ..dataset._identity import resolve_sample_ids
from ..dataset.abc import DatasetGrowth, MapStyleABC
from ..dataset.metadata import Metadata
from ..dataset.universe import SampleIdentity
from ..provider import translation_request
from ..types import Lang, Modality, Role, Sample, TextItem, TextMeta, TextView

if TYPE_CHECKING:
    from ..dataset.cost.source import CostSource
    from ..dataset._costs import CostFn


DatasetFactory = Callable[[], Any]
WorkMetric = Callable[[Any], int | float]


class DatasetAdapter(MapStyleABC):
    """Own one mapped dataset while preserving loading and lineage contracts."""

    def __init__(self, dataset: MapStyleABC, *, allow_scan: bool = False) -> None:
        if not isinstance(dataset, MapStyleABC):
            raise TypeError("dataset must be a map-style dataset.")
        if not isinstance(dataset, SampleIdentity):
            raise TypeError("dataset must provide stable sample_id().")
        if type(allow_scan) is not bool:
            raise TypeError("allow_scan must be a boolean.")
        self._dataset = dataset
        self._allow_scan = allow_scan
        self._closed = False

    @property
    def dataset(self) -> MapStyleABC:
        self._ensure_open()
        self._require_ready()
        return self._dataset

    @property
    def metadata(self) -> Metadata:
        return self.dataset.metadata

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        positions = tuple(_position(index, len(self)) for index in indexes)
        getitems = getattr(self.dataset, "__getitems__", None)
        if callable(getitems):
            values = getitems(positions)
            if not isinstance(values, Sequence):
                raise TypeError("dataset batch read must return a sequence.")
            if len(values) != len(positions):
                raise ValueError("dataset batch read returned the wrong sample count.")
            return list(cast(Sequence[Sample], values))
        return [self.dataset[index] for index in positions]

    def sample_id(self, index: int) -> str:
        identity = cast(SampleIdentity, self.dataset)
        value = identity.sample_id(_position(index, len(self)))
        if not isinstance(value, str) or not value:
            raise ValueError("sample_id() must return a non-empty string.")
        return value

    def sample_ids(self, indexes: Sequence[int]) -> tuple[str, ...]:
        raw = tuple(operator.index(index) for index in indexes)
        positions = raw
        if any(index < 0 for index in raw):
            length = len(self)
            positions = tuple(_position(index, length) for index in raw)
        return resolve_sample_ids(cast(SampleIdentity, self.dataset), positions)

    def global_index(self, index: int) -> int:
        position = _position(index, len(self))
        method = getattr(self.dataset, "global_index", None)
        if not callable(method):
            return position
        value = method(position)
        if type(value) is not int:
            raise TypeError("global_index() must return an integer.")
        return value

    def refresh(self) -> DatasetGrowth | None:
        return self.dataset.refresh()

    def _planning_length(self) -> int:
        return self.dataset._planning_length()

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ):
        yield from self.dataset._shuffle(
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            num_replicas=num_replicas,
            rank=rank,
        )

    @property
    def sealed(self) -> bool:
        return dataset_sealed(self.dataset)

    def wait_until(self, count: int, *, timeout: float | None = None) -> None:
        method = getattr(self.dataset, "wait_until", None)
        if not callable(method):
            raise TypeError("dataset does not provide wait_until().")
        if timeout is None:
            method(count)
        else:
            method(count, timeout=timeout)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close_dataset(self._dataset)

    def __enter__(self) -> DatasetAdapter:
        self._ensure_open()
        enter = getattr(self.dataset, "__enter__", None)
        if callable(enter):
            enter()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("dataset is closed.")

    def _require_ready(self) -> None:
        require_prepared(
            self._dataset,
            "DatasetAdapter",
            # Older pickles do not carry this field; default to the safe
            # fail-fast behavior when restoring them.
            allow_scan=getattr(self, "_allow_scan", False),
        )


class TranslationRequestDataset(DatasetAdapter):
    def __init__(
        self,
        dataset: MapStyleABC,
        *,
        source_role: Role,
        target_role: Role,
        target_language: Lang,
        input_id: str,
        allow_scan: bool = False,
    ) -> None:
        super().__init__(dataset, allow_scan=allow_scan)
        self.source_role = source_role
        self.target_role = target_role
        self.target_language = target_language
        self.input_id = input_id

    def __getitem__(self, index: int) -> Sample:
        return self._request(self.dataset[_position(index, len(self))])

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        return [self._request(sample) for sample in super().__getitems__(indexes)]

    def universe_id(self) -> str:
        return self.input_id

    def _request(self, sample: Sample) -> Sample:
        source_ref = (self.source_role, Modality.TEXT)
        source = _source_item(sample, self.source_role)
        return translation_request(
            {source_ref: source},
            self.target_language,
            source_role=self.source_role,
            target_role=self.target_role,
        )


class QualifiedDataset(DatasetAdapter):
    def __init__(
        self,
        dataset: MapStyleABC,
        *,
        branch_id: str,
        allow_scan: bool = False,
    ) -> None:
        super().__init__(dataset, allow_scan=allow_scan)
        self.branch_id = branch_id

    def __getitem__(self, index: int) -> Sample:
        return self.dataset[_position(index, len(self))]

    def sample_id(self, index: int) -> str:
        return f"{self.branch_id}:{super().sample_id(index)}"

    def sample_ids(self, indexes: Sequence[int]) -> tuple[str, ...]:
        return tuple(
            f"{self.branch_id}:{value}" for value in super().sample_ids(indexes)
        )

    def universe_id(self) -> str:
        return f"machine-translation-branch-v3:{self.branch_id}:{len(self)}"


@dataclass(frozen=True)
class SourceConfig:
    source_id: str
    dataset_factory: DatasetFactory = field(repr=False)


@dataclass(frozen=True)
class BranchConfig:
    source: SourceConfig = field(repr=False)
    branch_id: str
    source_role: Role
    target_role: Role
    target_language: Lang
    selection_factory: DatasetFactory | None = field(default=None, repr=False)
    costs: CostSource | CostFn | None = field(default=None, repr=False)
    cost_name: str = "cost"
    max_batch_memory: int | None = None
    work_metrics: Mapping[str, WorkMetric] = field(default_factory=dict, repr=False)

    @property
    def qualified_id(self) -> str:
        return f"{self.source.source_id}:{self.branch_id}"


@dataclass(frozen=True)
class TranslationRequestFactory:
    branch: BranchConfig
    dataset_factory: DatasetFactory = field(repr=False)

    @property
    def input_id(self) -> str:
        value = self.branch
        return (
            "translation-request-v3:"
            f"{value.source.source_id}:"
            f"{value.source_role.value}>"
            f"{value.target_role.value}:{value.target_language.value}"
        )

    def __call__(self) -> DatasetUniverse | SelectionView:
        source: Any | None = None
        try:
            source = self.dataset_factory()
            result = _request_dataset(source, self.branch, self.input_id)
            source = None
            return result
        finally:
            close_dataset(source)


def dataset_sealed(dataset: object) -> bool:
    value = getattr(dataset, "sealed", True)
    if type(value) is not bool:
        raise TypeError("dataset sealed must be a boolean when provided.")
    return value


def close_dataset(value: object | None) -> None:
    if value is None:
        return
    close = getattr(value, "close", None)
    if callable(close):
        close()


def _request_dataset(
    source: object,
    branch: BranchConfig,
    input_id: str,
) -> DatasetUniverse | SelectionView:
    def request(dataset: MapStyleABC) -> TranslationRequestDataset:
        return TranslationRequestDataset(
            dataset,
            source_role=branch.source_role,
            target_role=branch.target_role,
            target_language=branch.target_language,
            input_id=input_id,
        )

    if isinstance(source, SelectionView):
        target = DatasetUniverse(request(source.universe))
        return source.rebase(target)
    if isinstance(source, DatasetUniverse):
        return DatasetUniverse(request(source))
    if not isinstance(source, MapStyleABC):
        raise TypeError("dataset_factory must return a map-style dataset.")
    return DatasetUniverse(request(source))


def _source_item(sample: Sample, role: Role) -> TextItem:
    item = sample.get((role, Modality.TEXT))
    if not isinstance(item, TextItem):
        raise TypeError(f"translation role {role.value!r} must contain text.")
    text = item.views.get(TextView.TEXT)
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"translation role {role.value!r} text must be non-empty.")
    language = item.meta.get(TextMeta.LANG)
    if not isinstance(language, Lang) or language is Lang.UND:
        raise ValueError(
            f"translation role {role.value!r} text requires a declared language."
        )
    return item


def _position(index: int, length: int) -> int:
    position = operator.index(index)
    if position < 0:
        position += length
    if position < 0 or position >= length:
        raise IndexError("dataset index out of range")
    return position


__all__ = [
    "BranchConfig",
    "DatasetFactory",
    "QualifiedDataset",
    "SourceConfig",
    "TranslationRequestFactory",
    "WorkMetric",
    "close_dataset",
    "dataset_sealed",
]
