from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from typing_extensions import Unpack

from ..dataset._selection import selected_index_groups
from ..dataset.abc import MapStyleABC
from ..types import Spec
from ..types.item import Sample
from ._selection import selected_index
from .cache.identity import (
    filter_base,
    filter_spec,
    filter_universe,
)
from .cache.generations import GenerationLease, lease_filter_generation
from .cache.storage import read_metrics, read_partitions
from .rules import normalized_labels, validate_string
from .runtime.apply import _AppliedFilter, apply_filter
from .runtime.options import options as apply_options
from .types import (
    DatasetFactory,
    FilterApplyReport,
    FilterApplyKwargs,
    FilterDecision,
    FilterFactory,
    FilterLabel,
    FilterPredicate,
    _Index,
)

if TYPE_CHECKING:
    from .decision import DecisionView

def _unavailable_filter_factory() -> FilterPredicate:
    raise RuntimeError("cached filtered dataset cannot rebuild its upstream rule.")


class FilterRule:
    __slots__ = ("_content_id", "_factory", "_name", "_rule_id", "_version")

    def __init__(
        self,
        name: str,
        factory: FilterFactory,
        *,
        rule_id: str | None = None,
        version: str | None = None,
        content_id: str | None = None,
    ) -> None:
        validate_string("name", name)
        if not callable(factory):
            raise TypeError("factory must be callable.")
        if rule_id is not None:
            validate_string("rule_id", rule_id)
        if version is not None:
            validate_string("version", version)
        if content_id is not None:
            validate_string("content_id", content_id)
        self._name = name
        self._factory = factory
        self._rule_id = name if rule_id is None else rule_id
        self._version = version
        self._content_id = content_id

    def __repr__(self) -> str:
        fields = [f"name={self.name!r}", f"factory={self.factory!r}"]
        if self.rule_id != self.name:
            fields.append(f"rule_id={self.rule_id!r}")
        if self.version is not None:
            fields.append(f"version={self.version!r}")
        if self.content_id is not None:
            fields.append(f"content_id={self.content_id!r}")
        return f"FilterRule({', '.join(fields)})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FilterRule):
            return NotImplemented
        return (
            self.name == other.name
            and self.rule_id == other.rule_id
            and self.version == other.version
            and self.content_id == other.content_id
        )

    def __hash__(self) -> int:
        return hash((self.name, self.rule_id, self.version, self.content_id))

    def __setstate__(self, state: object) -> None:
        if not isinstance(state, tuple) or len(state) != 2:
            raise TypeError("invalid FilterRule pickle state.")
        namespace, slots = state
        if namespace is not None or not isinstance(slots, dict):
            raise TypeError("invalid FilterRule pickle state.")
        try:
            name = slots["_name"]
            factory = slots["_factory"]
        except KeyError as exc:
            raise ValueError("FilterRule pickle state is missing required fields.") from exc
        self.__init__(
            name,
            factory,
            rule_id=slots.get("_rule_id"),
            version=slots.get("_version"),
            content_id=slots.get("_content_id"),
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def factory(self) -> FilterFactory:
        return self._factory

    @property
    def rule_id(self) -> str:
        return self._rule_id

    @property
    def version(self) -> str | None:
        return self._version

    @property
    def content_id(self) -> str | None:
        return self._content_id

    def apply(
        self,
        *,
        dataset_factory: DatasetFactory,
        labels: FilterLabel | Sequence[FilterLabel] | None = None,
        **apply_kwargs: Unpack[FilterApplyKwargs],
    ) -> FilteredDataset:
        return FilteredDataset(
            self.name,
            self.factory,
            rule_id=self.rule_id,
            version=self.version,
            content_id=self.content_id,
            dataset_factory=dataset_factory,
            labels=labels,
            **apply_kwargs,
        )

    def bind(
        self,
        *,
        dataset_factory: DatasetFactory,
        labels: FilterLabel | Sequence[FilterLabel] | None = None,
        input_id: str | None = None,
        metrics: bool = False,
        max_new_samples: int = 100_000,
    ) -> DecisionView:
        """Bind this rule to bounded explicit decision production."""

        from .decision import DecisionView

        selected = ("accept",) if labels is None else normalized_labels(labels)
        return DecisionView(
            rule=self,
            dataset_factory=dataset_factory,
            labels=selected,
            input_id=input_id,
            metrics=metrics,
            max_new_samples=max_new_samples,
        )

    def apply_with_report(
        self,
        *,
        dataset_factory: DatasetFactory,
        labels: FilterLabel | Sequence[FilterLabel] | None = None,
        **apply_kwargs: Unpack[FilterApplyKwargs],
    ) -> FilterApplyResult:
        return FilteredDataset._apply_with_report(
            self.name,
            self.factory,
            rule_id=self.rule_id,
            version=self.version,
            content_id=self.content_id,
            dataset_factory=dataset_factory,
            labels=labels,
            **apply_kwargs,
        )


class _FilterCache:
    __slots__ = (
        "_base",
        "_cache_path",
        "_counts",
        "_dataset_factory",
        "_indexes",
        "_input_id",
        "_labels",
        "_lease",
        "_metrics_path",
        "_rule",
    )

    def __init__(
        self,
        base: MapStyleABC,
        partitions: Mapping[str, _Index],
        rule: FilterRule,
        cache_path: Path,
        dataset_factory: DatasetFactory,
        lease: GenerationLease,
        metrics_path: Path | None = None,
        input_id: str | None = None,
        allow_logical: bool = False,
    ) -> None:
        base = filter_base(
            base,
            input_id=input_id,
            allow_logical=allow_logical,
        )
        if not isinstance(rule, FilterRule):
            raise TypeError("rule must be a FilterRule.")
        cache_path = Path(cache_path)
        if not isinstance(lease, GenerationLease):
            raise TypeError("lease must be a GenerationLease.")
        if lease.path != cache_path:
            raise ValueError("lease must pin the filter cache generation.")
        normalized = {key: indices for key, indices in partitions.items()}
        self._base = base
        self._indexes = MappingProxyType(normalized)
        self._labels = tuple(normalized)
        self._counts = MappingProxyType(
            {key: len(indices) for key, indices in normalized.items()}
        )
        self._dataset_factory = dataset_factory
        self._rule = rule
        self._cache_path = cache_path
        self._lease = lease
        self._metrics_path = None if metrics_path is None else Path(metrics_path)
        self._input_id = input_id

    def __repr__(self) -> str:
        return (
            "_FilterCache("
            f"base={self.base!r}, "
            f"labels={self.labels!r}, "
            f"rule={self.rule!r}, "
            f"cache_path={self.cache_path!r}, "
            f"metrics_path={self.metrics_path!r}"
            ")"
        )

    def __reduce__(self):
        return (
            _restore_filter_cache,
            (
                self.dataset_factory,
                self.rule.name,
                self.cache_path,
                self.metrics_path,
                self.input_id,
                self.rule.rule_id,
                self.rule.version,
                self.rule.content_id,
            ),
        )

    @property
    def base(self) -> MapStyleABC:
        return self._base

    @property
    def labels(self) -> tuple[str, ...]:
        return self._labels

    @property
    def counts(self) -> MappingProxyType[str, int]:
        return self._counts

    @property
    def partitions(self) -> MappingProxyType[str, tuple[int, ...]]:
        return MappingProxyType(
            {key: tuple(indices) for key, indices in self._indexes.items()}
        )

    def iter_partitions(self) -> Iterator[tuple[str, Iterator[int]]]:
        """Yield partition labels with lazy index iterators."""

        for partition_label, indices in self._indexes.items():
            yield partition_label, iter(indices)

    @property
    def rule(self) -> FilterRule:
        return self._rule

    @property
    def cache_path(self) -> Path:
        return self._cache_path

    @property
    def metrics_path(self) -> Path | None:
        return self._metrics_path

    @property
    def input_id(self) -> str | None:
        return self._input_id

    @property
    def dataset_factory(self) -> DatasetFactory:
        return self._dataset_factory

    @property
    def spec(self) -> Spec:
        return filter_spec(self.base)

    def iter_metrics(self) -> Iterable[Mapping[str, Any]]:
        if self.metrics_path is None:
            raise ValueError("filtered dataset does not include metrics.")
        yield from read_metrics(self.metrics_path)

    def close(self) -> None:
        """Release this decision generation lease without owning its dataset."""

        self._lease.close()


class FilteredDataset(MapStyleABC):
    __slots__ = ("_cache", "_dataset_factory", "_indices", "_labels")

    def __init__(
        self,
        name: str,
        factory: FilterFactory,
        *,
        rule_id: str | None = None,
        version: str | None = None,
        content_id: str | None = None,
        dataset_factory: DatasetFactory,
        labels: FilterLabel | Sequence[FilterLabel] | None = None,
        **apply_kwargs: Unpack[FilterApplyKwargs],
    ) -> None:
        normalized = None if labels is None else normalized_labels(labels)
        options = apply_options(apply_kwargs)
        rule = FilterRule(
            name,
            factory,
            rule_id=rule_id,
            version=version,
            content_id=content_id,
        )
        applied = apply_filter(
            rule,
            input_id=options["input_id"],
            metrics=options["metrics"],
            device=options["device"],
            batch_size=options["batch_size"],
            num_workers=options["num_workers"],
            prefetch_factor=options["prefetch_factor"],
            commit_samples=options["commit_samples"],
            max_shard_samples=options["max_shard_samples"],
            write_workers=options["write_workers"],
            write_prefetch=options["write_prefetch"],
            worker_timeout=options["worker_timeout"],
            runtime=options["runtime"],
            rebuild=options["rebuild"],
            dataset_factory=dataset_factory,
            with_report=False,
        )
        self._bind_cache(
            _cache_from_applied(
                applied,
                rule,
                dataset_factory,
                input_id=options["input_id"],
            ),
            labels=normalized,
        )

    @classmethod
    def _apply_with_report(
        cls,
        name: str,
        factory: FilterFactory,
        *,
        rule_id: str | None = None,
        version: str | None = None,
        content_id: str | None = None,
        dataset_factory: DatasetFactory,
        labels: FilterLabel | Sequence[FilterLabel] | None = None,
        **apply_kwargs: Unpack[FilterApplyKwargs],
    ) -> FilterApplyResult:
        normalized = None if labels is None else normalized_labels(labels)
        options = apply_options(apply_kwargs)
        rule = FilterRule(
            name,
            factory,
            rule_id=rule_id,
            version=version,
            content_id=content_id,
        )
        applied = apply_filter(
            rule,
            input_id=options["input_id"],
            metrics=options["metrics"],
            device=options["device"],
            batch_size=options["batch_size"],
            num_workers=options["num_workers"],
            prefetch_factor=options["prefetch_factor"],
            commit_samples=options["commit_samples"],
            max_shard_samples=options["max_shard_samples"],
            write_workers=options["write_workers"],
            write_prefetch=options["write_prefetch"],
            worker_timeout=options["worker_timeout"],
            runtime=options["runtime"],
            rebuild=options["rebuild"],
            dataset_factory=dataset_factory,
            with_report=True,
        )
        dataset = cls._from_cache(
            _cache_from_applied(
                applied,
                rule,
                dataset_factory,
                input_id=options["input_id"],
            ),
            labels=normalized,
        )
        report = applied.report
        if report is None:
            raise RuntimeError("filter apply report was not collected.")
        return FilterApplyResult(dataset=dataset, report=report)

    def _bind_cache(
        self,
        cache: _FilterCache,
        *,
        labels: tuple[str, ...] | None,
    ) -> None:
        normalized = selected_labels(labels, cache.labels)
        self._cache = cache
        self._indices = selected_index(cache._indexes, normalized)
        self._labels = normalized
        self._dataset_factory = _make_filtered_dataset_factory(
            cache.dataset_factory,
            cache.rule,
            normalized,
            cache.cache_path,
            cache.metrics_path,
            cache.input_id,
        )

    @classmethod
    def _from_cache(
        cls,
        cache: _FilterCache,
        *,
        labels: FilterLabel | Sequence[FilterLabel] | None = None,
    ) -> FilteredDataset:
        instance = cls.__new__(cls)
        normalized = None if labels is None else normalized_labels(labels)
        instance._bind_cache(cache, labels=normalized)
        return instance

    @classmethod
    def _from_generation(
        cls,
        base: MapStyleABC,
        rule: FilterRule,
        cache_path: Path,
        labels: Sequence[str],
        *,
        dataset_factory: DatasetFactory,
        metrics_path: Path | None = None,
        input_id: str | None = None,
    ) -> FilteredDataset:
        generation = lease_filter_generation(cache_path)
        try:
            cache = _FilterCache(
                base,
                read_partitions(generation.path),
                rule,
                generation.path,
                lease=generation.lease,
                dataset_factory=dataset_factory,
                metrics_path=metrics_path,
                input_id=input_id,
            )
            return cls._from_cache(cache, labels=tuple(labels))
        except Exception:
            generation.lease.close()
            raise

    def __repr__(self) -> str:
        return (
            "FilteredDataset("
            f"base={self.base!r}, "
            f"count={len(self)}, "
            f"labels={self.labels!r}, "
            f"rule={self.rule!r}, "
            f"cache_path={self.cache_path!r}"
            ")"
        )

    def __reduce__(self):
        return _restore_filtered_dataset, (self._cache, self.labels)

    @property
    def base(self) -> MapStyleABC:
        return self._cache.base

    @property
    def indices(self) -> tuple[int, ...]:
        return tuple(self._indices)

    def iter_indices(self) -> Iterator[int]:
        """Iterate selected physical indexes without materializing a tuple."""

        yield from self._indices

    def iter_partitions(self) -> Iterator[tuple[str, Iterator[int]]]:
        """Yield selected labels with lazy physical-index iterators."""

        for partition_label in self.labels:
            indexes = self._cache._indexes.get(partition_label, ())
            yield partition_label, iter(indexes)

    def global_index(self, index: int) -> int:
        return int(self._indices[index])

    @property
    def available_labels(self) -> tuple[str, ...]:
        return self._cache.labels

    @property
    def labels(self) -> tuple[str, ...]:
        return self._labels

    @property
    def counts(self) -> MappingProxyType[str, int]:
        return MappingProxyType(
            {key: self._cache.counts.get(key, 0) for key in self.labels}
        )

    @property
    def available_counts(self) -> MappingProxyType[str, int]:
        return self._cache.counts

    @property
    def rule(self) -> FilterRule:
        return self._cache.rule

    @property
    def cache_path(self) -> Path:
        return self._cache.cache_path

    @property
    def metrics_path(self) -> Path | None:
        return self._cache.metrics_path

    @property
    def input_id(self) -> str | None:
        return self._cache.input_id

    @property
    def dataset_factory(self) -> DatasetFactory:
        return self._dataset_factory

    @property
    def spec(self) -> Spec:
        return filter_spec(self.base)

    def select_by(self, *labels: FilterLabel) -> FilteredDataset:
        return type(self)._from_cache(self._cache, labels=labels)

    def iter_metrics(self) -> Iterable[Mapping[str, Any]]:
        yield from self._cache.iter_metrics()

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, index: int) -> Sample:
        return filter_universe(self.base)[self._indices[index]]

    def cost_row(self, index: int) -> Any:
        return filter_universe(self.base).cost_row(self._indices[index])

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        yield from selected_index_groups(
            filter_universe(self.base),
            self._indices,
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            num_replicas=num_replicas,
            rank=rank,
        )


@dataclass(frozen=True)
class FilterApplyResult:
    dataset: FilteredDataset
    report: FilterApplyReport


@dataclass(frozen=True)
class FilteredDatasetFactory:
    base: DatasetFactory
    rule_name: str
    labels: tuple[str, ...]
    cache_path: Path
    metrics_path: Path | None
    input_id: str | None
    rule_id: str
    lease: GenerationLease = field(repr=False, compare=False)
    version: str | None = None
    content_id: str | None = None

    def __call__(self) -> MapStyleABC:
        return FilteredDataset._from_generation(
            filter_base(self.base()),
            FilterRule(
                self.rule_name,
                _unavailable_filter_factory,
                rule_id=self.rule_id,
                version=self.version,
                content_id=self.content_id,
            ),
            self.cache_path,
            self.labels,
            dataset_factory=self.base,
            metrics_path=self.metrics_path,
            input_id=self.input_id,
        )

    def __reduce__(self):
        return (
            _restore_filtered_dataset_factory,
            (
                self.base,
                self.rule_name,
                self.labels,
                self.cache_path,
                self.metrics_path,
                self.input_id,
                self.rule_id,
                self.version,
                self.content_id,
            ),
        )


def _cache_from_applied(
    applied: _AppliedFilter,
    rule: FilterRule,
    dataset_factory: DatasetFactory,
    *,
    input_id: str | None,
) -> _FilterCache:
    try:
        return _FilterCache(
            applied.base,
            applied.partitions,
            rule,
            applied.generation.path,
            lease=applied.generation.lease,
            dataset_factory=dataset_factory,
            metrics_path=applied.metrics_path,
            input_id=input_id,
        )
    except Exception:
        applied.generation.lease.close()
        raise


def _restore_filter_cache(
    dataset_factory: DatasetFactory,
    rule_name: str,
    cache_path: Path,
    metrics_path: Path | None,
    input_id: str | None,
    rule_id: str | None = None,
    version: str | None = None,
    content_id: str | None = None,
) -> _FilterCache:
    generation = lease_filter_generation(cache_path)
    try:
        return _FilterCache(
            filter_base(dataset_factory()),
            read_partitions(generation.path),
            FilterRule(
                rule_name,
                _unavailable_filter_factory,
                rule_id=rule_id,
                version=version,
                content_id=content_id,
            ),
            generation.path,
            lease=generation.lease,
            dataset_factory=dataset_factory,
            metrics_path=metrics_path,
            input_id=input_id,
        )
    except Exception:
        generation.lease.close()
        raise


def _restore_filtered_dataset(
    cache: _FilterCache,
    labels: tuple[str, ...],
) -> FilteredDataset:
    return FilteredDataset._from_cache(cache, labels=labels)


def _make_filtered_dataset_factory(
    base: DatasetFactory,
    rule: FilterRule,
    labels: tuple[str, ...],
    cache_path: Path,
    metrics_path: Path | None,
    input_id: str | None,
) -> FilteredDatasetFactory:
    return _filtered_dataset_factory(
        base,
        rule.name,
        labels,
        cache_path,
        metrics_path,
        input_id,
        rule.rule_id,
        rule.version,
        rule.content_id,
    )


def _restore_filtered_dataset_factory(
    base: DatasetFactory,
    rule_name: str,
    labels: tuple[str, ...],
    cache_path: Path,
    metrics_path: Path | None,
    input_id: str | None,
    rule_id: str | None = None,
    version: str | None = None,
    content_id: str | None = None,
) -> FilteredDatasetFactory:
    return _filtered_dataset_factory(
        base,
        rule_name,
        labels,
        cache_path,
        metrics_path,
        input_id,
        rule_name if rule_id is None else rule_id,
        version,
        content_id,
    )


def _filtered_dataset_factory(
    base: DatasetFactory,
    rule_name: str,
    labels: tuple[str, ...],
    cache_path: Path,
    metrics_path: Path | None,
    input_id: str | None,
    rule_id: str,
    version: str | None,
    content_id: str | None,
) -> FilteredDatasetFactory:
    generation = lease_filter_generation(cache_path)
    return FilteredDatasetFactory(
        base=base,
        rule_name=rule_name,
        labels=labels,
        cache_path=Path(cache_path),
        metrics_path=None if metrics_path is None else Path(metrics_path),
        input_id=input_id,
        rule_id=rule_id,
        version=version,
        content_id=content_id,
        lease=generation.lease,
    )


def selected_labels(
    labels: FilterLabel | Sequence[FilterLabel] | None,
    available: Sequence[str],
) -> tuple[str, ...]:
    if labels is None:
        return tuple(available)
    return normalized_labels(labels)


__all__ = [
    "DatasetFactory",
    "FilterApplyReport",
    "FilterApplyResult",
    "FilterDecision",
    "FilterFactory",
    "FilteredDataset",
    "FilterLabel",
    "FilterPredicate",
    "FilterRule",
]
