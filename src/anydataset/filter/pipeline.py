"""Compose committed filter decisions at a dataset read boundary."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from ..dataset import DatasetUniverse, MapStyleABC, Selection, SelectionView
from ..dataset.view import _LiveSelectionView
from .decision import DecisionSource
from ._rule import normalized_labels
from .rule import FilterRule
from .types import FilterLabel


@dataclass(frozen=True)
class FilterStage:
    """One immutable rule, selection, and decision-catalog metric contract."""

    rule: FilterRule
    labels: tuple[str, ...] = ("accept",)
    metrics: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.rule, FilterRule):
            raise TypeError("filter stage rule must be a FilterRule.")
        if not isinstance(self.labels, tuple):
            raise TypeError("filter stage labels must be a tuple.")
        if not self.labels:
            raise ValueError("filter stage labels must not be empty.")
        if any(not isinstance(label, str) or not label for label in self.labels):
            raise ValueError("filter stage labels must be non-empty strings.")
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("filter stage labels must be unique.")
        if type(self.metrics) is not bool:
            raise TypeError("filter stage metrics must be a boolean.")

    @classmethod
    def create(
        cls,
        rule: FilterRule,
        labels: FilterLabel | Sequence[FilterLabel] | None = None,
        *,
        metrics: bool = False,
    ) -> FilterStage:
        selected = ("accept",) if labels is None else normalized_labels(labels)
        return cls(rule=rule, labels=selected, metrics=metrics)


@dataclass(frozen=True)
class FilterPipeline:
    """An ordered, read-only composition of published filter decisions.

    Each rule remains bound to the complete dataset universe. Selections are
    intersected only by the returned dataset view, so adding a stage never
    changes another stage's decision identity or production coverage.
    """

    stages: tuple[FilterStage, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.stages, tuple):
            raise TypeError("filter pipeline stages must be a tuple.")
        if any(not isinstance(stage, FilterStage) for stage in self.stages):
            raise TypeError("filter pipeline stages must contain FilterStage values.")

    def __bool__(self) -> bool:
        return bool(self.stages)

    def append(
        self,
        rule: FilterRule,
        labels: FilterLabel | Sequence[FilterLabel] | None = None,
        *,
        metrics: bool = False,
    ) -> FilterPipeline:
        return FilterPipeline(
            self.stages + (FilterStage.create(rule, labels, metrics=metrics),)
        )

    def bind(
        self,
        dataset_factory: Callable[[], Any],
        *,
        input_id: str | None = None,
        max_new_samples: int = 100_000,
        source: DecisionSource | None = None,
    ) -> BoundFilterPipeline:
        return BoundFilterPipeline(
            self,
            dataset_factory,
            input_id=input_id,
            max_new_samples=max_new_samples,
            source=source,
        )

    def selection_id(self, *, input_id: str) -> str:
        """Identify the ordered terminal intersection for downstream input."""

        _validate_concrete_input_id(input_id)
        selected = input_id
        for stage in self.stages:
            selected = stage.rule.selection_id(
                input_id=selected,
                labels=stage.labels,
            )
        return selected

    def selection_factory(
        self,
        dataset_factory: Callable[[], Any],
        *,
        input_id: str | None = None,
        max_new_samples: int = 100_000,
        source: DecisionSource | None = None,
    ) -> BoundFilterPipeline | None:
        _validate_input_id(input_id)
        _validate_max_new_samples(max_new_samples)
        _validate_source(source)
        if not self:
            return None
        return self.bind(
            dataset_factory,
            input_id=input_id,
            max_new_samples=max_new_samples,
            source=source,
        )

    def open(
        self,
        *,
        dataset_factory: Callable[[], Any],
        input_id: str | None = None,
        max_new_samples: int = 100_000,
        allow_scan: bool = False,
    ) -> MapStyleABC:
        _validate_allow_scan(allow_scan)
        return self.bind(
            dataset_factory,
            input_id=input_id,
            max_new_samples=max_new_samples,
        ).open(allow_scan=allow_scan)

    def open_live(
        self,
        *,
        dataset_factory: Callable[[], Any],
        input_id: str | None = None,
        max_new_samples: int = 100_000,
        timeout: float | None = None,
        poll_interval: float = 0.1,
        allow_scan: bool = False,
    ) -> MapStyleABC:
        """Open a growing source and decision intersection."""

        _validate_allow_scan(allow_scan)
        return self.bind(
            dataset_factory,
            input_id=input_id,
            max_new_samples=max_new_samples,
        ).open_live(
            timeout=timeout,
            poll_interval=poll_interval,
            allow_scan=allow_scan,
        )


@dataclass(frozen=True)
class BoundFilterPipeline:
    """A reusable factory for one fixed committed decision-catalog contract."""

    pipeline: FilterPipeline
    dataset_factory: Callable[[], Any]
    input_id: str | None = None
    max_new_samples: int = 100_000
    source: DecisionSource | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.pipeline, FilterPipeline):
            raise TypeError("bound filter pipeline requires a FilterPipeline.")
        if not callable(self.dataset_factory):
            raise TypeError("bound filter pipeline dataset_factory must be callable.")
        _validate_input_id(self.input_id)
        _validate_max_new_samples(self.max_new_samples)
        _validate_source(self.source)

    def __call__(self) -> MapStyleABC:
        return self.open()

    @property
    def selection_id(self) -> str:
        if self.input_id is None:
            raise ValueError(
                "BoundFilterPipeline.selection_id requires the pipeline input_id."
            )
        return self.pipeline.selection_id(input_id=self.input_id)

    def open(self, *, allow_scan: bool = False) -> MapStyleABC:
        _validate_allow_scan(allow_scan)
        dataset = self.dataset_factory()
        if not isinstance(dataset, MapStyleABC):
            raise TypeError("filter pipeline requires a map-style dataset.")
        try:
            for stage in self.pipeline.stages:
                decisions = stage.rule.bind(
                    dataset_factory=_OpenedDatasetFactory(dataset),
                    labels=stage.labels,
                    input_id=self.input_id,
                    metrics=stage.metrics,
                    max_new_samples=self.max_new_samples,
                    source=self.source,
                )
                dataset = (
                    decisions.open(allow_scan=True)
                    if allow_scan
                    else decisions.open()
                )
            return dataset
        except BaseException:
            _close(dataset)
            raise

    def open_live(
        self,
        *,
        timeout: float | None = None,
        poll_interval: float = 0.1,
        allow_scan: bool = False,
    ) -> MapStyleABC:
        """Open every stage over one growing map-style dataset."""

        _validate_allow_scan(allow_scan)
        dataset = self.dataset_factory()
        if not isinstance(dataset, MapStyleABC):
            raise TypeError("filter pipeline requires a map-style dataset.")
        try:
            for stage in self.pipeline.stages:
                decisions = stage.rule.bind(
                    dataset_factory=_OpenedDatasetFactory(dataset),
                    labels=stage.labels,
                    input_id=self.input_id,
                    metrics=stage.metrics,
                    max_new_samples=self.max_new_samples,
                    source=self.source,
                )
                if allow_scan:
                    dataset = decisions.open_live(
                        timeout=timeout,
                        poll_interval=poll_interval,
                        allow_scan=True,
                    )
                else:
                    dataset = decisions.open_live(
                        timeout=timeout,
                        poll_interval=poll_interval,
                    )
            return dataset
        except BaseException:
            _close(dataset)
            raise

    def map_selection(
        self,
        universe: DatasetUniverse,
        *,
        follow: bool,
        timeout: float | None = None,
        poll_interval: float = 0.1,
        allow_scan: bool = False,
    ) -> MapStyleABC:
        """Map every committed stage onto one aligned fixed/live universe."""

        if not isinstance(universe, DatasetUniverse):
            raise TypeError("filter pipeline target must be a DatasetUniverse.")
        if type(follow) is not bool:
            raise TypeError("filter pipeline follow must be a boolean.")
        _validate_allow_scan(allow_scan)
        selections = self._selections(
            universe,
            follow=follow,
            timeout=timeout,
            poll_interval=poll_interval,
            allow_scan=allow_scan,
        )
        return _mapped_view(
            universe,
            selections,
            follow=follow,
            timeout=timeout,
            poll_interval=poll_interval,
            allow_scan=allow_scan,
        )

    def _selections(
        self,
        universe: DatasetUniverse,
        *,
        follow: bool,
        timeout: float | None,
        poll_interval: float,
        allow_scan: bool = False,
    ) -> tuple[Selection, ...]:
        _validate_allow_scan(allow_scan)
        selections: list[Selection] = []
        try:
            for stage in self.pipeline.stages:
                decisions = stage.rule.bind(
                    dataset_factory=self.dataset_factory,
                    labels=stage.labels,
                    input_id=self.input_id,
                    metrics=stage.metrics,
                    max_new_samples=self.max_new_samples,
                    source=self.source,
                )
                selections.append(
                    decisions.selection(
                        universe,
                        follow=follow,
                        timeout=timeout,
                        poll_interval=poll_interval,
                        allow_scan=allow_scan,
                    )
                )
            return tuple(selections)
        except BaseException:
            for selection in reversed(selections):
                _close(selection)
            raise


@dataclass(frozen=True)
class BoundSelection:
    """An intersection of decision pipelines over one aligned target universe."""

    dataset_factory: Callable[[], Any]
    pipelines: tuple[BoundFilterPipeline, ...]

    def __post_init__(self) -> None:
        if not callable(self.dataset_factory):
            raise TypeError("bound selection dataset_factory must be callable.")
        if not isinstance(self.pipelines, tuple) or not self.pipelines:
            raise ValueError("bound selection pipelines must be a non-empty tuple.")
        if any(not isinstance(value, BoundFilterPipeline) for value in self.pipelines):
            raise TypeError(
                "bound selection pipelines must contain BoundFilterPipeline values."
            )

    def __call__(self) -> MapStyleABC:
        return self.open()

    def open(self, *, allow_scan: bool = False) -> MapStyleABC:
        _validate_allow_scan(allow_scan)
        dataset = self.dataset_factory()
        if not isinstance(dataset, MapStyleABC):
            raise TypeError("bound selection requires a map-style target dataset.")
        universe: DatasetUniverse | None = None
        try:
            universe = DatasetUniverse(dataset)
            result = self.map_selection(
                universe,
                follow=False,
                allow_scan=allow_scan,
            )
            universe = None
            return result
        except BaseException:
            _close(universe if universe is not None else dataset)
            raise

    def map_selection(
        self,
        universe: DatasetUniverse,
        *,
        follow: bool,
        timeout: float | None = None,
        poll_interval: float = 0.1,
        allow_scan: bool = False,
    ) -> MapStyleABC:
        """Map every pipeline onto one fixed or growing target universe."""

        if not isinstance(universe, DatasetUniverse):
            raise TypeError("bound selection target must be a DatasetUniverse.")
        if type(follow) is not bool:
            raise TypeError("bound selection follow must be a boolean.")
        _validate_allow_scan(allow_scan)
        selections: list[Selection] = []
        try:
            for pipeline in self.pipelines:
                selections.extend(
                    pipeline._selections(
                        universe,
                        follow=follow,
                        timeout=timeout,
                        poll_interval=poll_interval,
                        allow_scan=allow_scan,
                    )
                )
            return _mapped_view(
                universe,
                tuple(selections),
                follow=follow,
                timeout=timeout,
                poll_interval=poll_interval,
                allow_scan=allow_scan,
            )
        except BaseException:
            for selection in reversed(selections):
                _close(selection)
            raise


@dataclass(frozen=True)
class _OpenedDatasetFactory:
    dataset: MapStyleABC

    def __call__(self) -> MapStyleABC:
        return self.dataset


def _close(value: object) -> None:
    close = getattr(value, "close", None)
    if callable(close):
        close()


def _mapped_view(
    universe: DatasetUniverse,
    selections: tuple[Selection, ...],
    *,
    follow: bool,
    timeout: float | None,
    poll_interval: float,
    allow_scan: bool = False,
) -> MapStyleABC:
    _validate_allow_scan(allow_scan)
    if follow:
        return _LiveSelectionView(
            universe,
            selections,
            resources=(universe, *selections),
            timeout=timeout,
            poll_interval=poll_interval,
        )
    return SelectionView(universe, selections, allow_scan=allow_scan)


def _validate_input_id(value: str | None) -> None:
    if value is not None and (not isinstance(value, str) or not value):
        raise ValueError("bound filter pipeline input_id must be non-empty or None.")


def _validate_concrete_input_id(value: object) -> None:
    if not isinstance(value, str):
        raise TypeError("filter pipeline selection input_id must be a string.")
    if not value:
        raise ValueError("filter pipeline selection input_id must not be empty.")


def _validate_source(value: DecisionSource | None) -> None:
    if value is not None and not isinstance(value, DecisionSource):
        raise TypeError("filter pipeline source must be a DecisionSource or None.")


def _validate_max_new_samples(value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("bound filter pipeline max_new_samples must be an integer.")
    if value <= 0:
        raise ValueError("bound filter pipeline max_new_samples must be positive.")


def _validate_allow_scan(value: bool) -> None:
    if type(value) is not bool:
        raise TypeError("allow_scan must be a boolean.")


__all__ = ["BoundFilterPipeline", "BoundSelection", "FilterPipeline", "FilterStage"]
