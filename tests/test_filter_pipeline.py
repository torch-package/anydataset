from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import pytest

from anydataset.dataset import DatasetUniverse, MapStyleABC, SelectionView
from anydataset.filter import (
    BoundSelection,
    DecisionSource,
    FilterDecision,
    FilterPipeline,
    FilterRule,
    FilterStage,
)
from anydataset.types import Modality, Role, Sample, TextItem, TextView


class _Rows(MapStyleABC):
    def __init__(self, values: Sequence[int]) -> None:
        self.values = tuple(values)
        self.closed = False

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int) -> Sample:
        return cast(
            Sample,
            {
                (Role.DEFAULT, Modality.TEXT): TextItem(
                    views={TextView.TEXT: str(self.values[index])}
                )
            },
        )

    def sample_id(self, index: int) -> str:
        return f"sample-{self.values[index]}"

    def universe_id(self) -> str:
        return "filter-pipeline-rows"

    def close(self) -> None:
        self.closed = True


class _ProjectionRows(_Rows):
    def __init__(
        self,
        values: Sequence[int],
        *,
        observable: bool,
        observations: list[str],
    ) -> None:
        self.observable = observable
        self.observations = observations
        super().__init__(values)

    def _observe(self, name: str) -> None:
        if not self.observable:
            self.observations.append(name)
            raise AssertionError(f"pipeline projection must not call source {name}()")

    def __len__(self) -> int:
        self._observe("len")
        return super().__len__()

    def sample_id(self, index: int) -> str:
        self._observe("sample_id")
        return super().sample_id(index)

    def universe_id(self) -> str:
        self._observe("universe_id")
        return super().universe_id()

    def prepare(self) -> None:
        self._observe("prepare")


class _CloseOnceRows(_Rows):
    def __init__(self, values: Sequence[int]) -> None:
        super().__init__(values)
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1
        if self.close_calls > 1:
            raise RuntimeError("dataset was closed more than once")


def _value(sample: Sample) -> int:
    item = cast(TextItem, sample[Role.DEFAULT, Modality.TEXT])
    return int(cast(str, item.views[TextView.TEXT]))


def _even_factory():
    return lambda sample: "accept" if _value(sample) % 2 == 0 else "reject"


def _small_factory():
    return lambda sample: "accept" if _value(sample) < 4 else "reject"


def _even_metrics_factory():
    def predicate(sample: Sample) -> FilterDecision:
        value = _value(sample)
        return FilterDecision(
            label="accept" if value % 2 == 0 else "reject",
            metrics={"value": value},
        )

    return predicate


def _produce_all(decisions: Any) -> None:
    status = decisions.status()
    while status.completed_samples < status.total_samples:
        status = decisions.produce(device="cpu", write_workers=0)


def test_pipeline_opens_ordered_intersection_over_complete_universe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    rows = _Rows(range(6))
    constructions = 0

    def dataset_factory() -> _Rows:
        nonlocal constructions
        constructions += 1
        return rows

    even = FilterRule("pipeline-even", _even_factory)
    small = FilterRule("pipeline-small", _small_factory)
    even.bind(dataset_factory=dataset_factory).produce(device="cpu", write_workers=0)
    small.bind(dataset_factory=dataset_factory).produce(device="cpu", write_workers=0)
    constructions = 0

    pipeline = FilterPipeline().append(even).append(small)
    with cast(
        SelectionView,
        pipeline.open(dataset_factory=dataset_factory),
    ) as selected:
        assert [_value(sample) for sample in selected] == [0, 2]
        assert len(selected.universe) == 6

    assert constructions == 1
    assert rows.closed


def test_pipeline_closes_opened_dataset_when_a_stage_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    rows = _Rows(range(4))
    even = FilterRule("pipeline-ready", _even_metrics_factory)
    missing = FilterRule("pipeline-missing", _small_factory)
    _produce_all(
        even.bind(
            dataset_factory=lambda: rows,
            input_id="pipeline-close-input",
            metrics=True,
            max_new_samples=2,
        )
    )
    pipeline = FilterPipeline().append(even, metrics=True).append(missing, metrics=True)

    with pytest.raises(FileNotFoundError, match="pipeline-missing"):
        pipeline.open(
            dataset_factory=lambda: rows,
            input_id="pipeline-close-input",
            max_new_samples=2,
        )

    assert rows.closed


def test_pipeline_opens_metrics_catalog_with_bound_input_and_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    rows = _Rows(range(6))
    rule = FilterRule("pipeline-bound-catalog", _even_metrics_factory)
    _produce_all(
        rule.bind(
            dataset_factory=lambda: rows,
            input_id="pipeline-bound-input",
            metrics=True,
            max_new_samples=2,
        )
    )

    pipeline = FilterPipeline().append(rule, metrics=True)
    with cast(
        SelectionView,
        pipeline.open(
            dataset_factory=lambda: rows,
            input_id="pipeline-bound-input",
            max_new_samples=2,
        ),
    ) as selected:
        assert [_value(sample) for sample in selected] == [0, 2, 4]


def test_pipeline_opens_live_selection_over_committed_decisions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    rule = FilterRule("pipeline-live", _even_factory)
    _produce_all(
        rule.bind(
            dataset_factory=lambda: _Rows(range(6)),
            input_id="pipeline-live-input",
            max_new_samples=2,
        )
    )

    selected = (
        FilterPipeline()
        .append(rule)
        .open_live(
            dataset_factory=lambda: _Rows(range(6)),
            input_id="pipeline-live-input",
            max_new_samples=2,
            timeout=1.0,
            poll_interval=0.01,
        )
    )
    try:
        assert [_value(sample) for sample in selected] == [0, 2, 4]
        assert selected.sealed
    finally:
        selected.close()


def test_pipeline_maps_committed_intersection_without_source_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    observations: list[str] = []
    observable = [True]

    def source() -> _ProjectionRows:
        return _ProjectionRows(
            range(6),
            observable=observable[0],
            observations=observations,
        )

    even = FilterRule("pipeline-project-even", _even_factory)
    small = FilterRule("pipeline-project-small", _small_factory)
    for rule in (even, small):
        _produce_all(
            rule.bind(
                dataset_factory=source,
                input_id="pipeline-project-input",
                max_new_samples=2,
            )
        )
    observable[0] = False
    target = _Rows(range(6))
    bound = (
        FilterPipeline()
        .append(even)
        .append(small)
        .bind(
            source,
            input_id="pipeline-project-input",
            max_new_samples=2,
            source=DecisionSource.dataset(
                _ProjectionRows,
                catalog_id="pipeline-project-input",
            ),
        )
    )

    with cast(
        SelectionView,
        bound.map_selection(DatasetUniverse(target), follow=False),
    ) as selected:
        assert len(selected.universe) == 6
        assert selected.indices == (0, 2)

    assert observations == []


def test_bound_selection_intersects_distinct_catalog_mappers_without_source_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    observations: list[str] = []
    observable = [True]

    def source() -> _ProjectionRows:
        return _ProjectionRows(
            range(6),
            observable=observable[0],
            observations=observations,
        )

    pipelines = []
    for name, rule in (
        ("even", FilterRule("bound-selection-even", _even_factory)),
        ("small", FilterRule("bound-selection-small", _small_factory)),
    ):
        input_id = f"bound-selection-{name}-input"
        _produce_all(
            rule.bind(
                dataset_factory=source,
                input_id=input_id,
                max_new_samples=2,
            )
        )
        pipelines.append(
            FilterPipeline()
            .append(rule)
            .bind(
                source,
                input_id=input_id,
                max_new_samples=2,
                source=DecisionSource.dataset(
                    _ProjectionRows,
                    catalog_id=input_id,
                ),
            )
        )

    observable[0] = False
    target = _Rows(range(6))
    with cast(
        SelectionView,
        BoundSelection(lambda: target, tuple(pipelines)).open(),
    ) as selected:
        assert selected.indices == (0, 2)

    assert observations == []


def test_pipeline_mapping_failure_leaves_borrowed_target_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    target = _CloseOnceRows(range(2))
    bound = (
        FilterPipeline()
        .append(FilterRule("pipeline-project-missing", _even_factory))
        .bind(
            lambda: _Rows(range(2)),
            input_id="pipeline-project-missing-input",
            max_new_samples=2,
            source=DecisionSource.dataset(
                _Rows,
                catalog_id="pipeline-project-missing-input",
            ),
        )
    )
    universe = DatasetUniverse(target)

    with pytest.raises(FileNotFoundError, match="No decision prefix"):
        bound.map_selection(universe, follow=False)

    assert target.close_calls == 0
    universe.close()
    assert target.close_calls == 1


def test_pipeline_forwards_one_bound_contract_to_every_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _Rows(range(3))
    calls: list[tuple[str, dict[str, Any]]] = []

    class _Decisions:
        def __init__(self, dataset_factory: Any) -> None:
            self.dataset_factory = dataset_factory

        def open(self) -> MapStyleABC:
            return self.dataset_factory()

        def open_live(self, **_options: Any) -> MapStyleABC:
            return self.dataset_factory()

    def bind(rule: FilterRule, **kwargs: Any) -> _Decisions:
        calls.append((rule.name, kwargs))
        return _Decisions(kwargs["dataset_factory"])

    monkeypatch.setattr(FilterRule, "bind", bind)
    first = FilterRule("pipeline-spy-first", _even_factory)
    second = FilterRule("pipeline-spy-second", _small_factory)
    source = DecisionSource.dataset(_Rows, catalog_id="pipeline-spy-source")
    bound = (
        FilterPipeline()
        .append(first, labels="accept", metrics=True)
        .append(second, labels=("accept", "review"))
        .bind(
            lambda: rows,
            input_id="pipeline-spy-input",
            max_new_samples=7,
            source=source,
        )
    )

    opened = bound.open()
    opened.close()
    live = bound.open_live()
    live.close()

    assert [name for name, _kwargs in calls] == [
        "pipeline-spy-first",
        "pipeline-spy-second",
        "pipeline-spy-first",
        "pipeline-spy-second",
    ]
    assert [kwargs["labels"] for _name, kwargs in calls] == [
        ("accept",),
        ("accept", "review"),
        ("accept",),
        ("accept", "review"),
    ]
    assert [kwargs["metrics"] for _name, kwargs in calls] == [
        True,
        False,
        True,
        False,
    ]
    assert all(
        kwargs["input_id"] == "pipeline-spy-input"
        and kwargs["max_new_samples"] == 7
        and kwargs["source"] is source
        for _name, kwargs in calls
    )


def test_pipeline_validates_stages_and_empty_selection_factory() -> None:
    rule = FilterRule("pipeline-rule", _even_factory)

    assert FilterPipeline().selection_factory(lambda: _Rows(())) is None
    stage = FilterStage.create(
        rule,
        labels=("accept", "review"),
        metrics=True,
    )
    assert stage.labels == ("accept", "review")
    assert stage.metrics is True
    with pytest.raises(ValueError, match="unique"):
        FilterStage(rule, ("accept", "accept"))


@pytest.mark.parametrize("metrics", [None, 0, 1, "true"])
def test_pipeline_rejects_non_boolean_stage_metrics(metrics: object) -> None:
    rule = FilterRule("pipeline-invalid-metrics", _even_factory)

    with pytest.raises(TypeError, match="metrics must be a boolean"):
        FilterPipeline().append(rule, metrics=metrics)  # type: ignore[arg-type]


@pytest.mark.parametrize("input_id", ["", 1, False])
def test_pipeline_rejects_invalid_input_id_before_opening_dataset(
    input_id: object,
) -> None:
    opened = False

    def dataset_factory() -> _Rows:
        nonlocal opened
        opened = True
        return _Rows(())

    pipeline = FilterPipeline().append(
        FilterRule("pipeline-invalid-input", _even_factory)
    )
    with pytest.raises(ValueError, match="input_id must be non-empty or None"):
        pipeline.open(
            dataset_factory=dataset_factory,
            input_id=input_id,  # type: ignore[arg-type]
        )

    assert opened is False


@pytest.mark.parametrize("max_new_samples", [True, 0, -1, 1.5])
def test_pipeline_rejects_invalid_window_before_opening_dataset(
    max_new_samples: object,
) -> None:
    opened = False

    def dataset_factory() -> _Rows:
        nonlocal opened
        opened = True
        return _Rows(())

    pipeline = FilterPipeline().append(
        FilterRule("pipeline-invalid-window", _even_factory)
    )
    error = TypeError if isinstance(max_new_samples, (bool, float)) else ValueError
    with pytest.raises(error, match="max_new_samples"):
        pipeline.open(
            dataset_factory=dataset_factory,
            max_new_samples=max_new_samples,  # type: ignore[arg-type]
        )

    assert opened is False


def test_empty_pipeline_selection_factory_validates_bound_contract() -> None:
    with pytest.raises(ValueError, match="input_id"):
        FilterPipeline().selection_factory(lambda: _Rows(()), input_id="")
    with pytest.raises(ValueError, match="max_new_samples"):
        FilterPipeline().selection_factory(lambda: _Rows(()), max_new_samples=0)


def test_pipeline_selection_identity_composes_ordered_stages() -> None:
    even = FilterRule("pipeline-even-id", _even_factory, version="2")
    small = FilterRule("pipeline-small-id", _small_factory, content_id="threshold-4")
    pipeline = (
        FilterPipeline()
        .append(even, labels=("accept", "review"))
        .append(small, labels="accept")
    )
    bound = pipeline.bind(lambda: _Rows(range(6)), input_id="rows-v3")

    expected = small.selection_id(
        input_id=even.selection_id(
            input_id="rows-v3",
            labels=("review", "accept"),
        ),
        labels="accept",
    )
    assert bound.selection_id == expected
    assert pipeline.selection_id(input_id="rows-v3") == expected
    assert FilterPipeline().selection_id(input_id="rows-v3") == "rows-v3"

    with pytest.raises(ValueError, match="requires the pipeline input_id"):
        _ = pipeline.bind(lambda: _Rows(range(6))).selection_id
