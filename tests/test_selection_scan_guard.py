from __future__ import annotations

import pytest

from anydataset.dataset import (
    AnyDataset,
    DatasetUniverse,
    IndexSelection,
    SelectionView,
)
from anydataset.dataset.view import DecisionSet, project_selection, rebase_selection
from anydataset.dataset.view import _resolved_selection_indices, StaticSelection
from anydataset.types import Modality, Role, Source, Spec, TextItem, TextView


class _UnpreparedDataset(AnyDataset):
    def __init__(self, count: int = 3) -> None:
        super().__init__(Spec(Source.HF, "example/selection-scan-guard", split="train"))
        self.count = count
        self.prepare_calls = 0

    def prepare(self) -> list[dict[tuple[Role, Modality], TextItem]]:
        if self._dataset is not None:
            return self._dataset
        self.prepare_calls += 1
        self._dataset = [
            {
                (Role.DEFAULT, Modality.TEXT): TextItem(
                    views={TextView.TEXT: f"text-{index}"}
                )
            }
            for index in range(self.count)
        ]
        return self._dataset

    def sample_id(self, index: int) -> str:
        return f"sample-{index}"


def test_resolved_snapshot_does_not_wait_for_unknown_decisions(monkeypatch) -> None:
    source = _UnpreparedDataset()
    source.prepare()
    selection = DecisionSet(DatasetUniverse(source), (True, None, True)).select(True)

    def forbid_wait(*args, **kwargs):
        raise AssertionError("a resolved snapshot must not wait for publication")

    monkeypatch.setattr(StaticSelection, "wait_complete", forbid_wait, raising=False)
    monkeypatch.setattr(StaticSelection, "wait_decision", forbid_wait, raising=False)
    assert _resolved_selection_indices(selection, sample_count=3) == (0,)


def test_selection_view_read_guard_does_not_prepare_unless_opted_in() -> None:
    source = _UnpreparedDataset()
    universe = DatasetUniverse(source)
    selection = IndexSelection(universe, ())
    view = SelectionView(universe, (selection,))

    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        len(view)
    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        _ = view.indices
    assert source.prepare_calls == 0

    opted_in = SelectionView(universe, (selection,), allow_scan=True)
    assert len(opted_in) == 0
    assert opted_in.indices == ()
    assert source.prepare_calls == 1


def test_prepared_selection_view_keeps_default_reads_available() -> None:
    source = _UnpreparedDataset(count=2)
    source.prepare()
    universe = DatasetUniverse(source)
    selection = IndexSelection(universe, (1,))
    view = SelectionView(universe, (selection,))

    assert len(view) == 1
    assert view.indices == (1,)


def test_decision_set_guards_cold_constructor_and_propagates_allow_scan() -> None:
    source = _UnpreparedDataset(count=3)
    universe = DatasetUniverse(source)

    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        DecisionSet(universe, (True, False, True))
    assert source.prepare_calls == 0

    selected = DecisionSet(
        universe,
        (True, False, True),
        allow_scan=True,
    ).select(True)
    assert source.prepare_calls == 1
    assert selected.allow_scan is True
    assert selected.contains(0) is True
    assert selected.indices == (0, 2)


def test_decision_set_reads_and_lineage_helpers_fail_before_cold_prepare() -> None:
    source = _UnpreparedDataset(count=2)
    source.prepare()
    universe = DatasetUniverse(source)
    decisions = DecisionSet(universe, (True, False))

    # Simulate a worker-reopened/cold source after the immutable decision set
    # was constructed.  Reads must not silently re-prepare it.
    source._dataset = None
    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        decisions.decision(0)
    assert source.prepare_calls == 1
    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        decisions.select(True).contains(0)
    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        len(decisions.select(True))

    assert decisions.decision(0, allow_scan=True) is True
    assert source.prepare_calls == 2

    target_source = _UnpreparedDataset(count=2)
    target = DatasetUniverse(target_source)
    selection = IndexSelection(universe, ())
    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        rebase_selection(selection, target)
    assert source.prepare_calls == 2
    assert target_source.prepare_calls == 0
    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        project_selection(selection, target)
    assert target_source.prepare_calls == 0

    # Both lineage helpers retain the historical eager path only when the
    # caller explicitly authorizes source preparation.
    source_for_rebase = _UnpreparedDataset(count=2)
    target_for_rebase = _UnpreparedDataset(count=2)
    source_universe = DatasetUniverse(source_for_rebase)
    target_universe = DatasetUniverse(target_for_rebase)
    empty = IndexSelection(source_universe, ())
    rebased = rebase_selection(empty, target_universe, allow_scan=True)
    projected = project_selection(empty, target_universe, allow_scan=True)
    assert len(rebased) == 0
    assert len(projected) == 0
    assert source_for_rebase.prepare_calls == 1
    assert target_for_rebase.prepare_calls == 1
