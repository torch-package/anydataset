from __future__ import annotations

import pytest

from anydataset.dataset import AnyDataset, DatasetUniverse, IndexSelection, SelectionView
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
