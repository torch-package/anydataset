from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from anydataset.dataset import DatasetSegment, MapStyleABC
from anydataset.filter import FilterRule
from anydataset.types import Modality, Role, Sample, TextItem, TextView


class _Rows(MapStyleABC):
    def __init__(self, values: Sequence[int]) -> None:
        self.values = tuple(values)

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
        return "resolved-prefix-rows"


@dataclass
class _State:
    values: tuple[int, ...]
    segment_reads: int = 0


class _GrowingRows(_Rows):
    def __init__(self, state: _State) -> None:
        super().__init__(state.values)
        self.state = state

    @property
    def follows_segment_growth(self) -> bool:
        return True

    @property
    def sealed(self) -> bool:
        return True

    @property
    def segments(self) -> tuple[DatasetSegment, ...]:
        self.state.segment_reads += 1
        rows = _Rows(self.values)
        return (DatasetSegment("complete", 0, len(rows), rows),)

    def universe_id(self) -> str:
        return "resolved-prefix-growing-rows"


def test_open_live_reuses_decisions_across_resolved_prefix(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    state = _State(tuple(range(256)))
    view = FilterRule(
        "resolved-prefix",
        lambda: lambda sample: _value(sample) % 2 == 0,
    ).bind(dataset_factory=lambda: _GrowingRows(state))
    status = view.produce(device="cpu", write_workers=0)
    assert status.completed_samples == status.total_samples

    state.segment_reads = 0
    live = view.open_live()
    try:
        assert len(live) == 128
        assert state.segment_reads <= 2
    finally:
        live.close()


def _value(sample: Sample) -> int:
    item = cast(TextItem, sample[Role.DEFAULT, Modality.TEXT])
    return int(cast(str, item.views[TextView.TEXT]))
