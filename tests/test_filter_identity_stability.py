from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from anydataset import AnyDataset, FilterRule, Spec, register_source
from anydataset.dataset.source.registry import source_exists
from anydataset.types import Modality, Role, Sample, TextItem, TextView


_TEXT = (Role.DEFAULT, Modality.TEXT)
_POSITIONAL_SOURCE = "unit_test_positional_identity_rows"
_STABLE_SOURCE = "unit_test_stable_identity_rows"


class _PositionalRows:
    """Rows source without native sample identity."""

    def __init__(self, values: Sequence[int]) -> None:
        self.values = tuple(values)

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int) -> Sample:
        return {
            _TEXT: TextItem(views={TextView.TEXT: str(self.values[index])}, meta={})
        }


class _StableRows(_PositionalRows):
    def sample_id(self, index: int) -> str:
        return f"stable:{self.values[index]}"


class _PositionalSource:
    def prepare(self, spec: Spec, cache_path: Path) -> _PositionalRows:
        del cache_path
        return _PositionalRows(spec.load_options["values"])


class _StableSource:
    def prepare(self, spec: Spec, cache_path: Path) -> _StableRows:
        del cache_path
        return _StableRows(spec.load_options["values"])


def _dataset(source: str) -> AnyDataset:
    if not source_exists(source):
        register_source(
            source, _PositionalSource if source == _POSITIONAL_SOURCE else _StableSource
        )
    return AnyDataset(
        Spec(
            source=source,
            path="/tmp/identity-stability",
            load_options={"values": [0, 1]},
        ),
    )


def _rule() -> FilterRule:
    return FilterRule("stability", lambda: lambda sample: True)


def test_decision_production_rejects_positional_identity_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    dataset = _dataset(_POSITIONAL_SOURCE)
    dataset.prepare()

    assert dataset.sample_identity_stable is False
    decisions = _rule().bind(dataset_factory=lambda: dataset)
    with pytest.raises(RuntimeError, match="stable sample identity"):
        decisions.produce(device="cpu", write_workers=0)


def test_decision_production_accepts_positional_identity_with_opt_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    dataset = _dataset(_POSITIONAL_SOURCE)

    decisions = _rule().bind(
        dataset_factory=lambda: dataset,
        allow_positional_sample_ids=True,
    )
    status = decisions.produce(device="cpu", write_workers=0)

    assert status.counts == {"accept": 2}


def test_decision_production_accepts_native_sample_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    dataset = _dataset(_STABLE_SOURCE)
    dataset.prepare()

    assert dataset.sample_identity_stable is True
    decisions = _rule().bind(dataset_factory=lambda: dataset)
    status = decisions.produce(device="cpu", write_workers=0)

    assert status.counts == {"accept": 2}


def test_bind_rejects_non_boolean_opt_in() -> None:
    dataset = _dataset(_STABLE_SOURCE)

    with pytest.raises(TypeError, match="allow_positional_sample_ids"):
        _rule().bind(dataset_factory=lambda: dataset, allow_positional_sample_ids="yes")  # type: ignore[arg-type]


def test_positional_id_guard_is_not_a_suffix_match() -> None:
    from anydataset.dataset import MapStyleABC
    from anydataset.dataset._segment import DatasetSegment

    class _OneRow(MapStyleABC):
        def __len__(self) -> int:
            return 1

        def __getitem__(self, index: int) -> Sample:
            return {
                _TEXT: TextItem(views={TextView.TEXT: "x"}, meta={}),
            }

        def sample_id(self, index: int) -> str:
            return f"unit:{index}"

    segment = DatasetSegment("unit", 0, 1, _OneRow())

    from anydataset.filter.decision import _assert_durable_sample_ids

    # A native id merely ending in the positional shape must stay durable.
    values = _assert_durable_sample_ids(
        segment,
        ("mirror-spec:0123456789abcdef:7",),
        allow_positional=False,
    )
    assert values == ("mirror-spec:0123456789abcdef:7",)

    with pytest.raises(RuntimeError, match="stable sample identity"):
        _assert_durable_sample_ids(
            segment,
            ("spec:0123456789abcdef:7",),
            allow_positional=False,
        )


def test_decision_production_rejects_positional_ids_through_delegating_wrappers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wrapper-level stability must not launder positional base identity."""

    from anydataset.dataset import DatasetUniverse

    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    dataset = _dataset(_POSITIONAL_SOURCE)
    universe = DatasetUniverse(dataset)

    # The wrapper itself reports stable identity because AnyDataset provides
    # sample_id(); the durable write boundary must still reject the resolved
    # positional values.
    assert universe.sample_identity_stable is True

    decisions = _rule().bind(dataset_factory=lambda: universe)
    with pytest.raises(RuntimeError, match="stable sample identity"):
        decisions.produce(device="cpu", write_workers=0)


def test_select_preserves_positional_identity_opt_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    dataset = _dataset(_POSITIONAL_SOURCE)

    decisions = _rule().bind(
        dataset_factory=lambda: dataset,
        labels=("accept", "reject"),
        allow_positional_sample_ids=True,
    )
    selected = decisions.select("accept")

    assert selected.allow_positional_sample_ids is True
    status = selected.produce(device="cpu", write_workers=0)
    assert status.counts == {"accept": 2}
