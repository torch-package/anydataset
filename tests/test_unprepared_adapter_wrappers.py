from __future__ import annotations

import pytest

from anydataset._translation.dataset import (
    DatasetAdapter,
    QualifiedDataset,
    TranslationRequestDataset,
)
from anydataset.dataset import AnyDataset
from anydataset.dataset._guards import unprepared_anydataset
from anydataset.filter import RejectReplaceDataset
from anydataset.types import (
    Lang,
    Modality,
    Role,
    Source,
    Spec,
    TextItem,
    TextMeta,
    TextView,
)


class _ColdDataset(AnyDataset):
    """Small source whose prepare call is observable in guard tests."""

    def __init__(self, count: int = 3) -> None:
        super().__init__(Spec(Source.HF, "example/cold-adapter", split="train"))
        self.count = count
        self.prepare_calls = 0

    def prepare(self) -> list[dict[tuple[Role, Modality], TextItem]]:
        if self._dataset is None:
            self.prepare_calls += 1
            self._dataset = [
                {
                    (Role.DEFAULT, Modality.TEXT): TextItem(
                        views={TextView.TEXT: f"text-{index}"},
                        meta={TextMeta.LANG: Lang.ZH},
                    )
                }
                for index in range(self.count)
            ]
        return self._dataset

    def sample_id(self, index: int) -> str:
        return f"cold-{index}"


class _PassthroughAdapter(DatasetAdapter):
    def __getitem__(self, index: int):
        return self.dataset[index]


def test_dataset_adapter_defers_prepare_and_fails_on_first_read() -> None:
    source = _ColdDataset()
    adapter = _PassthroughAdapter(source)

    assert source.prepare_calls == 0
    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        len(adapter)
    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        adapter[0]
    assert source.prepare_calls == 0


def test_dataset_adapter_allow_scan_explicitly_prepares_once() -> None:
    source = _ColdDataset()
    adapter = _PassthroughAdapter(source, allow_scan=True)

    assert len(adapter) == source.count
    assert adapter.sample_id(-1) == "cold-2"
    assert source.prepare_calls == 1


def test_translation_and_qualified_adapters_guard_cold_sources() -> None:
    source = _ColdDataset()
    request = TranslationRequestDataset(
        source,
        source_role=Role.DEFAULT,
        target_role=Role.TARGET,
        target_language=Lang.EN,
        input_id="cold-input",
    )

    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        request[0]
    assert source.prepare_calls == 0

    source = _ColdDataset()
    request = TranslationRequestDataset(
        source,
        source_role=Role.DEFAULT,
        target_role=Role.TARGET,
        target_language=Lang.EN,
        input_id="cold-input",
        allow_scan=True,
    )
    target = request[0][Role.TARGET, Modality.TEXT]
    assert target.meta[TextMeta.LANG] is Lang.EN
    assert TextView.TEXT not in target.views
    assert source.prepare_calls == 1

    source = _ColdDataset()
    qualified = QualifiedDataset(source, branch_id="cold:branch")
    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        qualified.universe_id()
    assert source.prepare_calls == 0


def test_online_filter_guard_traverses_nested_adapter() -> None:
    source = _ColdDataset()
    adapter = _PassthroughAdapter(source)
    wrapped = RejectReplaceDataset(adapter, lambda _sample: True)

    assert unprepared_anydataset(wrapped) is source
    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        len(wrapped)
    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        wrapped[0]
    assert source.prepare_calls == 0


def test_online_filter_allow_scan_explicitly_prepares_cold_source() -> None:
    source = _ColdDataset()
    wrapped = RejectReplaceDataset(
        source,
        lambda _sample: True,
        allow_scan=True,
        min_buffer=1,
    )

    assert len(wrapped) == source.count
    assert wrapped[0][Role.DEFAULT, Modality.TEXT].views[TextView.TEXT] == "text-0"
    assert source.prepare_calls == 1
