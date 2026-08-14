from __future__ import annotations

import os
import stat
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from anydataset import Lang, machine_translation
from anydataset._translation.execution import produce_branches
from anydataset.dataset import (
    CostBatching,
    DatasetUniverse,
    DecisionSet,
    MapStyleABC,
    SelectionView,
)
from anydataset.permissions import WritePermissions
from anydataset.provider import TranslationProviderFactory
from anydataset.runtime import Runtime
from anydataset.store import MaterializationStatus
from anydataset.types import Modality, Role, Sample, TextItem, TextMeta, TextView


class _ParallelTextDataset(MapStyleABC):
    def __init__(self, pairs: Sequence[tuple[str, str]]) -> None:
        self.pairs = tuple(pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> Sample:
        zh, en = self.pairs[index]
        return {
            (Role.SOURCE, Modality.TEXT): _item(zh, Lang.ZH),
            (Role.TARGET, Modality.TEXT): _item(en, Lang.EN),
        }

    def sample_id(self, index: int) -> str:
        return f"wmt-{index}"

    def universe_id(self) -> str:
        return f"wmt:{len(self)}"

    def cost_row(self, index: int) -> Mapping[str, int]:
        zh, en = self.pairs[index]
        return {"zh": len(zh), "en": len(en)}


class _UnsupervisedDataset(MapStyleABC):
    def __init__(self, texts: Sequence[str]) -> None:
        self.texts = tuple(texts)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> Sample:
        return {(Role.DEFAULT, Modality.TEXT): _item(self.texts[index], Lang.ZH)}

    def sample_id(self, index: int) -> str:
        return f"mono-{index}"

    def cost_row(self, index: int) -> int:
        return len(self.texts[index])


@dataclass(frozen=True)
class _ParallelFactory:
    pairs: tuple[tuple[str, str], ...]

    def __call__(self) -> _ParallelTextDataset:
        return _ParallelTextDataset(self.pairs)


@dataclass(frozen=True)
class _UnsupervisedFactory:
    texts: tuple[str, ...]

    def __call__(self) -> _UnsupervisedDataset:
        return _UnsupervisedDataset(self.texts)


@dataclass(frozen=True)
class _SelectedFactory:
    source: Any
    decisions: tuple[str, ...] = ("accept", "reject")

    def __call__(self) -> SelectionView:
        dataset = self.source()
        universe = DatasetUniverse(dataset)
        selection = DecisionSet(universe, self.decisions).select("accept")
        return SelectionView(universe, (selection,))


@dataclass(frozen=True)
class _BackendFactory:
    def __call__(self, device: str) -> _Backend:
        return _Backend(device)


@dataclass(frozen=True)
class _Backend:
    device: str

    def translate(
        self,
        texts: Sequence[str],
        source_languages: Sequence[Lang],
        target_languages: Sequence[Lang],
    ) -> Sequence[str]:
        return tuple(
            f"{source.value}>{target.value}:{text}:n{len(texts)}:{self.device}"
            for text, source, target in zip(
                texts,
                source_languages,
                target_languages,
                strict=True,
            )
        )


@dataclass(frozen=True)
class _RoleCost:
    key: str

    def __call__(self, row: Any) -> int:
        if not isinstance(row, Mapping):
            raise TypeError("cost row must be a mapping.")
        value = row[self.key]
        if not isinstance(value, int):
            raise TypeError("cost value must be an integer.")
        return value


@dataclass(frozen=True)
class _IntegerCost:
    def __call__(self, row: Any) -> int:
        if not isinstance(row, int):
            raise TypeError("cost row must be an integer.")
        return row


@dataclass(frozen=True)
class _TargetTextLength:
    def __call__(self, sample: Sample) -> int:
        return len(_text(sample, Role.TARGET))


@dataclass(frozen=True)
class _BlockingTranslationBranch:
    branch_id: str
    qualified_id: str
    target_language: Lang
    started: Path
    completed: Path

    def produce(
        self,
        *,
        device: Any = "cpu",
        max_new_samples: int | None = None,
    ) -> MaterializationStatus:
        del device, max_new_samples
        self.started.write_text("started")
        time.sleep(5)
        self.completed.write_text("completed")
        return MaterializationStatus(
            output_dir=self.completed.parent,
            expected_samples=1,
            completed_samples=1,
        )


@dataclass(frozen=True)
class _FailingTranslationBranch:
    branch_id: str
    qualified_id: str
    target_language: Lang
    started: Path
    failed: Path

    def produce(
        self,
        *,
        device: Any = "cpu",
        max_new_samples: int | None = None,
    ) -> MaterializationStatus:
        del device, max_new_samples
        deadline = time.monotonic() + 2
        while not self.started.exists():
            if time.monotonic() >= deadline:
                raise RuntimeError("earlier branch did not start")
            time.sleep(0.01)
        self.failed.write_text(str(time.monotonic()))
        raise RuntimeError("later branch failed")


def test_source_projects_wmt_roles_and_runs_languages_concurrently(
    tmp_path: Path,
) -> None:
    wmt = _ParallelFactory((("你", "hi"), ("世界", "world")))
    translations = _translations(tmp_path, batch_size=2, fragment_samples=1)
    source = translations.add_source("wmt19", wmt)
    source.lang(
        Lang.EN,
        from_role=Role.SOURCE,
        into=Role.TARGET,
        branch_id="zh-en",
        selection_factory=_SelectedFactory(wmt, ("accept", "reject")),
        costs=_RoleCost("zh"),
        max_batch_memory=8,
    )
    source.lang(
        Lang.ZH,
        from_role=Role.TARGET,
        into=Role.SOURCE,
        branch_id="en-zh",
        selection_factory=_SelectedFactory(wmt, ("reject", "accept")),
        costs=_RoleCost("en"),
        max_batch_memory=16,
    )

    status = source.produce(
        assignments={"zh-en": "cpu:0", "en-zh": "cpu:1"},
        max_new_samples=2,
    )
    source.seal()

    assert status["zh-en"].completed_samples == 2
    assert status["en-zh"].completed_samples == 2
    assert source.sealed
    for branch_id, generated_role, language in (
        ("zh-en", Role.TARGET, Lang.EN),
        ("en-zh", Role.SOURCE, Lang.ZH),
    ):
        branch = source.branch(branch_id)
        complete = branch.open_complete()
        selected_branch = branch.open()
        try:
            assert len(complete) == 2
            assert len(selected_branch) == 1
            assert _language(selected_branch[0], generated_role) is language
        finally:
            complete.close()
            selected_branch.close()

    dataset = translations.open()
    try:
        assert dataset.sealed
        assert len(dataset) == 2
        assert dataset.segment_ids == ("wmt19:zh-en", "wmt19:en-zh")
        assert _text(dataset[0], Role.TARGET) == "zh>en:你:n2:cpu:0"
        assert _text(dataset[1], Role.SOURCE) == "en>zh:world:n2:cpu:1"
        assert dataset.sample_id(0) == "wmt19:zh-en:wmt-0"
        assert dataset.sample_id(1) == "wmt19:en-zh:wmt-1"
    finally:
        dataset.close()


def test_later_branch_failure_terminates_an_earlier_blocked_branch(
    tmp_path: Path,
) -> None:
    started = tmp_path / "started"
    completed = tmp_path / "completed"
    failed = tmp_path / "failed"
    branches = (
        _BlockingTranslationBranch(
            "blocked",
            "source:blocked",
            Lang.EN,
            started,
            completed,
        ),
        _FailingTranslationBranch(
            "failed",
            "source:failed",
            Lang.JA,
            started,
            failed,
        ),
    )

    with pytest.raises(RuntimeError, match="later branch failed"):
        produce_branches(
            branches,
            assignments={"blocked": "cpu", "failed": "cpu"},
            max_new_samples=None,
            runtime=Runtime(process_start_method="spawn"),
        )
    returned_at = time.monotonic()

    assert returned_at - float(failed.read_text()) < 2
    assert not completed.exists()


def test_source_accepts_an_unsupervised_default_role(tmp_path: Path) -> None:
    translations = _translations(tmp_path)
    source = translations.add_source(
        "unsupervised-zh-v1",
        _UnsupervisedFactory(("你好",)),
    )
    source.lang(Lang.EN)

    source.produce(assignments={Lang.EN: "cpu"})
    source.seal()
    dataset = translations.open()
    try:
        assert set(dataset[0]) == {
            (Role.DEFAULT, Modality.TEXT),
            (Role.TARGET, Modality.TEXT),
        }
        assert _text(dataset[0], Role.DEFAULT) == "你好"
        assert _text(dataset[0], Role.TARGET) == "zh>en:你好:n1:cpu"
    finally:
        dataset.close()


def test_language_assignment_maps_to_an_explicit_branch_id(tmp_path: Path) -> None:
    wmt = _ParallelFactory((("你", "hi"),))
    translations = _translations(tmp_path)
    source = translations.add_source("wmt19", wmt)
    source.lang(
        Lang.EN,
        from_role=Role.SOURCE,
        into=Role.TARGET,
        branch_id="zh-en",
    )

    status = source.produce(assignments={Lang.EN: "cpu"})

    assert status["zh-en"].completed_samples == 1


def test_source_uses_cost_aware_provider_batches(tmp_path: Path) -> None:
    translations = _translations(tmp_path, batch_size=3)
    source = translations.add_source(
        "costed-mono-zh",
        _UnsupervisedFactory(("aaa", "bbb", "ccc")),
    )
    source.lang(
        Lang.EN,
        costs=_IntegerCost(),
        max_batch_memory=6,
    )

    source.produce(assignments={Lang.EN: "cpu"})
    source.seal()
    dataset = translations.open()
    try:
        outputs = [_text(dataset[index], Role.TARGET) for index in range(3)]
        assert sum(":n2:" in output for output in outputs) == 2
        assert sum(":n1:" in output for output in outputs) == 1
    finally:
        dataset.close()


def test_branch_passes_named_cost_and_work_metrics_to_binding_options(
    tmp_path: Path,
) -> None:
    batching = CostBatching(oldest_pending_policy="include")
    translations = _translations(tmp_path, cost_batching=batching)
    source = translations.add_source(
        "mono",
        _UnsupervisedFactory(("你好",)),
    )
    source.lang(
        Lang.EN,
        costs=_IntegerCost(),
        cost_name="prompt_tokens",
        max_batch_memory=8,
        work_metrics={"target_text_units": _TargetTextLength()},
    )

    expected = MaterializationStatus(
        output_dir=tmp_path / "translations" / "sources" / "mono" / "branches" / "en",
        expected_samples=1,
        completed_samples=0,
    )
    with patch(
        "anydataset.store.binding.SampleMaterializer"
    ) as materializer_cls:
        materializer_cls.return_value.status.return_value = expected
        assert source.branch(Lang.EN).status() is expected

    kwargs = materializer_cls.call_args.kwargs
    assert kwargs["cost_name"] == "prompt_tokens"
    assert kwargs["cost_batching"] is batching
    assert tuple(kwargs["work_metrics"]) == ("target_text_units",)


def test_collection_and_branch_propagate_write_permissions(tmp_path: Path) -> None:
    permissions = WritePermissions(file=0o664, directory=0o775)
    cache_permissions = WritePermissions(file=0o640, directory=0o750)
    umask = 0o077
    output = tmp_path / "translations"
    previous_umask = os.umask(umask)
    try:
        translations = machine_translation(
            output_dir=output,
            provider_id="translator-v1",
            permissions=permissions,
            cache_permissions=cache_permissions,
            write_workers=0,
        )
        source = translations.add_source(
            "mono",
            _UnsupervisedFactory(("hello",)),
        )
        source.lang(Lang.EN)

        expected = MaterializationStatus(
            output_dir=output / "sources" / "mono" / "branches" / "en",
            expected_samples=1,
            completed_samples=0,
        )
        with patch("anydataset.translation.MaterializedSampleBinding") as binding:
            binding.return_value.status.return_value = expected
            assert source.branch(Lang.EN).status() is expected

        assert binding.call_args.kwargs["permissions"] is permissions
        assert binding.call_args.kwargs["cache_permissions"] is cache_permissions
        assert stat.S_IMODE(output.stat().st_mode) == permissions.directory & ~umask
        for path in (output / ".sources.lock", output / "sources.json"):
            assert stat.S_IMODE(path.stat().st_mode) == permissions.file & ~umask
    finally:
        os.umask(previous_umask)


def test_sources_must_be_finished_before_append_and_remain_frozen(
    tmp_path: Path,
) -> None:
    first_factory = _UnsupervisedFactory(("一",))
    second_factory = _UnsupervisedFactory(("二",))
    translations = _translations(tmp_path)
    first = translations.add_source("first", first_factory)
    first.lang(Lang.EN)

    with pytest.raises(RuntimeError, match="unsealed branches: en"):
        first.seal()
    with pytest.raises(RuntimeError, match="finish and seal source 'first'"):
        translations.add_source("second", second_factory)
    with pytest.raises(ValueError, match="already bound"):
        translations.add_source("first", second_factory)

    first.produce(assignments={Lang.EN: "cpu"})
    first.seal()
    fixed_before_append = translations.open()

    second = translations.add_source("second", second_factory)
    second.lang(Lang.JA)
    with pytest.raises(RuntimeError, match="sealed source 'first'"):
        first.lang(Lang.JA)
    with pytest.raises(RuntimeError, match="source 'first' is sealed"):
        first.produce(assignments={Lang.EN: "cpu"})

    second.produce(assignments={Lang.JA: "cpu"})
    second.seal()
    current = translations.open()
    try:
        assert len(fixed_before_append) == 1
        assert fixed_before_append.sample_id(0) == "first:en:mono-0"
        assert current.segment_ids == ("first:en", "second:ja")
        assert current.sample_id(0) == fixed_before_append.sample_id(0)
        assert current.sample_id(1) == "second:ja:mono-0"
    finally:
        fixed_before_append.close()
        current.close()


def test_catalog_can_be_rebound_in_a_later_process_configuration(
    tmp_path: Path,
) -> None:
    factory = _UnsupervisedFactory(("你好",))
    first = _translations(tmp_path)
    source = first.add_source("mono", factory)
    source.lang(Lang.EN)
    source.produce(assignments={Lang.EN: "cpu"})
    source.seal()

    reopened = _translations(tmp_path)
    rebound = reopened.add_source("mono", factory)
    rebound.lang(Lang.EN)
    dataset = reopened.open()
    try:
        assert len(dataset) == 1
        assert _text(dataset[0], Role.TARGET) == "zh>en:你好:n1:cpu"
    finally:
        dataset.close()


def test_catalog_can_be_read_without_provider_factory(tmp_path: Path) -> None:
    factory = _UnsupervisedFactory(("你好",))
    translations = _translations(tmp_path)
    source = translations.add_source("mono", factory)
    source.lang(Lang.EN)
    source.produce(assignments={Lang.EN: "cpu"})
    source.seal()

    reopened = machine_translation(
        output_dir=tmp_path / "translations",
        staging_dir=tmp_path / "staging",
        provider_id="translator-v1",
        write_workers=0,
    )
    rebound = reopened.add_source("mono", factory)
    rebound.lang(Lang.EN)
    branch = rebound.branch(Lang.EN)

    assert branch.status().sealed
    with branch.open() as dataset:
        assert _text(dataset[0], Role.TARGET) == "zh>en:你好:n1:cpu"
    with pytest.raises(RuntimeError, match="production requires"):
        branch.produce(device="cpu")


def test_catalog_can_be_attached_without_catalog_writes(tmp_path: Path) -> None:
    factory = _UnsupervisedFactory(("你好",))
    translations = _translations(tmp_path)
    source = translations.add_source("mono", factory)
    source.lang(Lang.EN)
    source.produce(assignments={Lang.EN: "cpu"})
    source.seal()

    reopened = _translations(tmp_path)
    with patch(
        "anydataset._translation.catalog.CatalogStore._lock",
        side_effect=AssertionError("read-only attachment must not acquire a catalog lock"),
    ):
        rebound = reopened.attach_source("mono", factory)
        rebound.attach_lang(Lang.EN)

    branch = rebound.branch(Lang.EN)
    assert branch.status().sealed
    with branch.open() as dataset:
        assert _text(dataset[0], Role.TARGET) == "zh>en:你好:n1:cpu"


def test_read_only_attachment_can_skip_access_lock(tmp_path: Path) -> None:
    factory = _UnsupervisedFactory(("你好",))
    translations = _translations(tmp_path)
    source = translations.add_source("mono", factory)
    source.lang(Lang.EN)
    source.produce(assignments={Lang.EN: "cpu"})
    source.seal()

    reopened = machine_translation(
        output_dir=tmp_path / "translations",
        staging_dir=tmp_path / "staging",
        provider_id="translator-v1",
        read_access_lease=False,
    )
    rebound = reopened.attach_source("mono", factory)
    rebound.attach_lang(Lang.EN)
    with patch(
        "anydataset.store.binding.FileLease.acquire",
        side_effect=AssertionError("read-only attachment must not create an access lock"),
    ):
        assert rebound.status()["en"].sealed
        with rebound.branch(Lang.EN).open() as dataset:
            assert _text(dataset[0], Role.TARGET) == "zh>en:你好:n1:cpu"


def test_source_validates_languages_and_assignments(tmp_path: Path) -> None:
    translations = _translations(tmp_path)
    with pytest.raises(ValueError, match="at least one"):
        translations.open()

    source = translations.add_source(
        "mono",
        _UnsupervisedFactory(("你好",)),
    )
    source.lang(Lang.EN)
    with pytest.raises(ValueError, match="already bound"):
        source.lang(Lang.EN)
    with pytest.raises(ValueError, match="missing device assignments"):
        source.produce(assignments={})


def _translations(
    tmp_path: Path,
    *,
    batch_size: int = 1,
    cost_batching: CostBatching | None = None,
    fragment_samples: int | None = None,
):
    return machine_translation(
        output_dir=tmp_path / "translations",
        staging_dir=tmp_path / "staging",
        provider_factory=TranslationProviderFactory(_BackendFactory()),
        provider_id="translator-v1",
        batch_size=batch_size,
        cost_batching=cost_batching,
        fragment_samples=fragment_samples,
        write_workers=0,
    )


def _item(text: str, language: Lang) -> TextItem:
    return TextItem(
        views={TextView.TEXT: text},
        meta={TextMeta.LANG: language},
    )


def _text(sample: Sample, role: Role) -> str:
    item = sample[role, Modality.TEXT]
    assert isinstance(item, TextItem)
    value = item.views[TextView.TEXT]
    assert isinstance(value, str)
    return value


def _language(sample: Sample, role: Role) -> Lang:
    item = sample[role, Modality.TEXT]
    assert isinstance(item, TextItem)
    value = item.meta[TextMeta.LANG]
    assert isinstance(value, Lang)
    return value
