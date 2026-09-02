from __future__ import annotations

import os
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest

import anydataset.filter.runtime.writer as filter_writer
from anydataset._io.permissions import active_permissions
from anydataset.dataset import MapStyleABC
from anydataset.filter import FilterRule
from anydataset.permissions import WritePermissions
from anydataset.runtime import Runtime
from anydataset.store.jsonio import read_json
from anydataset.types import Modality, Role, Sample, TextItem, TextView


_TEXT = (Role.DEFAULT, Modality.TEXT)


class _Rows(MapStyleABC):
    def __init__(self, values: Sequence[int], universe: str) -> None:
        self.values = tuple(values)
        self._universe = universe

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int) -> Sample:
        return {
            _TEXT: TextItem(
                views={TextView.TEXT: str(self.values[index])},
                meta={},
            )
        }

    def sample_id(self, index: int) -> str:
        return f"{self._universe}:{self.values[index]}"

    def universe_id(self) -> str:
        return self._universe


@dataclass(frozen=True)
class _RowsFactory:
    values: tuple[int, ...]
    universe: str

    def __call__(self) -> _Rows:
        return _Rows(self.values, self.universe)


def _value(sample: Sample) -> int:
    item = cast(TextItem, sample[_TEXT])
    return int(cast(str, item.views[TextView.TEXT]))


def _parity(sample: Sample) -> str:
    return "accept" if _value(sample) % 2 == 0 else "reject"


def _parity_factory():
    return _parity


@dataclass(frozen=True)
class _RecordingFactory:
    path: Path

    def __call__(self):
        assert os.environ["RANK"] == "0"
        assert os.environ["WORLD_SIZE"] == "1"
        permissions = active_permissions()
        value = (
            "none"
            if permissions is None
            else f"{permissions.file:o}:{permissions.directory:o}"
        )
        shard = os.environ["ANYDATASET_SHARD_INDEX"]
        (self.path / f"worker-{shard}.txt").write_text(value, encoding="utf-8")
        return _parity


class _FailAfterFirstFragment:
    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __call__(self, sample: Sample) -> str:
        if _value(sample) == 1 and not self.marker.exists():
            self.marker.write_text("failed\n", encoding="utf-8")
            raise RuntimeError("stop after first fragment")
        return _parity(sample)


@dataclass(frozen=True)
class _FailAfterFirstFragmentFactory:
    marker: Path

    def __call__(self) -> _FailAfterFirstFragment:
        return _FailAfterFirstFragment(self.marker)


def test_filter_permissions_bind_apply_select_and_background_writer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ANYDATASET_HOME", str(home))
    permissions = WritePermissions(file=0o640, directory=0o750)
    umask = 0o077
    factory = _RowsFactory((0, 1, 2), "permission-thread")
    rule = FilterRule("permission-thread", _parity_factory)
    decisions = rule.bind(dataset_factory=factory, permissions=permissions)

    assert decisions.permissions is permissions
    assert decisions.select("reject").permissions is permissions
    with pytest.raises(TypeError, match="permissions must be WritePermissions"):
        rule.bind(dataset_factory=factory, permissions=object())  # type: ignore[arg-type]

    observed: list[WritePermissions | None] = []
    write_fragment = filter_writer.write_filter_fragment

    def checked_write_fragment(*args, **kwargs) -> None:
        observed.append(active_permissions())
        write_fragment(*args, **kwargs)

    monkeypatch.setattr(filter_writer, "write_filter_fragment", checked_write_fragment)
    previous_umask = os.umask(umask)
    try:
        selected = rule.apply(
            dataset_factory=factory,
            device="cpu",
            commit_samples=1,
            write_workers=2,
            permissions=permissions,
        )
        try:
            assert [_value(sample) for sample in selected] == [0, 2]
        finally:
            selected.close()
    finally:
        os.umask(previous_umask)

    assert observed
    assert all(value == permissions for value in observed)
    _assert_tree_modes(home / "cache", permissions, umask=umask)


def test_filter_permissions_reach_spawn_workers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    workers = tmp_path / "workers"
    workers.mkdir()
    monkeypatch.setenv("ANYDATASET_HOME", str(home))
    permissions = WritePermissions(file=0o640, directory=0o750)
    umask = 0o077
    decisions = FilterRule(
        "permission-process",
        _RecordingFactory(workers),
    ).bind(
        dataset_factory=_RowsFactory((0, 1, 2, 3), "permission-process"),
        permissions=permissions,
    )

    previous_umask = os.umask(umask)
    try:
        status = decisions.produce(
            device=("cpu:0", "cpu:1"),
            write_workers=0,
            runtime=Runtime(process_start_method="spawn"),
        )
    finally:
        os.umask(previous_umask)

    assert status.completed_samples == status.total_samples
    records = sorted(path.read_text(encoding="utf-8") for path in workers.iterdir())
    assert records == ["640:750", "640:750"]
    _assert_tree_modes(home / "cache", permissions, umask=umask)


def test_filter_catalog_default_modes_follow_umask(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ANYDATASET_HOME", str(home))
    umask = 0o002
    previous_umask = os.umask(umask)
    try:
        FilterRule("permission-default", _parity_factory).bind(
            dataset_factory=_RowsFactory((0, 1), "permission-default"),
        ).produce(device="cpu", write_workers=0)
    finally:
        os.umask(previous_umask)

    root = next((home / "cache" / "decisions").iterdir())
    catalog_paths = (
        root / ".catalog.lock",
        root / "catalog.json",
        *tuple((root / "lineage").iterdir()),
    )
    assert stat.S_IMODE(root.stat().st_mode) == 0o775
    assert stat.S_IMODE((root / "lineage").stat().st_mode) == 0o775
    for path in catalog_paths:
        assert stat.S_IMODE(path.stat().st_mode) == 0o664, path


def test_filter_resume_rejects_permission_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ANYDATASET_HOME", str(home))
    factory = _RowsFactory((0, 1, 2), "permission-resume")
    rule = FilterRule(
        "permission-resume",
        _FailAfterFirstFragmentFactory(tmp_path / "failed"),
    )
    first = WritePermissions(file=0o640, directory=0o750)
    second = WritePermissions(file=0o660, directory=0o770)

    with pytest.raises(RuntimeError, match="first fragment"):
        rule.bind(dataset_factory=factory, permissions=first).produce(
            device="cpu",
            commit_samples=1,
            write_workers=0,
        )

    resume_files = tuple((home / "cache").rglob("resume.json"))
    assert len(resume_files) == 1
    resume = read_json(resume_files[0])
    assert resume["schema_version"] == 2
    assert resume["permissions"] == first.to_dict()
    with pytest.raises(ValueError, match="resume permissions"):
        rule.bind(dataset_factory=factory, permissions=second).produce(
            device="cpu",
            commit_samples=1,
            write_workers=0,
        )
    assert read_json(resume_files[0])["permissions"] == first.to_dict()


def test_filter_resumes_with_minimum_owner_permissions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ANYDATASET_HOME", str(home))
    permissions = WritePermissions(file=0o600, directory=0o700)
    umask = 0o077
    decisions = FilterRule("permission-minimum", _parity_factory).bind(
        dataset_factory=_RowsFactory((0, 1, 2), "permission-minimum"),
        max_new_samples=2,
        permissions=permissions,
    )

    previous_umask = os.umask(umask)
    try:
        first = decisions.produce(device="cpu", commit_samples=1, write_workers=0)
        second = decisions.produce(device="cpu", commit_samples=1, write_workers=0)
    finally:
        os.umask(previous_umask)

    assert first.completed_samples == 2
    assert second.completed_samples == 3
    _assert_tree_modes(home / "cache", permissions, umask=umask)


def _assert_tree_modes(
    root: Path,
    permissions: WritePermissions,
    *,
    umask: int,
) -> None:
    assert root.is_dir()
    for path in (root, *root.rglob("*")):
        if path.is_symlink():
            continue
        requested = permissions.directory if path.is_dir() else permissions.file
        expected = requested & ~umask
        assert stat.S_IMODE(path.stat().st_mode) == expected, path
