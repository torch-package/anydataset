from __future__ import annotations

import os
import pickle
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock, patch

import pytest
import torch

from anydataset._io.locking import FileLease, FileLockError
from anydataset.dataset.abc import MapStyleABC
from anydataset.dataset.universe import DatasetUniverse
from anydataset.dataset.view import DecisionSet, SelectionView, _LiveSelectionView
from anydataset.filter import DecisionSource, FilterPipeline, FilterRule
from anydataset.store import (
    DatasetWriter,
    MaterializedModalityBinding,
    MaterializedSampleBinding,
    MaterializedViewAccess,
    MaterializedViewBinding,
    ViewMaterializationOptions,
)
from anydataset.permissions import WritePermissions
from anydataset.store.binding import _access_lock_path
from anydataset.store.jsonio import read_json, write_json
from anydataset.store.materialize.materializer import ViewMaterializer
from anydataset.store.materialize.segments import (
    CATALOG_FILENAME,
    FixedSegmentDataset,
    LiveSegmentDataset,
)
from anydataset.store.reader import StoreDataset
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioReq,
    AudioView,
    Modality,
    Role,
    Sample,
    Schema,
)


_REF = (Role.DEFAULT, Modality.AUDIO)
_READER_SCHEMA = cast(
    Schema,
    {
        _REF: AudioReq(
            views=frozenset({AudioView.LONGCAT}),
            meta=frozenset(),
        )
    },
)


def _dataset_factory():
    raise AssertionError("binding construction must not open the dataset")


def _provider_factory(_device: str):
    raise AssertionError("binding construction must not load the provider")


class _ReaderSource(MapStyleABC):
    sealed = True

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> Sample:
        if index not in range(2):
            raise IndexError(index)
        return cast(
            Sample,
            {
                _REF: AudioItem(
                    views={
                        AudioView.WAVEFORM: (
                            torch.tensor([[float(index)]], dtype=torch.float32),
                            16_000,
                        )
                    },
                    meta={AudioMeta.DURATION: 1.0},
                )
            },
        )

    def sample_id(self, index: int) -> str:
        if index not in range(2):
            raise IndexError(index)
        return f"reader-source-{index}"


@dataclass(frozen=True)
class _ReaderProvider:
    device: str

    output = AudioView.LONGCAT

    def __call__(self, views: dict[Any, Any]) -> dict[str, torch.Tensor]:
        waveform, _sample_rate = views[AudioView.WAVEFORM]
        return {"semantic_codes": waveform.to(torch.int64) + 10}


class _FailingReaderProvider(_ReaderProvider):
    def __call__(self, views: dict[Any, Any]) -> dict[str, torch.Tensor]:
        del views
        raise RuntimeError("reader provider failed")


class _CloseFailure:
    def close(self) -> None:
        raise RuntimeError("reader close failed")


class _CloseOnceReaderSource(_ReaderSource):
    def __init__(self) -> None:
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1
        if self.close_calls > 1:
            raise RuntimeError("reader target was closed more than once")


@dataclass(frozen=True)
class _LegacyProjector:
    def __call__(self) -> MapStyleABC:
        raise AssertionError("legacy projector was opened as a selection source")

    def project(self, _dataset: MapStyleABC) -> MapStyleABC:
        raise ValueError("legacy projection branch must not run")


def _reader_dataset_factory() -> _ReaderSource:
    return _ReaderSource()


def _reader_provider_factory(device: str) -> _ReaderProvider:
    return _ReaderProvider(device)


def _failing_reader_provider_factory(device: str) -> _FailingReaderProvider:
    return _FailingReaderProvider(device)


def _reader_selection_factory() -> SelectionView:
    universe = DatasetUniverse(_ReaderSource())
    selected = DecisionSet(universe, (True, False)).select(True)
    return SelectionView(universe, (selected,))


def _serial_materialization_options(
    **overrides: Any,
) -> ViewMaterializationOptions:
    """Use in tests that do not exercise worker parallelism."""

    return ViewMaterializationOptions(
        fragment_samples=1,
        num_workers=0,
        write_workers=0,
        **overrides,
    )


def _binding(
    tmp_path: Path,
    *,
    access: MaterializedViewAccess = MaterializedViewAccess.WRITE,
) -> MaterializedViewBinding:
    return MaterializedViewBinding(
        output_dir=tmp_path / "tokens",
        access=access,
        staging_dir=tmp_path / "staging",
        split="train",
        dataset_id="binding-dataset-v1",
        dataset_factory=_dataset_factory,
        provider_factory=(
            _provider_factory if access is MaterializedViewAccess.WRITE else None
        ),
        input_id="binding-input-v1",
        provider_id="binding-provider-v1",
        output=AudioView.DAC,
        schema={
            (Role.DEFAULT, Modality.AUDIO): AudioReq(views=frozenset({AudioView.DAC}))
        },
    )


def _reader_binding(
    tmp_path: Path,
    *,
    access: MaterializedViewAccess,
    selected: bool = False,
    failing_provider: bool = False,
) -> MaterializedViewBinding:
    provider_factory = None
    if access is MaterializedViewAccess.WRITE:
        provider_factory = (
            _failing_reader_provider_factory
            if failing_provider
            else _reader_provider_factory
        )
    return MaterializedViewBinding(
        output_dir=tmp_path / "reader-output",
        access=access,
        staging_dir=tmp_path / "reader-staging",
        split="train",
        dataset_id="reader-dataset-v1",
        dataset_factory=_reader_dataset_factory,
        provider_factory=provider_factory,
        selection_factory=_reader_selection_factory if selected else None,
        input_id="reader-input-v1",
        provider_id="reader-provider-v1",
        output=AudioView.LONGCAT,
        schema=_READER_SCHEMA,
    )


def _write_ready_reader_store(binding: MaterializedViewBinding) -> None:
    materializer = ViewMaterializer(
        binding.output_dir,
        split=binding.split,
        input_id=binding.input_id,
        provider_id=binding.provider_id,
        output=binding.output,
        schema=binding.schema,
        dataset_id=binding.dataset_id,
    )
    output_id = materializer._output_id
    assert output_id is not None
    DatasetWriter(
        binding.output_dir,
        dataset_id="reader-dataset-v1",
        split="train",
        provenance={
            "input_id": "reader-input-v1",
            "provider_id": "reader-provider-v1",
            "output_id": output_id,
        },
    ).write(
        [
            {
                _REF: AudioItem(
                    views={AudioView.LONGCAT: {"semantic_codes": torch.tensor([[17]])}}
                )
            }
        ]
    )


def test_binding_exposes_segment_catalog_identity_without_opening_store(
    tmp_path: Path,
) -> None:
    binding = _binding(tmp_path, access=MaterializedViewAccess.READ)

    catalog_id = binding.segment_catalog_id()

    assert catalog_id is not None
    assert catalog_id.startswith("materialized-catalog-v1:")
    assert (
        catalog_id
        == replace(
            binding,
            output_dir=tmp_path / "another-output",
            staging_dir=tmp_path / "another-staging",
        ).segment_catalog_id()
    )


@pytest.mark.parametrize(
    ("ignored_key", "changes", "expected", "observed"),
    [
        (
            "dataset_id",
            {"dataset_id": "reader-dataset-v2"},
            "reader-dataset-v2",
            "reader-dataset-v1",
        ),
        (
            "input_id",
            {"input_id": "reader-input-v2"},
            "reader-input-v2",
            "reader-input-v1",
        ),
        (
            "split",
            {"split": "validation"},
            "validation",
            "train",
        ),
        (
            "provider_id",
            {"provider_id": "reader-provider-v2"},
            "reader-provider-v2",
            "reader-provider-v1",
        ),
    ],
)
def test_read_binding_can_ignore_named_identity_mismatch_and_reuse_catalog_hash(
    tmp_path: Path,
    ignored_key: str,
    changes: dict[str, str],
    expected: str,
    observed: str,
) -> None:
    write = _reader_binding(tmp_path, access=MaterializedViewAccess.WRITE)
    status = write.produce(
        _serial_materialization_options(),
        max_new_samples=1,
    )
    assert status.completed_samples == 1

    strict = replace(
        _reader_binding(tmp_path, access=MaterializedViewAccess.READ),
        **changes,
    )
    with pytest.raises(ValueError) as error:
        strict.open()
    assert ignored_key in str(error.value)
    assert f"expected {expected!r}" in str(error.value)
    assert f"observed {observed!r}" in str(error.value)

    compatible = replace(
        strict,
        identity_ignore_keys=frozenset({ignored_key}),
    )
    assert compatible.segment_catalog_id() == write.segment_catalog_id()
    with compatible.open() as dataset:
        assert len(dataset) == 1
        assert dataset.sample_id(0) == "reader-source-0"
        assert dataset.segment_catalog_id() == write.segment_catalog_id()


def test_read_binding_reports_all_mismatches_and_can_ignore_multiple_keys(
    tmp_path: Path,
) -> None:
    write = _reader_binding(tmp_path, access=MaterializedViewAccess.WRITE)
    write.produce(
        _serial_materialization_options(),
        max_new_samples=1,
    )
    strict = replace(
        _reader_binding(tmp_path, access=MaterializedViewAccess.READ),
        dataset_id="reader-dataset-v2",
        input_id="reader-input-v2",
    )

    with pytest.raises(ValueError) as error:
        strict.open()
    message = str(error.value)
    assert (
        "dataset_id expected 'reader-dataset-v2', observed 'reader-dataset-v1'"
        in message
    )
    assert "input_id expected 'reader-input-v2', observed 'reader-input-v1'" in message

    compatible = replace(
        strict,
        identity_ignore_keys=frozenset({"dataset_id", "input_id"}),
    )
    with compatible.open() as dataset:
        assert len(dataset) == 1
        assert dataset.segment_catalog_id() == write.segment_catalog_id()


def test_read_binding_uses_ready_manifest_identity_for_compatibility_hash(
    tmp_path: Path,
) -> None:
    stored = _reader_binding(tmp_path, access=MaterializedViewAccess.READ)
    _write_ready_reader_store(stored)
    compatible = replace(
        stored,
        dataset_id="reader-dataset-v2",
        identity_ignore_keys=frozenset({"dataset_id"}),
    )

    assert not (Path(stored.output_dir) / CATALOG_FILENAME).exists()
    assert compatible.segment_catalog_id() == stored.segment_catalog_id()
    with stored.open() as canonical:
        expected_universe_id = canonical.universe_id()
    with compatible.open() as dataset:
        assert dataset.universe_id() == expected_universe_id


def test_compatible_live_reader_refreshes_observed_identity(
    tmp_path: Path,
) -> None:
    write = _reader_binding(tmp_path, access=MaterializedViewAccess.WRITE)
    compatible = replace(
        _reader_binding(tmp_path, access=MaterializedViewAccess.READ),
        dataset_id="reader-dataset-v2",
        identity_ignore_keys=frozenset({"dataset_id"}),
    )

    assert compatible.segment_catalog_id() is None
    dataset = compatible.open_live(poll_interval=0.005)
    try:
        assert dataset.segment_catalog_id() is None
        assert dataset.universe_id() is None

        write.produce(
            _serial_materialization_options(),
            max_new_samples=1,
        )

        assert len(dataset) == 0
        dataset.refresh()
        assert len(dataset) == 1
        assert dataset.segment_catalog_id() == write.segment_catalog_id()
        with _reader_binding(
            tmp_path,
            access=MaterializedViewAccess.READ,
        ).open() as canonical:
            assert dataset.universe_id() == canonical.universe_id()
    finally:
        dataset.close()


def test_output_contract_identity_remains_strict(
    tmp_path: Path,
) -> None:
    write = _reader_binding(tmp_path, access=MaterializedViewAccess.WRITE)
    write.produce(
        _serial_materialization_options(),
        max_new_samples=1,
    )
    schema = cast(
        Schema,
        {
            _REF: AudioReq(
                views=frozenset({AudioView.LONGCAT}),
                meta=frozenset({AudioMeta.DURATION}),
            )
        },
    )
    incompatible = replace(
        _reader_binding(tmp_path, access=MaterializedViewAccess.READ),
        schema=schema,
    )

    with pytest.raises(ValueError) as error:
        incompatible.open()
    assert "output_id expected" in str(error.value)
    assert "observed" in str(error.value)
    with pytest.raises(ValueError, match="unsupported.*output_id"):
        replace(
            incompatible,
            identity_ignore_keys=frozenset({"output_id"}),
        )


def test_segment_store_identity_error_reports_expected_and_observed_fields(
    tmp_path: Path,
) -> None:
    write = _reader_binding(tmp_path, access=MaterializedViewAccess.WRITE)
    write.produce(
        _serial_materialization_options(),
        max_new_samples=1,
    )
    root = Path(write.output_dir)
    catalog = cast(dict[str, Any], read_json(root / CATALOG_FILENAME))
    entries = cast(list[dict[str, Any]], catalog["entries"])
    manifest_path = root / cast(str, entries[0]["store_path"]) / "dataset.json"
    manifest = cast(dict[str, Any], read_json(manifest_path))
    provenance = cast(dict[str, str], manifest["provenance"])
    provenance["provider_id"] = "reader-provider-v0"
    write_json(manifest_path, manifest)

    with _reader_binding(
        tmp_path,
        access=MaterializedViewAccess.READ,
    ).open() as dataset:
        with pytest.raises(ValueError) as error:
            dataset[0]
    message = str(error.value)
    assert "provider_id expected 'reader-provider-v1'" in message
    assert "observed 'reader-provider-v0'" in message


def test_compatible_reader_pickle_preserves_observed_identity_anchor(
    tmp_path: Path,
) -> None:
    write = _reader_binding(tmp_path, access=MaterializedViewAccess.WRITE)
    write.produce(
        _serial_materialization_options(),
        max_new_samples=1,
    )
    compatible = replace(
        _reader_binding(tmp_path, access=MaterializedViewAccess.READ),
        dataset_id="reader-dataset-v2",
        identity_ignore_keys=frozenset({"dataset_id"}),
    )
    dataset = compatible.open()
    try:
        expected_catalog_id = dataset.segment_catalog_id()
        payload = pickle.dumps(dataset)
        restored = pickle.loads(payload)
        try:
            assert restored.segment_catalog_id() == expected_catalog_id
        finally:
            restored.close()

        path = Path(write.output_dir) / CATALOG_FILENAME
        catalog = cast(dict[str, Any], read_json(path))
        catalog["dataset_id"] = "reader-dataset-v0"
        write_json(path, catalog)
        with pytest.raises(ValueError) as error:
            pickle.loads(payload)
        message = str(error.value)
        assert "dataset_id expected 'reader-dataset-v1'" in message
        assert "observed 'reader-dataset-v0'" in message
    finally:
        dataset.close()


def test_segment_reader_pickle_migrates_legacy_strict_state(
    tmp_path: Path,
) -> None:
    write = _reader_binding(tmp_path, access=MaterializedViewAccess.WRITE)
    write.produce(
        _serial_materialization_options(),
        max_new_samples=1,
    )
    dataset = _reader_binding(
        tmp_path,
        access=MaterializedViewAccess.READ,
    ).open()
    try:
        state = dataset.__getstate__()
        state.pop("identity_ignore_keys")
        state.pop("catalog_identity")
        state.pop("snapshot")
        restored = FixedSegmentDataset.__new__(FixedSegmentDataset)
        restored.__setstate__(state)
        try:
            assert restored.segment_catalog_id() == write.segment_catalog_id()
        finally:
            restored.close()
    finally:
        dataset.close()


def test_segment_reader_rejects_compatibility_pickle_without_observed_identity(
    tmp_path: Path,
) -> None:
    write = _reader_binding(tmp_path, access=MaterializedViewAccess.WRITE)
    write.produce(
        _serial_materialization_options(),
        max_new_samples=1,
    )
    dataset = replace(
        _reader_binding(tmp_path, access=MaterializedViewAccess.READ),
        dataset_id="reader-dataset-v2",
        identity_ignore_keys=frozenset({"dataset_id"}),
    ).open()
    try:
        state = dataset.__getstate__()
        state.pop("catalog_identity")
        state.pop("snapshot")
        restored = FixedSegmentDataset.__new__(FixedSegmentDataset)
        with pytest.raises(ValueError, match="missing its observed catalog identity"):
            restored.__setstate__(state)
    finally:
        dataset.close()


def _projected_reader_materializer(tmp_path: Path) -> ViewMaterializer:
    return ViewMaterializer(
        tmp_path / "projected-reader-output",
        split="train",
        input_id="projected-reader-materialization-input",
        provider_id="projected-reader-provider",
        output=AudioView.LONGCAT,
        schema=_READER_SCHEMA,
        dataset_id="projected-reader-dataset",
    )


def test_fixed_reader_maps_bound_pipeline_without_opening_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    input_id = "projected-reader-selection-input"
    rule = FilterRule(
        "projected-reader-accept-all",
        lambda: lambda _sample: "accept",
    )
    decisions = rule.bind(
        dataset_factory=_reader_dataset_factory,
        input_id=input_id,
        max_new_samples=2,
    )
    produced = decisions.produce(device="cpu", num_workers=0, write_workers=0)
    assert produced.completed_samples == produced.total_samples == 2
    selection = (
        FilterPipeline()
        .append(rule)
        .bind(
            _reader_dataset_factory,
            input_id=input_id,
            max_new_samples=2,
            source=DecisionSource.dataset(_ReaderSource, catalog_id=input_id),
        )
    )
    target = _ReaderSource()
    monkeypatch.setattr(
        ViewMaterializer,
        "_consumer_dataset",
        lambda _self, **_kwargs: target,
    )

    with _projected_reader_materializer(tmp_path).open(
        dataset_factory=_dataset_factory,
        selection_factory=selection,
    ) as selected:
        assert isinstance(selected, SelectionView)
        assert [selected.sample_id(index) for index in range(len(selected))] == [
            "reader-source-0",
            "reader-source-1",
        ]


def test_fixed_reader_requires_stable_decision_source_without_opening_factory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    input_id = "source-backed-reader-selection-input"
    source_calls = 0

    def source() -> _ReaderSource:
        nonlocal source_calls
        source_calls += 1
        return _ReaderSource()

    rule = FilterRule(
        "source-backed-reader-accept-all",
        lambda: lambda _sample: "accept",
    )
    produced = rule.bind(
        dataset_factory=source,
        input_id=input_id,
        max_new_samples=2,
    ).produce(device="cpu", num_workers=0, write_workers=0)
    assert produced.completed_samples == produced.total_samples == 2
    source_calls = 0
    selection = (
        FilterPipeline()
        .append(rule)
        .bind(
            source,
            input_id=input_id,
            max_new_samples=2,
        )
    )
    target = _ReaderSource()
    monkeypatch.setattr(
        ViewMaterializer,
        "_consumer_dataset",
        lambda _self, **_kwargs: target,
    )

    with pytest.raises(ValueError, match="stable DecisionSource"):
        _projected_reader_materializer(tmp_path).open(
            dataset_factory=_dataset_factory,
            selection_factory=selection,
        )

    assert source_calls == 0


def test_legacy_projector_is_not_special_cased_and_closes_target_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = _CloseOnceReaderSource()
    monkeypatch.setattr(
        ViewMaterializer,
        "_consumer_dataset",
        lambda _self, **_kwargs: target,
    )

    with pytest.raises(AssertionError, match="opened as a selection source"):
        _projected_reader_materializer(tmp_path).open(
            dataset_factory=_dataset_factory,
            selection_factory=_LegacyProjector(),
        )

    assert target.close_calls == 1


def _open_real_reader(tmp_path: Path, kind: str) -> tuple[Path, MapStyleABC]:
    read = _reader_binding(
        tmp_path,
        access=MaterializedViewAccess.READ,
        selected=kind.endswith("selection"),
    )
    if kind == "ready":
        _write_ready_reader_store(read)
        reader = read.open()
        assert isinstance(reader, StoreDataset)
    else:
        write = _reader_binding(tmp_path, access=MaterializedViewAccess.WRITE)
        status = write.produce(
            _serial_materialization_options(),
            max_new_samples=1,
        )
        assert status.completed_samples == 1
        if kind.startswith("live"):
            reader = read.open_live(poll_interval=0.005)
        else:
            reader = read.open()
        expected_type = {
            "fixed": FixedSegmentDataset,
            "live": LiveSegmentDataset,
            "fixed-selection": SelectionView,
            "live-selection": _LiveSelectionView,
        }[kind]
        assert isinstance(reader, expected_type)
    return Path(read.output_dir), reader


def _assert_write_lease_released(output: Path) -> None:
    path = _access_lock_path(output, MaterializedViewAccess.WRITE)
    with FileLease(path, mode="exclusive"):
        pass


def _tree_snapshot(root: Path) -> dict[str, tuple[int, int, int]]:
    paths = (root, *sorted(root.rglob("*")))
    return {
        str(path.relative_to(root)) if path != root else ".": (
            stat.S_IMODE(path.stat().st_mode),
            path.stat().st_size,
            path.stat().st_mtime_ns,
        )
        for path in paths
    }


@contextmanager
def _read_only_tree(root: Path) -> Iterator[None]:
    paths = (root, *sorted(root.rglob("*")))
    modes = {path: stat.S_IMODE(path.stat().st_mode) for path in paths}
    files = tuple(path for path in paths if not path.is_dir())
    directories = tuple(path for path in paths if path.is_dir())
    for path in files:
        path.chmod(modes[path] & ~0o222)
    for path in sorted(directories, key=lambda value: len(value.parts), reverse=True):
        path.chmod(modes[path] & ~0o222)
    try:
        yield
    finally:
        for path in sorted(directories, key=lambda value: len(value.parts)):
            path.chmod(modes[path])
        for path in files:
            path.chmod(modes[path])


def test_binding_constructs_without_opening_dependencies(
    tmp_path: Path,
) -> None:
    binding = _binding(tmp_path)
    assert binding.output_dir == tmp_path / "tokens"
    assert binding.staging_dir == tmp_path / "staging"
    assert binding.provider_id == "binding-provider-v1"
    assert binding._materializer().shuffle is False


def test_materialization_options_double_reader_capacity() -> None:
    options = ViewMaterializationOptions()

    assert options.num_workers == 2
    assert options.prefetch_factor == 4


@pytest.mark.parametrize(
    "binding_type",
    [MaterializedViewBinding, MaterializedSampleBinding, MaterializedModalityBinding],
)
def test_all_bindings_propagate_permissions_and_execution_options(
    tmp_path: Path,
    binding_type: type[MaterializedViewBinding],
) -> None:
    permissions = WritePermissions(file=0o640, directory=0o750)
    binding = binding_type(
        output_dir=tmp_path / binding_type.__name__,
        access=MaterializedViewAccess.WRITE,
        dataset_factory=_dataset_factory,
        provider_factory=_provider_factory,
        provider_id="binding-provider-v1",
        output=AudioView.DAC,
        schema={
            (Role.DEFAULT, Modality.AUDIO): AudioReq(views=frozenset({AudioView.DAC}))
        },
        input_id="binding-input-v1",
        permissions=permissions,
    )

    materializer = binding._materializer(
        ViewMaterializationOptions(shuffle=False, seed=23)
    )

    assert binding.permissions == permissions
    assert materializer.permissions == permissions
    assert materializer.shuffle is False
    assert materializer.seed == 23


def test_binding_access_lease_uses_permissions(tmp_path: Path) -> None:
    permissions = WritePermissions(file=0o640, directory=0o750)
    umask = 0o077
    binding = MaterializedViewBinding(
        output_dir=tmp_path / "nested" / "tokens",
        access=MaterializedViewAccess.WRITE,
        dataset_factory=_dataset_factory,
        provider_factory=_provider_factory,
        provider_id="binding-provider-v1",
        output=AudioView.DAC,
        schema={
            (Role.DEFAULT, Modality.AUDIO): AudioReq(views=frozenset({AudioView.DAC}))
        },
        input_id="binding-input-v1",
        permissions=permissions,
    )
    previous_umask = os.umask(umask)
    try:
        with binding._lease():
            pass
    finally:
        os.umask(previous_umask)

    path = _access_lock_path(binding.output_dir, MaterializedViewAccess.WRITE)
    assert stat.S_IMODE(path.stat().st_mode) == permissions.file & ~umask
    assert stat.S_IMODE(path.parent.stat().st_mode) == permissions.directory & ~umask


def test_binding_validates_factories_and_options(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="dataset_factory"):
        MaterializedViewBinding(
            output_dir=tmp_path,
            access=MaterializedViewAccess.WRITE,
            dataset_factory=None,  # type: ignore[arg-type]
            provider_factory=_provider_factory,
            input_id="binding-input-v1",
            provider_id="binding-provider-v1",
            output=AudioView.DAC,
            schema={
                (Role.DEFAULT, Modality.AUDIO): AudioReq(
                    views=frozenset({AudioView.DAC})
                )
            },
        )

    with pytest.raises(TypeError, match="options"):
        _binding(tmp_path).status(object())  # type: ignore[arg-type]


def test_binding_requires_explicit_valid_access_and_role_dependencies(
    tmp_path: Path,
) -> None:
    values = {
        "output_dir": tmp_path / "tokens",
        "access": MaterializedViewAccess.READ,
        "dataset_factory": _dataset_factory,
        "provider_id": "binding-provider-v1",
        "output": AudioView.DAC,
        "schema": {
            (Role.DEFAULT, Modality.AUDIO): AudioReq(views=frozenset({AudioView.DAC}))
        },
        "input_id": "binding-input-v1",
    }
    with pytest.raises(TypeError, match="MaterializedViewAccess"):
        MaterializedViewBinding(**{**values, "access": "read"})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cannot configure provider_factory"):
        MaterializedViewBinding(
            **values,
            provider_factory=_provider_factory,
        )
    with pytest.raises(ValueError, match="require provider_factory"):
        MaterializedViewBinding(
            **{**values, "access": MaterializedViewAccess.WRITE},
        )
    for key in ("schema", "output_id"):
        with pytest.raises(ValueError, match="unsupported.*ignore key"):
            MaterializedViewBinding(
                **values,
                identity_ignore_keys=frozenset({key}),
            )
    with pytest.raises(TypeError, match="frozenset"):
        MaterializedViewBinding(
            **values,
            identity_ignore_keys=cast(Any, {"dataset_id"}),
        )
    with pytest.raises(ValueError, match="write.*cannot ignore"):
        MaterializedViewBinding(
            **{**values, "access": MaterializedViewAccess.WRITE},
            provider_factory=_provider_factory,
            identity_ignore_keys=frozenset({"dataset_id"}),
        )


def test_binding_rejects_operations_outside_access_role(tmp_path: Path) -> None:
    read = _binding(tmp_path, access=MaterializedViewAccess.READ)
    write = _binding(tmp_path, access=MaterializedViewAccess.WRITE)

    with pytest.raises(PermissionError, match="requires 'write' access"):
        read.produce()
    with pytest.raises(PermissionError, match="requires 'write' access"):
        read.start()
    with pytest.raises(PermissionError, match="requires 'read' access"):
        write.open()
    with pytest.raises(PermissionError, match="requires 'read' access"):
        write.open_live()
    with pytest.raises(PermissionError, match="requires 'write' access"):
        read.write()


@pytest.mark.parametrize(
    "binding_type",
    [MaterializedViewBinding, MaterializedSampleBinding, MaterializedModalityBinding],
)
def test_all_binding_modes_enforce_access_roles(
    tmp_path: Path,
    binding_type: type[MaterializedViewBinding],
) -> None:
    values = {
        "output_dir": tmp_path / binding_type.__name__,
        "dataset_factory": _dataset_factory,
        "provider_id": "binding-provider-v1",
        "output": AudioView.DAC,
        "schema": {
            (Role.DEFAULT, Modality.AUDIO): AudioReq(views=frozenset({AudioView.DAC}))
        },
        "input_id": "binding-input-v1",
    }
    read = binding_type(access=MaterializedViewAccess.READ, **values)
    write = binding_type(
        access=MaterializedViewAccess.WRITE,
        provider_factory=_provider_factory,
        **values,
    )

    with pytest.raises(PermissionError, match="requires 'write' access"):
        read.produce()
    with pytest.raises(PermissionError, match="requires 'write' access"):
        read.start()
    with pytest.raises(PermissionError, match="requires 'read' access"):
        write.open()


def test_modality_binding_requires_an_immutable_role_set(tmp_path: Path) -> None:
    values = {
        "output_dir": tmp_path / "modality",
        "access": MaterializedViewAccess.READ,
        "dataset_factory": _dataset_factory,
        "provider_id": "binding-provider-v1",
        "output": AudioView.DAC,
        "schema": {
            (Role.DEFAULT, Modality.AUDIO): AudioReq(views=frozenset({AudioView.DAC}))
        },
        "input_id": "binding-input-v1",
    }
    with pytest.raises(TypeError, match="frozenset"):
        MaterializedModalityBinding(
            **values,
            roles={Role.DEFAULT},  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="must not be empty"):
        MaterializedModalityBinding(**values, roles=frozenset())
    with pytest.raises(TypeError, match="only Role"):
        MaterializedModalityBinding(
            **values,
            roles=frozenset({"default"}),  # type: ignore[arg-type]
        )


def test_write_access_lease_is_exclusive(tmp_path: Path) -> None:
    write_path = _access_lock_path(tmp_path / "tokens", MaterializedViewAccess.WRITE)
    with FileLease(write_path, mode="exclusive"):
        with pytest.raises(FileLockError, match="already held"):
            FileLease(write_path, mode="exclusive").acquire()


def test_open_does_not_acquire_access_lease(tmp_path: Path) -> None:
    dataset = Mock()
    binding = _binding(tmp_path, access=MaterializedViewAccess.READ)
    materializer = Mock()
    materializer.open.return_value = dataset
    with (
        patch.object(
            MaterializedViewBinding, "_materializer", return_value=materializer
        ),
        patch.object(
            MaterializedViewBinding,
            "_lease",
            side_effect=AssertionError("read access acquired a lease"),
        ),
    ):
        assert binding.open() is dataset


def test_read_status_does_not_construct_the_source(tmp_path: Path) -> None:
    binding = _binding(tmp_path, access=MaterializedViewAccess.READ)
    materializer = Mock()
    expected = Mock()
    materializer.status.return_value = expected

    with patch.object(
        MaterializedViewBinding,
        "_materializer",
        return_value=materializer,
    ):
        assert binding.status() is expected

    materializer.status.assert_called_once_with()


def test_read_status_requires_an_explicit_input_identity(tmp_path: Path) -> None:
    binding = replace(
        _binding(tmp_path, access=MaterializedViewAccess.READ),
        input_id=None,
        input_id_factory=lambda _dataset: "binding-input-v1",
    )

    with pytest.raises(ValueError, match="requires an explicit input_id"):
        binding.status()


def test_write_status_constructs_the_source_for_exact_coverage(tmp_path: Path) -> None:
    binding = _binding(tmp_path, access=MaterializedViewAccess.WRITE)
    materializer = Mock()
    expected = Mock()
    materializer.status.return_value = expected

    with patch.object(
        MaterializedViewBinding,
        "_materializer",
        return_value=materializer,
    ):
        assert binding.status() is expected

    materializer.status.assert_called_once_with(dataset_factory=_dataset_factory)


def test_file_lease_pickle_reacquires_and_close_releases(tmp_path: Path) -> None:
    path = tmp_path / "read.lock"
    first = FileLease(path, mode="shared").acquire()
    restored = pickle.loads(pickle.dumps(first))
    assert restored.active
    first.close()
    restored.close()
    with FileLease(path, mode="exclusive"):
        pass


def test_file_lease_wait_timeout_is_explicit(tmp_path: Path) -> None:
    path = tmp_path / "write.lock"
    with FileLease(path, mode="exclusive"):
        with pytest.raises(TimeoutError, match="Timed out waiting"):
            FileLease(
                path,
                mode="exclusive",
                wait_timeout=0.01,
                poll_interval=0.001,
            ).acquire()


@pytest.mark.parametrize(
    "kind",
    ["ready", "fixed", "live", "fixed-selection", "live-selection"],
)
def test_real_readers_do_not_create_access_lock(tmp_path: Path, kind: str) -> None:
    output, reader = _open_real_reader(tmp_path, kind)
    try:
        assert len(reader) == 1
        assert reader.sample_id(0) in {
            "reader-source-0",
            "000000000000-reader-dataset-v1",
        }
        assert not _access_lock_path(output, MaterializedViewAccess.READ).exists()
    finally:
        reader.close()

    reopened = (
        _reader_binding(
            tmp_path,
            access=MaterializedViewAccess.READ,
            selected=kind.endswith("selection"),
        ).open_live()
        if kind.startswith("live")
        else _reader_binding(
            tmp_path,
            access=MaterializedViewAccess.READ,
            selected=kind.endswith("selection"),
        ).open()
    )
    reopened.close()


@pytest.mark.parametrize(
    "mode",
    ["fixed", "live", "fixed-filtered", "live-filtered", "status"],
)
def test_read_paths_do_not_modify_read_only_store_or_filter_trees(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    home = tmp_path / "anydataset"
    monkeypatch.setenv("ANYDATASET_HOME", str(home))
    write = _reader_binding(tmp_path, access=MaterializedViewAccess.WRITE)
    produced = write.produce(
        _serial_materialization_options(),
        max_new_samples=2,
    )
    assert produced.completed_samples == 2

    selection = None
    source_available = [True]

    def source() -> _ReaderSource:
        if not source_available[0]:
            pytest.fail("read-only decision mapping opened its source factory")
        return _ReaderSource()

    if mode.endswith("filtered"):
        input_id = "reader-input-v1"
        rule = FilterRule(
            "read-only-prefix-selection",
            lambda: lambda _sample: "accept",
        )
        decision = rule.bind(
            dataset_factory=source,
            input_id=input_id,
            max_new_samples=1,
        ).produce(device="cpu", num_workers=0, write_workers=0)
        assert decision.completed_samples == 1
        selection = (
            FilterPipeline()
            .append(rule)
            .bind(
                source,
                input_id=input_id,
                max_new_samples=1,
                source=DecisionSource.dataset(_ReaderSource, catalog_id=input_id),
            )
        )
        source_available[0] = False

    home.mkdir(parents=True, exist_ok=True)
    read = replace(
        _reader_binding(tmp_path, access=MaterializedViewAccess.READ),
        selection_factory=selection,
    )
    output = Path(read.output_dir)

    with _read_only_tree(output), _read_only_tree(home):
        before = (_tree_snapshot(output), _tree_snapshot(home))
        if mode == "status":
            status = read.status()
            assert status.completed_samples == 2
        else:
            reader = (
                read.open_live(poll_interval=0.005)
                if mode.startswith("live")
                else read.open()
            )
            try:
                assert len(reader) == (1 if mode.endswith("filtered") else 2)
                assert reader.sample_id(0) == "reader-source-0"
            finally:
                reader.close()
        after = (_tree_snapshot(output), _tree_snapshot(home))

    assert after == before


def test_fixed_reader_reuses_decisions_produced_from_live_sibling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "home"))
    write = _reader_binding(tmp_path, access=MaterializedViewAccess.WRITE)
    status = write.produce(
        _serial_materialization_options(),
        max_new_samples=1,
    )
    assert status.completed_samples == 1

    read = _reader_binding(tmp_path, access=MaterializedViewAccess.READ)
    reader_kind = "live"

    def source() -> MapStyleABC:
        if reader_kind == "live":
            return read.open_live(poll_interval=0.005)
        return read.open()

    decisions = FilterRule(
        "live-fixed-catalog",
        lambda: lambda _sample: "accept",
    ).bind(dataset_factory=source, max_new_samples=1)

    produced = decisions.produce(device="cpu", num_workers=0, write_workers=0)
    assert produced.completed_samples == produced.total_samples == 1

    reader_kind = "fixed"
    with decisions.open() as selected:
        assert len(selected) == 1
        assert selected.sample_id(0) == "reader-source-0"


def test_reader_construction_failure_does_not_create_access_lock(
    tmp_path: Path,
) -> None:
    binding = _reader_binding(tmp_path, access=MaterializedViewAccess.READ)
    output = Path(binding.output_dir)
    output.mkdir()
    (output / CATALOG_FILENAME).write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="catalog fields"):
        binding.open()

    assert not _access_lock_path(output, MaterializedViewAccess.READ).exists()


def test_reader_close_failure_does_not_create_access_lock(tmp_path: Path) -> None:
    binding = _reader_binding(tmp_path, access=MaterializedViewAccess.READ)
    _write_ready_reader_store(binding)
    reader = binding.open()
    assert isinstance(reader, StoreDataset)
    reader._resources.add(_CloseFailure())

    with pytest.raises(RuntimeError, match="reader close failed"):
        reader.close()

    assert not _access_lock_path(
        binding.output_dir,
        MaterializedViewAccess.READ,
    ).exists()


def test_provider_failure_releases_write_lease(tmp_path: Path) -> None:
    binding = _reader_binding(
        tmp_path,
        access=MaterializedViewAccess.WRITE,
        failing_provider=True,
    )

    with pytest.raises(RuntimeError, match="reader provider failed"):
        binding.produce(
            _serial_materialization_options(),
            max_new_samples=1,
        )

    _assert_write_lease_released(Path(binding.output_dir))


def test_write_binding_starts_background_producer(tmp_path: Path) -> None:
    binding = _reader_binding(
        tmp_path,
        access=MaterializedViewAccess.WRITE,
    )

    handle = binding.start(
        _serial_materialization_options(),
        max_new_samples=1,
    )
    try:
        status = handle.wait(timeout=30.0)
    finally:
        handle.close()

    assert status.completed_samples == 1
    assert binding.status().completed_samples == 1


def test_missing_read_status_does_not_create_parent_directory(tmp_path: Path) -> None:
    binding = _reader_binding(
        tmp_path / "missing",
        access=MaterializedViewAccess.READ,
    )
    parent = Path(binding.output_dir).parent

    status = binding.status()

    assert status.completed_samples == 0
    assert not parent.exists()


def test_write_status_observes_locked_producer_without_taking_access_lease(tmp_path):
    from anydataset.store.materialize.segments import producer_lock_path

    binding = _reader_binding(tmp_path, access=MaterializedViewAccess.WRITE)
    access = _access_lock_path(binding.output_dir, MaterializedViewAccess.WRITE)
    with FileLease(access, mode="exclusive"):
        with FileLease(producer_lock_path(binding.output_dir), mode="exclusive"):
            status = binding.status()
            assert status.writer_active
            assert status.completed_samples == 0
            assert not status.sealed
        assert not binding.status().writer_active
    assert producer_lock_path(binding.output_dir).exists()
    assert not binding.status().writer_active
