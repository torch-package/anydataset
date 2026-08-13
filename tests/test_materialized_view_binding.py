from __future__ import annotations

import multiprocessing
import os
import pickle
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock, patch

import pytest
import torch

from anydataset._io.locking import FileLease, FileLockError
from anydataset.dataset.abc import MapStyleABC
from anydataset.dataset.universe import DatasetUniverse
from anydataset.dataset.view import DecisionSet, SelectionView, _LiveSelectionView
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


def _use_reader_process(reader: MapStyleABC, connection: Any) -> None:
    try:
        connection.send(("ready", len(reader), reader.sample_id(0)))
        if connection.recv() != "close":
            raise RuntimeError("reader process received an invalid command")
        close = getattr(reader, "close", None)
        if callable(close):
            close()
        connection.send(("closed",))
    except BaseException as exc:
        connection.send(("error", type(exc).__name__, str(exc)))
    finally:
        connection.close()


def _close_reader_process(reader: MapStyleABC, connection: Any) -> None:
    try:
        close = getattr(reader, "close", None)
        if callable(close):
            close()
        connection.send(("closed",))
    except BaseException as exc:
        connection.send(("error", type(exc).__name__, str(exc)))
    finally:
        connection.close()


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
            (Role.DEFAULT, Modality.AUDIO): AudioReq(
                views=frozenset({AudioView.DAC})
            )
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
                    views={
                        AudioView.LONGCAT: {
                            "semantic_codes": torch.tensor([[17]])
                        }
                    }
                )
            }
        ]
    )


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
            ViewMaterializationOptions(fragment_samples=1, write_workers=0),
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


def _assert_read_lease_held(output: Path) -> None:
    path = _access_lock_path(output, MaterializedViewAccess.READ)
    with pytest.raises(FileLockError, match="already held"):
        FileLease(path, mode="exclusive").acquire()


def _assert_read_lease_released(output: Path) -> None:
    path = _access_lock_path(output, MaterializedViewAccess.READ)
    with FileLease(path, mode="exclusive"):
        pass


def _assert_write_lease_released(output: Path) -> None:
    path = _access_lock_path(output, MaterializedViewAccess.WRITE)
    with FileLease(path, mode="exclusive"):
        pass


def _receive(connection: Any) -> tuple[Any, ...]:
    assert connection.poll(10), "reader subprocess did not report lifecycle state"
    message = connection.recv()
    assert message[0] != "error", message
    return message


def test_binding_constructs_without_opening_dependencies(
    tmp_path: Path,
) -> None:
    binding = _binding(tmp_path)
    assert binding.output_dir == tmp_path / "tokens"
    assert binding.staging_dir == tmp_path / "staging"
    assert binding.provider_id == "binding-provider-v1"


@pytest.mark.parametrize(
    "binding_type",
    [MaterializedViewBinding, MaterializedSampleBinding, MaterializedModalityBinding],
)
def test_all_bindings_propagate_permissions(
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
            (Role.DEFAULT, Modality.AUDIO): AudioReq(
                views=frozenset({AudioView.DAC})
            )
        },
        input_id="binding-input-v1",
        permissions=permissions,
    )

    assert binding.permissions == permissions
    assert binding._materializer().permissions == permissions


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
            (Role.DEFAULT, Modality.AUDIO): AudioReq(
                views=frozenset({AudioView.DAC})
            )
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
            (Role.DEFAULT, Modality.AUDIO): AudioReq(
                views=frozenset({AudioView.DAC})
            )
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


def test_binding_rejects_operations_outside_access_role(tmp_path: Path) -> None:
    read = _binding(tmp_path, access=MaterializedViewAccess.READ)
    write = _binding(tmp_path, access=MaterializedViewAccess.WRITE)

    with pytest.raises(PermissionError, match="requires 'write' access"):
        read.produce()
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
            (Role.DEFAULT, Modality.AUDIO): AudioReq(
                views=frozenset({AudioView.DAC})
            )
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
            (Role.DEFAULT, Modality.AUDIO): AudioReq(
                views=frozenset({AudioView.DAC})
            )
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


def test_access_lease_compatibility_matrix(tmp_path: Path) -> None:
    read_path = _access_lock_path(tmp_path / "tokens", MaterializedViewAccess.READ)
    write_path = _access_lock_path(tmp_path / "tokens", MaterializedViewAccess.WRITE)
    with FileLease(read_path, mode="shared"):
        with FileLease(read_path, mode="shared"):
            with FileLease(write_path, mode="exclusive"):
                with pytest.raises(FileLockError, match="already held"):
                    FileLease(write_path, mode="exclusive").acquire()


def test_open_holds_read_lease_through_reader_close(tmp_path: Path) -> None:
    dataset = Mock()
    dataset.close = Mock()
    lease = Mock(spec=FileLease)
    binding = _binding(tmp_path, access=MaterializedViewAccess.READ)
    materializer = Mock()
    materializer.open.return_value = dataset
    with (
        patch.object(MaterializedViewBinding, "_materializer", return_value=materializer),
        patch.object(MaterializedViewBinding, "_lease", return_value=lease),
        pytest.raises(TypeError, match="lifecycle resource ownership"),
    ):
        binding.open()
    lease.acquire.assert_called_once_with()
    lease.close.assert_called_once_with()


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
def test_real_readers_hold_lease_until_close(tmp_path: Path, kind: str) -> None:
    output, reader = _open_real_reader(tmp_path, kind)
    try:
        assert len(reader) == 1
        assert reader.sample_id(0) in {"reader-source-0", "000000000000-reader-dataset-v1"}
        _assert_read_lease_held(output)
    finally:
        reader.close()

    _assert_read_lease_released(output)
    reopened = _reader_binding(
        tmp_path,
        access=MaterializedViewAccess.READ,
        selected=kind.endswith("selection"),
    ).open_live() if kind.startswith("live") else _reader_binding(
        tmp_path,
        access=MaterializedViewAccess.READ,
        selected=kind.endswith("selection"),
    ).open()
    reopened.close()


def test_reader_construction_failure_releases_lease(tmp_path: Path) -> None:
    binding = _reader_binding(tmp_path, access=MaterializedViewAccess.READ)
    output = Path(binding.output_dir)
    output.mkdir()
    (output / CATALOG_FILENAME).write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="catalog fields"):
        binding.open()

    _assert_read_lease_released(output)


def test_reader_close_failure_still_releases_lease(tmp_path: Path) -> None:
    binding = _reader_binding(tmp_path, access=MaterializedViewAccess.READ)
    _write_ready_reader_store(binding)
    reader = binding.open()
    assert isinstance(reader, StoreDataset)
    reader._resources.add(_CloseFailure())

    with pytest.raises(RuntimeError, match="reader close failed"):
        reader.close()

    _assert_read_lease_released(Path(binding.output_dir))


def test_provider_failure_releases_write_lease(tmp_path: Path) -> None:
    binding = _reader_binding(
        tmp_path,
        access=MaterializedViewAccess.WRITE,
        failing_provider=True,
    )

    with pytest.raises(RuntimeError, match="reader provider failed"):
        binding.produce(
            ViewMaterializationOptions(fragment_samples=1, write_workers=0),
            max_new_samples=1,
        )

    _assert_write_lease_released(Path(binding.output_dir))


@pytest.mark.parametrize(
    "kind",
    ["ready", "fixed", "live", "fixed-selection", "live-selection"],
)
def test_real_reader_pickle_reacquires_independent_lease(
    tmp_path: Path,
    kind: str,
) -> None:
    output, reader = _open_real_reader(tmp_path, kind)
    restored = pickle.loads(pickle.dumps(reader))
    try:
        assert len(restored) == 1
        assert restored.sample_id(0) == reader.sample_id(0)
        reader.close()
        _assert_read_lease_held(output)
    finally:
        reader.close()
        restored.close()

    _assert_read_lease_released(output)


@pytest.mark.parametrize(
    "kind",
    ["ready", "fixed", "live", "fixed-selection", "live-selection"],
)
def test_spawned_reader_reacquires_lease_until_child_close(
    tmp_path: Path,
    kind: str,
) -> None:
    output, reader = _open_real_reader(tmp_path, kind)
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_use_reader_process, args=(reader, child))
    try:
        process.start()
        child.close()
        message = _receive(parent)
        assert message[0] == "ready"
        assert message[1] == 1

        reader.close()
        _assert_read_lease_held(output)
        parent.send("close")
        assert _receive(parent) == ("closed",)
        process.join(timeout=10)
        assert process.exitcode == 0
        _assert_read_lease_released(output)
    finally:
        reader.close()
        parent.close()
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="requires fork",
)
@pytest.mark.parametrize(
    "kind",
    ["ready", "fixed", "live", "fixed-selection", "live-selection"],
)
def test_fork_child_close_does_not_release_parent_lease(
    tmp_path: Path,
    kind: str,
) -> None:
    output, reader = _open_real_reader(tmp_path, kind)
    context = multiprocessing.get_context("fork")
    parent, child = context.Pipe()
    process = context.Process(target=_close_reader_process, args=(reader, child))
    try:
        process.start()
        child.close()
        assert _receive(parent) == ("closed",)
        process.join(timeout=10)
        assert process.exitcode == 0
        _assert_read_lease_held(output)
    finally:
        reader.close()
        parent.close()
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)

    _assert_read_lease_released(output)


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="requires fork",
)
@pytest.mark.parametrize(
    "kind",
    ["ready", "fixed", "live", "fixed-selection", "live-selection"],
)
def test_fork_reader_reacquires_lease_on_first_child_access(
    tmp_path: Path,
    kind: str,
) -> None:
    output, reader = _open_real_reader(tmp_path, kind)
    context = multiprocessing.get_context("fork")
    parent, child = context.Pipe()
    process = context.Process(target=_use_reader_process, args=(reader, child))
    try:
        process.start()
        child.close()
        message = _receive(parent)
        assert message[0] == "ready"
        assert message[1] == 1

        reader.close()
        _assert_read_lease_held(output)
        parent.send("close")
        assert _receive(parent) == ("closed",)
        process.join(timeout=10)
        assert process.exitcode == 0
        _assert_read_lease_released(output)
    finally:
        reader.close()
        parent.close()
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)
