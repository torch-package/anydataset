from __future__ import annotations

import hashlib
import io
import multiprocessing
import os
import pickle
import tarfile
import wave
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from anydataset import AnyDataset, Source, Spec
from anydataset.presets import YODAS
from anydataset.types import AudioMeta, Modality, Role
from anydataset.virtual_disk import (
    VirtualDisk,
    VirtualDiskBusyError,
    VirtualDiskCapacityError,
    VirtualDiskError,
)


class _Rows:
    def __init__(
        self, cache: Path, *, flush: int = 0, fail_close: bool = False
    ) -> None:
        self.cache = cache
        self.flush = flush
        self.fail_close = fail_close
        self.closed = False

    def __len__(self) -> int:
        return 1

    def close(self) -> None:
        assert self.cache.exists(), "cache was removed before source close"
        self.closed = True
        (self.cache / "flush").write_bytes(b"f" * self.flush)
        if self.fail_close:
            raise RuntimeError("close failed")


class _Source:
    def __init__(
        self, *, size: int = 3, flush: int = 0, fail_close: bool = False
    ) -> None:
        self.size, self.flush, self.fail_close = size, flush, fail_close
        self.rows: _Rows | None = None

    def prepare(self, spec: Spec, cache_path: Path) -> Any:
        raise AssertionError("persistent preparation must not run")

    def prepare_scoped(
        self, spec: Spec, cache_path: Path, *, max_bytes: int | None
    ) -> _Rows:
        cache_path.mkdir(parents=True, exist_ok=False)
        (cache_path / "input").write_bytes(b"x" * self.size)
        self.rows = _Rows(cache_path, flush=self.flush, fail_close=self.fail_close)
        return self.rows


def _dataset(source: _Source | None = None) -> AnyDataset:
    result = AnyDataset(Spec(Source.HF, "fixture", split="train"))
    result._source = _Source() if source is None else source
    return result


def test_scoped_sources_close_before_cleanup_and_only_output_is_published(
    tmp_path: Path,
) -> None:
    disk = VirtualDisk(tmp_path / "ring", slot_bytes=100)
    backend = _Source(flush=7)
    dataset = _dataset(backend)
    identity = dataset.spec.id
    with disk.staging("a") as stage:
        assert stage.prepare(dataset) is dataset
        assert len(dataset) == 1
        (stage.path / "output").write_bytes(b"ready")
        assert backend.rows is not None
        cache = backend.rows.cache
        assert not disk.status().prefetch_ready
    assert stage.peak_observed_bytes == 15
    assert backend.rows.closed
    assert not cache.exists()
    assert dataset.spec.id == identity
    assert disk.rotate().active_path.joinpath("output").read_bytes() == b"ready"
    assert not (disk.active_path / ".sources").exists()
    with pytest.raises(RuntimeError, match="closed"):
        len(dataset)
    with pytest.raises(RuntimeError, match="closed"):
        stage.check_capacity()


@pytest.mark.parametrize("kind", ["prepare", "flush", "body", "close", "caught"])
def test_failed_scope_never_publishes_or_invalidates_an_active_reader(
    tmp_path: Path, kind: str
) -> None:
    disk = VirtualDisk(tmp_path / "ring", slot_bytes=20)
    disk.stage_chunk("old", lambda path: (path / "old").write_bytes(b"old"))
    disk.rotate()
    with disk.acquire_active() as reader:
        backend = _Source(
            size=21 if kind in {"prepare", "caught"} else 3,
            flush=21 if kind == "flush" else 0,
            fail_close=kind == "close",
        )
        with pytest.raises((RuntimeError, VirtualDiskCapacityError)):
            with disk.staging("failed") as stage:
                if kind == "caught":
                    with pytest.raises(VirtualDiskCapacityError):
                        stage.prepare(_dataset(backend))
                else:
                    stage.prepare(_dataset(backend))
                if kind == "body":
                    raise RuntimeError("body failed")
        assert not disk.status().prefetch_ready
        assert disk.status().prefetch_chunk is None
        assert reader.path.joinpath("old").read_bytes() == b"old"
        assert backend.rows is not None and backend.rows.closed
        if kind != "close":
            assert not backend.rows.cache.exists()
    disk.stage_chunk("retry", lambda path: (path / "new").write_bytes(b"new"))
    assert disk.rotate().active_chunk == "retry"


def test_live_staging_lease_and_active_reader_are_not_reclaimed(tmp_path: Path) -> None:
    disk = VirtualDisk(tmp_path / "ring", slot_bytes=100)
    disk.stage_chunk("old", lambda path: (path / "old").write_bytes(b"old"))
    disk.rotate()
    with disk.acquire_active():
        with disk.staging("next") as stage:
            stage.prepare(_dataset())
            reopened = VirtualDisk(disk.root, slot_bytes=100)
            assert stage.path.joinpath(".sources").is_dir()
            with pytest.raises(VirtualDiskBusyError):
                with reopened.staging("racer"):
                    pass
        with pytest.raises(VirtualDiskBusyError):
            reopened.rotate()
    assert disk.rotate().active_chunk == "next"


def _crash_stage(root: str) -> None:
    disk = VirtualDisk(root, slot_bytes=100)
    with disk.staging("crash") as stage:
        stage.prepare(_dataset())
        os._exit(17)


def test_process_crash_reclaims_only_orphaned_staging_on_reopen(tmp_path: Path) -> None:
    root = tmp_path / "ring"
    disk = VirtualDisk(root, slot_bytes=100)
    disk.stage_chunk("old", lambda path: (path / "old").write_bytes(b"old"))
    disk.rotate()
    process = multiprocessing.get_context("spawn").Process(
        target=_crash_stage, args=(str(root),)
    )
    process.start()
    process.join(20)
    if process.is_alive():
        process.kill()
        process.join(5)
        pytest.fail("crash fixture did not exit")
    assert process.exitcode == 17
    reopened = VirtualDisk(root, slot_bytes=100)
    assert not tuple(reopened.prefetch_path.iterdir())
    assert reopened.active_path.joinpath("old").read_bytes() == b"old"
    assert not reopened.status().prefetch_ready


def test_scoped_reader_cannot_escape_through_pickle_fork_or_reopen(
    tmp_path: Path,
) -> None:
    dataset = _dataset()
    with dataset.prepared(tmp_path / "scratch"):
        with pytest.raises(TypeError, match="pickled"):
            pickle.dumps(dataset)
        with mock.patch("anydataset.dataset.abc.os.getpid", return_value=-1):
            with pytest.raises(RuntimeError, match="process boundaries"):
                len(dataset)
    with pytest.raises(RuntimeError, match="fresh dataset"):
        with dataset.prepared(tmp_path / "another"):
            pass


def test_already_prepared_dataset_is_rejected_without_closing_it(
    tmp_path: Path,
) -> None:
    dataset = _dataset()
    existing = mock.Mock()
    dataset._dataset = existing
    with pytest.raises(RuntimeError, match="fresh dataset"):
        with VirtualDisk(tmp_path / "ring").staging("a") as stage:
            stage.prepare(dataset)
    existing.close.assert_not_called()


def _archive() -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, samples in (("second", 800), ("first", 1600)):
            audio = io.BytesIO()
            with wave.open(audio, "wb") as writer:
                writer.setnchannels(1)
                writer.setsampwidth(2)
                writer.setframerate(16000)
                writer.writeframes(b"\x00\x01" * samples)
            payload = audio.getvalue()
            info = tarfile.TarInfo(f"./00000000/{name}.wav")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


def test_real_hf_builder_uses_only_scoped_files_and_preserves_original_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("datasets")
    hub = pytest.importorskip("huggingface_hub")
    payload = _archive()
    # Optional codec runtime imports can initialize Torch's own process-wide
    # settings. Warm that dependency before auditing source cache routing.
    decoder = pytest.importorskip("torchcodec.decoders")
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        member = archive.extractfile(archive.getmembers()[0])
        assert member is not None
        decoder.AudioDecoder(member.read()).get_all_samples()
    url = f"hf://datasets/espnet/yodas@{'a' * 40}/data/en000/audio/00000000.tar.gz"
    spec = YODAS(archive="en000/00000000", revision="a" * 40).spec
    disk = VirtualDisk(tmp_path / "ring", slot_bytes=1024 * 1024)
    global_cache = tmp_path / "global"
    monkeypatch.setenv("ANYDATASET_HOME", str(global_cache / "anydataset"))
    monkeypatch.setenv("HF_HUB_CACHE", str(global_cache / "hub"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(global_cache / "arrow"))
    environment = dict(os.environ)
    remote = mock.Mock()
    remote.info.return_value = {
        "size": len(payload),
        "lfs": {"sha256": hashlib.sha256(payload).hexdigest()},
    }
    remote.open.side_effect = lambda *args, **kwargs: io.BytesIO(payload)
    with (
        mock.patch.object(hub, "HfFileSystem", return_value=remote),
        mock.patch.object(
            hub, "hf_hub_download", side_effect=AssertionError("global Hub write")
        ),
        mock.patch.object(
            hub.HfApi, "hf_hub_download", side_effect=AssertionError("global Hub write")
        ),
    ):
        for chunk in ("first", "second"):
            dataset = YODAS(archive="en000/00000000", revision="a" * 40)
            with disk.staging(chunk) as stage:
                stage.prepare(dataset)
                rows = dataset.dataset
                assert len(rows) == 2
                assert rows[0]["__url__"] == url
                assert rows[0]["__key__"] == "./00000000/second"
                audio = dataset[0][Role.DEFAULT, Modality.AUDIO]
                waveform, rate = audio.waveform()
                assert rate == 16000 and waveform.shape[-1] == 800
                assert (
                    audio.meta[AudioMeta.LABELS]["yodas_archive"]
                    == "data/en000/audio/00000000.tar.gz"
                )
                with pytest.raises(TypeError, match="pickled"):
                    pickle.dumps(rows)
                (stage.path / "payload").write_bytes(b"ready")
            with pytest.raises(RuntimeError, match="closed"):
                len(rows)
            assert dataset.spec.id == spec.id
            disk.rotate()
    assert remote.open.call_count == 2  # Explicit redownload after scope cleanup.
    remote.open.assert_called_with(url, "rb", block_size=0, cache_type="none")
    # Third-party codec/numerical imports may initialize these runtime settings;
    # no source/cache-routing environment variable may change.
    runtime_keys = {"KMP_DUPLICATE_LIB_OK", "TORCHINDUCTOR_CACHE_DIR"}
    assert {k: v for k, v in os.environ.items() if k not in runtime_keys} == {
        k: v for k, v in environment.items() if k not in runtime_keys
    }
    assert not global_cache.exists()


@pytest.mark.parametrize(
    "option",
    [
        {"data_files": {"train": ["hf://datasets/org/repo@main/a.tar"]}},
        {"data_files": {"train": [f"hf://datasets/org/repo@{'a' * 40}/*.tar"]}},
        {"streaming": True},
        {"revision": "main"},
        {"revision": "b" * 40},
        {"download_config": {}},
        {"storage_options": {}},
    ],
)
def test_scoped_hf_rejects_unsafe_options_before_network(
    tmp_path: Path, option: dict[str, Any]
) -> None:
    spec = Spec(
        Source.HF,
        "webdataset",
        split="train",
        load_options={
            "data_files": {"train": [f"hf://datasets/org/repo@{'a' * 40}/a.tar"]},
            **option,
        },
    )
    with mock.patch(
        "huggingface_hub.HfFileSystem", side_effect=AssertionError("network")
    ):
        with pytest.raises(ValueError):
            with AnyDataset(spec).prepared(tmp_path / "scratch"):
                pass
    assert not (tmp_path / "scratch").exists()


@pytest.mark.parametrize("case", ["budget", "short", "long", "hash"])
def test_scoped_download_fails_before_arrow_on_bad_content(
    tmp_path: Path, case: str
) -> None:
    payload = b"tar bytes"
    size = len(payload) + (1 if case == "short" else -1 if case == "long" else 0)
    remote = mock.Mock()
    remote.info.return_value = {
        "size": size,
        "lfs": {
            "sha256": "0" * 64
            if case == "hash"
            else hashlib.sha256(payload).hexdigest()
        },
    }
    remote.open.return_value = io.BytesIO(payload)
    spec = Spec(
        Source.HF,
        "webdataset",
        split="train",
        load_options={
            "data_files": {"train": [f"hf://datasets/org/repo@{'a' * 40}/a.tar"]}
        },
    )
    with (
        mock.patch("huggingface_hub.HfFileSystem", return_value=remote),
        mock.patch(
            "datasets.load_dataset", side_effect=AssertionError("Arrow must not start")
        ),
    ):
        with pytest.raises(ValueError):
            with AnyDataset(spec).prepared(
                tmp_path / "scratch", max_bytes=1 if case == "budget" else 1000
            ):
                pass
    if case == "budget":
        remote.open.assert_not_called()
        assert not (tmp_path / "scratch").exists()


def test_source_without_scoped_capability_fails_explicitly(tmp_path: Path) -> None:
    dataset = AnyDataset(Spec(Source.HF_DISK, str(tmp_path)))
    with pytest.raises(TypeError, match="does not support scoped"):
        with dataset.prepared(tmp_path / "scratch"):
            pass


def test_scoped_symlink_rejection_never_deletes_external_files(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").write_bytes(b"keep")
    disk = VirtualDisk(tmp_path / "ring")
    with pytest.raises(VirtualDiskError, match="symlinks"):
        with disk.staging("bad") as stage:
            stage.prepare(_dataset())
            (stage.path / "link").symlink_to(outside, target_is_directory=True)
    assert (outside / "keep").read_bytes() == b"keep"
    assert not disk.status().prefetch_ready


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX fork lifecycle")
def test_forked_scope_cannot_abort_parent_or_release_its_lease(tmp_path: Path) -> None:
    disk = VirtualDisk(tmp_path / "ring", slot_bytes=100)
    context = disk.staging("parent")
    stage = context.__enter__()
    dataset = stage.prepare(_dataset())
    child = os.fork()
    if child == 0:
        try:
            context.__exit__(None, None, None)
        except RuntimeError:
            os._exit(0)
        os._exit(1)
    _, status = os.waitpid(child, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert len(dataset) == 1
    other = VirtualDisk(disk.root, slot_bytes=100)
    with pytest.raises(VirtualDiskBusyError):
        with other.staging("racer"):
            pass
    (stage.path / "output").write_bytes(b"parent")
    context.__exit__(None, None, None)
    assert disk.rotate().active_chunk == "parent"
