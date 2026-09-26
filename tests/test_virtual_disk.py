from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import anydataset.virtual_disk as virtual_disk_module
from anydataset._io.locking import FileLock
from anydataset.virtual_disk import (
    VirtualDisk,
    VirtualDiskBusyError,
    VirtualDiskCapacityError,
    VirtualDiskEmptyError,
)


def _write(path: Path, data: bytes) -> None:
    path.joinpath("payload.bin").write_bytes(data)


def test_ring_stages_rotates_and_reuses_the_old_slot(tmp_path: Path) -> None:
    disk = VirtualDisk(tmp_path / "disk", slot_bytes=64)

    with pytest.raises(VirtualDiskEmptyError):
        disk.acquire_active()

    disk.stage_chunk("chunk-0", lambda path: _write(path, b"zero"))
    first = disk.rotate()
    assert first.active_chunk == "chunk-0"
    assert first.active_path.joinpath("payload.bin").read_bytes() == b"zero"

    disk.stage_chunk("chunk-1", lambda path: _write(path, b"one"))
    second = disk.rotate()
    assert second.active_chunk == "chunk-1"
    assert second.prefetch_chunk == "chunk-0"
    assert not second.prefetch_ready
    assert second.active_path.joinpath("payload.bin").read_bytes() == b"one"

    # The stale slot is reclaimed only when the next producer starts, keeping
    # the old payload available for diagnostics until that point.
    disk.stage_chunk("chunk-2", lambda path: _write(path, b"two"))
    assert disk.status().prefetch_ready


def test_active_lease_prevents_rotation_until_reader_closes(tmp_path: Path) -> None:
    disk = VirtualDisk(tmp_path / "disk", slot_bytes=64)
    disk.stage_chunk("chunk-0", lambda path: _write(path, b"zero"))
    disk.rotate()
    disk.stage_chunk("chunk-1", lambda path: _write(path, b"one"))

    reader = disk.acquire_active()
    try:
        with pytest.raises(VirtualDiskBusyError):
            disk.rotate()
    finally:
        reader.close()

    assert disk.rotate().active_chunk == "chunk-1"


def test_metadata_survives_reopen(tmp_path: Path) -> None:
    root = tmp_path / "disk"
    disk = VirtualDisk(root, slot_bytes=64, metadata_bytes=100_000)
    disk.put_metadata("revision", {"source": "remote", "chunk": 3})
    disk.put_metadata("sample-0", {"num_samples": 123})
    disk.close()

    reopened = VirtualDisk(root, slot_bytes=64, metadata_bytes=100_000)
    assert reopened.get_metadata("revision") == {"source": "remote", "chunk": 3}
    assert reopened.get_metadata("sample-0") == {"num_samples": 123}
    state = json.loads((root / "state.json").read_text(encoding="utf-8"))
    assert state["slots"][2]["role"] == "metadata"
    assert state["slots"][2]["chunk_id"] == "__metadata__"


def test_default_constructor_waits_for_concurrent_initializer(tmp_path: Path) -> None:
    root = tmp_path / "disk"
    lock = FileLock(root / "state.lock")
    with ThreadPoolExecutor(max_workers=1) as executor:
        with lock:
            future = executor.submit(
                VirtualDisk,
                root,
                slot_bytes=64,
                poll_interval=0.001,
            )
            time.sleep(0.02)
            assert not future.done()
        disk = future.result(timeout=1.0)
    assert disk.status().generation == 0
    disk.close()


def test_default_active_reader_waits_for_short_state_lock(tmp_path: Path) -> None:
    root = tmp_path / "disk"
    disk = VirtualDisk(root, slot_bytes=64, poll_interval=0.001)
    disk.stage_chunk("chunk-0", lambda path: _write(path, b"zero"))
    disk.rotate()
    lock = FileLock(root / "state.lock")

    with ThreadPoolExecutor(max_workers=1) as executor:
        with lock:
            future = executor.submit(disk.acquire_active)
            time.sleep(0.02)
            assert not future.done()
        reader = future.result(timeout=1.0)

    assert reader.chunk_id == "chunk-0"
    reader.close()
    disk.close()


def test_metadata_slot_retains_mmap_facts_across_payload_rotation(
    tmp_path: Path,
) -> None:
    import numpy as np
    from anydataset.dataset.metadata import Field, Column
    from anydataset.store._metadata import MetadataCatalog, MetadataCatalogWriter
    from anydataset.types.item import Role, Modality, TextView

    disk = VirtualDisk(tmp_path / "disk", slot_bytes=64, metadata_bytes=100_000)
    key = (Role.DEFAULT, Modality.TEXT, TextView.TEXT, "num_chars")
    writer = MetadataCatalogWriter(
        disk.metadata_path / "facts", (Field(key),), capacity=4
    )
    writer.write({key: Column(np.array([123, 456], dtype=np.int64))})
    writer.seal()
    writer.close()
    for index in range(3):
        disk.stage_chunk(f"chunk-{index}", lambda path: _write(path, b"payload"))
        disk.rotate()
    reader = MetadataCatalog(disk.metadata_path / "facts")
    assert reader.read_many([1, 0, 1])[key].values.tolist() == [456, 123, 456]
    reader.close()
    with pytest.raises(RuntimeError, match="closed"):
        reader[0]
    disk.close()


def test_prefetch_async_is_single_bounded_worker(tmp_path: Path) -> None:
    disk = VirtualDisk(tmp_path / "disk", slot_bytes=64)
    started = threading.Event()
    release = threading.Event()

    def producer(path: Path) -> None:
        started.set()
        assert release.wait(2)
        _write(path, b"chunk")

    first = disk.prefetch_async("chunk-0", producer)
    assert started.wait(2)
    second = disk.prefetch_async("chunk-1", lambda path: _write(path, b"next"))
    release.set()
    assert first.result(timeout=2).prefetch_ready
    with pytest.raises(VirtualDiskBusyError):
        second.result(timeout=2)


def test_chunk_quota_is_enforced_before_publish(tmp_path: Path) -> None:
    disk = VirtualDisk(tmp_path / "disk", slot_bytes=4)
    with pytest.raises(VirtualDiskCapacityError):
        disk.stage_chunk("too-large", lambda path: _write(path, b"12345"))
    assert not disk.status().prefetch_ready
    assert disk.status().prefetch_chunk is None


def test_reconstruct_fsyncs_the_verified_tree_before_publishing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    disk = VirtualDisk(tmp_path / "disk", slot_bytes=64)
    synced: list[Path] = []
    fsync_directory = virtual_disk_module._fsync_directory_strict

    def record(path: Path) -> None:
        synced.append(path)
        fsync_directory(path)

    monkeypatch.setattr(virtual_disk_module, "_fsync_directory_strict", record)
    identity = "ab" * 32

    def produce(path: Path) -> None:
        nested = path / "nested"
        nested.mkdir()
        _write(nested, b"payload")

    def validate(path: Path) -> None:
        assert path.joinpath("nested", "payload.bin").read_bytes() == b"payload"

    result = disk.reconstruct(
        "chunk-rebuilt",
        produce,
        generation=100_001,
        identity=identity,
        validate=validate,
    )

    assert synced == [
        result.active_path / "nested",
        result.active_path,
        result.active_path.parent,
    ]
    assert result.generation == 100_001
    assert result.active_chunk == "chunk-rebuilt"
    assert (
        result.active_path.joinpath("nested", "payload.bin").read_bytes() == b"payload"
    )
    state = json.loads((disk.root / "state.json").read_text(encoding="utf-8"))
    assert state["reconstruction"] == {
        "identity": identity,
        "chunk_id": "chunk-rebuilt",
        "generation": 100_001,
    }


def test_reconstruct_rechecks_quota_after_validation(tmp_path: Path) -> None:
    disk = VirtualDisk(tmp_path / "disk", slot_bytes=4)

    def validate(path: Path) -> None:
        _write(path, b"12345")

    with pytest.raises(VirtualDiskCapacityError):
        disk.reconstruct(
            "chunk-too-large",
            lambda path: _write(path, b"1234"),
            generation=1,
            identity="cd" * 32,
            validate=validate,
        )

    assert disk.status().generation == 0
    assert disk.status().active_chunk is None


def test_reconstruct_does_not_publish_when_directory_fsync_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    disk = VirtualDisk(tmp_path / "disk", slot_bytes=64)

    def fail(path: Path) -> None:
        raise OSError(f"directory fsync failed: {path}")

    monkeypatch.setattr(virtual_disk_module, "_fsync_directory_strict", fail)
    with pytest.raises(OSError, match="directory fsync failed"):
        disk.reconstruct(
            "chunk-not-durable",
            lambda path: _write(path, b"payload"),
            generation=1,
            identity="ef" * 32,
            validate=lambda path: None,
        )

    assert disk.status().generation == 0
    assert disk.status().active_chunk is None
