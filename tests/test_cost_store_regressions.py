from __future__ import annotations

import gc
import inspect
import json
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast
from unittest import mock

import pytest

import anydataset.dataset.cost.manifest as cost_manifest
from anydataset.dataset import CostContext, CostManifest
from anydataset.store.manifest.io import (
    ManifestParquetCache,
    ManifestRowGroupCache,
    read_samples_manifest,
    read_samples_manifest_row_group,
    write_samples_manifest,
)
from anydataset.store.manifest.schema import SampleManifestEntry


def test_manifest_lock_poll_interval_is_short_and_configurable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANYDATASET_COST_LOCK_POLL_SECONDS", raising=False)
    parameters = inspect.signature(CostManifest.__init__).parameters
    assert "lock_poll_interval" in parameters

    default = CostManifest(tmp_path / "default", CostContext("v1"), rank=0)
    try:
        assert default.lock_poll_interval == pytest.approx(0.01)
    finally:
        default.close()

    explicit = CostManifest(
        tmp_path / "explicit",
        CostContext("v1"),
        rank=0,
        lock_poll_interval=0.05,
    )
    try:
        assert explicit.lock_poll_interval == pytest.approx(0.05)
    finally:
        explicit.close()

    monkeypatch.setenv("ANYDATASET_COST_LOCK_POLL_SECONDS", "0.2")
    from_env = CostManifest(tmp_path / "env", CostContext("v1"), rank=0)
    try:
        assert from_env.lock_poll_interval == pytest.approx(0.2)
    finally:
        from_env.close()


def test_manifest_stores_uint64_inode_fingerprints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    huge_inode = (1 << 64) - 1
    file_state = cast(
        Callable[[Path], tuple[int, int, int, int, int] | None],
        getattr(cost_manifest, "_file_state", None),
    )
    assert callable(file_state)

    def fake_file_state(path: Path):
        state = file_state(path)
        if state is None:
            return None
        device, _inode, size, mtime_ns, ctime_ns = state
        return (device, huge_inode, size, mtime_ns, ctime_ns)

    monkeypatch.setattr(cost_manifest, "_file_state", fake_file_state)

    path = tmp_path / "costs"
    manifest = CostManifest(path, CostContext("v1"), rank=0)
    try:
        manifest.put("sample-a", 11)
        assert manifest.lookup("sample-a") == 11
    finally:
        manifest.close()

    reopened = CostManifest(path, CostContext("v1"), rank=0)
    try:
        assert reopened.lookup("sample-a") == 11
        assert reopened._shard_state[reopened.shard_path].fingerprint[1] == huge_inode
    finally:
        reopened.close()


def test_manifest_refresh_survives_vanished_sibling_then_tail_import(
    tmp_path: Path,
) -> None:
    path = tmp_path / "costs"
    with CostManifest(path, CostContext("v1"), rank=0) as rank_zero:
        rank_zero.put("sample-a", 11)
        shard_zero = rank_zero.shard_path
    with CostManifest(path, CostContext("v1"), rank=1) as rank_one:
        rank_one.put("sample-b", 13)
        shard_one = rank_one.shard_path

    reader = CostManifest(path, CostContext("v1"), rank=0)
    try:
        assert reader.lookup("sample-a") == 11
        assert reader.lookup("sample-b") == 13
        with shard_zero.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"sample_id": "sample-c", "cost": 17}) + "\n")
        shard_one.unlink()

        reader.refresh()
        assert reader.lookup("sample-c") == 17
        assert reader.lookup("sample-b") is None
    finally:
        reader.close()


def test_row_group_read_retries_transient_system_error(tmp_path: Path) -> None:
    import anydataset.store.manifest.io as manifest_io

    root = tmp_path / "store"
    write_samples_manifest(
        root,
        (
            SampleManifestEntry(sample_id=f"sample-{index}", sample_index=index)
            for index in range(3)
        ),
    )
    calls = 0
    original = manifest_io._read_manifest_rows

    def flaky(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise SystemError("bad argument to internal function")
        return original(*args, **kwargs)

    with mock.patch.object(manifest_io, "_read_manifest_rows", flaky):
        rows = read_samples_manifest_row_group(root, 0)
    assert len(rows) == 3
    assert calls == 2


def test_sample_row_group_cache_reuses_json_decoding(tmp_path: Path) -> None:
    import anydataset.store.manifest.io as manifest_io

    root = tmp_path / "store"
    write_samples_manifest(
        root,
        (
            SampleManifestEntry(sample_id=f"sample-{index}", sample_index=index)
            for index in range(3)
        ),
    )
    cache = ManifestRowGroupCache(max_groups=1)
    original = manifest_io.json.loads
    calls = 0

    def counting(value: str, *args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return original(value, *args, **kwargs)

    with mock.patch.object(manifest_io.json, "loads", counting):
        first = read_samples_manifest_row_group(root, 0, row_group_cache=cache)
        second = read_samples_manifest_row_group(root, 0, row_group_cache=cache)

    assert second is first
    assert calls == len(first)


def test_row_group_read_reraises_persistent_system_error(tmp_path: Path) -> None:
    import anydataset.store.manifest.io as manifest_io

    root = tmp_path / "store"
    write_samples_manifest(
        root,
        (
            SampleManifestEntry(sample_id=f"sample-{index}", sample_index=index)
            for index in range(3)
        ),
    )
    calls = 0

    def broken(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        nonlocal calls
        calls += 1
        raise SystemError("bad argument to internal function")

    with mock.patch.object(manifest_io, "_read_manifest_rows", broken):
        with pytest.raises(SystemError):
            read_samples_manifest_row_group(root, 0)
    assert calls == manifest_io._ROW_GROUP_READ_ATTEMPTS


def test_manifest_row_group_cache_is_bounded_and_fork_safe(tmp_path: Path) -> None:
    from anydataset._io.files import stat_fingerprint

    path = tmp_path / "samples.parquet"
    path.write_bytes(b"one")
    fingerprint = stat_fingerprint(path.stat())
    cache = ManifestRowGroupCache(max_groups=2)

    cache.put(path, 0, ("g0",), fingerprint=fingerprint)
    cache.put(path, 1, ("g1",), fingerprint=fingerprint)
    assert cache.get(path, 0, fingerprint=fingerprint) == ("g0",)
    cache.put(path, 2, ("g2",), fingerprint=fingerprint)
    assert len(cache._groups) == 2
    assert cache.get(path, 1, fingerprint=fingerprint) is None
    assert cache.get(path, 2, fingerprint=fingerprint) == ("g2",)

    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1))
    rebuilt = stat_fingerprint(path.stat())
    assert cache.get(path, 0, fingerprint=rebuilt) is None

    cache._pid = -1
    assert cache.get(path, 2, fingerprint=fingerprint) == ("g2",)
    cache.clear()
    assert not cache._groups


def test_abandoned_manifest_stream_releases_the_cache_lock(tmp_path: Path) -> None:
    root = tmp_path / "store"
    write_samples_manifest(
        root,
        (
            SampleManifestEntry(sample_id=f"sample-{index}", sample_index=index)
            for index in range(3)
        ),
    )
    cache = ManifestParquetCache()
    stream = read_samples_manifest(root, cache=cache)
    next(stream)
    holder = [stream]
    del stream

    def abandon() -> None:
        holder.clear()
        gc.collect()

    collector = threading.Thread(target=abandon)
    collector.start()
    collector.join()

    acquired: list[bool] = []

    def acquire() -> None:
        if cache._lock.acquire(timeout=5):
            acquired.append(True)
            cache._lock.release()
        else:
            acquired.append(False)

    acquirer = threading.Thread(target=acquire)
    acquirer.start()
    acquirer.join(timeout=10)
    assert acquired == [True]
    cache.close()
