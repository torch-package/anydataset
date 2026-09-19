from __future__ import annotations

import time
from unittest import mock

import pytest

from scripts.benchmark_writer_index import WaitSampler


def sampler(tmp_path, *, limit=10):
    observer = WaitSampler(interval=0.001, limit=limit)
    observer.task = tmp_path
    (tmp_path / "wchan").write_text("nfs_wait_bit_killable\n")
    (tmp_path / "stat").write_text("1 (name with ) spaces) D 0 0")
    (tmp_path / "schedstat").write_text("10 20 30\n")
    return observer


def test_snapshot_contains_no_frame_values(tmp_path):
    observer = sampler(tmp_path)
    secret_local = "must-not-appear-in-report"
    observer.started = time.perf_counter()
    result = observer._snapshot()
    assert result["wchan"] == "nfs_wait_bit_killable"
    assert result["state"] == "D"
    assert result["schedstat"] == [10, 20, 30]
    assert secret_local not in str(result)
    assert len(result["stack"]) <= 16


def test_lifecycle_bounds_and_no_frame_references(tmp_path):
    observer = sampler(tmp_path, limit=2)
    with mock.patch("sys.platform", "linux"), observer:
        time.sleep(0.03)
    assert not observer.thread.is_alive()
    report = observer.report()
    assert report["truncated"]
    assert report["error"] is None
    assert len(report["samples"]) == 2
    assert report["max_gap_seconds"] > 0


def test_exception_does_not_escape_diagnostic_thread(tmp_path):
    observer = sampler(tmp_path)
    with mock.patch("sys.platform", "linux"), observer:
        (tmp_path / "wchan").unlink()
        time.sleep(0.03)
    assert "FileNotFoundError" in observer.report()["error"]


def test_original_writer_error_preserved(tmp_path):
    observer = sampler(tmp_path)
    with pytest.raises(ValueError, match="writer failed"):
        with mock.patch("sys.platform", "linux"), observer:
            raise ValueError("writer failed")
    assert not observer.thread.is_alive()


def test_unsupported_platform_explicit(tmp_path):
    observer = sampler(tmp_path)
    with (
        mock.patch("sys.platform", "darwin"),
        pytest.raises(RuntimeError, match="Linux"),
    ):
        observer.__enter__()
    assert not observer.thread.is_alive()


def test_missing_procfs_fails_before_thread(tmp_path):
    observer = WaitSampler()
    observer.task = tmp_path
    with mock.patch("sys.platform", "linux"), pytest.raises(FileNotFoundError):
        observer.__enter__()
    assert not observer.thread.is_alive()
