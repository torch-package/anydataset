from __future__ import annotations

import os
import time
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import pytest

from anydataset._runtime.producer import start_producer
from anydataset.runtime import (
    ProducerCancelled,
    ProducerError,
    ProducerPhase,
)


def _return_value() -> dict[str, int]:
    return {"value": 3}


def _raise_value() -> None:
    raise ValueError("producer failed")


class _UnpicklableResult:
    def __reduce__(self):
        raise TypeError("cannot pickle result")


def _return_unpicklable() -> _UnpicklableResult:
    return _UnpicklableResult()


def _exit_without_result() -> None:
    os._exit(7)


def _nested_worker(pid_path: Path) -> None:
    pid_path.write_text(str(os.getpid()), encoding="ascii")
    while True:
        time.sleep(0.01)


@dataclass(frozen=True)
class _NestedProducer:
    pid_path: Path

    def __call__(self) -> None:
        process = get_context("spawn").Process(
            target=_nested_worker,
            args=(self.pid_path,),
        )
        process.start()
        process.join()


@dataclass(frozen=True)
class _BlockingProducer:
    started: Path

    def __call__(self) -> None:
        self.started.touch()
        while True:
            time.sleep(0.01)


def test_producer_handle_returns_result_and_terminal_status() -> None:
    handle = start_producer(_return_value, label="test")
    try:
        assert handle.wait(timeout=10.0) == {"value": 3}
        status = handle.status()
        assert status.phase is ProducerPhase.SUCCEEDED
        assert status.pid is not None
        assert handle.done
    finally:
        handle.close()


def test_producer_handle_propagates_worker_error() -> None:
    handle = start_producer(_raise_value, label="test")
    try:
        with pytest.raises(ProducerError, match="ValueError: producer failed"):
            handle.wait(timeout=10.0)
        status = handle.status()
        assert status.phase is ProducerPhase.FAILED
        assert status.error_type == "ValueError"
    finally:
        handle.close()


def test_producer_handle_reports_unpicklable_result() -> None:
    handle = start_producer(_return_unpicklable, label="test")
    try:
        with pytest.raises(ProducerError, match="result must be picklable"):
            handle.wait(timeout=10.0)
        assert handle.status().error_type == "TypeError"
    finally:
        handle.close()


def test_producer_handle_reports_worker_exit_without_result() -> None:
    handle = start_producer(_exit_without_result, label="test")
    try:
        with pytest.raises(ProducerError, match="exited with code 7"):
            handle.wait(timeout=10.0)
    finally:
        handle.close()


def test_producer_timeout_does_not_cancel_worker(tmp_path: Path) -> None:
    started = tmp_path / "started"
    handle = start_producer(_BlockingProducer(started), label="test")
    try:
        for _ in range(100):
            if started.exists():
                break
            time.sleep(0.01)
        with pytest.raises(TimeoutError, match="did not finish"):
            handle.wait(timeout=0.01)
        assert handle.phase is ProducerPhase.RUNNING
    finally:
        handle.cancel()

    assert handle.phase is ProducerPhase.CANCELLED
    with pytest.raises(ProducerCancelled):
        handle.wait()
    handle.close()


@pytest.mark.skipif(os.name != "posix", reason="process groups require POSIX")
def test_producer_cancel_terminates_nested_workers(tmp_path: Path) -> None:
    pid_path = tmp_path / "nested.pid"
    handle = start_producer(_NestedProducer(pid_path), label="test")
    try:
        for _ in range(500):
            if pid_path.exists():
                break
            time.sleep(0.01)
        assert pid_path.exists()
        nested_pid = int(pid_path.read_text(encoding="ascii"))
        handle.cancel()
        for _ in range(500):
            if not _process_exists(nested_pid):
                break
            time.sleep(0.01)
        assert not _process_exists(nested_pid)
    finally:
        handle.close()


def _process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True
