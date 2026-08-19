"""Process-backed handles for bounded dataset producers.

The module owns producer process lifetime, result propagation, and cancellation.
Materialization and filter modules provide the callable that performs one
bounded publication window.
"""

from __future__ import annotations

import os
import pickle
import signal
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from enum import auto
from math import isfinite
from multiprocessing.process import BaseProcess
from queue import Empty
from time import monotonic
from typing import Any, Generic, NoReturn, TypeVar, cast

from .parallel import (
    StartMethod,
    multiprocessing_context,
    validate_process_parent,
    validate_process_value,
)
from ..types._enum import _StrEnum

T = TypeVar("T")

_RESULT_POLL_SECONDS = 0.05
_FINAL_RESULT_WAIT_SECONDS = 1.0
_MAX_ERROR_MESSAGE_CHARS = 16_384
_MAX_ERROR_TRACEBACK_CHARS = 32_768


class ProducerPhase(_StrEnum):
    """Lifecycle state of one background producer call."""

    RUNNING = auto()
    SUCCEEDED = auto()
    FAILED = auto()
    CANCELLED = auto()


class ProducerError(RuntimeError):
    """Base error raised when a background producer does not succeed."""


class ProducerCancelled(ProducerError):
    """Raised when a producer is cancelled before it completes."""


@dataclass(frozen=True)
class ProducerStatus:
    """A non-blocking observation of a producer process."""

    phase: ProducerPhase
    pid: int | None
    error_type: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class _ProducerResult:
    value: object | None = None
    error_type: str | None = None
    error_message: str = ""
    error_traceback: str = ""


class ProducerHandle(Generic[T]):
    """Control one bounded producer call running in a child process."""

    def __init__(
        self,
        process: BaseProcess,
        results: Any,
        *,
        label: str,
    ) -> None:
        if not isinstance(label, str) or not label:
            raise ValueError("producer label must be a non-empty string.")
        self._process: BaseProcess | None = process
        self._results: Any | None = results
        self._label = label
        self._pid = process.pid
        self._phase = ProducerPhase.RUNNING
        self._value: T | None = None
        self._error: ProducerError | None = None
        self._error_type: str | None = None

    @property
    def phase(self) -> ProducerPhase:
        """Return the latest lifecycle phase without waiting for completion."""

        self.status()
        return self._phase

    @property
    def done(self) -> bool:
        """Return whether the producer reached a terminal state."""

        return self.phase is not ProducerPhase.RUNNING

    def status(self) -> ProducerStatus:
        """Poll the process and return its current status."""

        if self._phase is ProducerPhase.RUNNING:
            self._poll_result()
        error = self._error
        return ProducerStatus(
            phase=self._phase,
            pid=self._pid,
            error_type=self._error_type,
            error_message=None if error is None else str(error),
        )

    def wait(self, timeout: float | None = None) -> T:
        """Wait for completion and return the producer result.

        A timeout does not cancel the producer. Call cancel() explicitly when
        the caller wants to stop the child process.
        """

        timeout = _validate_timeout(timeout)
        if self._phase is ProducerPhase.RUNNING:
            results = self._results
            process = self._process
            if results is None or process is None:
                raise RuntimeError("producer handle lost its process resources.")
            deadline = None if timeout is None else monotonic() + timeout
            result: _ProducerResult | None = None
            while result is None and self._phase is ProducerPhase.RUNNING:
                remaining = None if deadline is None else deadline - monotonic()
                if remaining is not None and remaining < 0:
                    self.status()
                    if self._phase is ProducerPhase.RUNNING:
                        raise TimeoutError(
                            f"{self._label} did not finish within the requested timeout."
                        )
                    break
                poll_timeout = (
                    _RESULT_POLL_SECONDS
                    if remaining is None
                    else min(remaining, _RESULT_POLL_SECONDS)
                )
                try:
                    raw = results.get(timeout=poll_timeout)
                except Empty:
                    self.status()
                    if (
                        self._phase is ProducerPhase.RUNNING
                        and deadline is not None
                        and monotonic() >= deadline
                    ):
                        raise TimeoutError(
                            f"{self._label} did not finish within the requested timeout."
                        )
                    continue
                result = _validate_result(raw)
            if result is not None:
                self._finish(result)
        if self._phase is ProducerPhase.SUCCEEDED:
            return cast(T, self._value)
        self._raise_terminal_error()

    def cancel(self) -> None:
        """Terminate an active producer and retain already committed data."""

        self.status()
        if self._phase is not ProducerPhase.RUNNING:
            return
        process = self._process
        if process is None:
            self._phase = ProducerPhase.CANCELLED
            self._error = ProducerCancelled(f"{self._label} was cancelled.")
            self._error_type = type(self._error).__name__
            self._cleanup_resources()
            return
        if process.is_alive():
            _terminate_worker(process)
        else:
            process.join()
        self._phase = ProducerPhase.CANCELLED
        self._error = ProducerCancelled(f"{self._label} was cancelled.")
        self._error_type = type(self._error).__name__
        self._cleanup_resources()

    def close(self) -> None:
        """Release process resources, cancelling an active producer first."""

        if self._phase is ProducerPhase.RUNNING:
            self.cancel()
            return
        self._cleanup_resources()

    def __enter__(self) -> ProducerHandle[T]:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback_obj: object) -> None:
        del exc_type, exc, traceback_obj
        self.close()

    def _poll_result(self) -> None:
        results = self._results
        process = self._process
        if results is None or process is None:
            return
        try:
            result = _validate_result(results.get_nowait())
        except Empty:
            result = None
        if result is not None:
            self._finish(result)
            return
        if process.exitcode is not None:
            process.join()
            try:
                result = _validate_result(
                    results.get(timeout=_FINAL_RESULT_WAIT_SECONDS)
                )
            except Empty:
                self._finish(
                    _ProducerResult(
                        error_type="WorkerExit",
                        error_message=(
                            f"{self._label} worker exited with code {process.exitcode}."
                        ),
                    )
                )
            else:
                self._finish(result)

    def _finish(self, result: _ProducerResult) -> None:
        process = self._process
        if process is not None:
            process.join()
            if process.exitcode not in (0, None) and result.error_type is None:
                result = _ProducerResult(
                    error_type="WorkerExit",
                    error_message=(
                        f"{self._label} worker exited with code {process.exitcode}."
                    ),
                )
        if result.error_type is None:
            self._value = cast(T, result.value)
            self._phase = ProducerPhase.SUCCEEDED
        else:
            message = f"{result.error_type}: {result.error_message}"
            if result.error_traceback:
                message = f"{message}\n{result.error_traceback}"
            self._error = ProducerError(f"{self._label} failed: {message}")
            self._error_type = result.error_type
            self._phase = ProducerPhase.FAILED
        self._cleanup_resources()

    def _raise_terminal_error(self) -> NoReturn:
        if self._error is None:
            raise ProducerError(f"{self._label} failed without an error.")
        raise self._error

    def _cleanup_resources(self) -> None:
        process = self._process
        if process is not None and not process.is_alive():
            process.close()
        results = self._results
        if results is not None:
            results.close()
            results.join_thread()
        self._process = None
        self._results = None


def start_producer(
    producer: Callable[[], T],
    *,
    start_method: StartMethod = "spawn",
    label: str = "producer",
) -> ProducerHandle[T]:
    """Start one picklable bounded producer in a background process."""

    if not callable(producer):
        raise TypeError("producer must be callable.")
    if not isinstance(label, str) or not label:
        raise ValueError("producer label must be a non-empty string.")
    validate_process_parent(context=f"{label} producer")
    validate_process_value(
        "producer",
        producer,
        context=f"{label} producer",
        start_method=start_method,
    )
    context = multiprocessing_context(start_method)
    results = context.Queue(maxsize=1)
    ready = context.Event()
    process = context.Process(
        target=_run_producer,
        args=(producer, results, ready),
        name=f"anydataset-{label}",
    )
    try:
        process.start()
    except Exception:
        results.close()
        results.join_thread()
        raise
    if not ready.wait(timeout=5.0):
        _terminate_worker(process)
        results.close()
        results.join_thread()
        raise RuntimeError(f"{label} worker did not initialize its process session.")
    return ProducerHandle(process, results, label=label)


def _run_producer(producer: Callable[[], object], results: Any, ready: Any) -> None:
    if os.name == "posix":
        os.setsid()
    ready.set()
    try:
        value = producer()
    except Exception as error:
        _put_result(
            results,
            _ProducerResult(
                error_type=type(error).__name__,
                error_message=_bounded_text(str(error), _MAX_ERROR_MESSAGE_CHARS),
                error_traceback=_bounded_text(
                    traceback.format_exc(),
                    _MAX_ERROR_TRACEBACK_CHARS,
                ),
            ),
        )
    else:
        result = _ProducerResult(value=value)
        try:
            pickle.dumps(result)
        except Exception as error:
            result = _ProducerResult(
                error_type=type(error).__name__,
                error_message=(
                    "producer result must be picklable across the process boundary: "
                    f"{error}"
                ),
            )
        _put_result(results, result)


def _put_result(results: Any, result: _ProducerResult) -> None:
    results.put(result)


def _terminate_worker(process: BaseProcess) -> None:
    if os.name != "posix" or process.pid is None:
        process.terminate()
        process.join(timeout=5.0)
        if process.is_alive():
            process.kill()
            process.join(timeout=5.0)
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except (PermissionError, ProcessLookupError):
        if process.is_alive():
            process.terminate()
    process.join(timeout=5.0)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (PermissionError, ProcessLookupError):
        if process.is_alive():
            process.kill()
    if process.is_alive():
        process.join(timeout=5.0)


def _validate_result(value: object) -> _ProducerResult:
    if not isinstance(value, _ProducerResult):
        raise ProducerError("producer worker returned an invalid result.")
    return value


def _validate_timeout(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("timeout must be a number or None.")
    result = float(value)
    if not isfinite(result):
        raise ValueError("timeout must be finite.")
    if result < 0:
        raise ValueError("timeout must be non-negative.")
    return result


def _bounded_text(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return f"{value[:limit]}\n... <truncated {len(value) - limit} characters>"


__all__ = [
    "ProducerCancelled",
    "ProducerError",
    "ProducerHandle",
    "ProducerPhase",
    "ProducerStatus",
    "start_producer",
]
