"""Bounded subprocess transport for CPU-only batch metadata planning."""

from __future__ import annotations

import os
import queue
import socket
import subprocess
import sys
import threading
import weakref
from collections.abc import Iterable, Iterator, Sequence
from contextvars import copy_context
from itertools import islice
from pathlib import Path
from typing import Any
import warnings

from .._runtime.cancellation import cancel_reads
from ._planning import _Plan, _Record, receive, send


def _stop(process: subprocess.Popen, connection: socket.socket) -> None:
    try:
        connection.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    connection.close()
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=2)


class Planner:
    """One reusable, lazily started metadata worker per sampler.

    A transport thread services bounded cost reads; it never chooses batches.
    Dataset refresh, index-group creation and DDP remain on the owning rank.
    No dataset, callback, manifest handle or process group is serialized.
    """

    def __init__(self, *, timeout: float | None = None) -> None:
        # ANYDATASET_PLANNER_TIMEOUT raises the no-progress ceiling for
        # contended nodes where the first plan legitimately runs long.
        self.timeout = float(
            timeout
            if timeout is not None
            else os.environ.get("ANYDATASET_PLANNER_TIMEOUT", "60.0")
        )
        self.process: subprocess.Popen | None = None
        self.connection: socket.socket | None = None
        self._finalizer: weakref.finalize | None = None
        self._active = False
        self._cancel: threading.Event | None = None
        self._reader_cancel: threading.Event | None = None
        self._thread: threading.Thread | None = None

    @property
    def pid(self) -> int | None:
        return None if self.process is None else self.process.pid

    def _start(self) -> socket.socket:
        if self.connection is not None:
            if self.process is not None and self.process.poll() is not None:
                code = self.process.returncode
                self.close()
                raise RuntimeError(f"batch planner exited unexpectedly: code={code}")
            return self.connection
        parent, child = socket.socketpair()
        try:
            # Exec a stdlib-only file, not multiprocessing.spawn (which imports
            # the training __main__ and Torch in every metadata worker).
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(Path(__file__).with_name("_planning.py")),
                    str(child.fileno()),
                ],
                pass_fds=(child.fileno(),),
            )
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        # Short polls also wake a recv after another thread closes its socket
        # on macOS; the complete-message deadline is enforced by receive().
        parent.settimeout(min(self.timeout, 0.1))
        self.process = process
        self.connection = parent
        self._finalizer = weakref.finalize(self, _stop, process, parent)
        return parent

    def close(self) -> None:
        if self._cancel is not None:
            self._cancel.set()
        if self._reader_cancel is not None:
            self._reader_cancel.set()
        if self._finalizer is not None:
            self._finalizer()
        self._finalizer = None
        self.connection = None
        self.process = None
        thread = self._thread
        if (
            thread is not None
            and thread.ident is not None
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=self.timeout + 0.1)
            if thread.is_alive():
                raise RuntimeError("batch planner cost reader did not stop")

    def sort(
        self,
        records: Sequence[_Record],
        *,
        shuffle_ties: bool,
        seed: int,
        epoch: int,
        pool_number: int,
    ) -> tuple[_Record, ...]:
        connection = self._start()
        try:
            send(
                connection,
                (
                    "sort",
                    (
                        [(r.index, r.cost) for r in records],
                        shuffle_ties,
                        seed,
                        epoch,
                        pool_number,
                    ),
                ),
            )
            kind, value = receive(connection, timeout=self.timeout)
            self._error(kind, value)
            if kind != "sorted":
                raise RuntimeError(f"unexpected bucket response: {kind}")
            return tuple(_Record(*row) for row in value)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _error(kind: str, value: Any) -> None:
        if kind == "error":
            name, message = value
            errors = {
                "ValueError": ValueError,
                "TypeError": TypeError,
                "OverflowError": OverflowError,
                "TimeoutError": TimeoutError,
            }
            raise errors.get(name, RuntimeError)(
                f"batch planner subprocess {name}: {message}"
            )

    def plans(
        self,
        records: Iterable[_Record],
        *,
        cancel_event: threading.Event | None = None,
        **config: Any,
    ) -> Iterator[_Plan]:
        if self._active:
            raise RuntimeError("a batch planner cannot serve concurrent iterators")
        source = iter(records)
        cancelled = threading.Event()
        outputs: queue.Queue = queue.Queue(maxsize=2)
        connection = self._start()
        self._active = True

        def publish(message) -> None:
            while not cancelled.is_set():
                try:
                    outputs.put(message, timeout=0.05)
                    return
                except queue.Full:
                    continue

        def exchange() -> None:
            send(connection, ("plan", config))
            while not cancelled.is_set():
                kind, value = receive(connection, timeout=self.timeout)
                if kind == "read":
                    # Propagate close() into store lock acquisition, including
                    # sample-id resolution before the next cancellation check.
                    # Leave the scope before closing the source so cleanup is
                    # never interrupted by the cancellation it is handling.
                    with cancel_reads(cancelled):
                        rows = tuple(islice(source, value))
                    if cancelled.is_set():
                        return
                    send(connection, [(r.index, r.cost) for r in rows])
                elif kind == "end":
                    return
                else:
                    publish((kind, value))
                    if kind == "error":
                        return

        def transport() -> None:
            try:
                try:
                    exchange()
                finally:
                    close = getattr(source, "close", None)
                    if close is not None:
                        close()
                publish(("end", None))
            except BaseException as error:
                publish(("local_error", error))

        context = copy_context()
        thread = threading.Thread(
            target=context.run,
            args=(transport,),
            name="anydataset-planner-transport",
            daemon=True,
        )
        self._cancel = cancelled
        self._reader_cancel = cancel_event
        self._thread = thread
        completed = False
        try:
            thread.start()
            while True:
                try:
                    kind, value = outputs.get(timeout=self.timeout)
                except queue.Empty as error:
                    raise TimeoutError(
                        f"batch planner made no progress within {self.timeout}s"
                    ) from error
                self._error(kind, value)
                if kind == "local_error":
                    raise value
                if kind == "warning":
                    warnings.warn(value, RuntimeWarning, stacklevel=2)
                elif kind == "end":
                    completed = True
                    return
                elif kind == "plan":
                    rows, cost = value
                    yield _Plan(tuple(_Record(*row) for row in rows), cost)
                else:
                    raise RuntimeError(f"unexpected batch planner response: {kind}")
        finally:
            cancelled.set()
            if cancel_event is not None:
                cancel_event.set()
            if not completed:
                self.close()
            thread.join(timeout=self.timeout + 0.1)
            self._active = thread.is_alive()
            if not self._active:
                self._thread = None
                self._cancel = None
                self._reader_cancel = None
            if thread.is_alive():
                raise RuntimeError(
                    "batch planner cost reader did not stop within its deadline; "
                    "use bounded metadata reads and cost functions"
                )
