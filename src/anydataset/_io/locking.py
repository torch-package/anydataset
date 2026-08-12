from __future__ import annotations

import fcntl
import threading
import time
from pathlib import Path
from types import TracebackType
from typing import TextIO

from .._validation import optional_positive_float, positive_float


_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


class FileLockError(RuntimeError):
    pass


class FileLock:
    def __init__(
        self,
        path: Path,
        *,
        wait_timeout: float | None = None,
        poll_interval: float = 0.2,
    ) -> None:
        self.path = path
        self.wait_timeout = optional_positive_float("wait_timeout", wait_timeout)
        self.poll_interval = positive_float("poll_interval", poll_interval)
        self.file: TextIO | None = None

    def __enter__(self) -> FileLock:
        deadline = (
            None
            if self.wait_timeout is None
            else time.monotonic() + self.wait_timeout
        )
        while True:
            try:
                return self._acquire()
            except FileLockError as exc:
                if deadline is None:
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Timed out waiting for file lock: {self.path}"
                    ) from exc
                time.sleep(min(self.poll_interval, remaining))

    def _acquire(self) -> FileLock:
        lock = _thread_lock(self.path)
        if not lock.acquire(blocking=False):
            raise FileLockError(f"File lock is already held: {self.path}")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.file = self.path.open("a+", encoding="utf-8")
            try:
                fcntl.flock(
                    self.file.fileno(),
                    fcntl.LOCK_EX | fcntl.LOCK_NB,
                )
            except BlockingIOError as exc:
                raise FileLockError(
                    f"File lock is already held: {self.path}"
                ) from exc
            return self
        except Exception:
            if self.file is not None:
                self.file.close()
                self.file = None
            lock.release()
            raise

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self.file is not None:
            fcntl.flock(self.file.fileno(), fcntl.LOCK_UN)
            self.file.close()
            self.file = None
        _thread_lock(self.path).release()


def _thread_lock(path: Path) -> threading.Lock:
    key = str(path)
    with _LOCKS_GUARD:
        if key not in _LOCKS:
            _LOCKS[key] = threading.Lock()
        return _LOCKS[key]
