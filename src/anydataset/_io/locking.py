from __future__ import annotations

import fcntl
import os
import threading
import time
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, TextIO

from .._validation import optional_positive_float, positive_float
from ..permissions import WritePermissions
from .permissions import (
    active_permissions,
    make_directory,
    open_file_descriptor,
    use_permissions,
    validate_permissions,
)


_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


class FileLockError(RuntimeError):
    pass


FileLeaseMode = Literal["shared", "exclusive"]


def writer_active(path: str | Path) -> bool:
    """Observe an exclusive writer without creating files or waiting.

    The result is advisory and may change immediately. A shared probe avoids
    conflicting with another observer or a shared reader lease.
    """
    try:
        fd = os.open(Path(path), os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
    except FileNotFoundError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


class FileLease:
    """Process-owned shared or exclusive advisory file lease.

    Unlike ``FileLock``, a lease is acquired explicitly and can outlive one
    context-manager frame. Active shared leases reacquire an independent
    descriptor after pickle/spawn. A forked child closes, but never unlocks,
    the inherited descriptor so it cannot release the parent's lease.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        mode: FileLeaseMode,
        wait_timeout: float | None = None,
        poll_interval: float = 0.2,
        permissions: WritePermissions | None = None,
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        if mode not in {"shared", "exclusive"}:
            raise ValueError("file lease mode must be 'shared' or 'exclusive'.")
        self.mode: FileLeaseMode = mode
        self.wait_timeout = optional_positive_float("wait_timeout", wait_timeout)
        self.poll_interval = positive_float("poll_interval", poll_interval)
        self.permissions = validate_permissions(permissions)
        self._fd: int | None = None
        self._pid = os.getpid()

    @property
    def active(self) -> bool:
        return self._fd is not None

    def acquire(self) -> FileLease:
        if self._fd is not None:
            raise RuntimeError(f"File lease is already active: {self.path}")
        deadline = (
            None if self.wait_timeout is None else time.monotonic() + self.wait_timeout
        )
        while True:
            try:
                self._acquire()
                return self
            except FileLockError as exc:
                if deadline is None:
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Timed out waiting for file lease: {self.path}"
                    ) from exc
                time.sleep(min(self.poll_interval, remaining))

    def ensure_active(self) -> None:
        if self._fd is None:
            raise RuntimeError(f"File lease is closed: {self.path}")
        if self._pid == os.getpid():
            return
        inherited = self._fd
        self._fd = None
        self._pid = os.getpid()
        os.close(inherited)
        self.acquire()

    def close(self) -> None:
        if self._fd is None:
            return
        fd = self._fd
        self._fd = None
        if self._pid != os.getpid():
            self._pid = os.getpid()
            os.close(fd)
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def __enter__(self) -> FileLease:
        return self.acquire()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __getstate__(self) -> dict[str, Any]:
        if self._fd is not None:
            self.ensure_active()
        return {
            "path": self.path,
            "mode": self.mode,
            "wait_timeout": self.wait_timeout,
            "poll_interval": self.poll_interval,
            "permissions": self.permissions,
            "active": self.active,
        }

    def __setstate__(self, state: object) -> None:
        legacy_fields = {
            "path",
            "mode",
            "wait_timeout",
            "poll_interval",
            "active",
        }
        current_fields = legacy_fields | {"permissions"}
        if not isinstance(state, dict) or frozenset(state) not in {
            frozenset(legacy_fields),
            frozenset(current_fields),
        }:
            raise TypeError("Invalid FileLease pickle state.")
        active = state["active"]
        if type(active) is not bool:
            raise TypeError("FileLease pickle active state must be a boolean.")
        self.__init__(
            state["path"],
            mode=state["mode"],
            wait_timeout=state["wait_timeout"],
            poll_interval=state["poll_interval"],
            permissions=state.get("permissions"),
        )
        if active:
            self.acquire()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _acquire(self) -> None:
        with use_permissions(self.permissions):
            make_directory(self.path.parent, parents=True, exist_ok=True)
            fd = open_file_descriptor(self.path, default_mode=0o600)
        operation = fcntl.LOCK_SH if self.mode == "shared" else fcntl.LOCK_EX
        try:
            fcntl.flock(fd, operation | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise FileLockError(f"File lease is already held: {self.path}") from exc
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        self._pid = os.getpid()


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
            None if self.wait_timeout is None else time.monotonic() + self.wait_timeout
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
            with use_permissions(active_permissions()):
                make_directory(self.path.parent, parents=True, exist_ok=True)
                fd = open_file_descriptor(self.path)
            self.file = os.fdopen(fd, "a+", encoding="utf-8")
            try:
                fcntl.flock(
                    self.file.fileno(),
                    fcntl.LOCK_EX | fcntl.LOCK_NB,
                )
            except BlockingIOError as exc:
                raise FileLockError(f"File lock is already held: {self.path}") from exc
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
