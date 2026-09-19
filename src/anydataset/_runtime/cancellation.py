"""Cooperative cancellation for scoped metadata reads and their lock waits."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from concurrent.futures import CancelledError
from contextlib import contextmanager
from contextvars import ContextVar


_CANCEL: ContextVar[threading.Event | None] = ContextVar(
    "anydataset_read_cancel", default=None
)


@contextmanager
def cancel_reads(event: threading.Event) -> Iterator[None]:
    token = _CANCEL.set(event)
    try:
        yield
    finally:
        _CANCEL.reset(token)


def acquire(lock: threading.RLock) -> None:
    """Acquire normally, or poll cancellation inside a metadata read scope.

    Cancellation only interrupts acquisition, never a critical section or a
    native read using a live handle. The owner must still release the lock.
    """

    event = _CANCEL.get()
    if event is None:
        lock.acquire()
        return
    while not event.is_set():
        if lock.acquire(timeout=0.05):
            if not event.is_set():
                return
            lock.release()
            break
    raise CancelledError("metadata read was cancelled")


@contextmanager
def hold_lock(lock: threading.RLock) -> Iterator[None]:
    acquire(lock)
    try:
        yield
    finally:
        lock.release()
