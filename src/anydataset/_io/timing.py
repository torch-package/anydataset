"""Scoped, aggregate wall timing for synchronous writer diagnostics.

Only an explicitly enabled writer creates a collector. Fixed operation paths
retain no row history; self time includes uninstrumented work and timer overhead,
not an attribution to CPU or I/O. Context state is restored after every write.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from types import TracebackType
from typing import TypeVar


@dataclass
class Stat:
    calls: int = 0
    errors: int = 0
    seconds: float = 0.0
    self_seconds: float = 0.0
    first_seconds: float = 0.0
    max_seconds: float = 0.0


class Timing:
    def __init__(self) -> None:
        self.stats: dict[str, Stat] = {}
        self.current: Span | None = None
        self.opened = 0
        self.closed = 0

    @property
    def complete(self) -> bool:
        return self.current is None and self.opened == self.closed

    def report(self) -> dict[str, dict[str, int | float]]:
        return {name: asdict(stat) for name, stat in self.stats.items()}


class Span:
    def __init__(self, timing: Timing, name: str) -> None:
        self.timing = timing
        self.parent = timing.current
        self.path = name if self.parent is None else f"{self.parent.path}/{name}"
        self.children = 0.0
        self.started = 0.0

    def __enter__(self) -> None:
        self.timing.opened += 1
        self.timing.current = self
        self.started = time.perf_counter()

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        elapsed = time.perf_counter() - self.started
        self.timing.closed += 1
        self.timing.current = self.parent
        if self.parent is not None:
            self.parent.children += elapsed
        stat = self.timing.stats.get(self.path)
        if stat is None:
            stat = Stat()
            self.timing.stats[self.path] = stat
        if stat.calls == 0:
            stat.first_seconds = elapsed
        stat.calls += 1
        stat.errors += int(kind is not None)
        stat.seconds += elapsed
        stat.self_seconds += elapsed - self.children
        stat.max_seconds = max(stat.max_seconds, elapsed)


_ACTIVE: ContextVar[Timing | None] = ContextVar("writer_timing", default=None)
_OFF = nullcontext()
ValueT = TypeVar("ValueT")


@contextmanager
def collect(enabled: bool) -> Iterator[Timing | None]:
    timing = Timing() if enabled else None
    token = _ACTIVE.set(timing)
    try:
        yield timing
    finally:
        _ACTIVE.reset(token)


def measure(name: str) -> Span | nullcontext:
    timing = _ACTIVE.get()
    return _OFF if timing is None else Span(timing, name)


def iterate(values: Iterable[ValueT]) -> Iterator[ValueT]:
    if _ACTIVE.get() is None:
        yield from values
        return
    with measure("source_iter"):
        iterator = iter(values)
    while True:
        with measure("source_next"):
            try:
                value = next(iterator)
            except StopIteration:
                return
        # Consumer work must not remain inside the source span.
        yield value
