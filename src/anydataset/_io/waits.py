"""Opt-in Linux wait snapshots for diagnostic entry points, not production I/O."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import TracebackType
from typing import Any


class WaitSampler:
    """Diagnostic-only main-thread snapshots; not a blocked-time profiler."""

    def __init__(self, interval: float = 0.1, limit: int = 10_000) -> None:
        self.interval = interval
        self.limit = limit
        self.ident = threading.get_ident()
        self.task = Path("/proc/self/task") / str(threading.get_native_id())
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.samples: list[dict[str, Any]] = []
        self.error: str | None = None
        self.truncated = False
        self.started = 0.0
        self.ended = 0.0

    def _stack(self) -> list[str]:
        frame = sys._current_frames().get(self.ident)
        stack = []
        try:
            while frame is not None and len(stack) < 16:
                stack.append(
                    f"{Path(frame.f_code.co_filename).name}:"
                    f"{frame.f_code.co_name}:{frame.f_lineno}"
                )
                frame = frame.f_back
            return stack
        finally:
            del frame

    def _snapshot(self) -> dict[str, Any]:
        before = self._stack()
        wchan = (self.task / "wchan").read_text().strip()
        state = (self.task / "stat").read_text().rsplit(")", 1)[1].split()[0]
        schedstat = [int(x) for x in (self.task / "schedstat").read_text().split()]
        after = self._stack()
        return {
            "seconds": time.perf_counter() - self.started,
            "wchan": wchan,
            "state": state,
            "schedstat": schedstat,
            "stack": before,
            "stack_stable": before == after,
        }

    def _run(self) -> None:
        try:
            while not self.stop.wait(self.interval):
                if len(self.samples) == self.limit:
                    self.truncated = True
                    return
                self.samples.append(self._snapshot())
        except Exception as error:
            # A diagnostic failure is explicit but cannot replace writer errors.
            self.error = f"{type(error).__name__}: {error}"

    def __enter__(self) -> WaitSampler:
        if sys.platform != "linux":
            raise RuntimeError("--observe-waits requires Linux procfs")
        self.started = time.perf_counter()
        self._snapshot()  # Fail before writer I/O if procfs is inaccessible.
        self.thread.start()
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.ended = time.perf_counter()
        self.stop.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            self.error = "sampler did not stop within 5 seconds"

    def report(self) -> dict[str, Any]:
        times = [0.0, *(s["seconds"] for s in self.samples), self.ended - self.started]
        return {
            "interval_seconds": self.interval,
            "max_gap_seconds": max(b - a for a, b in zip(times, times[1:])),
            "error": self.error,
            "truncated": self.truncated,
            "samples": self.samples,
            "note": "GIL/scheduling blind spots; non-atomic snapshots, not wait durations",
        }
