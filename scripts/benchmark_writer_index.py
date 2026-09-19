"""Matched synchronous writer probe; reference override is diagnostic-only."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import resource
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from types import TracebackType
from typing import Any
from unittest.mock import patch

import torch

from anydataset import AnyDataset
from anydataset.store import DatasetWriter
from anydataset.store.part import viewwriter
from anydataset.store.payload.archive import write_payload_index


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


def artifact_hashes(root: Path) -> dict[str, str]:
    result = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        digest = hashlib.sha256()
        if path.suffix == ".json":
            value = json.loads(path.read_text())
            # Filesystem stat identity differs between fresh output stores.
            for field in (
                "fingerprint",
                "portable_fingerprint",
                "fingerprints",
                "portable_fingerprints",
            ):
                value.pop(field, None)
            digest.update(json.dumps(value, sort_keys=True).encode())
        else:
            with path.open("rb") as source:
                for block in iter(lambda: source.read(2**20), b""):
                    digest.update(block)
        result[str(path.relative_to(root))] = digest.hexdigest()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--reference-scan", action="store_true")
    parser.add_argument("--observe-waits", action="store_true")
    args = parser.parse_args()
    if args.output_root.exists():
        raise FileExistsError(args.output_root)
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO)

    def scan(root, view, shard, *, written_members=None):
        return write_payload_index(root, view, shard)

    override = (
        patch.object(viewwriter, "write_payload_index", side_effect=scan)
        if args.reference_scan
        else nullcontext()
    )
    with AnyDataset.from_store(args.input_root) as source, override:
        sampler = WaitSampler() if args.observe_waits else None
        with sampler if sampler is not None else nullcontext():
            cpu_started = resource.getrusage(resource.RUSAGE_SELF)
            started = time.perf_counter()
            DatasetWriter(
                args.output_root,
                dataset_id="writer-index-benchmark",
                max_shard_samples=100_000,
                max_shard_bytes=2**30,
            ).write(source, profile=True)
            elapsed = time.perf_counter() - started
            cpu_ended = resource.getrusage(resource.RUSAGE_SELF)
        rows = len(source)
    # Equality audit is deliberately outside the measured writer wall time.
    print(
        json.dumps(
            {
                "mode": "scan" if args.reference_scan else "recorded",
                "rows": rows,
                "seconds": elapsed,
                "cpu_user_seconds": cpu_ended.ru_utime - cpu_started.ru_utime,
                "cpu_system_seconds": cpu_ended.ru_stime - cpu_started.ru_stime,
                "wait_observation": sampler.report() if sampler is not None else None,
                "artifacts": artifact_hashes(args.output_root),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
