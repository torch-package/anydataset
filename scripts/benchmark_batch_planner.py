"""Measure the production cost planner without payload I/O or a full scan."""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections.abc import Sequence
from typing import cast, overload

from anydataset.dataset import MapStyleABC
from anydataset.dataset.batching import _BatchSampler
from anydataset.types import Sample


class IndexDataset(MapStyleABC):
    def __init__(self, size: int) -> None:
        self.size = size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> Sample:
        raise AssertionError("planner benchmark must not read payloads")

    def cost_row(self, index: int) -> int:
        raise AssertionError("precomputed costs must never invoke cost_row")


class DurationCosts(Sequence[int]):
    def __init__(self, size: int) -> None:
        self.size = size
        self.reads = 0

    def __len__(self) -> int:
        return self.size

    @overload
    def __getitem__(self, index: int) -> int: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[int]: ...

    def __getitem__(self, index: int | slice) -> int | Sequence[int]:
        if not isinstance(index, int):
            raise TypeError("benchmark costs only support point reads")
        if not 0 <= index < self.size:
            raise IndexError(index)
        self.reads += 1
        return 1 + (index * 73 % 167)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--cap", type=int, default=64)
    parser.add_argument("--budget", type=int, default=10688)
    args = parser.parse_args()
    if args.samples <= 0 or args.epochs <= 0:
        parser.error("samples and epochs must be positive")
    costs = DurationCosts(args.samples)
    plan = (
        IndexDataset(args.samples)
        .loading("cost_aware")
        .costs(costs, max_batch_memory=args.budget)
        .batching(
            planning_window=args.window,
            max_batch_samples=args.cap,
            cost_aggregation="padded_max",
        )
    )
    loader = plan.build()
    sampler = cast(_BatchSampler, loader.batch_sampler)
    assert costs.reads == 0
    try:
        for epoch in range(args.epochs):
            sampler.set_epoch(epoch)
            reads_before = costs.reads
            started = time.perf_counter()
            iterator = iter(sampler)
            first = next(iterator)
            first_s = time.perf_counter() - started
            reads_at_first = costs.reads - reads_before
            rows = len(first)
            batches = 1
            for indexes in iterator:
                rows += len(indexes)
                batches += 1
            elapsed = time.perf_counter() - started
            assert rows == args.samples
            print(
                json.dumps(
                    {
                        "platform": platform.platform(),
                        "epoch": epoch,
                        "samples": rows,
                        "batches": batches,
                        "first_batch_s": first_s,
                        "first_batch_cost_reads": reads_at_first,
                        "elapsed_s": elapsed,
                        "samples_per_s": rows / elapsed,
                        "execution": plan.effective_config()["planner_execution"],
                    }
                ),
                flush=True,
            )
    finally:
        sampler.close()


if __name__ == "__main__":
    main()
