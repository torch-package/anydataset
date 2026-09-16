"""Measure the production cost planner without payload I/O or a full scan."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
    def __init__(self, size: int, delay: float = 0.0) -> None:
        self.size = size
        self.reads = 0
        self.delay = delay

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
        if self.delay:
            time.sleep(self.delay)
        return 1 + (index * 73 % 167)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--cap", type=int, default=64)
    parser.add_argument("--budget", type=int, default=10688)
    parser.add_argument("--consumer-ms", type=float, default=0.0)
    parser.add_argument("--cost-read-ms", type=float, default=0.0)
    args = parser.parse_args()
    if args.samples <= 0 or args.epochs <= 0:
        parser.error("samples and epochs must be positive")
    if any(
        not math.isfinite(value) or value < 0
        for value in (args.consumer_ms, args.cost_read_ms)
    ):
        parser.error("synthetic delays must be finite and nonnegative")
    costs = DurationCosts(args.samples, args.cost_read_ms / 1000)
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
    reference: str | None = None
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
            seen = set(first)
            digest = hashlib.sha256(json.dumps(first).encode())
            valid = sum(1 + i * 73 % 167 for i in first)
            padded = len(first) * max(1 + i * 73 % 167 for i in first)
            demands: list[float] = []
            while True:
                if args.consumer_ms:
                    time.sleep(args.consumer_ms / 1000)
                demand = time.perf_counter()
                try:
                    indexes = next(iterator)
                except StopIteration:
                    break
                demands.append(time.perf_counter() - demand)
                rows += len(indexes)
                batches += 1
                assert not seen.intersection(indexes)
                seen.update(indexes)
                digest.update(json.dumps(indexes).encode())
                values = [1 + i * 73 % 167 for i in indexes]
                valid += sum(values)
                padded += max(values) * len(values)
            elapsed = time.perf_counter() - started
            assert (
                rows == len(seen) == args.samples
                and min(seen) == 0
                and max(seen) == args.samples - 1
            )
            signature = digest.hexdigest()
            if reference is None:
                reference = signature
            assert signature == reference
            ordered_demands = sorted(demands)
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
                        "window": args.window,
                        "cap": args.cap,
                        "budget": args.budget,
                        "plan_sha256": signature,
                        "cost_reads": costs.reads - reads_before,
                        "padding_ratio": 1 - valid / padded,
                        "valid_cost_units": valid,
                        "padded_cost_units": padded,
                        "post_first_demand_s": sum(demands),
                        "post_first_demand_p95_s": ordered_demands[
                            min(len(demands) - 1, int(len(demands) * 0.95))
                        ]
                        if demands
                        else 0.0,
                        "post_first_demand_max_s": max(demands, default=0.0),
                        "synthetic_consumer_ms": args.consumer_ms,
                        "synthetic_cost_read_ms": args.cost_read_ms,
                        "scope": "synthetic costs; consumer sleep included; demand includes IPC and parent bookkeeping, not pure selector CPU; no audio/model",
                    }
                ),
                flush=True,
            )
    finally:
        sampler.close()


if __name__ == "__main__":
    main()
