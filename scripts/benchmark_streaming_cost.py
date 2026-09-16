"""Compare a fixed map-style segment with the streaming pseudo-map window.

The benchmark intentionally uses the same bounded rows and the same cost
function in both paths.  It reports both read-only window access and the
end-to-end path that includes appending rows and waiting for their costs.  It
does not claim to measure network or audio decode throughput; use the reported
ratio as a local adapter overhead gate before substituting a real Emilia
producer.
"""

from __future__ import annotations

import argparse
import json
from tempfile import TemporaryDirectory
import time
from collections.abc import Iterable
from typing import Any

from anydataset._runtime.logging import write_event
from anydataset.dataset.cost.streaming import StreamingCostAdapter
from anydataset.dataset.cost.backend import DurableCostBackend
from anydataset.dataset.cost.types import CostIdentity


def _rows(count: int) -> list[tuple[int, int, str]]:
    return [(index, 8 + (index % 257), f"sample-{index:08d}") for index in range(count)]


def _cost(row: tuple[int, int, str]) -> int:
    return row[1]


def _work(row: tuple[int, int, str], cost: int) -> int:
    value = cost
    for _ in range(8):
        value = (value * 33 + row[0] + len(row[2])) % 1_000_003
    return value


def _consume_map(rows: Iterable[tuple[int, int, str]]) -> int:
    checksum = 0
    for row in rows:
        checksum += _work(row, _cost(row))
    return checksum


def _bench_map(rows: list[tuple[int, int, str]], repeats: int) -> tuple[float, int]:
    started = time.perf_counter()
    checksum = 0
    for _ in range(repeats):
        checksum += _consume_map(rows)
    return time.perf_counter() - started, checksum


def _bench_stream_window(
    rows: list[tuple[int, int, str]], repeats: int
) -> tuple[float, int, int]:
    adapter = StreamingCostAdapter(_cost, max_entries=len(rows) * 2)
    for row in rows:
        adapter.append(row[2], row, timeout=5)
    window = adapter.window()
    indexes = tuple(range(len(window)))
    costs = window.wait_for(indexes, timeout=5)
    started = time.perf_counter()
    checksum = 0
    for _ in range(repeats):
        for index in indexes:
            checksum += _work(window[index], costs[index])
    elapsed = time.perf_counter() - started
    window.close()
    adapter.close()
    return elapsed, checksum, len(costs)


def _bench_stream_end_to_end(
    rows: list[tuple[int, int, str]], *, chunk_size: int
) -> tuple[float, int, int]:
    adapter = StreamingCostAdapter(_cost, max_entries=chunk_size * 2)
    started = time.perf_counter()
    checksum = 0
    cost_requests = 0
    try:
        for offset in range(0, len(rows), chunk_size):
            chunk = rows[offset : offset + chunk_size]
            adapter.append_many(
                ((f"stream-{row[2]}", row) for row in chunk),
                timeout=5,
            )
            with adapter.window(start=-len(chunk)) as window:
                indexes = tuple(range(len(window)))
                costs = window.wait_for(indexes, timeout=5)
                cost_requests += len(costs)
                for index in indexes:
                    checksum += _work(window[index], costs[index])
    finally:
        adapter.close()
    return time.perf_counter() - started, checksum, cost_requests


def _bench_durable_cost(rows: list[tuple[int, int, str]]) -> tuple[float, float, int]:
    """Measure batched durable publication and warm ID lookup separately."""

    with TemporaryDirectory(prefix="anydataset-cost-bench-") as root:
        backend = DurableCostBackend(
            root,
            CostIdentity(
                signature="benchmark-cost",
                dataset_revision="synthetic-v1",
                cost_fn_version="row-length-v1",
            ),
        )
        values = tuple((row[2], row[1]) for row in rows)
        started = time.perf_counter()
        backend.put_costs(values)
        publish_elapsed = time.perf_counter() - started
        ids = tuple(row[2] for row in rows)
        started = time.perf_counter()
        found = backend.get_costs(ids)
        lookup_elapsed = time.perf_counter() - started
        backend.close()
    if len(found) != len(rows):
        raise RuntimeError("durable cost lookup lost rows")
    return publish_elapsed, lookup_elapsed, len(found)


def _run_once(
    *,
    samples: int,
    chunk_size: int,
    repeats: int,
) -> dict[str, Any]:
    rows = _rows(samples)
    fixed_rows = rows[:chunk_size]
    map_elapsed, map_checksum = _bench_map(fixed_rows, repeats)
    window_elapsed, window_checksum, window_cost_requests = _bench_stream_window(
        fixed_rows, repeats
    )
    full_map_elapsed, full_map_checksum = _bench_map(rows, 1)
    stream_elapsed, stream_checksum, cost_requests = _bench_stream_end_to_end(
        rows, chunk_size=chunk_size
    )
    durable_publish_elapsed, durable_lookup_elapsed, durable_count = (
        _bench_durable_cost(rows)
    )
    if map_checksum != window_checksum or full_map_checksum != stream_checksum:
        raise RuntimeError("map and streaming checksums differ")
    fixed_total = len(fixed_rows) * repeats
    full_total = samples
    map_rate = fixed_total / map_elapsed
    window_rate = fixed_total / window_elapsed
    full_map_rate = full_total / full_map_elapsed
    stream_rate = full_total / stream_elapsed
    durable_publish_rate = durable_count / durable_publish_elapsed
    durable_lookup_rate = durable_count / durable_lookup_elapsed
    result = {
        "samples": samples,
        "chunk_size": chunk_size,
        "repeats": repeats,
        "fixed_map_style_seconds": round(map_elapsed, 6),
        "fixed_stream_window_seconds": round(window_elapsed, 6),
        "fixed_map_style_samples_per_second": round(map_rate, 2),
        "fixed_stream_window_samples_per_second": round(window_rate, 2),
        "fixed_stream_to_map_ratio": round(window_rate / map_rate, 4),
        "full_map_style_samples_per_second": round(full_map_rate, 2),
        "full_streaming_samples_per_second": round(stream_rate, 2),
        "full_streaming_to_map_ratio": round(stream_rate / full_map_rate, 4),
        "durable_cost_publish_seconds": round(durable_publish_elapsed, 6),
        "durable_cost_publish_samples_per_second": round(durable_publish_rate, 2),
        "durable_cost_lookup_seconds": round(durable_lookup_elapsed, 6),
        "durable_cost_lookup_samples_per_second": round(durable_lookup_rate, 2),
        "durable_cost_lookup_to_map_ratio": round(
            durable_lookup_rate / full_map_rate, 4
        ),
        "fixed_window_cost_requests": window_cost_requests,
        "cost_requests": cost_requests,
        "checksum": map_checksum,
    }
    # Keep the benchmark's comparable map/stream rates in the same structured
    # run log as the adapter's cache/wait telemetry.  The human-readable JSON
    # stdout remains useful for CI, while events.jsonl is the durable analysis
    # record for a training run.
    try:
        write_event("anydataset.streaming_cost_benchmark", "speed_summary", result)
    except BaseException:
        # A benchmark result is still useful on stdout when the default run
        # log directory is unavailable (for example in a read-only CI job).
        pass
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=100_000)
    parser.add_argument("--chunk-size", type=int, default=2_048)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.samples <= 0 or args.chunk_size <= 0 or args.repeats <= 0:
        parser.error("samples, chunk-size, and repeats must be positive")
    print(
        json.dumps(
            _run_once(
                samples=args.samples,
                chunk_size=args.chunk_size,
                repeats=args.repeats,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
