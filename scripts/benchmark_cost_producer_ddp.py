#!/usr/bin/env python3
"""Measure asynchronous rank-local cost production and warm cost-aware loading."""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import math
import random
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import torch
import torch.distributed as dist

from anydataset.dataset import (
    CostContext,
    CostIdentity,
    CostManifest,
    CostProducer,
    CostProducerPhase,
    CostReader,
    CostSpec,
    LengthBucketOrder,
    LocalShardScope,
    OrderedIndexView,
)


LOGGER = logging.getLogger(__name__)
_MAX_BATCH_MEMORY = 10**12
_AFFINE_THRESHOLD = 1_000_000


def top_level_count_collate(batch: list[Any]) -> int:
    """Keep full-loader measurement focused on fetch/plan overhead."""

    return len(batch)


def sample_cost(sample: Any) -> int:
    """Count tensor elements and text characters in a canonical sample."""

    def visit(value: Any) -> int:
        if isinstance(value, torch.Tensor):
            return max(1, int(value.numel()))
        if isinstance(value, str):
            return max(1, len(value))
        if isinstance(value, Mapping):
            return sum(visit(child) for child in value.values())
        if isinstance(value, (tuple, list)):
            return sum(visit(child) for child in value)
        views = getattr(value, "views", None)
        meta = getattr(value, "meta", None)
        if isinstance(views, Mapping) or isinstance(meta, Mapping):
            return visit(views) + visit(meta)
        return 0

    return max(1, visit(sample))


@dataclass
class Measurement:
    elapsed_s: float
    first_yield_s: float | None
    samples: int
    batches: int
    samples_per_s: float
    wait_count_delta: int = 0
    wait_seconds_delta: float = 0.0
    first_yield_request_count: int | None = None
    first_yield_wait_count: int | None = None
    first_yield_waited_miss_count: int | None = None


def args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factory", default="zhuyin.datasets.unist:UniST")
    parser.add_argument("--split", default="train")
    parser.add_argument("--prefix-count", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--planning-window", type=int, default=256)
    parser.add_argument("--distributed-plan-window", type=int, default=32)
    parser.add_argument("--consumer-delay", type=float, default=0.0)
    parser.add_argument(
        "--producer-cost-delay",
        type=float,
        default=0.0,
        help="sleep before each benchmark sample cost (negative control)",
    )
    cold_group = parser.add_mutually_exclusive_group()
    cold_group.add_argument(
        "--cold-cost-aware",
        action="store_true",
        help="make the first epoch an ordered cost-aware full loader",
    )
    cold_group.add_argument(
        "--cold-bucket",
        action="store_true",
        help=(
            "make the first epoch a cost-aware length-bucket loader; requires "
            "--length-bucket-pool-size"
        ),
    )
    parser.add_argument(
        "--length-bucket-pool-size",
        type=int,
        default=0,
        help="enable CostReader-backed length bucketing with this pool size",
    )
    parser.add_argument(
        "--length-bucket-prefetch-pools",
        type=int,
        default=1,
        help="number of length-bucket pools prefetched by the bounded executor",
    )
    parser.add_argument("--manifest-root", type=Path, default=Path("debug/cost-ddp"))
    parser.add_argument("--report-root", type=Path, default=Path("debug/cost-ddp"))
    parser.add_argument("--run-id")
    parser.add_argument("--acceptance-ratio", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--random-seed", type=int, default=101)
    parser.add_argument(
        "--warm-trials",
        type=int,
        default=1,
        help="number of warm ordered/shuffled trials to run",
    )
    parser.add_argument(
        "--warm-reverse",
        action="store_true",
        help="alternate trials starting with shuffled then ordered",
    )
    parser.add_argument("--producer-publish-batch-size", type=int, default=256)
    parser.add_argument("--producer-warn-after", type=float, default=1.0)
    parser.add_argument("--progress-interval", type=float, default=10.0)
    parser.add_argument("--ddp-timeout", type=float, default=300.0)
    parser.add_argument("--backend", default="gloo")
    return parser


def parse_args() -> argparse.Namespace:
    parser = args_parser()
    args = parser.parse_args()
    for name in (
        "prefix_count",
        "batch_size",
        "planning_window",
        "distributed_plan_window",
        "producer_publish_batch_size",
        "length_bucket_prefetch_pools",
        "warm_trials",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    for name in ("consumer_delay", "producer_cost_delay", "producer_warn_after"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be non-negative")
    if args.progress_interval <= 0:
        parser.error("--progress-interval must be positive")
    if args.length_bucket_pool_size < 0:
        parser.error("--length-bucket-pool-size must be non-negative")
    if args.cold_bucket and args.length_bucket_pool_size <= 0:
        parser.error("--cold-bucket requires --length-bucket-pool-size")
    if args.ddp_timeout <= 0:
        parser.error("--ddp-timeout must be positive")
    if not 0.0 < args.acceptance_ratio <= 1.0:
        parser.error("--acceptance-ratio must be in (0, 1]")
    return args


def rank_world() -> tuple[int, int]:
    if not dist.is_available() or not dist.is_initialized():
        return 0, 1
    return dist.get_rank(), dist.get_world_size()


def create_planner_group(backend: str) -> dist.ProcessGroup | None:
    """Create the all-rank planner group used by windowed DDP planning."""

    _, world_size = rank_world()
    if world_size <= 1:
        return None
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("planner group requires an initialized process group")
    return cast(
        dist.ProcessGroup,
        dist.new_group(
            ranks=list(range(world_size)),
            backend=backend,
        ),
    )


def barrier() -> None:
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.barrier()


def max_elapsed(value: float) -> float:
    if (
        not dist.is_available()
        or not dist.is_initialized()
        or dist.get_world_size() == 1
    ):
        return value
    tensor = torch.tensor(value, dtype=torch.float64)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return float(tensor.item())


def equal_phase_counts(label: str, result: Measurement) -> str | None:
    """Return a diagnostic when ranks would take different DDP step counts."""

    _, world_size = rank_world()
    if world_size == 1:
        return None
    values: list[tuple[int, int] | None] = [None] * world_size
    dist.all_gather_object(values, (result.samples, result.batches))
    if len(set(values)) == 1:
        return None
    return f"{label} rank counts differ: {values}"


def collective_call(label: str, function: Callable[[], Any]) -> Any:
    """Synchronize fallible setup/phase status before the next collective."""

    rank, world_size = rank_world()
    value = None
    error: str | None = None
    try:
        value = function()
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
    if world_size == 1:
        if error:
            raise RuntimeError(f"{label} failed on rank {rank}: {error}")
        return value
    gathered: list[dict[str, Any] | None] = [None] * world_size
    dist.all_gather_object(gathered, {"rank": rank, "error": error})
    errors = [item for item in gathered if item is not None and item["error"]]
    if errors:
        detail = "; ".join(f"rank {item['rank']}: {item['error']}" for item in errors)
        raise RuntimeError(f"{label} failed collectively: {detail}")
    return value


def factory_from_path(path: str) -> Callable[..., Any]:
    module_name, separator, attribute = path.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("--factory must use module:attribute syntax")
    value: Any = importlib.import_module(module_name)
    for part in attribute.split("."):
        value = getattr(value, part)
    if not callable(value):
        raise TypeError(f"dataset factory {path!r} is not callable")
    return value


def prepare_dataset(args: argparse.Namespace) -> tuple[Any, str, str | None]:
    dataset = factory_from_path(args.factory)(split=args.split)
    load = getattr(dataset, "load", None)
    if callable(load):
        loaded = load()
        if loaded is not None:
            dataset = loaded
    prepare = getattr(dataset, "prepare", None)
    if callable(prepare):
        prepared = prepare()
        if prepared is not None and not hasattr(dataset, "__len__"):
            dataset = prepared
    if not hasattr(dataset, "__len__") or not hasattr(dataset, "__getitem__"):
        raise TypeError("dataset factory did not return a map-style dataset")
    spec = getattr(dataset, "spec", None)
    revision = str(getattr(spec, "id", f"{args.factory}:{args.split}"))
    identity = getattr(dataset, "universe_id", None)
    universe_id = cast(str | None, identity() if callable(identity) else None)
    return dataset, revision, universe_id


def failure_dict(failure: Any) -> dict[str, Any] | None:
    if failure is None:
        return None
    return {
        "sample_id": failure.sample_id,
        "stage": failure.stage,
        "error_type": failure.error_type,
        "message": failure.message,
        "attempts": failure.attempts,
        "index": failure.index,
        "created_at": failure.created_at,
        "metadata": dict(failure.metadata),
    }


def status_dict(status: Any) -> dict[str, Any]:
    result: dict[str, Any] = {
        name: getattr(status, name)
        for name in (
            "total_count",
            "processed_count",
            "published_count",
            "failed_count",
            "next_position",
            "current_index",
            "current_stage",
            "queue_depth",
            "consumer_watermark",
            "consumer_coverage",
            "first_published_at",
            "started_at",
            "completed_at",
            "degraded",
            "cancel_requested",
        )
    }
    result.update(
        {
            "phase": status.phase.value,
            "published_frontier": status.published_frontier,
            "consumer_frontier": status.consumer_frontier,
            "frontier_delta": status.frontier_delta,
            "frontier_lag": status.frontier_lag,
            "last_error": failure_dict(status.last_error),
            "errors": [failure_dict(error) for error in status.errors],
            "stage_metrics": {
                name: {
                    "count": metric.count,
                    "total_seconds": metric.total_seconds,
                    "average_seconds": metric.average_seconds,
                    "last_seconds": metric.last_seconds,
                }
                for name, metric in status.stage_metrics.items()
            },
        }
    )
    if status.scope is not None:
        result["scope"] = status.scope.to_dict()
    if status.identity is not None:
        result["identity"] = status.identity.to_dict()
    return result


def reader_waits(reader: CostReader) -> tuple[int, float]:
    status = reader.status()
    return status.wait_count, status.wait_total_seconds


def reader_requests(reader: CostReader) -> dict[str, Any]:
    """Return request-time cost hit counters, excluding later probes by delta."""

    status = reader.status()
    return {
        "requests": status.request_count,
        "immediate_hits": status.immediate_hit_count,
        "waited_misses": status.waited_miss_count,
        "max_wait_seconds": status.max_wait_seconds,
        "first_wait_request": status.first_wait_request,
        "first_immediate_hit_request": status.first_immediate_hit_request,
        "wait_events": tuple(asdict(event) for event in status.wait_events),
        "wait_events_dropped": status.wait_events_dropped,
    }


def request_delta(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    first_yield_request_count: int | None = None,
    first_yield_waited_miss_count: int | None = None,
) -> dict[str, Any]:
    """Compute request telemetry for the process's first cost-reading phase."""

    before_requests = cast(int, before["requests"])
    before_immediate_hits = cast(int, before["immediate_hits"])
    before_waited_misses = cast(int, before["waited_misses"])
    if before_requests != 0:
        raise ValueError("first-pass request telemetry must start before any cost read")
    requests = cast(int, after["requests"]) - before_requests
    immediate_hits = cast(int, after["immediate_hits"]) - before_immediate_hits
    waited_misses = cast(int, after["waited_misses"]) - before_waited_misses
    max_wait_seconds = float(cast(float | int | None, after["max_wait_seconds"]) or 0.0)
    first_wait_request = cast(int | None, after["first_wait_request"])
    first_immediate_hit_request = cast(
        int | None, after.get("first_immediate_hit_request")
    )
    if first_yield_waited_miss_count is None:
        # Keep the helper's historical standalone behavior for callers that
        # do not measure a loader. The benchmark always supplies the explicit
        # first-yield boundary below.
        pre_first_yield_waited_misses = 0
        if (
            first_wait_request == 1
            and isinstance(first_immediate_hit_request, int)
            and first_immediate_hit_request > 1
        ):
            pre_first_yield_waited_misses = first_immediate_hit_request - 1
    else:
        pre_first_yield_waited_misses = (
            first_yield_waited_miss_count - before_waited_misses
        )
    pre_first_yield_waited_misses = min(
        waited_misses, max(0, pre_first_yield_waited_misses)
    )
    wait_events = [
        dict(event)
        for event in after.get("wait_events", ())
        if before_requests
        < int(event["request_number"])
        <= cast(int, after["requests"])
    ]
    return {
        "requests": requests,
        "immediate_hits": immediate_hits,
        "waited_misses": waited_misses,
        "max_wait_seconds": max_wait_seconds,
        "first_wait_request": first_wait_request,
        "first_immediate_hit_request": first_immediate_hit_request,
        "first_yield_request_count": first_yield_request_count,
        "first_yield_waited_miss_count": first_yield_waited_miss_count,
        "pre_first_yield_waited_misses": pre_first_yield_waited_misses,
        "hit_ratio": 0.0 if requests == 0 else immediate_hits / requests,
        "post_first_yield_waited_misses": (
            waited_misses - pre_first_yield_waited_misses
        ),
        "wait_events": wait_events,
        "wait_events_dropped": (
            max(0, waited_misses - len(wait_events)) if "wait_events" in after else 0
        ),
    }


def ordered_reference(loader: Any, scope: LocalShardScope) -> dict[str, Any]:
    """Capture the sequential batch-sampler index stream for cold-path validation."""

    barrier()
    started = time.perf_counter()
    batches = [tuple(int(index) for index in batch) for batch in loader.batch_sampler]
    elapsed = time.perf_counter() - started
    flattened = tuple(index for batch in batches for index in batch)
    expected = tuple(int(index) for index in scope.indexes)
    return {
        "elapsed_s": max_elapsed(elapsed),
        "batches": len(batches),
        "samples": len(flattened),
        "expected_samples": len(expected),
        "matches_scope": flattened == expected,
        "first_batch": list(batches[0]) if batches else [],
        "last_batch": list(batches[-1]) if batches else [],
    }


def permutation(length: int, seed: int):
    if length <= _AFFINE_THRESHOLD:
        values = list(range(length))
        random.Random(seed).shuffle(values)
        return iter(values)
    generator = random.Random(seed)
    start = generator.randrange(length)
    step = generator.randrange(1, length)
    while math.gcd(step, length) != 1:
        step = step % length + 1
    return ((start + offset * step) % length for offset in range(length))


def measure_loader(
    loader: Any,
    reader: CostReader | None,
    *,
    plan_only: bool,
    consumer_delay: float = 0.0,
) -> Measurement:
    before = reader_waits(reader) if reader is not None else (0, 0.0)
    barrier()
    started = time.perf_counter()
    first: float | None = None
    first_yield_request_count: int | None = None
    first_yield_wait_count: int | None = None
    first_yield_waited_miss_count: int | None = None
    samples = batches = 0
    for value in loader.batch_sampler if plan_only else loader:
        now = time.perf_counter()
        if first is None:
            first = now - started
            if reader is not None:
                first_status = reader.status()
                first_yield_request_count = first_status.request_count
                first_yield_wait_count = first_status.wait_count
                first_yield_waited_miss_count = first_status.waited_miss_count
        samples += len(value) if plan_only else int(value)
        batches += 1
        if consumer_delay:
            time.sleep(consumer_delay)
    elapsed = time.perf_counter() - started
    after = reader_waits(reader) if reader is not None else (0, 0.0)
    return Measurement(
        elapsed_s=elapsed,
        first_yield_s=first,
        samples=samples,
        batches=batches,
        samples_per_s=0.0 if elapsed <= 0 else samples / elapsed,
        wait_count_delta=after[0] - before[0],
        wait_seconds_delta=after[1] - before[1],
        first_yield_request_count=first_yield_request_count,
        first_yield_wait_count=first_yield_wait_count,
        first_yield_waited_miss_count=first_yield_waited_miss_count,
    )


def measured_collective(
    label: str,
    loader: Any,
    reader: CostReader,
    *,
    plan_only: bool,
    consumer_delay: float = 0.0,
) -> Measurement:
    result = collective_call(
        label,
        lambda: measure_loader(
            loader,
            reader,
            plan_only=plan_only,
            consumer_delay=consumer_delay,
        ),
    )
    result.elapsed_s = max_elapsed(result.elapsed_s)
    result.samples_per_s = (
        0.0 if result.elapsed_s <= 0 else result.samples / result.elapsed_s
    )
    return result


def producer_rate(status: Any, consumer_rate: float) -> dict[str, Any]:
    elapsed = None
    if status.started_at is not None and status.completed_at is not None:
        elapsed = max(0.0, status.completed_at - status.started_at)
    rows = None if elapsed is None or elapsed <= 0 else status.published_count / elapsed
    dominant = None
    if status.stage_metrics:
        dominant = max(
            status.stage_metrics.items(), key=lambda item: item[1].total_seconds
        )[0]
    warning = None
    if rows is not None and consumer_rate > 0 and rows < consumer_rate:
        warning = "producer rows/s is below cold consumer samples/s"
        warnings.warn(warning, RuntimeWarning, stacklevel=2)
    return {
        "elapsed_s": elapsed,
        "rows_per_s": rows,
        "consumer_samples_per_s": consumer_rate,
        "dominant_stage": dominant,
        "speed_warning": warning,
    }


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    if not dist.is_available() or not dist.is_initialized():
        dist.init_process_group(
            backend=args.backend,
            init_method="env://",
            timeout=timedelta(seconds=args.ddp_timeout),
        )
    rank, world_size = rank_world()
    planner_group: dist.ProcessGroup | None = None
    run_box = [args.run_id or f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:8]}"]
    if world_size > 1:
        dist.broadcast_object_list(run_box, src=0)
    run_id = str(run_box[0])
    report_dir = args.report_root / run_id
    manifest_dir = args.manifest_root / run_id

    def check_fresh_paths() -> None:
        if not args.run_id:
            return
        occupied = []
        for path in dict.fromkeys((manifest_dir, report_dir)):
            if path.exists() and any(path.iterdir()):
                occupied.append(str(path))
        if occupied:
            raise RuntimeError(
                "explicit --run-id already has artifacts; choose a new run id: "
                + ", ".join(occupied)
            )

    try:
        collective_call("fresh run path check", check_fresh_paths)
        report_dir.mkdir(parents=True, exist_ok=True)
    except BaseException:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
        raise
    report: dict[str, Any] = {
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "environment": {
            "rank": rank,
            "world_size": world_size,
            "backend": args.backend,
            "run_id": run_id,
            "planner_group": "separate_all_rank_group" if world_size > 1 else None,
        },
        "phases": {},
        "acceptance": {"passed": True, "reasons": [], "warnings": []},
    }
    producer: CostProducer | None = None
    reader: CostReader | None = None
    manifest: CostManifest | None = None
    view: OrderedIndexView | None = None
    try:
        planner_group = create_planner_group(args.backend)
        dataset, revision, universe_id = collective_call(
            "dataset preparation", lambda: prepare_dataset(args)
        )
        if world_size > 1:
            identities: list[tuple[str, str | None] | None] = [None] * world_size
            dist.all_gather_object(identities, (revision, universe_id))
            if len(set(identities)) != 1:
                raise RuntimeError(
                    f"ranks resolved different dataset identities: {identities}"
                )
        prefix = min(args.prefix_count, len(dataset))
        if prefix <= 0:
            raise ValueError("dataset has no rows in requested prefix")
        if world_size > 1:
            prefixes: list[int | None] = [None] * world_size
            dist.all_gather_object(prefixes, prefix)
            if len(set(prefixes)) != 1:
                raise RuntimeError(
                    f"ranks resolved different prefix counts: {prefixes}"
                )

        def setup() -> tuple[OrderedIndexView, LocalShardScope, CostReader]:
            nonlocal manifest, producer
            local_view = OrderedIndexView(dataset, range(prefix))
            scope = LocalShardScope.contiguous(
                len(local_view),
                rank_id=rank,
                world_size=world_size,
                dataset_revision=revision,
            )

            def producer_sample_cost(sample: Any) -> int:
                if args.producer_cost_delay:
                    time.sleep(args.producer_cost_delay)
                return sample_cost(sample)

            spec = CostSpec.from_sample(
                producer_sample_cost,
                version="unist-sample-elements-v1",
            )
            context = CostContext(
                "unist-sample-elements-v1",
                universe_id or revision,
                {"dataset_revision": revision},
            )
            identity = CostIdentity(
                signature=context.signature,
                universe_id=context.universe_id,
                rank_id=rank,
                world_size=world_size,
                dataset_revision=revision,
                sharding_version="v1",
                scope_digest=scope.digest,
                cost_fn_version=spec.version,
                metadata={"factory": args.factory, "split": args.split},
            )
            local_manifest = CostManifest(manifest_dir, identity, rank=rank)
            local_producer = CostProducer(
                local_manifest,
                spec,
                local_view.sample_id,
                scope=scope,
                identity=identity,
                sample_fn=local_view.__getitem__,
                publish_batch_size=args.producer_publish_batch_size,
                warn_after=args.producer_warn_after,
            ).start()
            manifest, producer = local_manifest, local_producer
            return local_view, scope, local_producer.reader()

        scope_setup_started = time.perf_counter()
        view, scope, reader = collective_call("scope and producer setup", setup)
        if view is None or scope is None or reader is None or producer is None:
            raise RuntimeError("scope and producer setup returned an incomplete state")
        active_view = cast(OrderedIndexView, view)
        active_scope = cast(LocalShardScope, scope)
        active_reader = cast(CostReader, reader)
        active_producer = cast(CostProducer, producer)
        length_bucket = (
            None
            if args.length_bucket_pool_size == 0
            else LengthBucketOrder(
                pool_size=args.length_bucket_pool_size,
                prefetch_pools=args.length_bucket_prefetch_pools,
            )
        )
        scope_setup_s = max_elapsed(time.perf_counter() - scope_setup_started)
        report["dataset"] = {
            "factory": args.factory,
            "split": args.split,
            "revision": revision,
            "universe_id": universe_id,
            "dataset_length": len(dataset),
            "effective_prefix": prefix,
        }
        report["scope"] = {
            "start": scope.indexes.start,
            "stop": scope.indexes.stop,
            "count": len(scope),
            "digest": scope.digest,
            "rank_id": rank,
            "world_size": world_size,
            "setup_s": scope_setup_s,
        }

        # Per-rank scope self-checks are insufficient evidence for DDP
        # ownership: two ranks could independently report a valid-looking
        # stream that overlaps or leaves a gap.  The benchmark uses the
        # canonical contiguous partition, so exchange only boundaries (not
        # the full index lists) and record the collective topology check.
        local_bounds = (
            (
                int(active_scope.indexes.start),
                int(active_scope.indexes.stop),
            )
            if isinstance(active_scope.indexes, range)
            else (
                int(active_scope.indexes[0]) if active_scope.indexes else 0,
                int(active_scope.indexes[-1]) + 1 if active_scope.indexes else 0,
            )
        )
        scope_bounds: list[tuple[int, int] | None] = [None] * world_size
        if world_size > 1:
            dist.all_gather_object(scope_bounds, local_bounds)
        else:
            scope_bounds[0] = local_bounds
        ordered_bounds = [bound for bound in scope_bounds if bound is not None]
        topology_ok = (
            len(ordered_bounds) == world_size
            and sorted(ordered_bounds) == ordered_bounds
            and ordered_bounds[0][0] == 0
            and ordered_bounds[-1][1] == prefix
            and all(
                left[1] == right[0]
                for left, right in zip(ordered_bounds, ordered_bounds[1:])
            )
        )
        report["scope_topology"] = {
            "bounds": ordered_bounds,
            "covers_prefix": topology_ok,
            "non_overlapping": topology_ok,
        }
        if not topology_ok:
            report["acceptance"]["passed"] = False
            report["acceptance"]["reasons"].append(
                f"rank-local scopes do not partition prefix: {ordered_bounds!r}"
            )

        first_pass: Measurement | None = None
        first_pass_status: Any = None
        first_pass_requests: dict[str, Any] | None = None
        if args.cold_cost_aware or args.cold_bucket:
            first_pass_samples = 0
            first_pass_batches = 0
            first_pass_matches_scope = True

            def observe_first_pass(
                indexes: Sequence[int],
                _costs: Sequence[int],
                _plan_cost: int,
                _max_batch_memory: int,
            ) -> None:
                nonlocal \
                    first_pass_batches, \
                    first_pass_matches_scope, \
                    first_pass_samples
                first_pass_batches += 1
                for index in indexes:
                    if first_pass_samples >= len(active_scope):
                        first_pass_matches_scope = False
                    elif int(index) != int(active_scope.indexes[first_pass_samples]):
                        first_pass_matches_scope = False
                    first_pass_samples += 1

            requests_before = reader_requests(active_reader)
            first_pass_label = (
                "first-pass bucket loader"
                if args.cold_bucket
                else "first-pass cost-aware loader"
            )
            first_pass_loader = collective_call(
                f"{first_pass_label} setup",
                lambda: (
                    active_view.loading("cost_aware")
                    .costs(active_reader, max_batch_memory=_MAX_BATCH_MEMORY)
                    .batching(
                        planning_window=args.planning_window,
                        distributed_plan_window=args.distributed_plan_window,
                        max_batch_samples=args.batch_size,
                        max_padding_ratio=1.0,
                        cost_aggregation="sum",
                        ordered=True,
                        shuffle=False,
                        length_bucket=length_bucket if args.cold_bucket else None,
                        distributed_plan_sync="window",
                        planner_process_group=planner_group,
                        drop_distributed_tail=False,
                        epoch=0,
                        seed=args.seed,
                        plan_observer=observe_first_pass,
                    )
                    .runtime(num_workers=0, collate_fn=top_level_count_collate)
                    .build()
                ),
            )
            first_pass = measured_collective(
                first_pass_label,
                first_pass_loader,
                active_reader,
                plan_only=False,
                consumer_delay=args.consumer_delay,
            )
            requests_after = reader_requests(active_reader)
            first_pass_status = active_producer.status()
            first_pass_matches_scope = (
                first_pass_matches_scope and first_pass_samples == len(active_scope)
            )
            first_pass_reference = {
                "batches": first_pass_batches,
                "samples": first_pass_samples,
                "expected_samples": len(active_scope),
                "matches_scope": (
                    None if args.cold_bucket else first_pass_matches_scope
                ),
                "ordering": "length_bucket" if args.cold_bucket else "canonical",
            }
            first_pass_requests = request_delta(
                requests_before,
                requests_after,
                first_yield_request_count=first_pass.first_yield_request_count,
                first_yield_waited_miss_count=(
                    first_pass.first_yield_waited_miss_count
                ),
            )
            report["phases"][
                "first_pass_bucket" if args.cold_bucket else "first_pass_cost_aware"
            ] = {
                **asdict(first_pass),
                "producer_at_epoch_end": status_dict(first_pass_status),
                "index_reference": first_pass_reference,
                "matches_scope": first_pass_reference["matches_scope"],
                "request_telemetry": first_pass_requests,
            }
            count_warning = equal_phase_counts("first-pass cost-aware", first_pass)
            if count_warning:
                report["acceptance"]["passed"] = False
                report["acceptance"]["reasons"].append(count_warning)
            if not args.cold_bucket and not first_pass_reference["matches_scope"]:
                report["acceptance"]["passed"] = False
                report["acceptance"]["reasons"].append(
                    "first-pass cost-aware shuffle=False batch index stream differs "
                    "from rank-local scope"
                )
            if int(first_pass_requests["requests"]) != len(active_scope):
                report["acceptance"]["passed"] = False
                report["acceptance"]["reasons"].append(
                    "first-pass request telemetry does not cover the rank-local scope"
                )
            if int(first_pass_requests["post_first_yield_waited_misses"]) > 0:
                warning = (
                    "producer did not remain ahead after the allowed initial "
                    "publication wait"
                )
                LOGGER.warning("rank=%s %s", rank, warning)
                report["acceptance"]["passed"] = False
                report["acceptance"]["reasons"].append(warning)
        else:
            cold_loader = collective_call(
                "cold loader setup",
                lambda: (
                    active_view.loading("sequential")
                    .batching(
                        batch_size=args.batch_size,
                        shuffle=False,
                        distributed_plan_window=args.distributed_plan_window,
                        distributed_plan_sync="window",
                        planner_process_group=planner_group,
                        drop_distributed_tail=False,
                    )
                    .runtime(num_workers=0, collate_fn=top_level_count_collate)
                    .build()
                ),
            )

            reference = collective_call(
                "cold ordered index reference",
                lambda: ordered_reference(cold_loader, active_scope),
            )
            report["phases"]["cold_ordered_reference"] = reference
            if not reference["matches_scope"]:
                report["acceptance"]["passed"] = False
                report["acceptance"]["reasons"].append(
                    "cold shuffle=False batch index stream differs from rank-local scope"
                )

            def cold_epoch() -> tuple[Measurement, Any]:
                barrier()
                start = time.perf_counter()
                first: float | None = None
                consumed = batches = 0
                last_progress = start
                for count in cold_loader:
                    now = time.perf_counter()
                    first = now - start if first is None else first
                    consumed += int(count)
                    batches += 1
                    if active_scope.indexes:
                        scope_start = (
                            active_scope.indexes.start
                            if isinstance(active_scope.indexes, range)
                            else int(active_scope.indexes[0])
                        )
                        active_reader.report_consumed(scope_start + consumed)
                    if args.consumer_delay:
                        time.sleep(args.consumer_delay)
                    if now - last_progress >= args.progress_interval:
                        status = active_producer.status()
                        print(
                            f"rank={rank} cold consumed={consumed} producer={status.processed_count}/{status.total_count} published={status.published_count}",
                            flush=True,
                        )
                        last_progress = now
                elapsed = time.perf_counter() - start
                return Measurement(
                    elapsed, first, consumed, batches, 0.0
                ), active_producer.status()

            cold, cold_status = collective_call("cold sequential epoch", cold_epoch)
            cold.elapsed_s = max_elapsed(cold.elapsed_s)
            cold.samples_per_s = (
                0.0 if cold.elapsed_s <= 0 else cold.samples / cold.elapsed_s
            )
            count_warning = equal_phase_counts("cold sequential", cold)
            if count_warning:
                report["acceptance"]["passed"] = False
                report["acceptance"]["reasons"].append(count_warning)
            report["phases"]["cold_sequential"] = {
                **asdict(cold),
                "producer_at_epoch_end": status_dict(cold_status),
            }
            if cold_status.phase is not CostProducerPhase.COMPLETED:
                LOGGER.warning(
                    "rank=%s producer incomplete at cold epoch end: %s",
                    rank,
                    cold_status.phase.value,
                )
                report["acceptance"]["passed"] = False
                report["acceptance"]["reasons"].append(
                    f"producer incomplete at cold epoch end: {cold_status.phase.value}"
                )

        if first_pass is not None:
            cold = first_pass
            cold_status = first_pass_status

        producer_error = None
        try:
            active_producer.wait()
        except BaseException as exc:
            producer_error = f"{type(exc).__name__}: {exc}"
        collective_call("producer completion", lambda: producer_error)
        final_status = active_producer.status()
        report["phases"]["producer_completion"] = {
            "status": status_dict(final_status),
            "error": producer_error,
        }
        if (
            producer_error
            or final_status.phase is not CostProducerPhase.COMPLETED
            or final_status.degraded
            or final_status.failed_count != 0
        ):
            report["acceptance"]["passed"] = False
            report["acceptance"]["reasons"].append(
                "producer did not reach strict non-degraded completion"
            )
        report["phases"]["producer_rates"] = producer_rate(
            final_status, cold.samples_per_s
        )
        speed_warning = report["phases"]["producer_rates"]["speed_warning"]
        if speed_warning:
            LOGGER.warning("rank=%s %s", rank, speed_warning)
            report["acceptance"]["warnings"].append(speed_warning)
        if (
            first_pass_requests is not None
            and int(first_pass_requests["post_first_yield_waited_misses"]) > 0
        ):
            dominant = report["phases"]["producer_rates"]["dominant_stage"]
            lag_warning = (
                "first-pass cost requests outran producer publication: "
                f"waited_misses={first_pass_requests['waited_misses']}, "
                f"dominant_stage={dominant}"
            )
            LOGGER.warning("rank=%s %s", rank, lag_warning)
            report["acceptance"]["warnings"].append(lag_warning)

        hits = misses = exceptions = 0
        messages: list[str] = []
        probe_start = time.perf_counter()
        for offset in permutation(len(active_scope.indexes), args.random_seed):
            try:
                value = active_reader.try_get(active_scope.indexes[offset])
                hits += value is not None
                misses += value is None
            except BaseException as exc:
                exceptions += 1
                if len(messages) < 8:
                    messages.append(f"{type(exc).__name__}: {exc}")
        report["phases"]["random_access_probe"] = {
            "samples": len(active_scope),
            "hits": hits,
            "misses": misses,
            "exceptions": exceptions,
            "exception_messages": messages,
            "hit_ratio": hits / len(active_scope) if active_scope else 0.0,
            "elapsed_s": max_elapsed(time.perf_counter() - probe_start),
        }
        if hits != len(active_scope) or misses or exceptions:
            report["acceptance"]["passed"] = False
            report["acceptance"]["reasons"].append(
                "random access hit ratio is below 1.0"
            )

        warm_trials: list[dict[str, Any]] = []
        for trial in range(args.warm_trials):
            reverse = args.warm_reverse and trial % 2 == 0
            sequence = (
                (("shuffled", True), ("ordered", False))
                if reverse
                else (("ordered", False), ("shuffled", True))
            )
            warm: dict[str, Any] = {}
            trial_epoch = 1 + trial * 2
            for offset, (mode, shuffle) in enumerate(sequence):
                epoch = trial_epoch + offset
                loader = collective_call(
                    f"warm trial={trial} {mode} loader setup",
                    lambda shuffle=shuffle, epoch=epoch: (
                        active_view.loading("cost_aware")
                        .costs(active_reader, max_batch_memory=_MAX_BATCH_MEMORY)
                        .batching(
                            planning_window=args.planning_window,
                            distributed_plan_window=args.distributed_plan_window,
                            max_batch_samples=args.batch_size,
                            max_padding_ratio=1.0,
                            cost_aggregation="sum",
                            ordered=True,
                            shuffle=shuffle,
                            length_bucket=length_bucket,
                            distributed_plan_sync="window",
                            planner_process_group=planner_group,
                            drop_distributed_tail=False,
                            epoch=epoch,
                            seed=args.seed,
                        )
                        .runtime(num_workers=0, collate_fn=top_level_count_collate)
                        .build()
                    ),
                )
                plan = measured_collective(
                    f"warm trial={trial} {mode} plan-only",
                    loader,
                    active_reader,
                    plan_only=True,
                )
                full = measured_collective(
                    f"warm trial={trial} {mode} full-loader",
                    loader,
                    active_reader,
                    plan_only=False,
                )
                for name, result in (("plan_only", plan), ("full_loader", full)):
                    count_warning = equal_phase_counts(
                        f"warm trial={trial} {mode} {name}", result
                    )
                    if count_warning:
                        report["acceptance"]["passed"] = False
                        report["acceptance"]["reasons"].append(count_warning)
                warm[mode] = {
                    "shuffle": shuffle,
                    "plan_only": asdict(plan),
                    "full_loader": asdict(full),
                }
                for name, result in (("plan_only", plan), ("full_loader", full)):
                    if result.wait_count_delta or result.wait_seconds_delta > 1e-9:
                        report["acceptance"]["passed"] = False
                        report["acceptance"]["reasons"].append(
                            f"warm trial={trial} {mode} {name} waited for costs"
                        )
            ratios = {}
            for name in ("plan_only", "full_loader"):
                ordered_rate = warm["ordered"][name]["samples_per_s"]
                shuffled_rate = warm["shuffled"][name]["samples_per_s"]
                ratio = None if ordered_rate <= 0 else shuffled_rate / ordered_rate
                ratios[name] = ratio
                if ratio is None or ratio < args.acceptance_ratio:
                    report["acceptance"]["passed"] = False
                    report["acceptance"]["reasons"].append(
                        f"warm trial={trial} {name} shuffled/ordered ratio "
                        f"{ratio!r} < {args.acceptance_ratio}"
                    )
            warm_trials.append(
                {
                    "trial": trial,
                    "reverse": reverse,
                    "phases": warm,
                    "throughput_ratios": ratios,
                }
            )
        report["phases"]["warm_trials"] = warm_trials
        # Preserve the original single-trial report shape for downstream tools.
        report["phases"]["warm"] = warm_trials[0]["phases"]
        report["phases"]["warm_throughput_ratios"] = warm_trials[0]["throughput_ratios"]
    except BaseException as exc:
        report["acceptance"]["passed"] = False
        report["acceptance"]["reasons"].append(f"fatal: {type(exc).__name__}: {exc}")
        LOGGER.exception("benchmark failed")
    finally:
        if producer is not None:
            try:
                producer.close(drain=True)
            except BaseException as exc:
                report["acceptance"]["passed"] = False
                report["acceptance"]["reasons"].append(f"producer close failed: {exc}")
        if reader is not None:
            try:
                reader.close()
            except BaseException as exc:
                report["acceptance"]["passed"] = False
                report["acceptance"]["reasons"].append(f"reader close failed: {exc}")
        if manifest is not None:
            try:
                manifest.close()
            except BaseException as exc:
                report["acceptance"]["passed"] = False
                report["acceptance"]["reasons"].append(f"manifest close failed: {exc}")
        if view is not None:
            try:
                view.close()
            except BaseException as exc:
                report["acceptance"]["passed"] = False
                report["acceptance"]["reasons"].append(f"dataset close failed: {exc}")
        try:
            (report_dir / f"rank-{rank}.json").write_text(
                json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
            )
        except BaseException as exc:
            report["acceptance"]["passed"] = False
            report["acceptance"]["reasons"].append(f"rank report write failed: {exc}")
        if world_size > 1 and dist.is_available() and dist.is_initialized():
            reports: list[dict[str, Any] | None] = [None] * world_size
            try:
                dist.all_gather_object(reports, report)
            except BaseException as exc:
                report["acceptance"]["passed"] = False
                report["acceptance"]["reasons"].append(
                    f"aggregate report gather failed: {exc}"
                )
            if rank == 0 and all(item is not None for item in reports):
                aggregate = {
                    "run_id": run_id,
                    "world_size": world_size,
                    "ranks": reports,
                    "accepted": all(
                        item["acceptance"]["passed"]
                        for item in reports
                        if item is not None
                    ),
                }
                try:
                    (report_dir / "aggregate.json").write_text(
                        json.dumps(aggregate, indent=2, sort_keys=True),
                        encoding="utf-8",
                    )
                except BaseException as exc:
                    LOGGER.exception("aggregate report write failed: %s", exc)
        # The planner group owns windowed planning collectives and must be
        # torn down before the default model process group.
        if planner_group is not None and dist.is_available() and dist.is_initialized():
            try:
                dist.destroy_process_group(planner_group)
            except BaseException as exc:
                report["acceptance"]["passed"] = False
                report["acceptance"]["reasons"].append(
                    f"planner process group close failed: {exc}"
                )
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
    return 0 if report["acceptance"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
