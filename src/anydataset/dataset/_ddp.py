"""Distributed plan synchronization for cost-aware dataloaders."""

from __future__ import annotations

import logging
import os
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping
from itertools import islice
from time import perf_counter
from typing import Literal, TypeVar

import torch
import torch.distributed as dist

from .._runtime.sharding import runtime_rank
from .audit import AuditSink, audit_collective, audit_event


_DEFAULT_PLAN_WINDOW = 32
_SLOW_EPOCH_PLANNING_SECONDS = 1.0
PLAN_DEBUG_ENV = "ANYDATASET_DEBUG_DDP_PLANS"
_DEBUG_ENV = PLAN_DEBUG_ENV
_LOGGER = logging.getLogger(__name__)
_T = TypeVar("_T")
_PlanFailureStage = Literal[
    "local_planning",
    "count_collective",
    "remote_planning",
    "count_validation",
    "rank_balance",
]


def synchronized_plans(
    plans: Iterable[_T],
    *,
    drop_tail: bool,
    mode: Literal["epoch", "window"] = "epoch",
    plan_window: int = _DEFAULT_PLAN_WINDOW,
    balance_key: Callable[[_T], int] | None = None,
    audit_name: str | None = None,
    audit_sink: AuditSink | None = None,
    audit_operation_id: str | None = None,
    audit_fields: dict[str, object] | None = None,
) -> Iterator[_T]:
    if not dist.is_available() or not dist.is_initialized():
        yield from plans
        return

    sync_mode = _plan_sync_mode(mode)
    world_size = dist.get_world_size()
    if world_size == 1:
        yield from plans
        return
    window = _positive_plan_window(plan_window)
    if sync_mode == "epoch":
        yield from _synchronized_epoch(
            plans,
            drop_tail=drop_tail,
            world_size=world_size,
            balance_key=balance_key,
            audit_name=audit_name,
            audit_sink=audit_sink,
            audit_operation_id=audit_operation_id,
            audit_fields=audit_fields,
        )
        return

    yield from _synchronized_windows(
        plans,
        drop_tail=drop_tail,
        world_size=world_size,
        window=window,
        balance_key=balance_key,
        audit_name=audit_name,
        audit_sink=audit_sink,
        audit_operation_id=audit_operation_id,
        audit_fields=audit_fields,
    )


def _synchronized_epoch(
    plans: Iterable[_T],
    *,
    drop_tail: bool,
    world_size: int,
    balance_key: Callable[[_T], int] | None = None,
    audit_name: str | None = None,
    audit_sink: AuditSink | None = None,
    audit_operation_id: str | None = None,
    audit_fields: dict[str, object] | None = None,
) -> Iterator[_T]:
    rank_id = _rank_id()
    if debug_plans_enabled():
        log_debug_plan(f"epoch planning start rank={rank_id}")

    operation_id = _plan_operation_id(audit_operation_id, 0)
    started = perf_counter()
    local: list[_T] = []
    local_error: Exception | None = None
    try:
        local.extend(plans)
    except Exception as error:
        local_error = error
        local.clear()
    planning_elapsed = perf_counter() - started
    local_count = -1 if local_error is not None else len(local)
    _emit_plan_event(
        "plan_sync_start",
        sink=audit_sink,
        audit_name=audit_name,
        operation_id=operation_id,
        planner_operation_id=audit_operation_id,
        chunk=0,
        window_id="epoch",
        mode="epoch",
        window=None,
        rank=rank_id,
        world_size=world_size,
        local_count=local_count,
        planning_ms=planning_elapsed * 1000.0,
        audit_fields=audit_fields,
    )
    sync_started = perf_counter()
    try:
        counts = tuple(plan_counts(local_count, world_size))
    except BaseException as error:
        sync_elapsed = perf_counter() - sync_started
        _emit_plan_sync_error(
            error=error,
            stage="count_collective",
            sink=audit_sink,
            audit_name=audit_name,
            operation_id=operation_id,
            planner_operation_id=audit_operation_id,
            chunk=0,
            window_id="epoch",
            mode="epoch",
            window=None,
            rank=rank_id,
            world_size=world_size,
            local_count=local_count,
            counts=(),
            planning_ms=planning_elapsed * 1000.0,
            plan_sync_ms=sync_elapsed * 1000.0,
            audit_fields=audit_fields,
        )
        raise
    sync_elapsed = perf_counter() - sync_started
    failure: tuple[_PlanFailureStage, BaseException] | None = None
    kept_count = 0
    if local_error is not None:
        failure = ("local_planning", local_error)
    elif len(counts) != world_size or any(count < -1 for count in counts):
        failure = (
            "count_validation",
            RuntimeError(
                "dataloader received invalid rank-local plan counts: "
                f"rank={rank_id} local_count={local_count} counts={counts}. "
                f"Enable {PLAN_DEBUG_ENV}=1 and inspect dataset length/index groups."
            ),
        )
    elif -1 in counts:
        failure = (
            "remote_planning",
            RuntimeError(
                "dataloader detected a remote planning failure: "
                f"rank={rank_id} local_count={local_count} counts={counts}. "
                f"Enable {PLAN_DEBUG_ENV}=1 and inspect dataset planning errors."
            ),
        )
    else:
        kept_count = min(counts)
        if kept_count == 0 and any(count > 0 for count in counts):
            failure = (
                "rank_balance",
                RuntimeError(
                    "dataloader rank-local planning produced zero batches on at least "
                    "one DDP rank: "
                    f"rank={rank_id} local_count={local_count} counts={counts} "
                    f"kept={kept_count}. "
                    f"Enable {PLAN_DEBUG_ENV}=1 and inspect dataset length/index "
                    "groups."
                ),
            )
        elif any(count != kept_count for count in counts) and not drop_tail:
            failure = (
                "rank_balance",
                RuntimeError("dataloader cannot keep equal rank-local batch counts."),
            )
    if failure is not None:
        stage, error = failure
        _emit_plan_sync_error(
            error=error,
            stage=stage,
            sink=audit_sink,
            audit_name=audit_name,
            operation_id=operation_id,
            planner_operation_id=audit_operation_id,
            chunk=0,
            window_id="epoch",
            mode="epoch",
            window=None,
            rank=rank_id,
            world_size=world_size,
            local_count=local_count,
            counts=counts,
            planning_ms=planning_elapsed * 1000.0,
            plan_sync_ms=sync_elapsed * 1000.0,
            audit_fields=audit_fields,
        )
        raise error

    _emit_plan_event(
        "plan_sync_done",
        sink=audit_sink,
        audit_name=audit_name,
        operation_id=operation_id,
        planner_operation_id=audit_operation_id,
        chunk=0,
        window_id="epoch",
        mode="epoch",
        window=None,
        rank=rank_id,
        world_size=world_size,
        local_count=local_count,
        counts=counts,
        kept_count=kept_count,
        count_skew=max(counts) - min(counts),
        planning_ms=planning_elapsed * 1000.0,
        plan_sync_ms=sync_elapsed * 1000.0,
        latency_ms=sync_elapsed * 1000.0,
        status="done",
        audit_fields=audit_fields,
    )
    if planning_elapsed >= _SLOW_EPOCH_PLANNING_SECONDS:
        warnings.warn(
            "DDP epoch cost planning consumed the full rank-local plan before "
            "the first batch. Use distributed_plan_sync='window' to bound "
            "first-batch latency, after evaluating the extra collectives.",
            RuntimeWarning,
            stacklevel=3,
        )
    if any(count != kept_count for count in counts) and len(local) > kept_count:
        warnings.warn(
            "dataloader dropped rank-local final batches for equal DDP steps.",
            RuntimeWarning,
            stacklevel=2,
        )
    if debug_plans_enabled():
        log_debug_plan(
            "epoch planning completion "
            f"rank={rank_id} local_count={local_count} counts={counts} "
            f"kept={kept_count} planning_seconds={planning_elapsed:.3f} "
            f"sync_seconds={sync_elapsed:.3f}"
        )
    if kept_count == 0:
        return
    balanced = local[:kept_count]
    if balance_key is not None and world_size > 1:
        balanced.sort(key=balance_key)
    yield from balanced


def _synchronized_windows(
    plans: Iterable[_T],
    *,
    drop_tail: bool,
    world_size: int,
    window: int,
    balance_key: Callable[[_T], int] | None = None,
    audit_name: str | None = None,
    audit_sink: AuditSink | None = None,
    audit_operation_id: str | None = None,
    audit_fields: dict[str, object] | None = None,
) -> Iterator[_T]:
    source = iter(plans)
    chunk = 0
    rank_id = _rank_id()
    while True:
        if debug_plans_enabled():
            log_debug_plan(
                f"collecting rank-local plans rank={rank_id} "
                f"chunk={chunk} window={window}"
            )
        operation_id = _plan_operation_id(audit_operation_id, chunk)
        started = perf_counter()
        local_error: Exception | None = None
        try:
            local = list(islice(source, window))
        except Exception as error:
            # Every rank must still enter the count collective when one rank
            # fails during cost lookup. Otherwise healthy ranks remain blocked
            # in all_gather forever while the failing rank has already exited.
            local_error = error
            local = []
        planning_elapsed = perf_counter() - started
        local_count = -1 if local_error is not None else len(local)
        _emit_plan_event(
            "plan_sync_start",
            sink=audit_sink,
            audit_name=audit_name,
            operation_id=operation_id,
            planner_operation_id=audit_operation_id,
            chunk=chunk,
            window_id=chunk,
            mode="window",
            window=window,
            rank=rank_id,
            world_size=world_size,
            local_count=local_count,
            planning_ms=planning_elapsed * 1000.0,
            audit_fields=audit_fields,
        )
        sync_started = perf_counter()
        try:
            counts = tuple(plan_counts(local_count, world_size))
        except BaseException as error:
            sync_elapsed = perf_counter() - sync_started
            _emit_plan_sync_error(
                error=error,
                stage="count_collective",
                sink=audit_sink,
                audit_name=audit_name,
                operation_id=operation_id,
                planner_operation_id=audit_operation_id,
                chunk=chunk,
                window_id=chunk,
                mode="window",
                window=window,
                rank=rank_id,
                world_size=world_size,
                local_count=local_count,
                counts=(),
                planning_ms=planning_elapsed * 1000.0,
                plan_sync_ms=sync_elapsed * 1000.0,
                audit_fields=audit_fields,
            )
            raise
        sync_elapsed = perf_counter() - sync_started
        failure: tuple[_PlanFailureStage, BaseException] | None = None
        kept = 0
        if local_error is not None:
            failure = ("local_planning", local_error)
        elif len(counts) != world_size or any(count < -1 for count in counts):
            failure = (
                "count_validation",
                RuntimeError(
                    "dataloader received invalid rank-local plan counts: "
                    f"rank={rank_id} chunk={chunk} window={window} "
                    f"local_count={local_count} counts={counts}. "
                    f"Enable {PLAN_DEBUG_ENV}=1 and inspect dataset length/index groups."
                ),
            )
        elif -1 in counts:
            failure = (
                "remote_planning",
                RuntimeError(
                    "dataloader detected a remote planning failure: "
                    f"rank={rank_id} chunk={chunk} window={window} counts={counts}. "
                    f"Enable {PLAN_DEBUG_ENV}=1 and inspect dataset planning errors."
                ),
            )
        elif any(count > window for count in counts):
            failure = (
                "count_validation",
                RuntimeError(
                    "dataloader received invalid rank-local plan counts: "
                    f"rank={rank_id} chunk={chunk} window={window} "
                    f"local_count={local_count} counts={counts}. "
                    f"Enable {PLAN_DEBUG_ENV}=1 and inspect dataset length/index groups."
                ),
            )
        else:
            kept = min(counts)
            if chunk == 0 and kept == 0 and any(count > 0 for count in counts):
                failure = (
                    "rank_balance",
                    RuntimeError(
                        "dataloader rank-local planning produced zero batches on at "
                        "least one DDP rank: "
                        f"rank={rank_id} chunk={chunk} window={window} "
                        f"local_count={local_count} counts={counts} kept={kept}. "
                        f"Enable {PLAN_DEBUG_ENV}=1 and inspect dataset length/index "
                        "groups."
                    ),
                )
            elif any(count != kept for count in counts) and not drop_tail:
                failure = (
                    "rank_balance",
                    RuntimeError(
                        "dataloader cannot keep equal rank-local batch counts."
                    ),
                )
        if failure is not None:
            stage, error = failure
            _emit_plan_sync_error(
                error=error,
                stage=stage,
                sink=audit_sink,
                audit_name=audit_name,
                operation_id=operation_id,
                planner_operation_id=audit_operation_id,
                chunk=chunk,
                window_id=chunk,
                mode="window",
                window=window,
                rank=rank_id,
                world_size=world_size,
                local_count=local_count,
                counts=counts,
                planning_ms=planning_elapsed * 1000.0,
                plan_sync_ms=sync_elapsed * 1000.0,
                audit_fields=audit_fields,
            )
            raise error
        _emit_plan_event(
            "plan_sync_done",
            sink=audit_sink,
            audit_name=audit_name,
            operation_id=operation_id,
            planner_operation_id=audit_operation_id,
            chunk=chunk,
            window_id=chunk,
            mode="window",
            window=window,
            rank=rank_id,
            world_size=world_size,
            local_count=local_count,
            counts=counts,
            kept_count=kept,
            count_skew=max(counts) - min(counts),
            planning_ms=planning_elapsed * 1000.0,
            plan_sync_ms=sync_elapsed * 1000.0,
            latency_ms=sync_elapsed * 1000.0,
            status="done",
            audit_fields=audit_fields,
        )
        if any(count != kept for count in counts) and len(local) > kept:
            warnings.warn(
                "dataloader dropped rank-local final batches for equal DDP steps.",
                RuntimeWarning,
                stacklevel=2,
            )
        if debug_plans_enabled():
            log_debug_plan(
                "synchronized rank-local plans "
                f"rank={rank_id} chunk={chunk} window={window} "
                f"local_count={local_count} counts={counts} kept={kept} "
                f"planning_seconds={planning_elapsed:.3f} "
                f"sync_seconds={sync_elapsed:.3f}"
            )
        balanced = local[:kept]
        if balance_key is not None and world_size > 1:
            balanced.sort(key=balance_key)
        yield from balanced
        if kept < window:
            return
        chunk += 1


def _plan_operation_id(base: str | None, chunk: int) -> str:
    prefix = "planner" if base is None else base
    return f"{prefix}:chunk:{chunk}"


def _emit_plan_event(
    event: str,
    *,
    sink: AuditSink | None,
    audit_name: str | None,
    audit_fields: Mapping[str, object] | None = None,
    **fields: object,
) -> None:
    merged = dict(audit_fields or {})
    # These names are owned by the audit call/span and must not collide with
    # its explicit arguments or alter the foreground planning classification.
    merged.pop("event", None)
    merged.pop("sink", None)
    merged.update(fields)
    if audit_name is not None:
        merged.setdefault("dataloader", audit_name)
        merged.setdefault("planner", "cost_batching")
    merged["execution_scope"] = "foreground"
    merged["blocks_train_loop"] = True
    audit_event(
        event,
        sink=sink,
        **merged,
    )


def _emit_plan_sync_error(
    *,
    error: BaseException,
    stage: _PlanFailureStage,
    sink: AuditSink | None,
    audit_name: str | None,
    audit_fields: Mapping[str, object] | None = None,
    planning_ms: float,
    plan_sync_ms: float,
    **fields: object,
) -> None:
    _emit_plan_event(
        "plan_sync_error",
        sink=sink,
        audit_name=audit_name,
        audit_fields=audit_fields,
        stage=stage,
        status="error",
        planning_ms=planning_ms,
        plan_sync_ms=plan_sync_ms,
        latency_ms=plan_sync_ms,
        error_type=type(error).__name__,
        error=str(error)[:1000],
        **fields,
    )


def _plan_sync_mode(value: str) -> Literal["epoch", "window"]:
    if value == "epoch":
        return "epoch"
    if value == "window":
        return "window"
    raise ValueError("distributed plan sync mode must be 'epoch' or 'window'.")


def _positive_plan_window(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("distributed plan_window must be an integer.")
    if value <= 0:
        raise ValueError("distributed plan_window must be positive.")
    return value


def debug_plans_enabled() -> bool:
    value = os.environ.get(PLAN_DEBUG_ENV)
    return value is not None and value.lower() not in {"", "0", "false", "no"}


def _debug_enabled() -> bool:
    return debug_plans_enabled()


def log_debug_plan(message: str) -> None:
    _LOGGER.info(message)
    warnings.warn(message, RuntimeWarning, stacklevel=2)


def _rank_id() -> int:
    try:
        return dist.get_rank()
    except (RuntimeError, ValueError):
        return int(os.environ.get("RANK", "0"))


def plan_counts(local_count: int, world_size: int) -> tuple[int, ...]:
    device = _collective_device()
    local = torch.tensor([local_count], dtype=torch.int64, device=device)
    gathered = [
        torch.full((1,), -1, dtype=torch.int64, device=device)
        for _ in range(world_size)
    ]
    dist.all_gather(gathered, local)
    return tuple(int(value.item()) for value in gathered)


def minimum_rank_length(
    local_length: int,
    *,
    audit_name: str | None = None,
    audit_sink: AuditSink | None = None,
    audit_operation_id: str | None = None,
    audit_fields: Mapping[str, object] | None = None,
) -> int:
    """Return the shortest map-style length currently visible across DDP ranks."""

    if isinstance(local_length, bool) or not isinstance(local_length, int):
        raise TypeError("local_length must be an integer.")
    if local_length < 0:
        raise ValueError("local_length must be non-negative.")
    distributed = dist.is_available() and dist.is_initialized()
    world_size = dist.get_world_size() if distributed else 1
    if not distributed or world_size == 1:
        return int(
            audit_collective(
                "anydataset.minimum_rank_length",
                lambda: local_length,
                sink=audit_sink,
                operation_id=audit_operation_id,
                source="anydataset.dataset._ddp.minimum_rank_length",
                dataloader=audit_name,
                local_length=local_length,
                rank=_rank_id(),
                world_size=1,
                distributed=False,
                collective_op="local",
                **_audit_fields(
                    audit_fields,
                    "dataloader",
                    "local_length",
                    "rank",
                    "world_size",
                    "distributed",
                    "collective_op",
                ),
            )
        )
    def reduce_min() -> int:
        value = torch.tensor(
            local_length,
            dtype=torch.int64,
            device=_collective_device(),
        )
        dist.all_reduce(value, op=dist.ReduceOp.MIN)
        return int(value.item())

    return int(
        audit_collective(
            "anydataset.minimum_rank_length",
            reduce_min,
            sink=audit_sink,
            operation_id=audit_operation_id,
            source="anydataset.dataset._ddp.minimum_rank_length",
            dataloader=audit_name,
            local_length=local_length,
            world_size=dist.get_world_size(),
            reduce_op="min",
            **_audit_fields(
                audit_fields,
                "dataloader",
                "local_length",
                "world_size",
                "reduce_op",
            ),
        )
    )


def synchronized_flag(
    operation: Callable[[], bool],
    *,
    context: str,
    audit_name: str | None = None,
    audit_sink: AuditSink | None = None,
    audit_operation_id: str | None = None,
    audit_fields: Mapping[str, object] | None = None,
) -> bool:
    """Evaluate one setup flag without stranding peers after a local error."""

    if not callable(operation):
        raise TypeError("operation must be callable.")
    if not isinstance(context, str) or not context:
        raise TypeError("context must be a non-empty string.")
    distributed = dist.is_available() and dist.is_initialized()
    world_size = dist.get_world_size() if distributed else 1
    if not distributed or world_size == 1:
        def evaluate_local() -> bool:
            value = operation()
            if not isinstance(value, bool):
                raise TypeError(f"{context} operation must return a bool.")
            return value

        return bool(
            audit_collective(
                "anydataset.synchronized_flag",
                evaluate_local,
                sink=audit_sink,
                operation_id=audit_operation_id,
                source="anydataset.dataset._ddp.synchronized_flag",
                dataloader=audit_name,
                context=context,
                rank=_rank_id(),
                world_size=1,
                distributed=False,
                collective_op="local",
                **_audit_fields(
                    audit_fields,
                    "dataloader",
                    "context",
                    "rank",
                    "world_size",
                    "distributed",
                    "collective_op",
                ),
            )
        )

    def synchronize() -> bool:
        local_error: BaseException | None = None
        try:
            value = operation()
            if not isinstance(value, bool):
                raise TypeError(f"{context} operation must return a bool.")
            local = int(value)
        except BaseException as error:
            # All ranks must still enter the count collective after a local
            # readiness failure; otherwise healthy peers can wait forever.
            local_error = error
            local = -1
        states = audit_collective(
            "anydataset.plan_counts",
            lambda: plan_counts(local, world_size),
            sink=audit_sink,
            operation_id=(
                None
                if audit_operation_id is None
                else f"{audit_operation_id}:counts"
            ),
            source="anydataset.dataset._ddp.synchronized_flag.plan_counts",
            dataloader=audit_name,
            context=context,
            local_count=local,
            world_size=world_size,
            collective_op="all_gather",
            **_audit_fields(
                audit_fields,
                "dataloader",
                "context",
                "local_count",
                "world_size",
                "collective_op",
            ),
        )
        if local_error is not None:
            raise local_error
        if any(state < 0 for state in states):
            raise RuntimeError(
                f"dataloader detected a remote {context} failure: states={states}."
            )
        return all(state == 1 for state in states)

    return bool(
        audit_collective(
            "anydataset.synchronized_flag",
            synchronize,
            sink=audit_sink,
            operation_id=audit_operation_id,
            source="anydataset.dataset._ddp.synchronized_flag",
            dataloader=audit_name,
            context=context,
            world_size=world_size,
            **_audit_fields(
                audit_fields,
                "dataloader",
                "context",
                "world_size",
            ),
        )
    )


def broadcast_rank_length(
    local_length: int,
    *,
    source: int = 0,
    audit_name: str | None = None,
    audit_sink: AuditSink | None = None,
    audit_operation_id: str | None = None,
    audit_fields: Mapping[str, object] | None = None,
) -> int:
    """Broadcast one setup-time live-source prefix from the source rank.

    A growing source can expose different catalog revisions while ranks enter
    loader setup. The source rank owns the snapshot for that setup; all other
    ranks use the exact prefix it observed instead of independently choosing a
    shorter or newer revision.
    """

    if isinstance(local_length, bool) or not isinstance(local_length, int):
        raise TypeError("local_length must be an integer.")
    if local_length < 0:
        raise ValueError("local_length must be non-negative.")
    if isinstance(source, bool) or not isinstance(source, int):
        raise TypeError("source must be an integer.")
    if source < 0:
        raise ValueError("source must be non-negative.")
    distributed = dist.is_available() and dist.is_initialized()
    world_size = dist.get_world_size() if distributed else 1
    if distributed and source >= world_size:
        raise ValueError("source must be less than the DDP world size.")
    if not distributed or world_size == 1:
        return int(
            audit_collective(
                "anydataset.broadcast_rank_length",
                lambda: local_length,
                sink=audit_sink,
                operation_id=audit_operation_id,
                source="anydataset.dataset._ddp.broadcast_rank_length",
                dataloader=audit_name,
                local_length=local_length,
                source_rank=source,
                rank=_rank_id(),
                world_size=1,
                distributed=False,
                collective_op="local",
                **_audit_fields(
                    audit_fields,
                    "dataloader",
                    "local_length",
                    "source_rank",
                    "rank",
                    "world_size",
                    "distributed",
                    "collective_op",
                ),
            )
        )
    rank_id = dist.get_rank()

    def broadcast() -> int:
        value = torch.tensor(
            local_length if rank_id == source else 0,
            dtype=torch.int64,
            device=_collective_device(),
        )
        dist.broadcast(value, src=source)
        return int(value.item())

    return int(
        audit_collective(
            "anydataset.broadcast_rank_length",
            broadcast,
            sink=audit_sink,
            operation_id=audit_operation_id,
            source="anydataset.dataset._ddp.broadcast_rank_length",
            dataloader=audit_name,
            local_length=local_length,
            source_rank=source,
            rank=rank_id,
            world_size=world_size,
            **_audit_fields(
                audit_fields,
                "dataloader",
                "local_length",
                "source_rank",
                "rank",
                "world_size",
            ),
        )
    )


def _audit_fields(
    fields: Mapping[str, object] | None,
    *owned_names: str,
) -> dict[str, object]:
    """Copy caller fields while protecting collective span ownership."""

    merged = dict(fields or {})
    for name in (
        "name",
        "operation",
        "event",
        "sink",
        "collective",
        "source",
        "operation_id",
        "collective_seq",
        "execution_scope",
        "blocks_train_loop",
        "schema_version",
        "component",
        "time_ns",
        "monotonic_ns",
        "hostname",
        "run_id",
        "rank",
        "world_size",
        "node_rank",
        "local_rank",
        "local_world_size",
        "device",
        "cuda_visible_devices",
        "worker",
        "worker_count",
        "pid",
        "step_hint",
        *owned_names,
    ):
        merged.pop(name, None)
    return merged


def _collective_device() -> torch.device:
    backend = str(dist.get_backend()).lower()
    if backend == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def rank() -> tuple[int, int]:
    return runtime_rank()
