"""Distributed plan synchronization for cost-aware dataloaders."""

from __future__ import annotations

import logging
import operator
import os
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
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
    "plan_preflight",
    "remote_plan_preflight",
]


def synchronized_plans(
    plans: Iterable[_T],
    *,
    drop_tail: bool,
    mode: Literal["epoch", "window"] = "window",
    plan_window: int = _DEFAULT_PLAN_WINDOW,
    balance_key: Callable[[_T], int] | None = None,
    audit_name: str | None = None,
    audit_sink: AuditSink | None = None,
    audit_operation_id: str | None = None,
    audit_fields: dict[str, object] | None = None,
    before_yield: Callable[[_T], None] | None = None,
    process_group: object | None = None,
) -> Iterator[_T]:
    """Yield rank-balanced plans after synchronizing fallible preflight work.

    ``window`` mode requires an explicitly-created planner process group.  It
    keeps the planner collectives separate from the default model group, so a
    later window can be synchronized while the training loop is using the
    default group.  The group must be created by the training orchestrator
    before any rank enters the DataLoader; this function never calls
    ``new_group`` implicitly.  ``epoch`` mode remains available as an explicit
    conservative mode and materializes the complete local plan before yield.
    """

    if not dist.is_available() or not dist.is_initialized():
        yield from _local_plans(
            plans,
            before_yield=before_yield,
        )
        return

    sync_mode = _plan_sync_mode(mode)
    world_size = _world_size(process_group)
    if process_group is not None:
        _validate_process_group(process_group, world_size)
    if world_size == 1:
        yield from _local_plans(
            plans,
            before_yield=before_yield,
        )
        return
    _positive_plan_window(plan_window)
    if sync_mode == "window" and process_group is None:
        raise RuntimeError(
            "distributed_plan_sync='window' requires an explicit planner process "
            "group. Create it before DataLoader iteration and pass it as "
            "planner_process_group; refusing to fall back to epoch planning "
            "because that would scan the full rank-local shard before batch 1."
        )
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
            before_yield=before_yield,
            process_group=process_group,
        )
        return
    if sync_mode == "window":
        yield from _synchronized_windows(
            plans,
            drop_tail=drop_tail,
            world_size=world_size,
            window=plan_window,
            balance_key=balance_key,
            audit_name=audit_name,
            audit_sink=audit_sink,
            audit_operation_id=audit_operation_id,
            audit_fields=audit_fields,
            before_yield=before_yield,
            process_group=process_group,
        )
        return
    raise AssertionError(f"unreachable distributed plan sync mode: {sync_mode}")


def _local_plans(
    plans: Iterable[_T],
    *,
    before_yield: Callable[[_T], None] | None,
) -> Iterator[_T]:
    for plan in plans:
        if before_yield is not None:
            before_yield(plan)
        yield plan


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
    before_yield: Callable[[_T], None] | None = None,
    process_group: object | None = None,
) -> Iterator[_T]:
    rank_id = _rank_id(process_group)
    if debug_plans_enabled():
        log_debug_plan(f"epoch planning start rank={rank_id}")

    operation_id = _plan_operation_id(audit_operation_id, 0)
    started = perf_counter()
    local: list[_T] = []
    local_balance_keys: list[int] | None = None
    local_error: Exception | None = None
    try:
        local.extend(plans)
        local_balance_keys = _balance_keys(local, balance_key)
    except Exception as error:
        local_error = error
        local.clear()
        local_balance_keys = None
    planning_elapsed = perf_counter() - started
    start_error: Exception | None = None
    local_count = -1 if local_error is not None else len(local)
    try:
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
    except Exception as error:
        # A diagnostic callback is still rank-local work.  Encode its failure
        # in the same fixed count collective so healthy ranks cannot enter a
        # later collective while this rank exits early.
        start_error = error
        local_count = -1
    sync_started = perf_counter()
    try:
        counts = tuple(_call_plan_counts(local_count, world_size, process_group))
    except BaseException as error:
        sync_elapsed = perf_counter() - sync_started
        _try_emit_plan_sync_error(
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
    elif start_error is not None:
        failure = ("plan_preflight", start_error)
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
        _try_emit_plan_sync_error(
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

    delivery_error: Exception | None = None
    _try_emit_plan_event(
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
        delivery_error = _capture_delivery_error(
            delivery_error,
            lambda: warnings.warn(
                "DDP epoch cost planning consumed the full rank-local plan before "
                "the first batch. This keeps planner collectives ahead of DataLoader "
                "prefetch and model collectives; inspect cost producer throughput if "
                "the startup delay is unexpected.",
                RuntimeWarning,
                stacklevel=3,
            ),
        )
    if any(count != kept_count for count in counts) and len(local) > kept_count:
        delivery_error = _capture_delivery_error(
            delivery_error,
            lambda: warnings.warn(
                "dataloader dropped rank-local final batches for equal DDP steps.",
                RuntimeWarning,
                stacklevel=2,
            ),
        )
    if debug_plans_enabled():
        delivery_error = _capture_delivery_error(
            delivery_error,
            lambda: log_debug_plan(
                "epoch planning completion "
                f"rank={rank_id} local_count={local_count} counts={counts} "
                f"kept={kept_count} planning_seconds={planning_elapsed:.3f} "
                f"sync_seconds={sync_elapsed:.3f}"
            ),
        )
    balanced = _balanced_prefix(local, local_balance_keys, kept_count)
    for plan in balanced:
        if before_yield is not None:
            delivery_error = _capture_delivery_error(
                delivery_error,
                lambda plan=plan: before_yield(plan),
            )
    if before_yield is not None or delivery_error is not None:
        _synchronize_plan_preflight(
            delivery_error,
            world_size=world_size,
            rank_id=rank_id,
            chunk=0,
            mode="epoch",
            window=None,
            operation_id=operation_id,
            audit_name=audit_name,
            audit_sink=audit_sink,
            audit_operation_id=audit_operation_id,
            audit_fields=audit_fields,
            process_group=process_group,
        )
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
    before_yield: Callable[[_T], None] | None = None,
    process_group: object | None = None,
) -> Iterator[_T]:
    """Synchronize one bounded planner window at a time.

    The source is advanced only by ``window`` items before the first count
    collective.  This is the latency guarantee for a rank-local producer: a
    slow tail of the shard cannot delay the first batch.  Every window has a
    completion/preflight sentinel on the planner group so a callback failure
    on one rank cannot strand the others.
    """

    source = iter(plans)
    rank_id = _rank_id(process_group)
    chunk = 0
    while True:
        operation_id = _plan_operation_id(audit_operation_id, chunk)
        started = perf_counter()
        local_error: Exception | None = None
        local_balance_keys: list[int] | None = None
        try:
            local = list(islice(source, window))
            local_balance_keys = _balance_keys(local, balance_key)
        except Exception as error:
            local_error = error
            local = []
            local_balance_keys = None
        planning_elapsed = perf_counter() - started
        start_error: Exception | None = None
        local_count = -1 if local_error is not None else len(local)
        try:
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
        except Exception as error:
            # Keep the collective sequence fixed even when a rank-local audit
            # observer fails before the count rendezvous.
            start_error = error
            local_count = -1
        sync_started = perf_counter()
        try:
            counts = tuple(_call_plan_counts(local_count, world_size, process_group))
        except BaseException as error:
            sync_elapsed = perf_counter() - sync_started
            _try_emit_plan_sync_error(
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
        elif start_error is not None:
            failure = ("plan_preflight", start_error)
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
            # An entirely empty rank-local dataset is a clean end-of-stream
            # on every rank.  Only a partial first window is an imbalance:
            # letting one rank finish while another has work would otherwise
            # desynchronize the first training step.
            if kept == 0 and chunk == 0 and any(count > 0 for count in counts):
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
                    RuntimeError("dataloader cannot keep equal rank-local batch counts."),
                )
        if failure is not None:
            stage, error = failure
            _try_emit_plan_sync_error(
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

        delivery_error: Exception | None = None
        _try_emit_plan_event(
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
            delivery_error = _capture_delivery_error(
                delivery_error,
                lambda: warnings.warn(
                    "dataloader dropped rank-local final batches for equal DDP steps.",
                    RuntimeWarning,
                    stacklevel=2,
                ),
            )
        if debug_plans_enabled():
            delivery_error = _capture_delivery_error(
                delivery_error,
                lambda: log_debug_plan(
                    "synchronized rank-local plans "
                    f"rank={rank_id} chunk={chunk} window={window} "
                    f"local_count={local_count} counts={counts} kept={kept} "
                    f"planning_seconds={planning_elapsed:.3f} "
                    f"sync_seconds={sync_elapsed:.3f}"
                ),
            )

        balanced = _balanced_prefix(local, local_balance_keys, kept)
        for plan in balanced:
            if before_yield is not None:
                delivery_error = _capture_delivery_error(
                    delivery_error,
                    lambda plan=plan: before_yield(plan),
                )
        if before_yield is not None or delivery_error is not None:
            _synchronize_plan_preflight(
                delivery_error,
                world_size=world_size,
                rank_id=rank_id,
                chunk=chunk,
                mode="window",
                window=window,
                operation_id=operation_id,
                audit_name=audit_name,
                audit_sink=audit_sink,
                audit_operation_id=audit_operation_id,
                audit_fields=audit_fields,
                process_group=process_group,
            )
        yield from balanced
        if kept < window:
            return
        chunk += 1


def _balance_keys(
    plans: Sequence[_T],
    balance_key: Callable[[_T], int] | None,
) -> list[int] | None:
    if balance_key is None:
        return None
    return [operator.index(balance_key(plan)) for plan in plans]


def _balanced_prefix(
    plans: Sequence[_T],
    balance_keys: Sequence[int] | None,
    kept: int,
) -> list[_T]:
    balanced = list(plans[:kept])
    if balance_keys is None:
        return balanced
    positions = sorted(range(kept), key=balance_keys.__getitem__)
    return [balanced[position] for position in positions]


def _capture_delivery_error(
    current: Exception | None,
    operation: Callable[[], object],
) -> Exception | None:
    try:
        operation()
    except Exception as error:
        return error if current is None else current
    return current


def _try_emit_plan_event(
    event: str,
    *,
    sink: AuditSink | None,
    audit_name: str | None,
    audit_fields: Mapping[str, object] | None = None,
    **fields: object,
) -> None:
    """Emit a non-critical plan event without changing planner control flow."""

    try:
        _emit_plan_event(
            event,
            sink=sink,
            audit_name=audit_name,
            audit_fields=audit_fields,
            **fields,
        )
    except Exception:
        # Completion telemetry is best effort. A sink outage must not make one
        # rank enter a post-count sentinel while another rank proceeds to the
        # next planner window or model collective.
        _LOGGER.exception("failed to emit DDP plan event %s", event)


def _synchronize_plan_preflight(
    local_error: Exception | None,
    *,
    world_size: int,
    rank_id: int,
    chunk: int,
    mode: Literal["epoch", "window"],
    window: int | None,
    operation_id: str,
    audit_name: str | None,
    audit_sink: AuditSink | None,
    audit_operation_id: str | None,
    audit_fields: Mapping[str, object] | None,
    process_group: object | None = None,
) -> None:
    try:
        failures = _call_plan_preflight_failures(
            local_error is not None,
            world_size,
            process_group,
        )
    except BaseException as error:
        _try_emit_plan_sync_error(
            error=error,
            stage="count_collective",
            sink=audit_sink,
            audit_name=audit_name,
            operation_id=operation_id,
            planner_operation_id=audit_operation_id,
            chunk=chunk,
            window_id="epoch" if mode == "epoch" else chunk,
            mode=mode,
            window=window,
            rank=rank_id,
            world_size=world_size,
            local_count=-1 if local_error is not None else 0,
            counts=(),
            planning_ms=0.0,
            plan_sync_ms=0.0,
            audit_fields=audit_fields,
        )
        raise
    invalid = len(failures) != world_size
    if invalid:
        error = RuntimeError(
            "dataloader received invalid rank-local plan preflight statuses: "
            f"rank={rank_id} chunk={chunk} failures={failures}."
        )
        _try_emit_plan_sync_error(
            error=error,
            stage="count_validation",
            sink=audit_sink,
            audit_name=audit_name,
            operation_id=operation_id,
            planner_operation_id=audit_operation_id,
            chunk=chunk,
            window_id="epoch" if mode == "epoch" else chunk,
            mode=mode,
            window=window,
            rank=rank_id,
            world_size=world_size,
            local_count=-1 if local_error is not None else 0,
            counts=failures,
            planning_ms=0.0,
            plan_sync_ms=0.0,
            audit_fields=audit_fields,
        )
        raise error
    if local_error is not None:
        _try_emit_plan_sync_error(
            error=local_error,
            stage="plan_preflight",
            sink=audit_sink,
            audit_name=audit_name,
            operation_id=operation_id,
            planner_operation_id=audit_operation_id,
            chunk=chunk,
            window_id="epoch" if mode == "epoch" else chunk,
            mode=mode,
            window=window,
            rank=rank_id,
            world_size=world_size,
            local_count=-1,
            counts=failures,
            planning_ms=0.0,
            plan_sync_ms=0.0,
            audit_fields=audit_fields,
        )
        raise local_error
    if any(failures):
        error = RuntimeError(
            "dataloader detected a remote accepted-plan preflight failure: "
            f"rank={rank_id} chunk={chunk} failures={failures}. "
            "Inspect the failing rank's plan observer, warning, and audit logs."
        )
        _try_emit_plan_sync_error(
            error=error,
            stage="remote_plan_preflight",
            sink=audit_sink,
            audit_name=audit_name,
            operation_id=operation_id,
            planner_operation_id=audit_operation_id,
            chunk=chunk,
            window_id="epoch" if mode == "epoch" else chunk,
            mode=mode,
            window=window,
            rank=rank_id,
            world_size=world_size,
            local_count=0,
            counts=failures,
            planning_ms=0.0,
            plan_sync_ms=0.0,
            audit_fields=audit_fields,
        )
        raise error


def _try_emit_plan_sync_error(**fields: object) -> None:
    try:
        _emit_plan_sync_error(**fields)  # type: ignore[arg-type]
    except Exception:
        # The synchronized failure is authoritative; a broken diagnostic sink
        # must not replace it on only one rank after the sentinel completed.
        return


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


def _rank_id(process_group: object | None = None) -> int:
    try:
        if process_group is None:
            return dist.get_rank()
        return dist.get_rank(group=process_group)
    except (RuntimeError, ValueError):
        return int(os.environ.get("RANK", "0"))


def _call_plan_counts(
    local_count: int,
    world_size: int,
    process_group: object | None,
) -> tuple[int, ...]:
    if process_group is None:
        return plan_counts(local_count, world_size)
    return plan_counts(local_count, world_size, group=process_group)


def _call_plan_preflight_failures(
    local_failed: bool,
    world_size: int,
    process_group: object | None,
) -> tuple[bool, ...]:
    if process_group is None:
        return plan_preflight_failures(local_failed, world_size)
    return plan_preflight_failures(local_failed, world_size, group=process_group)


def plan_counts(
    local_count: int,
    world_size: int,
    *,
    group: object | None = None,
) -> tuple[int, ...]:
    device = _collective_device(group)
    local = torch.tensor([local_count], dtype=torch.int64, device=device)
    gathered = [
        torch.full((1,), -1, dtype=torch.int64, device=device)
        for _ in range(world_size)
    ]
    if group is None:
        dist.all_gather(gathered, local)
    else:
        dist.all_gather(gathered, local, group=group)
    return tuple(int(value.item()) for value in gathered)


def plan_preflight_failures(
    local_failed: bool,
    world_size: int,
    *,
    group: object | None = None,
) -> tuple[bool, ...]:
    """Gather accepted-plan preflight failures before the first DDP yield."""

    if not isinstance(local_failed, bool):
        raise TypeError("local_failed must be a bool.")
    if isinstance(world_size, bool) or not isinstance(world_size, int):
        raise TypeError("world_size must be an integer.")
    if world_size <= 0:
        raise ValueError("world_size must be positive.")
    device = _collective_device(group)
    local = torch.tensor([int(local_failed)], dtype=torch.int64, device=device)
    gathered = [
        torch.zeros((1,), dtype=torch.int64, device=device)
        for _ in range(world_size)
    ]
    if group is None:
        dist.all_gather(gathered, local)
    else:
        dist.all_gather(gathered, local, group=group)
    values = tuple(int(value.item()) for value in gathered)
    if any(value not in {0, 1} for value in values):
        raise RuntimeError(
            "dataloader received invalid rank-local plan preflight flags: "
            f"{values}."
        )
    return tuple(bool(value) for value in values)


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


def _world_size(process_group: object | None = None) -> int:
    if process_group is None:
        return dist.get_world_size()
    return dist.get_world_size(group=process_group)


def _validate_process_group(process_group: object, planner_world_size: int) -> None:
    """Reject a planner subgroup that cannot preserve training ownership.

    Cost plans are rank-local and the ownership/sharding rank is the training
    rank.  A subgroup would therefore silently compare different ownership
    sets.  The orchestrator must create a separate group containing the same
    ranks as the training group, in the same rank order.
    """

    world_size = dist.get_world_size()
    if planner_world_size != world_size:
        raise ValueError(
            "planner_process_group must contain all training ranks: "
            f"planner_world_size={planner_world_size} training_world_size={world_size}."
        )
    get_group_ranks = getattr(dist, "get_process_group_ranks", None)
    if get_group_ranks is not None:
        try:
            ranks = tuple(int(rank_id) for rank_id in get_group_ranks(process_group))
        except (KeyError, RuntimeError, ValueError, TypeError):
            ranks = ()
        if ranks and ranks != tuple(range(world_size)):
            raise ValueError(
                "planner_process_group must preserve global rank order for "
                f"rank-local ownership; ranks={ranks}."
            )
    default_group = getattr(getattr(dist, "group", None), "WORLD", None)
    if default_group is not None and process_group is default_group:
        raise ValueError(
            "planner_process_group must be a separate process group; "
            "the default DDP group is reserved for model collectives."
        )


def _collective_device(process_group: object | None = None) -> torch.device:
    if process_group is None:
        backend = str(dist.get_backend()).lower()
    else:
        backend = str(dist.get_backend(group=process_group)).lower()
    if backend == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def rank() -> tuple[int, int]:
    return runtime_rank()
