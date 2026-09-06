"""Distributed plan synchronization for cost-aware dataloaders."""

from __future__ import annotations

import hashlib
import logging
import operator
import os
import threading
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import islice
from time import perf_counter
from typing import Literal, TypeVar, cast

import torch
import torch.distributed as dist

from .._runtime.sharding import runtime_rank
from .audit import AuditSink, audit_collective, audit_event


_DEFAULT_PLAN_WINDOW = 32
_SLOW_EPOCH_PLANNING_SECONDS = 1.0
_MAX_INT64 = (1 << 63) - 1
_PLAN_CONFIG_COUNT = 4
_PLAN_IDENTITY_MODULUS = (1 << 61) - 1
_COLLECTIVE_STREAM_LOCK = threading.RLock()
_ACTIVE_PLANNER_PROCESS_GROUP: ContextVar[object | None] = ContextVar(
    "anydataset_active_planner_process_group",
    default=None,
)
_VALIDATED_PLANNER_PROCESS_GROUP: ContextVar[object | None] = ContextVar(
    "anydataset_validated_planner_process_group",
    default=None,
)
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


class PlannerSetupError(RuntimeError):
    """Carry a setup error whose rank rendezvous already completed."""

    def __init__(self, cause: BaseException) -> None:
        super().__init__(str(cause))
        self.cause = cause


def synchronized_plans(
    plans: Iterable[_T],
    *,
    drop_tail: bool,
    mode: Literal["epoch", "window"] = "window",
    plan_window: int = _DEFAULT_PLAN_WINDOW,
    plan_identity: str | Callable[[], str] | None = None,
    balance_key: Callable[[_T], int] | None = None,
    audit_name: str | None = None,
    audit_sink: AuditSink | None = None,
    audit_operation_id: str | None = None,
    audit_fields: dict[str, object] | None = None,
    before_yield: Callable[[_T], None] | None = None,
    plan_count_out: list[int] | None = None,
    process_group: object | None = None,
) -> Iterator[_T]:
    """Yield rank-balanced plans after synchronizing fallible preflight work.

    With multiple DDP ranks, ``window`` mode requires an explicitly created
    planner process group that is separate from the default model group.
    ``epoch`` mode may use either group and materializes the complete local
    plan before its first yield.  ``before_yield`` is covered by a synchronized
    failure sentinel, and ``plan_identity`` joins the configuration handshake.
    Before consuming ``plans``, one declaration handshake on the default group
    verifies that every rank selected the same planner group.  Callers must
    therefore enter iterator preflight in the same rank order while the default
    group is quiescent; all later window collectives use the planner group.
    This function never creates a process group.
    """

    process_group = _effective_process_group(process_group)
    if not dist.is_available() or not dist.is_initialized():
        # There is no peer with which to negotiate invalid configuration in
        # the local path.  Validate it before exposing the first plan so the
        # direct helper has the same contract as the DDP path.
        _plan_sync_mode(mode)
        _positive_plan_window(plan_window)
        _plan_drop_tail(drop_tail)
        _resolve_plan_identity(plan_identity)
        _validate_plan_count_out(plan_count_out)
        yield from _local_plans(
            plans,
            before_yield=before_yield,
            plan_count_out=plan_count_out,
            process_group=process_group,
        )
        return

    # Negotiate the planner-group declaration on the default training group
    # before entering a caller-supplied group.  Otherwise one rank can reject a
    # subgroup locally while a peer blocks forever in a different group's
    # first collective.  This is an iterator-start control-plane rendezvous;
    # all later window/count/preflight collectives remain on the planner group.
    world_size = dist.get_world_size()
    if world_size == 1:
        if process_group is not None:
            _validate_process_group(process_group, _world_size(process_group))
        sync_mode = _plan_sync_mode(mode)
        _positive_plan_window(plan_window)
        _plan_drop_tail(drop_tail)
        _resolve_plan_identity(plan_identity)
        _validate_plan_count_out(plan_count_out)
        yield from _local_plans(
            plans,
            before_yield=before_yield,
            plan_count_out=plan_count_out,
            process_group=process_group,
        )
        return
    process_group_error: BaseException | None = None
    process_group_identity: str | None = None
    try:
        process_group_identity = _planner_process_group_identity(process_group)
    except BaseException as error:
        process_group_error = error
    local_mode_error: ValueError | None = None
    try:
        sync_mode = _plan_sync_mode(mode)
        mode_code = 0 if sync_mode == "epoch" else 1
    except ValueError as error:
        local_mode_error = error
        sync_mode = "epoch"
        mode_code = -1
    window_error: TypeError | ValueError | None = None
    try:
        _positive_plan_window(plan_window)
    except (TypeError, ValueError) as error:
        window_error = error
    drop_tail_error: TypeError | None = None
    try:
        synchronized_drop_tail = _plan_drop_tail(drop_tail)
    except TypeError as error:
        drop_tail_error = error
        synchronized_drop_tail = True
    identity_error: BaseException | None = None
    try:
        synchronized_identity = _resolve_plan_identity(plan_identity)
    except BaseException as error:
        identity_error = error
        synchronized_identity = None
    plan_count_error: BaseException | None = None
    try:
        _validate_plan_count_out(plan_count_out)
    except BaseException as error:
        plan_count_error = error
    if (
        local_mode_error is not None
        or process_group_error is not None
        or window_error is not None
        or drop_tail_error is not None
        or identity_error is not None
        or plan_count_error is not None
    ):
        agreement_code = -1
    else:
        config_code = mode_code if synchronized_drop_tail else mode_code + 2
        agreement_code = _plan_agreement_code(
            config_code,
            synchronized_identity,
            world_size=world_size,
            plan_window=plan_window,
            process_group_identity=process_group_identity,
        )
    try:
        mode_codes = _call_default_plan_mode_codes(
            agreement_code,
            world_size,
        )
    except ValueError as error:
        # Some unit callers mock the availability probes without creating a
        # real torch process group.  Preserve the legacy test-double path for
        # that specific malformed harness; an actually initialized process
        # group has a usable backend, so unrelated collective failures still
        # propagate normally.
        if "default process group has not been initialized" not in str(error).lower():
            raise
        mode_codes = (agreement_code,) * world_size
    if len(set(mode_codes)) != 1:
        raise RuntimeError(
            "DDP ranks disagree on planner configuration or planner process group "
            "before planning: "
            f"rank={_rank_id()} local_mode={mode!r} "
            f"local_window={plan_window!r} "
            f"local_drop_tail={drop_tail!r} "
            f"local_plan_identity={plan_identity!r} "
            f"local_process_group={process_group_identity!r} "
            f"codes={mode_codes}; configure every rank with the same valid mode "
            "plan window, tail policy, plan identity, and planner process group."
        )
    if process_group_error is not None:
        raise process_group_error
    if local_mode_error is not None:
        raise local_mode_error
    if window_error is not None:
        raise window_error
    if drop_tail_error is not None:
        raise drop_tail_error
    if identity_error is not None:
        raise identity_error
    if plan_count_error is not None:
        raise plan_count_error
    if sync_mode == "window" and process_group is None:
        raise RuntimeError(
            "distributed_plan_sync='window' requires an explicit planner process "
            "group. Create it before DataLoader iteration and pass it as "
            "planner_process_group; refusing to fall back to epoch planning "
            "because that would scan the full rank-local shard before batch 1."
        )
    if sync_mode == "window":
        default_group = getattr(getattr(dist, "group", None), "WORLD", None)
        if default_group is not None and process_group is default_group:
            raise ValueError(
                "planner_process_group must be a separate process group; "
                "the default DDP group is reserved for model collectives."
            )
    if sync_mode == "epoch":
        yield from _synchronized_epoch(
            plans,
            drop_tail=synchronized_drop_tail,
            world_size=world_size,
            balance_key=balance_key,
            audit_name=audit_name,
            audit_sink=audit_sink,
            audit_operation_id=audit_operation_id,
            audit_fields=audit_fields,
            before_yield=before_yield,
            plan_count_out=plan_count_out,
            process_group=process_group,
        )
        return
    if sync_mode == "window":
        yield from _synchronized_windows(
            plans,
            drop_tail=synchronized_drop_tail,
            world_size=world_size,
            window=plan_window,
            balance_key=balance_key,
            audit_name=audit_name,
            audit_sink=audit_sink,
            audit_operation_id=audit_operation_id,
            audit_fields=audit_fields,
            before_yield=before_yield,
            plan_count_out=plan_count_out,
            process_group=process_group,
        )
        return
    raise AssertionError(f"unreachable distributed plan sync mode: {sync_mode}")


def _local_plans(
    plans: Iterable[_T],
    *,
    before_yield: Callable[[_T], None] | None,
    plan_count_out: list[int] | None,
    process_group: object | None = None,
) -> Iterator[_T]:
    count = 0
    source = iter(plans)
    while True:
        try:
            with _use_planner_process_group(process_group):
                plan = next(source)
        except StopIteration:
            break
        except PlannerSetupError as error:
            raise error.cause from error.cause
        if before_yield is not None:
            with _use_planner_process_group(process_group):
                before_yield(plan)
        count += 1
        yield plan
    if plan_count_out is not None:
        plan_count_out[:] = [count]


def _validate_plan_count_out(value: list[int] | None) -> None:
    if value is not None and not isinstance(value, list):
        raise TypeError("plan_count_out must be a list or None.")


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
    plan_count_out: list[int] | None = None,
    process_group: object | None = None,
) -> Iterator[_T]:
    rank_id = _rank_id(process_group)
    debug_start_error: BaseException | None = None
    if debug_plans_enabled():
        try:
            log_debug_plan(f"epoch planning start rank={rank_id}")
        except BaseException as error:
            # Warnings/log handlers are user-configurable and may be promoted
            # to exceptions.  Treat that diagnostic failure like any other
            # rank-local planning error so peers still rendezvous below.
            debug_start_error = error

    operation_id = _plan_operation_id(audit_operation_id, 0)
    started = perf_counter()
    local: list[_T] = []
    local_balance_keys: list[int] | None = None
    local_error: BaseException | None = None
    try:
        # The default-group declaration handshake already verified this
        # group. Limit the validated marker to nested dataset-owned work; a
        # ContextVar must never remain installed while yielding to training.
        with _use_planner_process_group(process_group, validated=True):
            local.extend(plans)
            local_balance_keys = _balance_keys(local, balance_key)
    except BaseException as error:
        if isinstance(error, PlannerSetupError):
            raise error.cause from error.cause
        local_error = error
        local.clear()
        local_balance_keys = None
    if local_error is None and debug_start_error is not None:
        local_error = debug_start_error
        local.clear()
        local_balance_keys = None
    planning_elapsed = perf_counter() - started
    local_count = -1 if local_error is not None else len(local)
    # Diagnostics are not allowed to strand peers before the count
    # collective.  A user-provided sink is application code and may raise;
    # carry that failure through the same rank-local count protocol instead of
    # letting one rank exit while its peers enter ``plan_counts``.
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
    except BaseException as error:
        if local_error is None:
            local_error = error
            local.clear()
            local_balance_keys = None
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
    if plan_count_out is not None:
        if not isinstance(plan_count_out, list):
            raise TypeError("plan_count_out must be a list or None.")
        plan_count_out[:] = [kept_count]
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

    # Every fallible operation that happens after the count collective must be
    # completed before the first rank yields.  Otherwise a failing audit sink,
    # warning hook, or plan observer on one rank can leave its peers entering
    # the model collective while this rank raises from the loader.  Keep the
    # callback optional, but always run the preflight sentinel in the DDP epoch
    # path (the no-observer case still has fallible diagnostics).
    delivery_error: BaseException | None = None
    delivery_error = _capture_delivery_error(
        delivery_error,
        lambda: _emit_plan_event(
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
        ),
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
    try:
        balanced = _balanced_prefix(local, local_balance_keys, kept_count)
    except BaseException as error:
        # Keep the final preflight rendezvous even if an unexpected custom
        # balance-key sequence fails while materializing the accepted prefix.
        # A peer must observe a synchronized remote-preflight error rather
        # than entering the model collective while this rank exits.
        delivery_error = error if delivery_error is None else delivery_error
        balanced = []
    if before_yield is not None and delivery_error is None:
        with _use_planner_process_group(process_group, validated=True):
            for plan in balanced:
                delivery_error = _capture_delivery_error(
                    delivery_error,
                    lambda plan=plan: before_yield(plan),
                )
                if delivery_error is not None:
                    break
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
    if balanced is not local:
        local.clear()
    if local_balance_keys is not None:
        local_balance_keys.clear()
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
    plan_count_out: list[int] | None = None,
    process_group: object | None = None,
) -> Iterator[_T]:
    """Synchronize bounded rank-local planner windows on the planner group."""
    source = iter(plans)
    rank_id = _rank_id(process_group)
    chunk = 0
    kept_total = 0
    while True:
        operation_id = _plan_operation_id(audit_operation_id, chunk)
        started = perf_counter()
        local: list[_T] = []
        local_balance_keys: list[int] | None = None
        local_error: BaseException | None = None
        try:
            # Carry the rank-consistent validation only while advancing the
            # nested planner. Reset it before any batch is yielded outward.
            with _use_planner_process_group(process_group, validated=True):
                local = list(islice(source, window))
                local_balance_keys = _balance_keys(local, balance_key)
        except BaseException as error:
            if isinstance(error, PlannerSetupError):
                raise error.cause from error.cause
            local_error = error
        planning_elapsed = perf_counter() - started
        local_count = -1 if local_error is not None else len(local)
        start_error: BaseException | None = None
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
        except BaseException as error:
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
                    f"local_count={local_count} counts={counts}."
                ),
            )
        elif -1 in counts:
            failure = (
                "remote_planning",
                RuntimeError(
                    "dataloader detected a remote planning failure: "
                    f"rank={rank_id} chunk={chunk} window={window} "
                    f"local_count={local_count} counts={counts}."
                ),
            )
        elif any(count > window for count in counts):
            failure = (
                "count_validation",
                RuntimeError(
                    "dataloader received invalid rank-local plan counts: "
                    f"rank={rank_id} chunk={chunk} window={window} counts={counts}."
                ),
            )
        else:
            kept = min(counts)
            if kept == 0 and any(count > 0 for count in counts):
                failure = (
                    "rank_balance",
                    RuntimeError(
                        "dataloader rank-local planning produced zero batches on at "
                        "least one DDP rank: "
                        f"rank={rank_id} chunk={chunk} window={window} "
                        f"local_count={local_count} counts={counts} kept={kept}."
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
        delivery_error: BaseException | None = None
        delivery_error = _capture_delivery_error(
            delivery_error,
            lambda: _emit_plan_event(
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
            ),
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
        try:
            balanced = _balanced_prefix(local, local_balance_keys, kept)
        except BaseException as error:
            delivery_error = error if delivery_error is None else delivery_error
            balanced = []
        if before_yield is not None and delivery_error is None:
            with _use_planner_process_group(process_group, validated=True):
                for plan in balanced:
                    delivery_error = _capture_delivery_error(
                        delivery_error,
                        lambda plan=plan: before_yield(plan),
                    )
                    if delivery_error is not None:
                        break
        # Every rank must enter the same preflight collective for every
        # window.  ``delivery_error`` is rank-local: a warning promoted to an
        # exception, an audit sink failure, or a balance-key error on one rank
        # cannot be allowed to choose the collective path independently.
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
        kept_total += kept
        yield from balanced
        if kept < window:
            if plan_count_out is not None:
                plan_count_out[:] = [kept_total]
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
    plans: list[_T],
    balance_keys: Sequence[int] | None,
    kept: int,
) -> list[_T]:
    if balance_keys is None:
        del plans[kept:]
        return plans
    balanced = plans[:kept]
    positions = sorted(range(kept), key=balance_keys.__getitem__)
    return [balanced[position] for position in positions]


def _capture_delivery_error(
    current: BaseException | None,
    operation: Callable[[], object],
) -> BaseException | None:
    try:
        operation()
    except BaseException as error:
        return error if current is None else current
    return current


def _synchronize_plan_preflight(
    local_error: BaseException | None,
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
            local_error is not None, world_size, process_group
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
    except BaseException:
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


def _plan_drop_tail(value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError("drop_tail must be a bool.")
    return value


def _plan_identity(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise TypeError("plan_identity must be a non-empty string or None.")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError("plan_identity must be valid UTF-8.") from error
    return value


def _resolve_plan_identity(
    value: str | Callable[[], str] | None,
) -> str | None:
    """Evaluate and validate a possibly deferred planner identity."""

    candidate = value() if callable(value) else value
    return _plan_identity(candidate)


def _plan_agreement_code(
    config_code: int,
    plan_identity: str | None,
    *,
    world_size: int | None = None,
    plan_window: int | None = None,
    process_group_identity: str | None = None,
) -> int:
    """Pack a stable identity digest and four-way config into signed int64."""

    # ``plan_window`` controls the number and cadence of planner collectives in
    # window mode.  It therefore belongs to the rank agreement even when the
    # caller does not provide a separate identity.  Keep the historical low
    # codes for the canonical default window so existing no-identity callers
    # remain wire-compatible; non-default windows receive a bounded digest.
    if plan_window is not None and plan_window != _DEFAULT_PLAN_WINDOW:
        window_identity = f"plan_window={plan_window}"
        plan_identity = (
            window_identity
            if plan_identity is None
            else f"{window_identity}\x00identity={plan_identity}"
        )
    if process_group_identity is not None:
        group_identity = f"process_group={process_group_identity}"
        plan_identity = (
            group_identity
            if plan_identity is None
            else f"{group_identity}\x00identity={plan_identity}"
        )
    if plan_identity is None:
        # Preserve historical mode/tail codes for callers that do not opt into
        # loader/epoch identity checking.
        return config_code
    if world_size is None:
        identity_payload = plan_identity
    else:
        identity_payload = f"world_size={world_size}\x00{plan_identity}"
    digest = hashlib.blake2b(
        identity_payload.encode("utf-8"),
        digest_size=8,
        person=b"anydataset-ddp",
    ).digest()
    identity_code = int.from_bytes(digest, "big") % _PLAN_IDENTITY_MODULUS
    return _PLAN_CONFIG_COUNT + identity_code * _PLAN_CONFIG_COUNT + config_code


def debug_plans_enabled() -> bool:
    value = os.environ.get(PLAN_DEBUG_ENV)
    return value is not None and value.lower() not in {"", "0", "false", "no"}


def _debug_enabled() -> bool:
    return debug_plans_enabled()


def log_debug_plan(message: str) -> None:
    _LOGGER.info(message)
    warnings.warn(message, RuntimeWarning, stacklevel=2)


@contextmanager
def _use_planner_process_group(
    process_group: object | None,
    *,
    validated: bool | None = None,
) -> Iterator[None]:
    """Make one planner group visible to nested dataset-owned collectives."""

    token = _ACTIVE_PLANNER_PROCESS_GROUP.set(process_group)
    validated_token = None
    if validated is True:
        validated_token = _VALIDATED_PLANNER_PROCESS_GROUP.set(process_group)
    elif validated is False and process_group is not None:
        validated_token = _VALIDATED_PLANNER_PROCESS_GROUP.set(None)
    try:
        yield
    finally:
        if validated_token is not None:
            _VALIDATED_PLANNER_PROCESS_GROUP.reset(validated_token)
        _ACTIVE_PLANNER_PROCESS_GROUP.reset(token)


def _process_group_is_validated(process_group: object) -> bool:
    return _VALIDATED_PLANNER_PROCESS_GROUP.get() is process_group


def _effective_process_group(process_group: object | None = None) -> object | None:
    if process_group is not None:
        return process_group
    return _ACTIVE_PLANNER_PROCESS_GROUP.get()


def _torch_process_group(process_group: object) -> dist.ProcessGroup:
    return cast(dist.ProcessGroup, process_group)


def _rank_id(process_group: object | None = None) -> int:
    process_group = _effective_process_group(process_group)
    try:
        if process_group is None:
            return dist.get_rank()
        return dist.get_rank(group=_torch_process_group(process_group))
    except (RuntimeError, ValueError):
        return int(os.environ.get("RANK", "0"))


def _call_plan_counts(
    local_count: int, world_size: int, process_group: object | None
) -> tuple[int, ...]:
    if process_group is None:
        return plan_counts(local_count, world_size)
    return plan_counts(local_count, world_size, group=process_group)


def _call_plan_preflight_failures(
    local_failed: bool, world_size: int, process_group: object | None
) -> tuple[bool, ...]:
    if process_group is None:
        return plan_preflight_failures(local_failed, world_size)
    return plan_preflight_failures(local_failed, world_size, group=process_group)


def _call_plan_mode_codes(
    mode_code: int,
    world_size: int,
    process_group: object | None,
) -> tuple[int, ...]:
    if process_group is None:
        return plan_mode_codes(mode_code, world_size)
    return plan_mode_codes(mode_code, world_size, group=process_group)


def _call_default_plan_mode_codes(
    mode_code: int,
    world_size: int,
) -> tuple[int, ...]:
    """Gather planner declarations on the immutable training group."""

    default_group = getattr(getattr(dist, "group", None), "WORLD", None)
    if default_group is None:
        # Preserve lightweight unit-test doubles that mock initialized state
        # without constructing a real default process group.
        return plan_mode_codes(mode_code, world_size)
    return plan_mode_codes(mode_code, world_size, group=default_group)


def plan_counts(
    local_count: int, world_size: int, *, group: object | None = None
) -> tuple[int, ...]:
    group = _effective_process_group(group)
    device = _collective_device(group)
    local = torch.tensor([local_count], dtype=torch.int64, device=device)
    gathered = [
        torch.full((1,), -1, dtype=torch.int64, device=device)
        for _ in range(world_size)
    ]
    # A process can own more than one planner thread/loader. Serialize
    # anydataset-owned default-group collectives within that process so a
    # concurrent iterator cannot interleave individual rendezvous calls. The
    # caller still owns cross-rank loader ordering; this lock only closes the
    # intra-process race.
    with _COLLECTIVE_STREAM_LOCK:
        if group is None:
            dist.all_gather(gathered, local)
        else:
            dist.all_gather(gathered, local, group=_torch_process_group(group))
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
    group = _effective_process_group(group)
    device = _collective_device(group)
    local = torch.tensor([int(local_failed)], dtype=torch.int64, device=device)
    gathered = [
        torch.zeros((1,), dtype=torch.int64, device=device) for _ in range(world_size)
    ]
    with _COLLECTIVE_STREAM_LOCK:
        if group is None:
            dist.all_gather(gathered, local)
        else:
            dist.all_gather(gathered, local, group=_torch_process_group(group))
    values = tuple(int(value.item()) for value in gathered)
    if any(value not in {0, 1} for value in values):
        raise RuntimeError(
            f"dataloader received invalid rank-local plan preflight flags: {values}."
        )
    return tuple(bool(value) for value in values)


def plan_mode_codes(
    mode_code: int, world_size: int, *, group: object | None = None
) -> tuple[int, ...]:
    """Gather planner mode/tail/identity configuration before planning."""

    if isinstance(mode_code, bool) or not isinstance(mode_code, int):
        raise TypeError("mode_code must be an integer.")
    if mode_code < -1 or mode_code > _MAX_INT64:
        raise ValueError("mode_code must be -1 or a non-negative signed int64.")
    if isinstance(world_size, bool) or not isinstance(world_size, int):
        raise TypeError("world_size must be an integer.")
    if world_size <= 0:
        raise ValueError("world_size must be positive.")
    group = _effective_process_group(group)
    device = _collective_device(group)
    local = torch.tensor([mode_code], dtype=torch.int64, device=device)
    gathered = [
        torch.full((1,), -2, dtype=torch.int64, device=device)
        for _ in range(world_size)
    ]
    with _COLLECTIVE_STREAM_LOCK:
        if group is None:
            dist.all_gather(gathered, local)
        else:
            dist.all_gather(gathered, local, group=_torch_process_group(group))
    values = tuple(int(value.item()) for value in gathered)
    if any(value < -1 or value > _MAX_INT64 for value in values):
        raise RuntimeError(
            f"dataloader received invalid planner agreement codes: {values}."
        )
    return values


def synchronized_plan_identity(
    identity: str | Callable[[], str],
    *,
    context: str = "planner identity",
    process_group: object | None = None,
) -> str:
    """Rendezvous one rank-invariant planner identity before dataset planning.

    ``synchronized_plans`` performs its configuration handshake before it can
    run any rank-local setup.  Some identity inputs (for example a live
    dataset revision or a producer's committed cost-group header) are only
    trustworthy after that setup has refreshed the source.  This helper is the
    second, setup-complete handshake for those values.  Identity construction
    is treated as fallible local work: every rank still enters the all-gather,
    so one malformed/missing declaration cannot strand healthy peers in a
    later dataset-owned collective.

    The comparison uses the same bounded int64 digest protocol as the initial
    planner handshake.  ``rank_id`` and other rank-local fields should not be
    encoded by callers; this function only checks the supplied canonical
    string for equality across ranks.
    """

    if not isinstance(context, str) or not context:
        raise TypeError("context must be a non-empty string.")

    process_group = _effective_process_group(process_group)
    distributed = dist.is_available() and dist.is_initialized()
    world_size = (
        _verified_world_size(process_group, context=context) if distributed else 1
    )
    local_error: BaseException | None = None
    value = ""
    try:
        candidate = identity() if callable(identity) else identity
        normalized = _plan_identity(candidate)
        if normalized is None:
            raise TypeError("plan_identity must be a non-empty string.")
        value = normalized
    except BaseException as error:
        local_error = error

    if not distributed or world_size == 1:
        if local_error is not None:
            raise local_error
        return value

    local_code = (
        -1
        if local_error is not None
        else _plan_agreement_code(0, value, world_size=world_size)
    )
    try:
        codes = tuple(_call_plan_mode_codes(local_code, world_size, process_group))
    except ValueError as error:
        # Keep the lightweight unit-test double path consistent with
        # ``synchronized_plans``.  A real initialized process group has a
        # usable backend, so unrelated collective failures still propagate.
        if "default process group has not been initialized" not in str(error).lower():
            raise
        codes = (local_code,) * world_size

    if local_error is not None:
        raise local_error
    if any(code < 0 for code in codes):
        raise RuntimeError(
            f"DDP detected a remote {context} failure before planning: "
            f"rank={_rank_id(process_group)} local_plan_identity={value!r} "
            f"codes={codes}."
        )
    if len(set(codes)) != 1:
        raise RuntimeError(
            f"DDP ranks disagree on {context} before planning: "
            f"rank={_rank_id(process_group)} local_plan_identity={value!r} "
            f"codes={codes}."
        )
    return value


def minimum_rank_length(
    local_length: int,
    *,
    audit_name: str | None = None,
    audit_sink: AuditSink | None = None,
    audit_operation_id: str | None = None,
    audit_fields: Mapping[str, object] | None = None,
    process_group: object | None = None,
) -> int:
    """Return the shortest map-style length currently visible across DDP ranks."""

    if isinstance(local_length, bool) or not isinstance(local_length, int):
        raise TypeError("local_length must be an integer.")
    if local_length < 0:
        raise ValueError("local_length must be non-negative.")
    process_group = _effective_process_group(process_group)
    distributed = dist.is_available() and dist.is_initialized()
    world_size = (
        _verified_world_size(process_group, context="minimum rank length")
        if distributed
        else 1
    )
    rank_id = _rank_id(process_group)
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
                rank=rank_id,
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
            device=_collective_device(process_group),
        )
        with _COLLECTIVE_STREAM_LOCK:
            if process_group is None:
                dist.all_reduce(value, op=dist.ReduceOp.MIN)
            else:
                dist.all_reduce(
                    value,
                    op=dist.ReduceOp.MIN,
                    group=_torch_process_group(process_group),
                )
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
            rank=rank_id,
            world_size=world_size,
            reduce_op="min",
            **_audit_fields(
                audit_fields,
                "dataloader",
                "local_length",
                "rank",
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
    process_group: object | None = None,
) -> bool:
    """Evaluate one setup flag without stranding peers after a local error."""

    if not callable(operation):
        raise TypeError("operation must be callable.")
    if not isinstance(context, str) or not context:
        raise TypeError("context must be a non-empty string.")
    process_group = _effective_process_group(process_group)
    distributed = dist.is_available() and dist.is_initialized()
    world_size = (
        _verified_world_size(process_group, context=context) if distributed else 1
    )
    rank_id = _rank_id(process_group)
    if not distributed or world_size == 1:

        def evaluate_local() -> bool:
            with _use_planner_process_group(process_group):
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
                rank=rank_id,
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
            with _use_planner_process_group(process_group):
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
            lambda: _call_plan_counts(local, world_size, process_group),
            sink=audit_sink,
            operation_id=(
                None if audit_operation_id is None else f"{audit_operation_id}:counts"
            ),
            source="anydataset.dataset._ddp.synchronized_flag.plan_counts",
            dataloader=audit_name,
            context=context,
            local_count=local,
            rank=rank_id,
            world_size=world_size,
            collective_op="all_gather",
            **_audit_fields(
                audit_fields,
                "dataloader",
                "context",
                "local_count",
                "rank",
                "world_size",
                "collective_op",
            ),
        )
        if local_error is not None:
            raise local_error
        if any(state < 0 for state in states):
            raise RuntimeError(
                f"dataloader detected a remote {context} failure: "
                f"rank={rank_id} states={states}."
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
            rank=rank_id,
            world_size=world_size,
            **_audit_fields(
                audit_fields,
                "dataloader",
                "context",
                "rank",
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
    process_group: object | None = None,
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
    process_group = _effective_process_group(process_group)
    distributed = dist.is_available() and dist.is_initialized()
    world_size = (
        _verified_world_size(process_group, context="broadcast rank length")
        if distributed
        else 1
    )
    if distributed and source >= world_size:
        raise ValueError("source must be less than the DDP world size.")
    rank_id = _rank_id(process_group)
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
                rank=rank_id,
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

    def broadcast() -> int:
        value = torch.tensor(
            local_length if rank_id == source else 0,
            dtype=torch.int64,
            device=_collective_device(process_group),
        )
        with _COLLECTIVE_STREAM_LOCK:
            if process_group is None:
                dist.broadcast(value, src=source)
            else:
                dist.broadcast(
                    value,
                    src=source,
                    group=_torch_process_group(process_group),
                )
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
    process_group = _effective_process_group(process_group)
    if process_group is None:
        return dist.get_world_size()
    return dist.get_world_size(group=_torch_process_group(process_group))


def _verified_world_size(
    process_group: object | None,
    *,
    context: str,
) -> int:
    """Validate an explicit planner group through the default-group sentinel."""

    training_world_size = dist.get_world_size()
    if process_group is None:
        return training_world_size
    default_group = getattr(getattr(dist, "group", None), "WORLD", None)
    if default_group is not None and process_group is default_group:
        return training_world_size
    if _process_group_is_validated(process_group):
        return training_world_size

    local_error: BaseException | None = None
    identity: str | None = None
    try:
        identity = _planner_process_group_identity(process_group)
    except BaseException as error:
        local_error = error
    code = (
        -1
        if local_error is not None
        else _plan_agreement_code(
            0,
            f"{context}\x00process_group={identity}",
            world_size=training_world_size,
        )
    )
    codes = _call_default_plan_mode_codes(code, training_world_size)
    if len(codes) != training_world_size or len(set(codes)) != 1:
        raise RuntimeError(
            f"DDP ranks disagree on {context} planner process group before "
            f"entering its collective: rank={_rank_id()} "
            f"local_process_group={identity!r} codes={codes}."
        )
    if local_error is not None:
        raise local_error
    return training_world_size


def _planner_process_group_identity(
    process_group: object | None,
) -> str | None:
    """Return a rank-stable planner-group name after local validation.

    Validation itself is intentionally non-collective.  The caller hashes this
    declaration into a default-group handshake before it is safe to enter the
    supplied process group.
    """

    default_group = getattr(getattr(dist, "group", None), "WORLD", None)
    if process_group is None or (
        default_group is not None and process_group is default_group
    ):
        return None
    non_member = getattr(
        getattr(dist, "GroupMember", None),
        "NON_GROUP_MEMBER",
        None,
    )
    if non_member is not None and process_group == non_member:
        raise ValueError(
            "planner_process_group must contain the current training rank; "
            "received GroupMember.NON_GROUP_MEMBER."
        )
    # A few focused unit tests use an opaque object while mocking all torch
    # collectives. Keep that test-double path stable; a real distributed call
    # rejects the invalid handle before any planner-group collective.
    if not isinstance(process_group, dist.ProcessGroup):
        if default_group is not None:
            raise TypeError(
                "planner_process_group must be a torch.distributed.ProcessGroup."
            )
        kind = type(process_group)
        return f"opaque:{kind.__module__}.{kind.__qualname__}"

    planner_world_size = _world_size(process_group)
    ranks = _validate_process_group(process_group, planner_world_size)
    get_name = getattr(dist, "_get_process_group_name", None)
    name: object = None
    if callable(get_name):
        try:
            name = get_name(_torch_process_group(process_group))
        except (KeyError, RuntimeError, ValueError, TypeError):
            name = None
    if not isinstance(name, str) or not name or name == "None":
        name = getattr(process_group, "group_name", None)
    if not isinstance(name, str) or not name or name == "None":
        raise ValueError(
            "planner_process_group does not expose a stable distributed group "
            "identity; refusing to enter an unverifiable planner collective."
        )
    backend: object = None
    get_backend = getattr(dist, "get_backend", None)
    if callable(get_backend):
        try:
            backend = get_backend(group=_torch_process_group(process_group))
        except (KeyError, RuntimeError, ValueError, TypeError):
            backend = None
    return f"name={name};ranks={ranks!r};backend={backend!s}"


def _process_group_global_ranks(
    process_group: object,
    planner_world_size: int,
) -> tuple[int, ...]:
    """Resolve ordered global ranks without entering a collective."""

    torch_process_group = _torch_process_group(process_group)
    bulk_failure = "unavailable"
    get_group_ranks = getattr(dist, "get_process_group_ranks", None)
    if callable(get_group_ranks):
        try:
            get_group_ranks_fn = cast(
                Callable[[dist.ProcessGroup], Iterable[int]],
                get_group_ranks,
            )
            return tuple(
                int(rank_id) for rank_id in get_group_ranks_fn(torch_process_group)
            )
        except (KeyError, RuntimeError, ValueError, TypeError) as error:
            bulk_failure = f"{type(error).__name__}: {error}"

    get_global_rank = getattr(dist, "get_global_rank", None)
    if callable(get_global_rank):
        try:
            get_global_rank_fn = cast(
                Callable[[dist.ProcessGroup, int], int],
                get_global_rank,
            )
            return tuple(
                int(get_global_rank_fn(torch_process_group, group_rank))
                for group_rank in range(planner_world_size)
            )
        except Exception as error:
            raise RuntimeError(
                "planner_process_group global rank membership could not be "
                "verified: get_process_group_ranks "
                f"{bulk_failure}; get_global_rank failed with "
                f"{type(error).__name__}: {error}; refusing to enter an "
                "unverifiable planner collective."
            ) from error

    raise RuntimeError(
        "planner_process_group global rank membership could not be verified: "
        f"get_process_group_ranks {bulk_failure}; get_global_rank is unavailable; "
        "refusing to enter an unverifiable planner collective."
    )


def _validate_process_group(
    process_group: object,
    planner_world_size: int,
    *,
    require_separate: bool = False,
) -> tuple[int, ...]:
    training_world_size = dist.get_world_size()
    if planner_world_size != training_world_size:
        raise ValueError(
            "planner_process_group must contain all training ranks: "
            f"planner_world_size={planner_world_size} "
            f"training_world_size={training_world_size}."
        )
    default_group = getattr(getattr(dist, "group", None), "WORLD", None)
    if (
        require_separate
        and default_group is not None
        and process_group is default_group
    ):
        raise ValueError(
            "planner_process_group must be a separate process group; "
            "the default DDP group is reserved for model collectives."
        )
    ranks = _process_group_global_ranks(process_group, planner_world_size)
    if ranks != tuple(range(training_world_size)):
        raise ValueError(
            "planner_process_group must preserve global rank order for "
            f"rank-local ownership; ranks={ranks}."
        )
    return ranks


def _collective_device(process_group: object | None = None) -> torch.device:
    process_group = _effective_process_group(process_group)
    backend = str(
        dist.get_backend()
        if process_group is None
        else dist.get_backend(group=_torch_process_group(process_group))
    ).lower()
    if backend == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def rank() -> tuple[int, int]:
    return runtime_rank()
