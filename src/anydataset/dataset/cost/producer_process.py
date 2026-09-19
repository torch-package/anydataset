"""Implementation helpers for the standalone cost-producer command.

The command constructs the manifest and producer only inside its own process;
training imports the detached reader APIs and never owns this lifecycle.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Callable, Mapping

from ..._io.locking import FileLease
from ._cost_limits import (
    _DEFAULT_FAILURE_DETAIL_LIMIT,
    _DEFAULT_PUBLISH_BATCH_SIZE,
    _DEFAULT_PUBLISH_INTERVAL_SECONDS,
    _DEFAULT_WAIT_TIMEOUT,
    _PRODUCER_QUEUE_POLL_SECONDS,
    _bounded_error_message,
    _bounded_error_type_name,
    _finite_non_negative_float,
    _load_bounded_json,
)
from ._core import CostProducer
from .manifest import CostManifest
from .types import (
    CostContext,
    CostIdentity,
    CostProducerCancelled,
    CostProducerPhase,
    CostProducerStatus,
    CostReuse,
    CostScopeError,
    CostSpec,
    LocalShardScope,
)


def _start_cost_producer(
    manifest: CostManifest,
    cost_fn: Callable[[Any], int] | CostSpec,
    sample_id: Callable[[int], str],
    cost_row: Callable[[int], Any],
    *,
    scope: LocalShardScope,
    identity: CostIdentity | CostContext | None,
    retries: int,
    publish_retries: int,
    publish_batch_size: int,
    publish_interval: float,
    retry_delay: float,
    wait_timeout: float,
    poll_interval: float,
    failure_detail_limit: int,
    compute_workers: int,
    allow_degraded: bool,
    cost_rows: Callable[[Sequence[int]], Sequence[Any]] | None,
    sample_ids: Callable[[Sequence[int]], Sequence[str]] | None,
    lease: FileLease | None = None,
) -> CostProducer:
    return CostProducer(
        manifest,
        cost_fn,
        sample_id,
        cost_row,
        scope=scope,
        identity=identity,
        retries=retries,
        publish_retries=publish_retries,
        publish_batch_size=publish_batch_size,
        publish_interval=publish_interval,
        retry_delay=retry_delay,
        wait_timeout=wait_timeout,
        poll_interval=poll_interval,
        failure_detail_limit=failure_detail_limit,
        compute_workers=compute_workers,
        allow_degraded=allow_degraded,
        cost_rows=cost_rows,
        sample_ids=sample_ids,
    )._start(lease=lease)


def _run_cost_producer(
    manifest_path: str | Path,
    context: CostContext | CostIdentity,
    rank: int,
    cost_fn: Callable[[Any], int] | CostSpec,
    sample_id: Callable[[int], str],
    cost_row: Callable[[int], Any],
    *,
    scope: LocalShardScope,
    identity: CostIdentity | CostContext | None = None,
    retries: int = 2,
    publish_retries: int = 2,
    publish_batch_size: int = _DEFAULT_PUBLISH_BATCH_SIZE,
    publish_interval: float = _DEFAULT_PUBLISH_INTERVAL_SECONDS,
    retry_delay: float = 0.05,
    wait_timeout: float = _DEFAULT_WAIT_TIMEOUT,
    poll_interval: float = _PRODUCER_QUEUE_POLL_SECONDS,
    failure_detail_limit: int = _DEFAULT_FAILURE_DETAIL_LIMIT,
    compute_workers: int = 1,
    allow_degraded: bool = False,
    cost_rows: Callable[[Sequence[int]], Sequence[Any]] | None = None,
    sample_ids: Callable[[Sequence[int]], Sequence[str]] | None = None,
    reuse: CostReuse = CostReuse.STRICT,
) -> CostProducerStatus:
    """Construct and run one whole-shard producer to its terminal state.

    The manifest and producer handles are created inside the standalone
    producer process and closed before returning. ``CostProducerError`` /
    ``CostProducerCancelled`` propagate from the terminal wait; a closed scope
    keeps its already-durable rows.
    """

    manifest = CostManifest(manifest_path, context, rank=rank, reuse=reuse)
    try:
        producer = _start_cost_producer(
            manifest,
            cost_fn,
            sample_id,
            cost_row,
            scope=scope,
            identity=identity,
            retries=retries,
            publish_retries=publish_retries,
            publish_batch_size=publish_batch_size,
            publish_interval=publish_interval,
            retry_delay=retry_delay,
            wait_timeout=wait_timeout,
            poll_interval=poll_interval,
            failure_detail_limit=failure_detail_limit,
            compute_workers=compute_workers,
            allow_degraded=allow_degraded,
            cost_rows=cost_rows,
            sample_ids=sample_ids,
        )
        try:
            return producer.wait()
        finally:
            producer.close(drain=False)
    finally:
        manifest.close()


def _run_cost_producer_follow(
    manifest_path: str | Path,
    context: CostContext | CostIdentity,
    rank: int,
    cost_fn: Callable[[Any], int] | CostSpec,
    sample_id: Callable[[int], str],
    cost_row: Callable[[int], Any],
    *,
    scope_provider: Callable[[], LocalShardScope | None],
    follow_interval: float = 30.0,
    cancel_event: threading.Event | None = None,
    identity_factory: Callable[[LocalShardScope], CostIdentity | None] | None = None,
    retries: int = 2,
    publish_retries: int = 2,
    publish_batch_size: int = _DEFAULT_PUBLISH_BATCH_SIZE,
    publish_interval: float = _DEFAULT_PUBLISH_INTERVAL_SECONDS,
    retry_delay: float = 0.05,
    wait_timeout: float = _DEFAULT_WAIT_TIMEOUT,
    poll_interval: float = _PRODUCER_QUEUE_POLL_SECONDS,
    failure_detail_limit: int = _DEFAULT_FAILURE_DETAIL_LIMIT,
    compute_workers: int = 1,
    allow_degraded: bool = False,
    cost_rows: Callable[[Sequence[int]], Sequence[Any]] | None = None,
    sample_ids: Callable[[Sequence[int]], Sequence[str]] | None = None,
    reuse: CostReuse = CostReuse.SAMPLE_IDENTITY,
) -> CostProducerStatus:
    """Keep one rank-local manifest current as an append-only scope grows.

    Each cycle runs a whole-shard producer for the scope reported by
    ``scope_provider`` (already durable rows are skipped) and then waits
    ``follow_interval``. ``None`` from the provider means the source is sealed;
    the last completed status is returned. One exclusive lease spans every
    cycle and idle interval, where the session remains RUNNING/follow_wait.
    The default reuse policy is sample-identity so a wider scope reuses the
    published prefix.
    """

    if not callable(scope_provider):
        raise TypeError("scope_provider must be callable.")
    interval = _finite_non_negative_float(follow_interval, "follow_interval")
    manifest = CostManifest(manifest_path, context, rank=rank, reuse=reuse)
    lease = FileLease(manifest.producer_lease_path, mode="exclusive")
    last_status: CostProducerStatus | None = None
    try:
        lease.acquire()
        last_digest: str | None = None
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise CostProducerCancelled("cost producer follow cancelled")
            scope = scope_provider()
            if scope is None:
                if last_status is None:
                    raise CostScopeError(
                        "follow scope provider sealed before declaring any scope."
                    )
                _write_follow_phase(manifest, CostProducerPhase.COMPLETED)
                return last_status
            if not isinstance(scope, LocalShardScope):
                raise TypeError("scope_provider must return a LocalShardScope or None.")
            if scope.digest == last_digest:
                # Nothing new committed: sleep without re-walking the shard.
                if cancel_event is not None:
                    cancel_event.wait(interval)
                else:
                    time.sleep(interval)
                continue
            identity = None if identity_factory is None else identity_factory(scope)
            producer = _start_cost_producer(
                manifest,
                cost_fn,
                sample_id,
                cost_row,
                scope=scope,
                identity=identity,
                retries=retries,
                publish_retries=publish_retries,
                publish_batch_size=publish_batch_size,
                publish_interval=publish_interval,
                retry_delay=retry_delay,
                wait_timeout=wait_timeout,
                poll_interval=poll_interval,
                failure_detail_limit=failure_detail_limit,
                compute_workers=compute_workers,
                allow_degraded=allow_degraded,
                cost_rows=cost_rows,
                sample_ids=sample_ids,
                lease=lease,
            )
            try:
                last_status = producer.wait()
                last_digest = scope.digest
                _write_follow_phase(manifest, CostProducerPhase.RUNNING)
            finally:
                producer.close(drain=False)
            if cancel_event is not None and cancel_event.is_set():
                raise CostProducerCancelled("cost producer follow cancelled")
            if cancel_event is not None:
                cancel_event.wait(interval)
            else:
                time.sleep(interval)
    except BaseException as error:
        if last_status is not None:
            session = manifest._read_producer_session()
            # A cycle already publishes its own terminal failure. Only the
            # inter-cycle RUNNING marker needs the follow owner's transition.
            if session is not None and session[0]["current_stage"] == "follow_wait":
                phase = (
                    CostProducerPhase.CANCELLED
                    if isinstance(error, (CostProducerCancelled, KeyboardInterrupt))
                    else CostProducerPhase.FAILED
                )
                _write_follow_phase(manifest, phase, error=error)
        raise
    finally:
        lease.close()
        manifest.close()


def _write_follow_phase(
    manifest: CostManifest,
    phase: CostProducerPhase,
    *,
    error: BaseException | None = None,
) -> None:
    """Transition a completed cycle under the invocation's continuous lease."""

    session = manifest._read_producer_session()
    if session is None:
        raise RuntimeError("follow producer has no completed cycle snapshot")
    snapshot, _identity = session
    now = time.time()
    snapshot.update(
        phase=phase.value,
        updated_at=now,
        completed_at=None if phase is CostProducerPhase.RUNNING else now,
        current_stage="follow_wait",
        current_index=None,
        error=None
        if error is None
        else {
            "stage": "follow_wait",
            "type": _bounded_error_type_name(error),
            "message": _bounded_error_message(error),
            "index": None,
        },
    )
    manifest._write_producer_session(snapshot)


def read_producer_session_snapshot(
    manifest_path: str | Path,
    *,
    rank: int,
) -> Mapping[str, Any] | None:
    """Best-effort bounded read of the durable producer session marker.

    Returns ``None`` when no session marker exists yet or the file cannot be
    read/parsed. This is a diagnostic convenience for process-backed producers;
    readers that need the full contract must use a :class:`CostReader`.
    """

    path = Path(manifest_path) / f"producer-session.rank-{rank}.json"
    try:
        value = _load_bounded_json(path, label="producer session snapshot")
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(value, Mapping):
        return None
    return value


__all__: list[str] = []
