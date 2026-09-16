"""Implementation helpers for the standalone cost-producer command.

The command constructs the manifest and producer only inside its own process;
training imports the detached reader APIs and never owns this lifecycle.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Callable, Mapping

from ._cost_limits import (
    _DEFAULT_FAILURE_DETAIL_LIMIT,
    _DEFAULT_PUBLISH_BATCH_SIZE,
    _DEFAULT_PUBLISH_INTERVAL_SECONDS,
    _DEFAULT_WAIT_TIMEOUT,
    _PRODUCER_QUEUE_POLL_SECONDS,
    _load_bounded_json,
)
from ._core import CostProducer
from .manifest import CostManifest
from .types import (
    CostContext,
    CostIdentity,
    CostProducerStatus,
    CostSpec,
    LocalShardScope,
)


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
) -> CostProducerStatus:
    """Construct and run one whole-shard producer to its terminal state.

    The manifest and producer handles are created inside the standalone
    producer process and closed before returning. ``CostProducerError`` /
    ``CostProducerCancelled`` propagate from the terminal wait; a closed scope
    keeps its already-durable rows.
    """

    manifest = CostManifest(manifest_path, context, rank=rank)
    try:
        producer = CostProducer(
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
        ).start()
        try:
            return producer.wait()
        finally:
            producer.close(drain=False)
    finally:
        manifest.close()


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
