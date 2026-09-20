"""Bounded planner diagnostics; no persistent cost or producer lifecycle."""

from __future__ import annotations


from collections.abc import Callable, Iterable, Mapping


from dataclasses import dataclass, field


from ..._runtime.logging import write_warning


from ._cost_limits import (
    _active_cost_diagnostic_writer,
    _MAX_BUCKET_CAUSE_MESSAGE_LENGTH,
    _MAX_BUCKET_INDEX_PREVIEW,
    _MAX_COST_CONFIG_ENTRIES,
    _bounded_cost_integer,
    _bounded_error_message,
    _bounded_error_type_name,
    _bounded_world_size,
    _detach_exception,
    _materialize_cost_batch,
    _non_negative_int,
    _nonempty_string,
    _safe_process_max_rss_bytes,
)


def _write_cost_diagnostic(
    writer: Callable[..., None],
    message: str,
    *,
    event: str,
    fields: Mapping[str, object],
) -> None:
    _active_cost_diagnostic_writer()(writer, message, event=event, fields=fields)


@dataclass(frozen=True)
class CostFailure:
    """Structured failure details for batch planning."""

    sample_id: str
    stage: str
    error_type: str
    message: str
    attempts: int = 1
    index: int | None = None
    created_at: float | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)


class CostBucketError(RuntimeError):
    """A sticky failure while joining or sorting one length-bucket pool.

    Bucket work is a read-side derivation of published costs.  Keeping its
    context separate from per-index :class:`CostFailure` records prevents a
    pool timeout or sort error from being mistaken for a missing producer row.
    The original exception is exposed as ``cause`` and is also chained when
    the error is raised from the bucket worker.
    """

    def __init__(
        self,
        *,
        pool_id: str,
        epoch: int,
        indexes: Iterable[int],
        stage: str,
        cause: BaseException,
        seed: int | None = None,
        rank_id: int | None = None,
        world_size: int | None = None,
        scope_digest: str | None = None,
    ) -> None:
        pool_id = _nonempty_string(pool_id, "pool_id")
        epoch = _non_negative_int(epoch, "epoch")
        stage = _nonempty_string(stage, "bucket stage")
        if not isinstance(cause, BaseException):
            raise TypeError("cause must be an exception.")
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise TypeError("seed must be an integer or None.")
            seed = _bounded_cost_integer(seed, name="bucket seed")
        if rank_id is not None:
            rank_id = _non_negative_int(rank_id, "rank_id")
        if world_size is not None:
            world_size = _bounded_world_size(world_size, name="world_size")
            if rank_id is not None and rank_id >= world_size:
                raise ValueError("rank_id must be smaller than world_size.")
        if scope_digest is not None:
            scope_digest = _nonempty_string(scope_digest, "scope_digest")
        try:
            bounded_indexes = _materialize_cost_batch(
                indexes,
                label="cost bucket error indexes",
                limit=_MAX_COST_CONFIG_ENTRIES,
            )
        except ValueError as error:
            _write_cost_diagnostic(
                write_warning,
                "cost bucket error indexes exceeded the bounded materialization limit",
                event="cost_bucket_error_index_retention_truncated",
                fields={
                    "index_limit": _MAX_COST_CONFIG_ENTRIES,
                    "retention_bounded": True,
                    "disk_retention_bounded": False,
                    "memory_retention_bounded": True,
                    "error_type": _bounded_error_type_name(error),
                    "error": _bounded_error_message(error, limit=500),
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                },
            )
            raise
        normalized_preview: list[int] = []
        index_count = 0
        for index in bounded_indexes:
            normalized = _non_negative_int(index, "bucket index")
            index_count += 1
            if len(normalized_preview) < _MAX_BUCKET_INDEX_PREVIEW:
                normalized_preview.append(normalized)
        normalized_indexes = tuple(normalized_preview)
        indexes_truncated = index_count > len(normalized_indexes)
        cause_text = _bounded_error_message(
            cause,
            limit=_MAX_BUCKET_CAUSE_MESSAGE_LENGTH,
        )
        if indexes_truncated:
            index_text = (
                f"indexes_preview={normalized_indexes!r}, index_count={index_count}"
            )
        else:
            index_text = f"indexes={normalized_indexes!r}"
        message = (
            "cost bucket failed: "
            f"pool_id={pool_id!r}, epoch={epoch}, stage={stage!r}, "
            f"{index_text}: {cause_text}"
        )
        failure = CostFailure(
            sample_id=f"<bucket:{pool_id}>",
            stage=f"bucket.{stage}",
            error_type=_bounded_error_type_name(cause),
            message=message,
            attempts=1,
            metadata={
                "pool_id": pool_id,
                "epoch": str(epoch),
                "stage": stage,
                "index_count": str(index_count),
                "indexes_truncated": str(indexes_truncated).lower(),
                **({} if seed is None else {"seed": str(seed)}),
                **({} if rank_id is None else {"rank_id": str(rank_id)}),
                **({} if world_size is None else {"world_size": str(world_size)}),
                **({} if scope_digest is None else {"scope_digest": scope_digest}),
            },
        )
        # Keep the synthetic failure for structured inspection, but expose a
        # bucket-specific exception type so callers do not confuse a pool
        # derivation error with a per-index producer failure.
        self.failure = failure
        self.pool_id = pool_id
        self.epoch = epoch
        self.indexes = normalized_indexes
        self.index_count = index_count
        self.indexes_truncated = indexes_truncated
        self.stage = stage
        self.cause = cause
        self.seed = seed
        self.rank_id = rank_id
        self.world_size = world_size
        self.scope_digest = scope_digest
        RuntimeError.__init__(self, message)
        # Retaining a traceback here can retain the callback's full local
        # object graph.  Keep the original exception object for API/chaining
        # compatibility but detach links that make it a long-lived root.
        _detach_exception(cause)


@dataclass(frozen=True)
class CostStageStats:
    """Aggregate timing counters for one planning stage."""

    count: int = 0
    total_seconds: float = 0.0
    last_seconds: float = 0.0

    @property
    def average_seconds(self) -> float:
        return 0.0 if self.count == 0 else self.total_seconds / self.count
