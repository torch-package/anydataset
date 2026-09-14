"""Implementation helpers for the standalone cost-producer command.

The command constructs the manifest and producer only inside its own process;
training imports the detached reader APIs and never owns this lifecycle.
"""

from __future__ import annotations

import multiprocessing
import pickle
from collections.abc import Sequence
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any, Callable, Mapping

from ..._runtime.logging import write_info
from ..._validation import positive_float
from ._cost_limits import (
    _DEFAULT_FAILURE_DETAIL_LIMIT,
    _DEFAULT_PUBLISH_BATCH_SIZE,
    _DEFAULT_PUBLISH_INTERVAL_SECONDS,
    _DEFAULT_WAIT_TIMEOUT,
    _MAX_COST_COMPUTE_WORKERS,
    _PRODUCER_QUEUE_POLL_SECONDS,
    _bounded_positive_int,
    _finite_non_negative_float,
    _load_bounded_json,
    _non_negative_int,
    _write_cost_diagnostic,
)
from ._core import CostProducer
from .manifest import CostManifest
from .types import (
    CostContext,
    CostIdentity,
    CostProducerPhase,
    CostProducerStatus,
    CostScopeError,
    CostSpec,
    LocalShardScope,
)

_SUBPROCESS_PRODUCER_PROCESS_NAME = "anydataset-cost-producer-process"
_STOP_JOIN_TIMEOUT_SECONDS = 30.0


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


def _subprocess_producer_entry(payload: tuple[Any, ...]) -> None:
    """Spawn target for the private compatibility subprocess handle."""

    (
        manifest_path,
        context,
        rank,
        cost_fn,
        sample_id,
        cost_row,
        options,
    ) = payload
    _run_cost_producer(
        manifest_path,
        context,
        rank,
        cost_fn,
        sample_id,
        cost_row,
        **options,
    )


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


class _SubprocessCostProducer:
    """Retained private name for old internal imports; construction is disabled.

    4.0 intentionally removed the training-side subprocess handle. The
    standalone command is the only producer entrance; keeping this private
    name avoids treating an old internal import as a public API while making
    accidental construction fail explicitly.

    The handle owns no threads, SQLite connections, or manifest state in the
    parent process, so a ``fork``-context DataLoader with workers remains
    valid while production is active. Callbacks and identity objects cross the
    ``spawn`` boundary by pickle and must therefore be importable/picklable
    (module-level functions or picklable objects, not lambdas or closures).
    Like any ``spawn``-context child, the parent's ``__main__`` module must be
    importable; from a REPL or notebook, use the
    ``python -m anydataset.dataset.cost.produce`` CLI in a separate process
    instead. The child process is a daemon: it dies with the parent, and the
    operating system releases the rank-local producer lease at that point.

    The durable session marker and manifest remain the authoritative status;
    :meth:`session_status` reads the marker without opening a manifest handle.
    """

    def __init__(
        self,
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
    ) -> None:
        if not isinstance(scope, LocalShardScope):
            raise TypeError("scope must be a LocalShardScope.")
        rank = _non_negative_int(rank, "rank")
        if scope.rank_id != rank:
            raise CostScopeError(
                "local shard scope rank does not match manifest rank: "
                f"scope_rank={scope.rank_id}, manifest_rank={rank}."
            )
        if identity is not None and not isinstance(
            identity, (CostIdentity, CostContext)
        ):
            raise TypeError("identity must be CostIdentity, CostContext, or None.")
        if cost_rows is not None and not callable(cost_rows):
            raise TypeError("cost_rows must be callable or None.")
        if sample_ids is not None and not callable(sample_ids):
            raise TypeError("sample_ids must be callable or None.")
        self.manifest_path = Path(manifest_path)
        self.context = context
        self.rank = rank
        self.cost_fn = cost_fn
        self.sample_id = sample_id
        self.cost_row = cost_row
        self.cost_rows = cost_rows
        self.sample_ids = sample_ids
        self.scope = scope
        self.identity = identity
        self.retries = _non_negative_int(retries, "retries")
        self.publish_retries = _non_negative_int(publish_retries, "publish_retries")
        self.publish_batch_size = _bounded_positive_int(
            publish_batch_size,
            "publish_batch_size",
        )
        self.publish_interval = _finite_non_negative_float(
            publish_interval,
            "publish_interval",
        )
        self.retry_delay = _finite_non_negative_float(retry_delay, "retry_delay")
        self.wait_timeout = positive_float("wait_timeout", wait_timeout)
        self.poll_interval = positive_float("poll_interval", poll_interval)
        self.failure_detail_limit = _bounded_positive_int(
            failure_detail_limit,
            "failure_detail_limit",
        )
        self.compute_workers = _bounded_positive_int(
            compute_workers,
            "compute_workers",
            maximum=_MAX_COST_COMPUTE_WORKERS,
        )
        self.allow_degraded = allow_degraded
        self._process: BaseProcess | None = None
        raise RuntimeError(
            "cost production is isolated to the anydataset-cost-producer "
            "command; training processes cannot create a producer handle"
        )

    @property
    def pid(self) -> int | None:
        """Return the child process id, or ``None`` before :meth:`start`."""

        process = self._process
        return None if process is None else process.pid

    @property
    def exitcode(self) -> int | None:
        """Return the child exit code, or ``None`` while it is still running."""

        process = self._process
        return None if process is None else process.exitcode

    def start(self) -> _SubprocessCostProducer:
        """Spawn the producer child process and return this handle."""

        if self._process is not None:
            raise RuntimeError(
                "cost producer subprocess start may only be called once."
            )
        payload = (
            self.manifest_path,
            self.context,
            self.rank,
            self.cost_fn,
            self.sample_id,
            self.cost_row,
            {
                "scope": self.scope,
                "identity": self.identity,
                "retries": self.retries,
                "publish_retries": self.publish_retries,
                "publish_batch_size": self.publish_batch_size,
                "publish_interval": self.publish_interval,
                "retry_delay": self.retry_delay,
                "wait_timeout": self.wait_timeout,
                "poll_interval": self.poll_interval,
                "failure_detail_limit": self.failure_detail_limit,
                "compute_workers": self.compute_workers,
                "allow_degraded": self.allow_degraded,
                "cost_rows": self.cost_rows,
                "sample_ids": self.sample_ids,
            },
        )
        try:
            pickle.dumps(payload)
        except (TypeError, AttributeError, pickle.PicklingError) as error:
            raise TypeError(
                "cost producer subprocess requires picklable callbacks and "
                "identity objects because they cross a spawn process "
                "boundary; use module-level functions instead of lambdas or "
                f"closures: {error}"
            ) from error
        spawn_context = multiprocessing.get_context("spawn")
        process = spawn_context.Process(
            target=_subprocess_producer_entry,
            args=(payload,),
            name=_SUBPROCESS_PRODUCER_PROCESS_NAME,
            daemon=True,
        )
        process.start()
        self._process = process
        _write_cost_diagnostic(
            write_info,
            "cost producer subprocess started",
            event="cost_subprocess_producer_started",
            fields={
                "pid": process.pid,
                "manifest_path": self.manifest_path,
                "rank": self.rank,
                "rank_id": self.rank,
                "scope_digest": self.scope.digest,
                "scope_index_count": len(self.scope),
                "compute_workers": self.compute_workers,
                "publish_batch_size": self.publish_batch_size,
                "publish_interval_seconds": self.publish_interval,
                "allow_degraded": self.allow_degraded,
                "parent_fork_loader_compatible": True,
            },
        )
        return self

    def poll(self) -> int | None:
        """Return the child exit code without waiting (``None`` if running)."""

        return self.exitcode

    def wait(self, timeout: float | None = None) -> int:
        """Wait for the child to exit and return its exit code.

        Exit code ``0`` means the producer reached ``COMPLETED``. A nonzero
        code means the producer failed, was cancelled, or crashed; inspect
        :meth:`session_status` for the durable terminal reason.
        """

        process = self._require_process()
        process.join(timeout)
        if process.is_alive():
            raise TimeoutError(
                "cost producer subprocess did not exit within timeout: "
                f"pid={process.pid}, manifest={self.manifest_path}."
            )
        exitcode = process.exitcode
        if exitcode is None:  # pragma: no cover - defensive
            raise RuntimeError("cost producer subprocess exited without a code.")
        return exitcode

    def stop(self) -> None:
        """Terminate the child process and wait for the operating system.

        Termination is abrupt: an active ``cost_row``/``cost_fn`` callback is
        not given a chance to finish, the rank-local lease is released by the
        operating system, and any incomplete JSONL tail is repaired by the
        next manifest refresh. Already-durable rows remain valid.
        """

        process = self._require_process()
        if process.is_alive():
            process.terminate()
            process.join(timeout=_STOP_JOIN_TIMEOUT_SECONDS)
        if process.is_alive():
            process.kill()
            process.join(timeout=_STOP_JOIN_TIMEOUT_SECONDS)

    def session_status(self) -> Mapping[str, Any] | None:
        """Return the durable producer session marker, when one exists."""

        return read_producer_session_snapshot(self.manifest_path, rank=self.rank)

    def terminal_phase(self) -> CostProducerPhase | None:
        """Return the durable session phase, or ``None`` when unreadable."""

        snapshot = self.session_status()
        if snapshot is None:
            return None
        try:
            return CostProducerPhase(str(snapshot.get("phase")))
        except ValueError:
            return None

    def _require_process(self) -> BaseProcess:
        process = self._process
        if process is None:
            raise RuntimeError("SubprocessCostProducer has not been started.")
        return process

    def __getstate__(self) -> None:
        """Reject process transfer of the child-process ownership handle."""

        raise TypeError(
            "cost producer subprocess is parent-process-local and cannot be "
            "pickled; construct a fresh handle from its descriptor in the "
            "owning process."
        )

    def __repr__(self) -> str:
        phase = None
        if self._process is not None:
            exitcode = self._process.exitcode
            phase = "running" if self._process.is_alive() else f"exit={exitcode}"
        return (
            f"_SubprocessCostProducer(manifest={self.manifest_path}, "
            f"rank={self.rank}, pid={self.pid}, state={phase})"
        )


__all__: list[str] = []
