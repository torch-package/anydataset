"""Planner-facing read-only cost source adapters."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Mapping
from typing import Protocol, runtime_checkable

from ..._validation import positive_float
from ._core import (
    CostContext,
    CostIdentity,
    CostReader,
    CostReaderStatus,
    CostScopeError,
    LocalShardScope,
    _DEFAULT_WAIT_TIMEOUT,
    _non_negative_int,
)
from .manifest import CostManifest


@runtime_checkable
class CostSource(Protocol):
    """Read-only lookup of independently produced, positive integer costs.

    A miss must wait with a finite deadline or raise; readers must never
    compute a cost, load a sample, or start a producer. Optional batch reads
    and lifecycle telemetry are provided by CostReader/ManifestCostSource.
    """

    def get(self, index: int, *, timeout: float | None = None) -> int: ...


def validate_cost_source(source: object) -> None:
    """Validate the shared loader/materialization boundary without reading costs."""

    if source is not None and (
        isinstance(source, Mapping) or not callable(getattr(source, "get", None))
    ):
        raise TypeError(
            "costs must be a read-only CostSource exposing get(index), or None; "
            "run anydataset-cost-producer separately and pass CostReader or "
            "ManifestCostSource. Callbacks, sequences and iterables are not accepted."
        )


class ManifestCostSource:
    """Read-only planner facade over a durable :class:`CostReader`.

    Cost production belongs to the standalone whole-shard producer command.
    This facade never owns a cost callback, producer handle, claims individual
    samples, starts a worker, or submits per-index prefetch work.
    """

    def __init__(
        self,
        manifest: CostManifest,
        sample_id: Callable[[int], str],
        *,
        wait_timeout: float = _DEFAULT_WAIT_TIMEOUT,
        poll_interval: float = 0.05,
        scope: LocalShardScope | None = None,
        identity: CostIdentity | CostContext | None = None,
    ) -> None:
        if not isinstance(manifest, CostManifest):
            raise TypeError("manifest must be a CostManifest.")
        if not callable(sample_id):
            raise TypeError("sample_id must be callable.")
        self.manifest = manifest
        self.sample_id = sample_id
        self.wait_timeout = positive_float("wait_timeout", wait_timeout)
        self.poll_interval = positive_float("poll_interval", poll_interval)
        self._lock = threading.RLock()
        self._closed = False
        self._scope = scope
        self._identity = identity
        self._reader: CostReader | None = None
        self._ready_lock = threading.Lock()
        self._ready_frontier = 0
        self._ready_manifest_revision: tuple[int, int] | None = None

    def reader(self) -> CostReader:
        """Return the source's single consumer-only reader view."""

        with self._lock:
            if self._closed:
                raise RuntimeError("ManifestCostSource is closed.")
            if self._reader is None:
                self._reader = CostReader(
                    self.manifest,
                    self.sample_id,
                    scope=self._scope,
                    identity=self._identity,
                    wait_timeout=self.wait_timeout,
                    poll_interval=self.poll_interval,
                )
            return self._reader

    def _sync_reader_declaration(
        self,
    ) -> tuple[LocalShardScope | None, CostIdentity | CostContext | None]:
        with self._lock:
            reader = self._reader
            if reader is None:
                return self._scope, self._identity
            with reader._lock:
                reader_scope = reader.scope
                reader_identity = reader.identity
            if self._scope is not None and reader_scope is not None:
                if self._scope.digest != reader_scope.digest:
                    raise CostScopeError(
                        "cost source and reader scopes must have the same scope_digest."
                    )
            elif reader_scope is not None:
                self._scope = reader_scope
            if self._identity is None and reader_identity is not None:
                self._identity = reader_identity
            return self._scope, self._identity

    @property
    def scope(self) -> LocalShardScope | None:
        """Return the effective rank-local read scope."""

        scope, _identity = self._sync_reader_declaration()
        return scope

    @property
    def identity(self) -> CostIdentity | CostContext | None:
        """Return the effective durable cost identity."""

        _scope, identity = self._sync_reader_declaration()
        return identity

    def get(
        self,
        index: int,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> int:
        return self.reader().get(
            index,
            timeout=timeout,
            cancel_event=cancel_event,
        )

    def try_get(self, index: int) -> int | None:
        return self.reader().try_get(index)

    def wait_for(
        self,
        indexes: Iterable[int],
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[int, int]:
        return self.reader().wait_for(
            indexes,
            timeout=timeout,
            cancel_event=cancel_event,
        )

    def _wait_for_cancelable(
        self,
        indexes: Iterable[int],
        *,
        timeout: float | None = None,
        cancel_event: threading.Event,
    ) -> dict[int, int]:
        return self.wait_for(indexes, timeout=timeout, cancel_event=cancel_event)

    def declare_scope(
        self,
        scope: LocalShardScope,
        *,
        identity: CostIdentity | CostContext | None = None,
    ) -> None:
        reader = self.reader()
        reader.declare_scope(scope, identity=identity)
        with self._lock:
            self._scope = reader.scope
            self._identity = reader.identity

    def declare_epoch(self, epoch: int, *, order_id: str, seed: int) -> None:
        self.reader().declare_epoch(epoch, order_id=order_id, seed=seed)

    def report_consumed(self, watermark: int) -> None:
        self.reader().report_consumed(watermark)

    def report_consumed_indexes(self, indexes: Iterable[int]) -> None:
        self.reader().report_consumed_indexes(indexes)

    def status(self) -> CostReaderStatus:
        return self.reader().status()

    def ready(self, sample_count: int) -> bool:
        """Check declared-scope coverage in the committed index, without recovery.

        Unindexed JSONL rows remain unavailable until a producer or explicit
        maintenance refresh publishes them. This probe never takes shared
        writer locks or mutates the persistent index.
        """

        expected = _non_negative_int(sample_count, "sample_count")
        declared_scope, declared_identity = self._sync_reader_declaration()
        if declared_scope is not None:
            if self.manifest._read_identity_file() is None:
                return False
            validated_identity = self.manifest._validate_scope_identity(
                declared_scope,
                declared_identity,
                require_persisted=True,
            )
            with self._lock:
                self._identity = validated_identity
        scope_indexes = None if declared_scope is None else declared_scope.indexes
        target_count = (
            expected if scope_indexes is None else min(expected, len(scope_indexes))
        )
        with self._ready_lock:
            while True:
                revision = self.manifest._read_index_revision()
                actual = self.manifest._count(local=declared_scope is not None)
                if actual < target_count:
                    return False
                if self._ready_manifest_revision != revision:
                    self._ready_frontier = 0
                    self._ready_manifest_revision = revision
                if self._ready_frontier > target_count:
                    raise RuntimeError(
                        "cost readiness sample_count decreased after coverage was verified."
                    )
                if self._ready_frontier == target_count:
                    return True
                start = self._ready_frontier
                if scope_indexes is None:
                    requested = (
                        self.sample_id(index) for index in range(start, target_count)
                    )
                else:
                    requested = (
                        self.sample_id(index)
                        for index in scope_indexes[start:target_count]
                    )
                covered = self.manifest._covered_prefix(
                    requested,
                    local=declared_scope is not None,
                    max_entries=target_count - start,
                )
                self._ready_frontier += covered
                if self.manifest._read_index_revision() != revision:
                    self._ready_frontier = 0
                    continue
                return self._ready_frontier == target_count

    def close(self) -> None:
        """Close the consumer view without stopping its external producer."""

        with self._lock:
            if self._closed:
                return
            self._closed = True
            reader = self._reader
        if reader is not None:
            reader.close()


__all__ = ["CostSource", "ManifestCostSource"]
