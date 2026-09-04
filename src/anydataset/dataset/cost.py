"""Persistent, signature-scoped cost metadata for lazy batch planning.

The manifest is deliberately independent from the planner. A planner consumes
durable values through :class:`ManifestCostSource`, while a bounded background
producer computes indexed misses ahead of the planner. Foreground reads never
run ``cost_fn`` as a contention fallback: they wait for a producer publication
and record observable wait time in the persistent run log.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from itertools import islice
from math import isfinite
from pathlib import Path
from queue import Empty, Full, Queue
from typing import Any, Iterator, Protocol, runtime_checkable

import torch.distributed as dist

from .._io.files import StatFingerprint, atomic_write_text, stat_fingerprint
from .._io.locking import FileLock, FileLockError
from .._io.permissions import make_directory
from .._runtime.logging import write_info, write_warning
from .._validation import positive_float


_NONBLOCKING_LOCK_TIMEOUT = 1e-6
_NONBLOCKING_LOCAL_TIMEOUT = 0.01
_NONBLOCKING_SQLITE_TIMEOUT_MS = 1
_INDEX_BATCH_ROWS = 256
_MAX_TAIL_REPAIR_BYTES = 64 * 1024
_DEFAULT_PREFETCH_WINDOW = 256
_DEFAULT_WAIT_TIMEOUT = 300.0
_PRODUCER_QUEUE_POLL_SECONDS = 0.1
_PRODUCER_BATCH_SIZE = 32

# Cost calculation is intentionally allowed to run concurrently, but claim
# and publication are short SQLite/file-backed write transactions.  A single
# process-local gate per manifest prevents a ThreadPool warm from stampeding
# those transactions (separate processes still coordinate through the file
# locks below).
_DURABLE_WRITE_LOCKS: dict[str, threading.Lock] = {}
_DURABLE_WRITE_LOCKS_GUARD = threading.Lock()


@dataclass(frozen=True)
class CostContext:
    """Identity of one cost calculation universe.

    signature must change whenever the cost function or any input that can
    affect its result changes. universe_id separates different dataset
    revisions that happen to use the same cost function version.
    """

    signature: str
    universe_id: str | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _nonempty_string(self.signature, "cost context signature")
        if self.universe_id is not None:
            _nonempty_string(self.universe_id, "cost context universe_id")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("cost context metadata must be a mapping.")
        normalized = dict(self.metadata)
        if any(
            not isinstance(key, str)
            or not key
            or not isinstance(value, str)
            or not value
            for key, value in normalized.items()
        ):
            raise TypeError(
                "cost context metadata must map non-empty strings to strings."
            )
        object.__setattr__(self, "metadata", normalized)

    def to_dict(self) -> dict[str, object]:
        return {
            "signature": self.signature,
            "universe_id": self.universe_id,
            "metadata": dict(sorted(self.metadata.items())),
        }


class CostManifestMismatch(ValueError):
    """Raised when a manifest is opened with a different cost context."""


class _CostManifestBusy(TimeoutError, RuntimeError):
    """Internal signal for a bounded manifest lock acquisition failure.

    ``RuntimeError`` is retained as a compatibility base for older private
    callers, while ``TimeoutError`` lets generic bounded-I/O handling classify
    the signal without inspecting its message.
    """


@dataclass
class _ShardState:
    """Read cursor for one append-only JSONL shard."""

    fingerprint: StatFingerprint
    offset: int
    line_number: int


@dataclass(frozen=True)
class _CostClaim:
    """An ownership token for one in-flight cost calculation."""

    sample_id: str
    token: str
    expires_at: float


@dataclass
class _ClaimState:
    """Read cursor for the append-only claim event log."""

    fingerprint: StatFingerprint
    offset: int
    line_number: int


class CostManifest:
    """Read and append cost rows in a rank-sharded JSONL manifest.

    A persistent SQLite sidecar indexes sample IDs to costs and shard state, so
    reopening a stable manifest does not rebuild an in-memory index from every
    historical JSONL row. The JSONL shards remain the recovery source of truth.
    One writer should own each rank shard. Initialization uses a manifest lock;
    claims use one shared claim lock; and each rank shard has its own append
    lock. Stable lookups use the SQLite index without taking any of these locks;
    changed logs are imported while holding only the corresponding shard lock.
    Different ranks append to independent cost shards, while the claim log is
    shared so the same sample can be de-duplicated during an active lease.

    ``allow_scan`` is a migration-only escape hatch. Opening a directory that
    contains legacy JSONL logs but no SQLite sidecar otherwise fails fast,
    rather than replaying complete logs on a foreground request.
    """

    schema_version = 1
    index_schema_version = 1

    def __init__(
        self,
        path: str | Path,
        context: CostContext,
        *,
        rank: int | None = None,
        allow_scan: bool = False,
        lock_wait_timeout: float = 1.0,
    ) -> None:
        if not isinstance(context, CostContext):
            raise TypeError("context must be a CostContext.")
        self.path = Path(path)
        self.context = context
        self.rank = _rank() if rank is None else _non_negative_int(rank, "rank")
        if not isinstance(allow_scan, bool):
            raise TypeError("allow_scan must be a boolean.")
        self.lock_wait_timeout = positive_float("lock_wait_timeout", lock_wait_timeout)
        self._allow_scan = allow_scan
        make_directory(self.path, parents=True, exist_ok=True)
        self._metadata_path = self.path / "metadata.json"
        self._index_path = self.path / "costs.index.sqlite3"
        self._shard_path = self.path / f"costs.rank-{self.rank}.jsonl"
        self._claims_path = self.path / "claims.jsonl"
        self._manifest_lock_path = self.path / ".manifest.lock"
        self._claims_lock_path = self.path / ".claims.lock"
        self._shard_lock_path = self.path / f".costs.rank-{self.rank}.lock"
        # Rebuilding the SQLite sidecar from append-only logs is an
        # intentionally explicit maintenance operation.  Without this guard,
        # opening a legacy manifest on a hot foreground path would parse every
        # historical JSONL row before the first lookup can return.
        if not self._index_path.exists() and not allow_scan:
            legacy_logs = tuple(self.path.glob("costs.rank-*.jsonl"))
            if legacy_logs or (self.path / "claims.jsonl").exists():
                raise ValueError(
                    "cost manifest index is missing; opening this legacy "
                    "manifest requires an explicit full-log import. "
                    "Pass allow_scan=True for migration or rebuild the "
                    "SQLite sidecar in a maintenance process."
                )
        self._lock = threading.RLock()
        self._index = sqlite3.connect(
            self._index_path,
            timeout=self.lock_wait_timeout,
            check_same_thread=False,
        )
        sqlite_timeout_ms = min(
            2_147_483_647,
            max(1, int(self.lock_wait_timeout * 1000.0)),
        )
        self._sqlite_timeout_ms = sqlite_timeout_ms
        self._index.execute(f"PRAGMA busy_timeout={sqlite_timeout_ms}")
        self._shard_state: dict[Path, _ShardState] = {}
        self._revision = 0
        # Shards can become visible before their durable SQLite cursor is
        # committed (for example while another DDP rank is appending).  Keep
        # those paths quarantined so a nonblocking planner never publishes a
        # second row against an incompletely indexed manifest.
        self._unindexed_shards: set[Path] = set()
        self._claims: dict[str, _CostClaim] = {}
        self._claims_state: _ClaimState | None = None
        self._prepare_schema()
        with self._lock:
            self._load_shard_states()
            # Loading every active claim is unnecessary for a foreground
            # opener.  Keep only the durable log cursor; claim probes below
            # fetch the requested sample by primary key.  An explicit
            # ``allow_scan`` migration still loads/replays the full claim log.
            self._load_claim_state(load_active=self._allow_scan)
            # A normal foreground construction must not replay append-only
            # logs.  A rank can be opening a newly selected loader while a
            # producer has accumulated a large suffix, and doing that replay
            # here would put the first planner window back behind an
            # unbounded scan.  The SQLite sidecar is the bounded point-lookup
            # source; a nonblocking refresh only reloads the indexed
            # active-claim snapshot when it changed.  Full log import is kept
            # behind the explicit migration-only ``allow_scan`` switch.  A
            # shard/claim log that is visible before its cursor transaction
            # commits is intentionally accepted here; its writer will finish
            # the cursor update, and a foreground miss may safely recompute.
            self._refresh_unlocked(blocking=self._allow_scan)
            if self._allow_scan:
                self._refresh_claims_unlocked(blocking=True)

    @property
    def shard_path(self) -> Path:
        """Return the append-only shard owned by this manifest instance."""

        return self._shard_path

    @property
    def shard_lock_path(self) -> Path:
        """Return the lock protecting this rank's append-only cost shard."""

        return self._shard_lock_path

    @property
    def claims_lock_path(self) -> Path:
        """Return the lock protecting the shared claim event log."""

        return self._claims_lock_path

    def close(self) -> None:
        """Close the local persistent index connection."""

        with self._local_lock():
            self._index.close()

    def __enter__(self) -> CostManifest:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self._index.close()
        except Exception:
            pass

    def lookup(self, sample_id: str) -> int | None:
        """Return a persisted cost, refreshing shards if they changed."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        return self._lookup(sample_id, blocking=True)

    def _lookup(self, sample_id: str, *, blocking: bool) -> int | None:
        """Look up one sample with an explicit local-lock policy."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        with self._local_lock(blocking=blocking):
            self._refresh_unlocked(blocking=blocking)
            return self._lookup_index(sample_id)

    def put(self, sample_id: str, cost: int) -> None:
        """Append one validated row, preserving an existing value."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        cost = _positive_int(cost, "cost")
        with self._local_lock():
            # Public writes are a maintenance/synchronization boundary. Make
            # every known shard current before checking for an existing value;
            # otherwise an unindexed row on another rank could later replay as
            # a conflicting duplicate. This blocking refresh is never used by
            # the foreground planner path.
            self._refresh_unlocked(blocking=True)
            with self._shard_lock(blocking=True):
                self._refresh_owned_shard_for_append(blocking=True)
                # The shared claim lock makes the check-and-append transition
                # atomic across ranks too; otherwise two ranks can append
                # conflicting rows before SQLite reports the conflict.
                with self._claims_lock(blocking=True):
                    self._refresh_claims_for_append(
                        blocking=True,
                        sample_id=sample_id,
                    )
                    existing = self._lookup_index(sample_id)
                    if existing is not None:
                        if existing != cost:
                            raise ValueError(
                                f"manifest cost conflict for sample_id={sample_id!r}: "
                                f"existing={existing}, new={cost}."
                            )
                    else:
                        self._append_cost_unlocked(sample_id, cost)
                    current = self._claims.get(sample_id)
                    if current is not None:
                        self._release_claim_unlocked(current)

    def _try_claim(
        self,
        sample_id: str,
        *,
        lease_seconds: float,
        blocking: bool = True,
    ) -> _CostClaim | None:
        """Claim a missing sample, or return ``None`` when it is busy.

        The process lock covers only the state transition. The caller must do
        the expensive calculation after this method returns.
        """

        sample_id = _nonempty_string(sample_id, "sample_id")
        lease_seconds = positive_float("lease_seconds", lease_seconds)
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        with self._local_lock(blocking=blocking):
            dirty_shards = self._refresh_unlocked(blocking=blocking)
            with self._claims_lock(blocking=blocking):
                self._refresh_claims_for_append(
                    blocking=blocking,
                    sample_id=sample_id,
                )
                if self._lookup_index(sample_id) is not None:
                    return None
                if not blocking and dirty_shards:
                    # A complete row may be visible in another rank's JSONL
                    # shard before its SQLite cursor transaction commits. Do
                    # not append a new claim while that suffix is unindexed;
                    # the caller computes directly outside the manifest.
                    raise _CostManifestBusy("cost manifest has an unindexed shard")
                now = time.time()
                current = self._claims.get(sample_id)
                if current is not None and current.expires_at > now:
                    return None
                claim = _CostClaim(
                    sample_id=sample_id,
                    token=uuid.uuid4().hex,
                    expires_at=now + lease_seconds,
                )
                self._append_claim_event_unlocked(
                    {
                        "op": "claim",
                        "sample_id": claim.sample_id,
                        "token": claim.token,
                        "expires_at": claim.expires_at,
                    }
                )
                return claim

    def _try_claim_many(
        self,
        sample_ids: Iterable[str],
        *,
        lease_seconds: float,
        blocking: bool = True,
    ) -> dict[str, _CostClaim]:
        """Claim several missing samples with one claims-log transaction."""

        normalized = tuple(
            _nonempty_string(sample_id, "sample_id") for sample_id in sample_ids
        )
        if len(set(normalized)) != len(normalized):
            raise ValueError("cost claim batch requires unique sample IDs.")
        lease_seconds = positive_float("lease_seconds", lease_seconds)
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        if not normalized:
            return {}
        with self._local_lock(blocking=blocking):
            dirty_shards = self._refresh_unlocked(blocking=blocking)
            with self._claims_lock(blocking=blocking):
                self._refresh_claims_for_append(blocking=blocking)
                if not blocking and dirty_shards:
                    raise _CostManifestBusy("cost manifest has an unindexed shard")
                now = time.time()
                claims: dict[str, _CostClaim] = {}
                events: list[dict[str, object]] = []
                for sample_id in normalized:
                    if self._lookup_index(sample_id) is not None:
                        continue
                    current = self._load_active_claim(sample_id)
                    if current is not None and current.expires_at > now:
                        continue
                    claim = _CostClaim(
                        sample_id=sample_id,
                        token=uuid.uuid4().hex,
                        expires_at=now + lease_seconds,
                    )
                    claims[sample_id] = claim
                    events.append(
                        {
                            "op": "claim",
                            "sample_id": claim.sample_id,
                            "token": claim.token,
                            "expires_at": claim.expires_at,
                        }
                    )
                if events:
                    self._append_claim_events_unlocked(events)
                return claims

    def _has_active_claim(self, sample_id: str, *, blocking: bool = True) -> bool:
        """Return whether another owner currently holds a sample claim."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        with self._local_lock(blocking=blocking):
            with self._claims_lock(blocking=blocking):
                if blocking:
                    self._refresh_claims_unlocked(
                        assume_locked=True,
                        blocking=True,
                    )
                # Always use a primary-key lookup for the requested sample.
                # In particular, a nonblocking planner probe must not load
                # the entire active-claim table when a warm queue is large.
                claim = self._load_active_claim(sample_id)
                return claim is not None and claim.expires_at > time.time()

    def _publish_claim(
        self,
        claim: _CostClaim,
        cost: int,
        *,
        blocking: bool = True,
    ) -> int | None:
        """Publish a claimed cost if the ownership token is still current.

        ``None`` means the lease was lost before publication; the caller must
        wait for or acquire the current owner rather than returning its stale
        result. An already persisted equal value is safe to return even when a
        late owner has lost its lease.
        """

        if not isinstance(claim, _CostClaim):
            raise TypeError("claim must be a CostManifest claim.")
        cost = _positive_int(cost, "cost")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        with self._local_lock(blocking=blocking):
            # A blocking publication is also a consistency boundary: import
            # any other-rank suffix before deciding whether this sample is
            # already present. The nonblocking planner path only checks file
            # cursors and falls back outside the manifest when one is dirty.
            dirty_shards = self._refresh_unlocked(blocking=blocking)
            if not blocking and dirty_shards:
                raise _CostManifestBusy("cost manifest has an unindexed shard")
            # Lock order is shard -> claims everywhere publication needs both.
            # Holding both across the ownership check and append closes the
            # lease-takeover window: a stale owner can never append after a
            # replacement claim has become visible.
            with self._shard_lock(blocking=blocking):
                self._refresh_owned_shard_for_append(blocking=blocking)
                with self._claims_lock(blocking=blocking):
                    self._refresh_claims_for_append(
                        blocking=blocking,
                        sample_id=claim.sample_id,
                    )
                    existing = self._lookup_index(claim.sample_id)
                    current = self._claims.get(claim.sample_id)
                    owns_claim = (
                        current is not None
                        and current.token == claim.token
                        and current.expires_at > time.time()
                    )
                    if not owns_claim:
                        if existing is None:
                            return None
                        if existing != cost:
                            raise ValueError(
                                "manifest cost conflict for sample_id="
                                f"{claim.sample_id!r}: existing={existing}, new={cost}."
                            )
                        return existing
                    if existing is not None:
                        if existing != cost:
                            raise ValueError(
                                "manifest cost conflict for sample_id="
                                f"{claim.sample_id!r}: existing={existing}, new={cost}."
                            )
                    else:
                        self._append_cost_unlocked(claim.sample_id, cost)
                    self._release_claim_unlocked(claim)
                    return cost

    def _publish_claims(
        self,
        claim_costs: Iterable[tuple[_CostClaim, int]],
        *,
        blocking: bool = True,
    ) -> dict[str, int | None]:
        """Publish several claimed costs in one shard/claims transaction.

        The append-only cost and claim logs are written before the SQLite
        transaction. If the transaction fails, the logs remain the recovery
        source of truth and the existing refresh path replays them later.
        """

        entries = tuple(claim_costs)
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        if not entries:
            return {}
        seen: set[str] = set()
        normalized: list[tuple[_CostClaim, int]] = []
        for claim, cost in entries:
            if not isinstance(claim, _CostClaim):
                raise TypeError("claim batch entries must contain CostManifest claims.")
            if claim.sample_id in seen:
                raise ValueError("cost publish batch requires unique sample IDs.")
            seen.add(claim.sample_id)
            normalized.append((claim, _positive_int(cost, "cost")))

        with self._local_lock(blocking=blocking):
            dirty_shards = self._refresh_unlocked(blocking=blocking)
            if not blocking and dirty_shards:
                raise _CostManifestBusy("cost manifest has an unindexed shard")
            with self._shard_lock(blocking=blocking):
                self._refresh_owned_shard_for_append(blocking=blocking)
                with self._claims_lock(blocking=blocking):
                    self._refresh_claims_for_append(blocking=blocking)
                    now = time.time()
                    results: dict[str, int | None] = {}
                    to_append: list[tuple[_CostClaim, int]] = []
                    release_events: list[dict[str, object]] = []
                    for claim, cost in normalized:
                        existing = self._lookup_index(claim.sample_id)
                        current = self._load_active_claim(claim.sample_id)
                        owns_claim = (
                            current is not None
                            and current.token == claim.token
                            and current.expires_at > now
                        )
                        if not owns_claim:
                            if existing is None:
                                results[claim.sample_id] = None
                                continue
                            if existing != cost:
                                raise ValueError(
                                    "manifest cost conflict for sample_id="
                                    f"{claim.sample_id!r}: existing={existing}, new={cost}."
                                )
                            results[claim.sample_id] = existing
                            continue
                        if existing is not None and existing != cost:
                            raise ValueError(
                                "manifest cost conflict for sample_id="
                                f"{claim.sample_id!r}: existing={existing}, new={cost}."
                            )
                        if existing is None:
                            to_append.append((claim, cost))
                        release_events.append(
                            {
                                "op": "release",
                                "sample_id": claim.sample_id,
                                "token": claim.token,
                            }
                        )
                        results[claim.sample_id] = cost

                    if not to_append and not release_events:
                        return results

                    _repair_incomplete_tail(self._shard_path)
                    shard_previous = self._shard_state.get(self._shard_path)
                    shard_before = _file_state(self._shard_path)
                    shard_cursor_current = _cursor_matches(
                        shard_previous, shard_before
                    )
                    if to_append:
                        with self._shard_path.open("a", encoding="utf-8") as handle:
                            for claim, cost in to_append:
                                handle.write(
                                    json.dumps(
                                        {"sample_id": claim.sample_id, "cost": cost},
                                        ensure_ascii=False,
                                        separators=(",", ":"),
                                    )
                                    + "\n"
                                )
                            handle.flush()
                    shard_fingerprint = _file_state(self._shard_path)

                    _repair_incomplete_tail(self._claims_path)
                    claims_previous = self._claims_state
                    claims_before = _file_state(self._claims_path)
                    claims_cursor_current = _cursor_matches(
                        claims_previous, claims_before
                    )
                    if release_events:
                        with self._claims_path.open("a", encoding="utf-8") as handle:
                            for event in release_events:
                                handle.write(
                                    json.dumps(
                                        event,
                                        ensure_ascii=False,
                                        separators=(",", ":"),
                                    )
                                    + "\n"
                                )
                            handle.flush()
                    claims_fingerprint = _file_state(self._claims_path)

                    affected = {claim.sample_id for claim, _ in normalized}
                    try:
                        self._index.execute("BEGIN")
                        if to_append and shard_fingerprint is not None:
                            for claim, cost in to_append:
                                self._index_row(claim.sample_id, self._shard_path, cost)
                            if shard_cursor_current:
                                self._save_shard_state(
                                    self._shard_path,
                                    _ShardState(
                                        fingerprint=shard_fingerprint,
                                        offset=shard_fingerprint[2],
                                        line_number=(
                                            0
                                            if shard_previous is None
                                            else shard_previous.line_number
                                        )
                                        + len(to_append),
                                    ),
                                )
                        if release_events and claims_fingerprint is not None:
                            for offset, event in enumerate(release_events, start=1):
                                self._apply_claim_event(
                                    event,
                                    line_number=(
                                        (0 if claims_previous is None else claims_previous.line_number)
                                        + offset
                                    ),
                                )
                            if claims_cursor_current:
                                self._save_claim_state(
                                    _ClaimState(
                                        fingerprint=claims_fingerprint,
                                        offset=claims_fingerprint[2],
                                        line_number=(
                                            0
                                            if claims_previous is None
                                            else claims_previous.line_number
                                        )
                                        + len(release_events),
                                    )
                                )
                        self._index.commit()
                    except BaseException:
                        try:
                            self._index.rollback()
                        except BaseException:
                            pass
                        for sample_id in affected:
                            try:
                                self._load_active_claim(sample_id)
                            except BaseException:
                                pass
                        raise
                    if to_append and shard_fingerprint is not None and shard_cursor_current:
                        self._shard_state[self._shard_path] = _ShardState(
                            fingerprint=shard_fingerprint,
                            offset=shard_fingerprint[2],
                            line_number=(
                                0 if shard_previous is None else shard_previous.line_number
                            )
                            + len(to_append),
                        )
                    if release_events and claims_fingerprint is not None and claims_cursor_current:
                        self._claims_state = _ClaimState(
                            fingerprint=claims_fingerprint,
                            offset=claims_fingerprint[2],
                            line_number=(
                                0 if claims_previous is None else claims_previous.line_number
                            )
                            + len(release_events),
                        )
                    self._revision += 1
                    return results

    def _release_claim(self, claim: _CostClaim, *, blocking: bool = True) -> None:
        """Release an owned claim after a failed calculation."""

        if not isinstance(claim, _CostClaim):
            raise TypeError("claim must be a CostManifest claim.")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        with self._local_lock(blocking=blocking):
            with self._claims_lock(blocking=blocking):
                self._refresh_claims_for_append(
                    blocking=blocking,
                    sample_id=claim.sample_id,
                )
                self._release_claim_unlocked(claim)

    def refresh(self) -> None:
        """Merge rows appended by other ranks or a background producer."""

        with self._local_lock():
            self._refresh_unlocked(blocking=True)

    def __len__(self) -> int:
        with self._local_lock():
            self._refresh_unlocked(blocking=True)
            row = self._index.execute(
                "SELECT cost_count FROM manifest_stats WHERE singleton = 1"
            ).fetchone()
            return 0 if row is None else int(row[0])

    def _covered_prefix(self, sample_ids: Iterable[str]) -> int:
        """Return the contiguous prefix already present in the durable index."""

        source = iter(sample_ids)
        covered = 0
        seen: set[str] = set()
        with self._local_lock():
            self._refresh_unlocked(blocking=True)
            while True:
                chunk = tuple(islice(source, _INDEX_BATCH_ROWS))
                if not chunk:
                    return covered
                normalized = tuple(
                    _nonempty_string(sample_id, "sample_id") for sample_id in chunk
                )
                for sample_id in normalized:
                    if sample_id in seen:
                        raise ValueError(
                            "cost readiness requires unique sample IDs; "
                            f"duplicate sample_id={sample_id!r}."
                        )
                    seen.add(sample_id)
                placeholders = ",".join("?" for _ in normalized)
                rows = self._index.execute(
                    f"""
                    SELECT sample_id, cost
                    FROM cost_rows
                    WHERE sample_id IN ({placeholders})
                    """,
                    normalized,
                )
                costs_by_id: dict[str, int] = {}
                for row in rows:
                    sample_id = str(row[0])
                    cost = int(row[1])
                    previous = costs_by_id.get(sample_id)
                    if previous is not None and previous != cost:
                        raise ValueError(
                            "manifest contains conflicting costs for "
                            f"sample_id={sample_id!r}."
                        )
                    costs_by_id[sample_id] = cost
                for sample_id in normalized:
                    if sample_id not in costs_by_id:
                        return covered
                    covered += 1

    def _prepare_schema(self) -> None:
        """Initialize a missing schema without serializing ready openers."""

        deadline = time.monotonic() + self.lock_wait_timeout
        last_contention: TimeoutError | None = None
        while True:
            if self._schema_ready():
                return
            try:
                with self._manifest_lock(blocking=False):
                    if self._schema_ready():
                        return
                    self._ensure_metadata()
                    self._ensure_index()
                    return
            except TimeoutError as error:
                last_contention = error

            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(
                    "timed out waiting for cost manifest schema initialization: "
                    f"{self.path}"
                ) from last_contention
            time.sleep(min(0.01, remaining))

    def _schema_ready(self) -> bool:
        """Return whether metadata and the committed SQLite schema are usable."""

        if not self._metadata_path.exists():
            return False
        try:
            self._ensure_metadata()
        except FileNotFoundError:
            return False

        self._index.execute(f"PRAGMA busy_timeout={_NONBLOCKING_SQLITE_TIMEOUT_MS}")
        try:
            try:
                current = self._index.execute(
                    "SELECT value FROM index_meta WHERE key = 'schema_version'"
                ).fetchone()
                stats = self._index.execute(
                    "SELECT cost_count FROM manifest_stats WHERE singleton = 1"
                ).fetchone()
            except sqlite3.OperationalError as error:
                detail = str(error).lower()
                if "no such table" in detail or "locked" in detail:
                    return False
                raise
        finally:
            self._index.execute(f"PRAGMA busy_timeout={self._sqlite_timeout_ms}")

        if current is None or stats is None:
            return False
        if current[0] != str(self.index_schema_version):
            raise ValueError(
                "unsupported cost index schema version: "
                f"{current[0]!r}; expected {self.index_schema_version}."
            )
        return True

    def _ensure_metadata(self) -> None:
        expected = {
            "schema_version": self.schema_version,
            "context": self.context.to_dict(),
        }
        if self._metadata_path.exists():
            try:
                actual = json.loads(self._metadata_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid cost manifest metadata: {self._metadata_path}"
                ) from error
            if not isinstance(actual, Mapping):
                raise ValueError(
                    f"invalid cost manifest metadata: {self._metadata_path}"
                )
            if actual != expected:
                raise CostManifestMismatch(
                    "cost manifest context does not match: "
                    f"expected={expected['context']!r}, "
                    f"found={actual.get('context')!r}."
                )
            return
        atomic_write_text(
            self._metadata_path,
            json.dumps(expected, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            default_mode=0o666,
        )

    def _ensure_index(self) -> None:
        """Create the persistent random-access index if it does not exist."""

        self._index.executescript(
            """
            CREATE TABLE IF NOT EXISTS index_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cost_rows (
                sample_id TEXT NOT NULL,
                shard TEXT NOT NULL,
                cost INTEGER NOT NULL,
                PRIMARY KEY (sample_id, shard)
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS cost_rows_by_sample
                ON cost_rows (sample_id);
            CREATE INDEX IF NOT EXISTS cost_rows_by_shard
                ON cost_rows (shard);
            CREATE TABLE IF NOT EXISTS manifest_stats (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                cost_count INTEGER NOT NULL CHECK (cost_count >= 0)
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS shard_state (
                shard TEXT PRIMARY KEY,
                device INTEGER NOT NULL,
                inode INTEGER NOT NULL,
                size INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                ctime_ns INTEGER NOT NULL,
                offset INTEGER NOT NULL,
                line_number INTEGER NOT NULL
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS active_claims (
                sample_id TEXT PRIMARY KEY,
                token TEXT NOT NULL,
                expires_at REAL NOT NULL
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS claim_log_state (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                device INTEGER NOT NULL,
                inode INTEGER NOT NULL,
                size INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                ctime_ns INTEGER NOT NULL,
                offset INTEGER NOT NULL,
                line_number INTEGER NOT NULL
            ) WITHOUT ROWID;
            """
        )
        current = self._index.execute(
            "SELECT value FROM index_meta WHERE key = 'schema_version'"
        ).fetchone()
        if current is None:
            self._index.execute(
                "INSERT INTO index_meta(key, value) VALUES ('schema_version', ?)",
                (str(self.index_schema_version),),
            )
        elif current[0] != str(self.index_schema_version):
            raise ValueError(
                "unsupported cost index schema version: "
                f"{current[0]!r}; expected {self.index_schema_version}."
            )
        stats = self._index.execute(
            "SELECT cost_count FROM manifest_stats WHERE singleton = 1"
        ).fetchone()
        if stats is None:
            row = self._index.execute(
                "SELECT COUNT(DISTINCT sample_id) FROM cost_rows"
            ).fetchone()
            cost_count = 0 if row is None else int(row[0])
            self._index.execute(
                "INSERT INTO manifest_stats(singleton, cost_count) VALUES (1, ?)",
                (cost_count,),
            )
        self._index.commit()

    def _load_shard_states(self) -> None:
        rows = self._index.execute(
            """
            SELECT shard, device, inode, size, mtime_ns, ctime_ns, offset,
                   line_number
            FROM shard_state
            """
        )
        self._shard_state = {
            self.path / str(shard): _ShardState(
                fingerprint=(
                    int(device),
                    int(inode),
                    int(size),
                    int(mtime_ns),
                    int(ctime_ns),
                ),
                offset=int(offset),
                line_number=int(line_number),
            )
            for (
                shard,
                device,
                inode,
                size,
                mtime_ns,
                ctime_ns,
                offset,
                line_number,
            ) in rows
        }

    def _load_shard_state(self, shard: Path) -> _ShardState | None:
        """Load one durable shard cursor without scanning every rank."""

        row = self._index.execute(
            """
            SELECT device, inode, size, mtime_ns, ctime_ns, offset,
                   line_number
            FROM shard_state
            WHERE shard = ?
            """,
            (shard.name,),
        ).fetchone()
        return (
            None
            if row is None
            else _ShardState(
                fingerprint=(
                    int(row[0]),
                    int(row[1]),
                    int(row[2]),
                    int(row[3]),
                    int(row[4]),
                ),
                offset=int(row[5]),
                line_number=int(row[6]),
            )
        )

    def _load_claim_state(self, *, load_active: bool = True) -> None:
        if type(load_active) is not bool:
            raise TypeError("load_active must be a boolean.")
        row = self._index.execute(
            """
            SELECT device, inode, size, mtime_ns, ctime_ns, offset, line_number
            FROM claim_log_state
            WHERE singleton = 1
            """
        ).fetchone()
        self._claims_state = (
            None
            if row is None
            else _ClaimState(
                fingerprint=(
                    int(row[0]),
                    int(row[1]),
                    int(row[2]),
                    int(row[3]),
                    int(row[4]),
                ),
                offset=int(row[5]),
                line_number=int(row[6]),
            )
        )
        if load_active:
            self._load_active_claims()

    def _load_claim_cursor(self) -> _ClaimState | None:
        """Load only the durable claim-log cursor.

        Append paths may have a stale in-memory cursor after a different
        process appended a claim event.  Reloading the cursor is deliberately
        separate from ``_load_claim_state``: the latter also selects every
        active claim, which is unnecessary while preparing one append.
        """

        row = self._index.execute(
            """
            SELECT device, inode, size, mtime_ns, ctime_ns, offset, line_number
            FROM claim_log_state
            WHERE singleton = 1
            """
        ).fetchone()
        return (
            None
            if row is None
            else _ClaimState(
                fingerprint=(
                    int(row[0]),
                    int(row[1]),
                    int(row[2]),
                    int(row[3]),
                    int(row[4]),
                ),
                offset=int(row[5]),
                line_number=int(row[6]),
            )
        )

    def _load_active_claims(self) -> None:
        """Refresh only the indexed active-claim snapshot."""

        rows = self._index.execute(
            "SELECT sample_id, token, expires_at FROM active_claims"
        )
        self._claims = {
            str(sample_id): _CostClaim(
                sample_id=str(sample_id),
                token=str(token),
                expires_at=float(expires_at),
            )
            for sample_id, token, expires_at in rows
        }

    def _load_active_claim(self, sample_id: str) -> _CostClaim | None:
        """Load one active claim by primary key without scanning the table."""

        row = self._index.execute(
            "SELECT token, expires_at FROM active_claims WHERE sample_id = ?",
            (sample_id,),
        ).fetchone()
        if row is None:
            self._claims.pop(sample_id, None)
            return None
        claim = _CostClaim(
            sample_id=sample_id,
            token=str(row[0]),
            expires_at=float(row[1]),
        )
        self._claims[sample_id] = claim
        return claim

    def _lookup_index(self, sample_id: str) -> int | None:
        rows = self._index.execute(
            "SELECT cost FROM cost_rows WHERE sample_id = ?",
            (sample_id,),
        ).fetchall()
        if not rows:
            return None
        cost = int(rows[0][0])
        if any(int(row[0]) != cost for row in rows[1:]):
            raise ValueError(
                f"manifest contains conflicting costs for sample_id={sample_id!r}."
            )
        return cost

    def _index_row(self, sample_id: str, shard: Path, cost: int) -> None:
        existing = self._lookup_index(sample_id)
        if existing is not None and existing != cost:
            raise ValueError(
                f"manifest contains conflicting costs for sample_id={sample_id!r}."
            )
        self._index.execute(
            """
            INSERT INTO cost_rows(sample_id, shard, cost)
            VALUES (?, ?, ?)
            ON CONFLICT(sample_id, shard) DO UPDATE SET cost = excluded.cost
            """,
            (sample_id, shard.name, cost),
        )
        if existing is None:
            self._index.execute(
                """
                UPDATE manifest_stats
                SET cost_count = cost_count + 1
                WHERE singleton = 1
                """
            )

    def _save_shard_state(self, shard: Path, state: _ShardState) -> None:
        device, inode, size, mtime_ns, ctime_ns = state.fingerprint
        self._index.execute(
            """
            INSERT INTO shard_state(
                shard, device, inode, size, mtime_ns, ctime_ns, offset,
                line_number
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(shard) DO UPDATE SET
                device = excluded.device,
                inode = excluded.inode,
                size = excluded.size,
                mtime_ns = excluded.mtime_ns,
                ctime_ns = excluded.ctime_ns,
                offset = excluded.offset,
                line_number = excluded.line_number
            """,
            (
                shard.name,
                device,
                inode,
                size,
                mtime_ns,
                ctime_ns,
                state.offset,
                state.line_number,
            ),
        )

    def _delete_shard_index(self, shard: Path) -> None:
        row = self._index.execute(
            """
            SELECT COUNT(*)
            FROM cost_rows AS target
            WHERE target.shard = ?
              AND NOT EXISTS (
                  SELECT 1
                  FROM cost_rows AS other
                  WHERE other.sample_id = target.sample_id
                    AND other.shard != target.shard
              )
            """,
            (shard.name,),
        ).fetchone()
        removed = 0 if row is None else int(row[0])
        self._index.execute("DELETE FROM cost_rows WHERE shard = ?", (shard.name,))
        self._index.execute("DELETE FROM shard_state WHERE shard = ?", (shard.name,))
        if removed:
            self._index.execute(
                """
                UPDATE manifest_stats
                SET cost_count = cost_count - ?
                WHERE singleton = 1
                """,
                (removed,),
            )

    def _save_claim_state(self, state: _ClaimState) -> None:
        device, inode, size, mtime_ns, ctime_ns = state.fingerprint
        self._index.execute(
            """
            INSERT INTO claim_log_state(
                singleton, device, inode, size, mtime_ns, ctime_ns, offset,
                line_number
            ) VALUES (1, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(singleton) DO UPDATE SET
                device = excluded.device,
                inode = excluded.inode,
                size = excluded.size,
                mtime_ns = excluded.mtime_ns,
                ctime_ns = excluded.ctime_ns,
                offset = excluded.offset,
                line_number = excluded.line_number
            """,
            (
                device,
                inode,
                size,
                mtime_ns,
                ctime_ns,
                state.offset,
                state.line_number,
            ),
        )

    def _clear_claim_index(self) -> None:
        self._index.execute("DELETE FROM active_claims")
        self._index.execute("DELETE FROM claim_log_state")
        self._claims.clear()
        self._claims_state = None

    @contextmanager
    def _local_lock(self, *, blocking: bool = True) -> Iterator[None]:
        """Guard one SQLite handle without allowing an unbounded wait.

        ``CostManifest`` is commonly shared by a planner and a background
        producer in one process.  A plain ``RLock`` acquire would let a slow
        suffix import strand the planner forever, even though the file locks
        below have bounded waits.  Nonblocking source calls can therefore
        fail fast and compute the exact value outside the manifest.
        """

        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        timeout = self.lock_wait_timeout if blocking else _NONBLOCKING_LOCAL_TIMEOUT
        acquired = self._lock.acquire(timeout=timeout)
        if not acquired:
            raise TimeoutError("timed out waiting for local cost manifest handle")
        try:
            if not blocking:
                self._index.execute(
                    f"PRAGMA busy_timeout={_NONBLOCKING_SQLITE_TIMEOUT_MS}"
                )
            yield
        finally:
            try:
                if not blocking:
                    try:
                        self._index.execute(
                            f"PRAGMA busy_timeout={self._sqlite_timeout_ms}"
                        )
                    except sqlite3.Error:
                        # Restoring a connection-local pragma is best effort;
                        # never mask the operation's original busy/error
                        # signal while releasing the local lock.
                        pass
            finally:
                self._lock.release()

    @contextmanager
    def _manifest_lock(
        self,
        *,
        wait_timeout: float | None = None,
        blocking: bool = True,
    ) -> Iterator[None]:
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        timeout = (
            wait_timeout
            if wait_timeout is not None
            else self.lock_wait_timeout
            if blocking
            else _NONBLOCKING_LOCK_TIMEOUT
        )
        with FileLock(self._manifest_lock_path, wait_timeout=timeout):
            yield

    @contextmanager
    def _claims_lock(
        self,
        *,
        wait_timeout: float | None = None,
        blocking: bool = True,
    ) -> Iterator[None]:
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        timeout = (
            wait_timeout
            if wait_timeout is not None
            else self.lock_wait_timeout
            if blocking
            else _NONBLOCKING_LOCK_TIMEOUT
        )
        with FileLock(self._claims_lock_path, wait_timeout=timeout):
            yield

    @contextmanager
    def _shard_lock(
        self,
        shard: Path | None = None,
        *,
        wait_timeout: float | None = None,
        blocking: bool = True,
    ) -> Iterator[None]:
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        timeout = (
            wait_timeout
            if wait_timeout is not None
            else self.lock_wait_timeout
            if blocking
            else _NONBLOCKING_LOCK_TIMEOUT
        )
        path = self._shard_lock_path if shard is None else self._shard_lock_for(shard)
        with FileLock(path, wait_timeout=timeout):
            yield

    def _shard_lock_for(self, shard: Path) -> Path:
        return self.path / f".{shard.stem}.lock"

    def _refresh_owned_shard_for_append(self, *, blocking: bool) -> None:
        """Make the owned shard cursor exact before appending one row.

        The caller holds this rank's shard lock.  Another manifest instance
        with the same rank may have appended since this instance last loaded
        its cursor.  Reuse a cursor already advanced in SQLite, then replay
        only the remaining suffix.  Nonblocking producers decline to replay a
        suffix so planner-adjacent work cannot inherit an unbounded scan.
        """

        durable = self._load_shard_state(self._shard_path)
        if durable is None:
            self._shard_state.pop(self._shard_path, None)
        else:
            self._shard_state[self._shard_path] = durable
        fingerprint = _file_state(self._shard_path)
        previous = self._shard_state.get(self._shard_path)
        if fingerprint is None:
            if previous is not None:
                if not blocking:
                    raise _CostManifestBusy("cost shard changed before append")
                self._delete_shard_index(self._shard_path)
                self._index.commit()
                self._shard_state.pop(self._shard_path, None)
            return
        if (
            previous is not None
            and previous.offset == fingerprint[2]
            and _same_file_version(previous.fingerprint, fingerprint)
        ):
            return
        if not blocking:
            raise _CostManifestBusy("cost shard has an unindexed suffix")
        if previous is not None and _requires_shard_reload(
            previous,
            fingerprint,
            path=self._shard_path,
        ):
            self._delete_shard_index(self._shard_path)
            self._index.commit()
            previous = None
            self._shard_state.pop(self._shard_path, None)
        self._read_shard(
            self._shard_path,
            fingerprint=fingerprint,
            offset=0 if previous is None else previous.offset,
            line_number=0 if previous is None else previous.line_number,
        )

    def _refresh_claims_for_append(
        self,
        *,
        blocking: bool,
        sample_id: str | None = None,
    ) -> None:
        """Make the shared claim cursor exact before appending one event.

        The caller holds ``.claims.lock``.  The durable SQLite state is loaded
        first so a stale instance cannot advance the cursor over another
        process's event.  Remaining JSONL work is replayed only by an explicit
        blocking path; best-effort producers report contention instead.
        """

        if sample_id is not None:
            sample_id = _nonempty_string(sample_id, "sample_id")
        self._claims_state = self._load_claim_cursor()
        fingerprint = _file_state(self._claims_path)
        previous = self._claims_state
        if fingerprint is None:
            if previous is not None:
                if not blocking:
                    raise _CostManifestBusy("cost claim log changed before append")
                self._clear_claim_index()
                self._index.commit()
            if sample_id is not None:
                self._load_active_claim(sample_id)
            return
        if (
            previous is not None
            and previous.offset == fingerprint[2]
            and _same_file_version(previous.fingerprint, fingerprint)
        ):
            if sample_id is not None:
                self._load_active_claim(sample_id)
            return
        if not blocking:
            raise _CostManifestBusy("cost claim log has an unindexed suffix")
        if previous is not None and _requires_shard_reload(
            previous,
            fingerprint,
            path=self._claims_path,
        ):
            self._clear_claim_index()
            self._index.commit()
            previous = None
        self._read_claims(
            fingerprint=fingerprint,
            offset=0 if previous is None else previous.offset,
            line_number=0 if previous is None else previous.line_number,
        )
        if sample_id is not None:
            self._load_active_claim(sample_id)

    def _append_cost_unlocked(self, sample_id: str, cost: int) -> None:
        payload = json.dumps(
            {"sample_id": sample_id, "cost": cost},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        _repair_incomplete_tail(self._shard_path)
        # Reload the durable cursor while the caller still owns the shard
        # lock.  A sibling process may have appended a row after this object
        # last refreshed; never advance a stale cursor over that suffix.
        previous = self._load_shard_state(self._shard_path)
        if previous is None:
            self._shard_state.pop(self._shard_path, None)
        else:
            self._shard_state[self._shard_path] = previous
        before = _file_state(self._shard_path)
        cursor_current = _cursor_matches(previous, before)
        with self._shard_path.open("a", encoding="utf-8") as handle:
            handle.write(payload + "\n")
            handle.flush()
        fingerprint = _file_state(self._shard_path)
        if fingerprint is not None:
            state = _ShardState(
                fingerprint=fingerprint,
                offset=fingerprint[2],
                line_number=1 if previous is None else previous.line_number + 1,
            )
            try:
                self._index_row(sample_id, self._shard_path, cost)
                if cursor_current:
                    self._save_shard_state(self._shard_path, state)
                self._index.commit()
            except BaseException:
                # The append-only row is intentionally retained as the
                # recovery source of truth.  Roll back the cursor/index so a
                # later refresh can replay that row after SQLite contention.
                try:
                    self._index.rollback()
                except BaseException:
                    pass
                raise
            if cursor_current:
                self._shard_state[self._shard_path] = state
            self._revision += 1

    def _append_claim_event_unlocked(self, event: Mapping[str, object]) -> None:
        self._append_claim_events_unlocked((event,))

    def _append_claim_events_unlocked(
        self,
        events: Iterable[Mapping[str, object]],
    ) -> None:
        """Append claim events and advance the claim cursor in one commit."""

        normalized = tuple(events)
        if not normalized:
            return
        payloads = tuple(
            json.dumps(event, ensure_ascii=False, separators=(",", ":"))
            for event in normalized
        )
        _repair_incomplete_tail(self._claims_path)
        # As with cost shards, do not let a stale claim cursor jump over an
        # event appended by another process.  The active-claim row can still
        # be updated immediately; the append-only log will be replayed from
        # the old cursor by a later maintenance refresh.
        previous = self._load_claim_cursor()
        self._claims_state = previous
        before = _file_state(self._claims_path)
        cursor_current = _cursor_matches(previous, before)
        with self._claims_path.open("a", encoding="utf-8") as handle:
            for payload in payloads:
                handle.write(payload + "\n")
            handle.flush()
        fingerprint = _file_state(self._claims_path)
        if fingerprint is None:
            return
        previous = self._claims_state
        state = _ClaimState(
            fingerprint=fingerprint,
            offset=fingerprint[2],
            line_number=(0 if previous is None else previous.line_number)
            + len(normalized),
        )
        try:
            self._index.execute("BEGIN")
            for offset, event in enumerate(normalized, start=1):
                self._apply_claim_event(
                    event,
                    line_number=(
                        (0 if previous is None else previous.line_number) + offset
                    ),
                )
            if cursor_current:
                self._save_claim_state(state)
            self._index.commit()
        except BaseException:
            try:
                self._index.rollback()
            except BaseException:
                pass
            # Restore only the affected sample.  This path is also used by
            # nonblocking foreground calls, so reloading every active claim
            # after a SQLite contention would recreate the cold-start scan we
            # are avoiding. Cleanup must not replace the original error.
            try:
                self._claims_state = self._load_claim_cursor()
            except BaseException:
                pass
            sample_ids = {
                event.get("sample_id")
                for event in normalized
                if isinstance(event.get("sample_id"), str)
                and bool(event.get("sample_id"))
            }
            for sample_id in sample_ids:
                try:
                    self._load_active_claim(str(sample_id))
                except BaseException:
                    pass
            raise
        if cursor_current:
            self._claims_state = state

    def _release_claim_unlocked(self, claim: _CostClaim) -> None:
        current = self._claims.get(claim.sample_id)
        if current is None or current.token != claim.token:
            return
        self._append_claim_event_unlocked(
            {
                "op": "release",
                "sample_id": claim.sample_id,
                "token": claim.token,
            }
        )

    def _refresh_unlocked(
        self,
        *,
        assume_locked: bool = False,
        blocking: bool = True,
    ) -> bool:
        if type(assume_locked) is not bool:
            raise TypeError("assume_locked must be a boolean.")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        snapshots: list[tuple[Path, StatFingerprint]] = []
        for shard in sorted(self.path.glob("costs.rank-*.jsonl")):
            fingerprint = _file_state(shard)
            if fingerprint is not None:
                snapshots.append((shard, fingerprint))
        snapshot_by_shard = dict(snapshots)
        changed = any(
            shard not in snapshot_by_shard
            or previous.offset != snapshot_by_shard[shard][2]
            or not _same_file_version(previous.fingerprint, snapshot_by_shard[shard])
            for shard, previous in self._shard_state.items()
        )
        changed = changed or any(
            shard not in self._shard_state for shard in snapshot_by_shard
        )
        if not changed:
            self._unindexed_shards.clear()
            return False
        # A foreground planner must never turn a changed/legacy log into a
        # synchronous replay.  The SQLite index is still a safe point lookup;
        # an explicit blocking maintenance/read call can advance the cursor
        # below when the append-only log has not been indexed yet.
        if not blocking:
            self._unindexed_shards = {
                shard
                for shard, previous in self._shard_state.items()
                if shard not in snapshot_by_shard
                or previous.offset != snapshot_by_shard[shard][2]
                or not _same_file_version(
                    previous.fingerprint, snapshot_by_shard[shard]
                )
            }
            self._unindexed_shards.update(
                shard for shard in snapshot_by_shard if shard not in self._shard_state
            )
            return True

        # Another process may already have imported the changed suffix into
        # the shared index while this instance retained an older local cursor.
        self._load_shard_states()
        # Recheck each file while holding only its rank-local append lock. This
        # lets rank 0 and rank 1 refresh concurrently; SQLite serializes only
        # the short index transactions performed by _read_shard().
        snapshots = []
        for shard in sorted(self.path.glob("costs.rank-*.jsonl")):
            fingerprint = _file_state(shard)
            if fingerprint is not None:
                snapshots.append((shard, fingerprint))
        snapshot_by_shard = dict(snapshots)
        for shard in tuple(self._shard_state):
            if shard not in snapshot_by_shard:
                # A replace/delete can make a shard disappear briefly. Take
                # its lock and recheck before deleting the durable index.
                with self._shard_lock(shard, blocking=True):
                    if _file_state(shard) is None:
                        self._delete_shard_index(shard)
                        self._shard_state.pop(shard, None)
                    else:
                        fingerprint = _file_state(shard)
                        if fingerprint is not None:
                            snapshots.append((shard, fingerprint))
                            snapshot_by_shard[shard] = fingerprint

        for shard, fingerprint in snapshots:
            lock_context = (
                nullcontext()
                if assume_locked
                else self._shard_lock(shard, blocking=True)
            )
            with lock_context:
                current_fingerprint = _file_state(shard)
                if current_fingerprint is None:
                    continue
                fingerprint = current_fingerprint
                previous = self._shard_state.get(shard)
                if previous is not None and _requires_shard_reload(
                    previous,
                    fingerprint,
                    path=shard,
                ):
                    self._delete_shard_index(shard)
                    self._shard_state.pop(shard, None)
                    self._index.commit()

                previous = self._shard_state.get(shard)
                if (
                    previous is not None
                    and previous.offset == fingerprint[2]
                    and _same_file_version(previous.fingerprint, fingerprint)
                ):
                    continue
                self._read_shard(
                    shard,
                    fingerprint=fingerprint,
                    offset=0 if previous is None else previous.offset,
                    line_number=0 if previous is None else previous.line_number,
                )
        self._index.commit()
        # Keep a conservative dirty set for a growing/incomplete file or a
        # writer that committed its log before its cursor transaction. A
        # nonblocking publisher must quarantine itself until maintenance has
        # indexed that suffix; extra direct computation is safe and bounded.
        current_snapshots: list[tuple[Path, StatFingerprint]] = []
        for shard in sorted(self.path.glob("costs.rank-*.jsonl")):
            fingerprint = _file_state(shard)
            if fingerprint is not None:
                current_snapshots.append((shard, fingerprint))
        current_by_shard = dict(current_snapshots)
        self._unindexed_shards = {
            shard
            for shard, state in self._shard_state.items()
            if shard not in current_by_shard
            or state.offset != current_by_shard[shard][2]
            or not _same_file_version(state.fingerprint, current_by_shard[shard])
        }
        self._unindexed_shards.update(
            shard for shard in current_by_shard if shard not in self._shard_state
        )
        self._revision += 1
        return bool(self._unindexed_shards)

    def _refresh_claims_unlocked(
        self,
        *,
        assume_locked: bool = False,
        blocking: bool = True,
    ) -> None:
        if type(assume_locked) is not bool:
            raise TypeError("assume_locked must be a boolean.")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        fingerprint = _file_state(self._claims_path)
        previous = self._claims_state
        changed = (
            previous is not None or bool(self._claims)
            if fingerprint is None
            else previous is None
            or previous.offset != fingerprint[2]
            or not _same_file_version(previous.fingerprint, fingerprint)
        )
        if not changed:
            return
        if not blocking:
            # New writers update ``active_claims`` in the same short SQLite
            # transaction as the claim-log append.  Do not replay or select
            # the whole claim table on a planner thread; callers that need a
            # claim use ``_load_active_claim(sample_id)`` under the claim
            # lock.  Refreshing the durable cursor here is a single-row
            # operation and is useful to a later append path.
            self._claims_state = self._load_claim_cursor()
            return
        if not assume_locked:
            with self._claims_lock(blocking=True):
                self._refresh_claims_unlocked(
                    assume_locked=True,
                    blocking=True,
                )
            return

        # Reuse a cursor and active-claim set advanced by another process.
        self._load_claim_state()
        fingerprint = _file_state(self._claims_path)
        previous = self._claims_state
        if fingerprint is None:
            if previous is not None or self._claims:
                self._clear_claim_index()
                self._index.commit()
            return
        if previous is not None:
            if previous.offset == fingerprint[2] and _same_file_version(
                previous.fingerprint, fingerprint
            ):
                return
            if _requires_shard_reload(
                previous,
                fingerprint,
                path=self._claims_path,
            ):
                self._clear_claim_index()
                self._index.commit()
                previous = None
        self._read_claims(
            fingerprint=fingerprint,
            offset=0 if previous is None else previous.offset,
            line_number=0 if previous is None else previous.line_number,
        )

    def _read_claims(
        self,
        *,
        fingerprint: StatFingerprint,
        offset: int,
        line_number: int,
    ) -> None:
        try:
            with self._claims_path.open("rb") as handle:
                handle.seek(offset)
                consumed = offset
                pending = 0
                pending_sample_ids: set[str] = set()
                transaction_open = False

                def commit_chunk() -> None:
                    nonlocal fingerprint, pending, transaction_open
                    current_fingerprint = _file_state(self._claims_path)
                    if (
                        current_fingerprint is not None
                        and current_fingerprint[2] == consumed
                    ):
                        fingerprint = current_fingerprint
                    state = _ClaimState(
                        fingerprint=fingerprint,
                        offset=consumed,
                        line_number=line_number,
                    )
                    self._save_claim_state(state)
                    self._index.commit()
                    self._claims_state = state
                    pending = 0
                    pending_sample_ids.clear()
                    transaction_open = False

                try:
                    while True:
                        raw_line = handle.readline()
                        if not raw_line:
                            break
                        if not raw_line.endswith(b"\n"):
                            break
                        consumed = handle.tell()
                        line_number += 1
                        raw_line = raw_line[:-1]
                        if not raw_line:
                            continue
                        line = raw_line.decode("utf-8")
                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError as error:
                            raise ValueError(
                                "invalid cost claim row: "
                                f"{self._claims_path}:{line_number}"
                            ) from error
                        if not transaction_open:
                            self._index.execute("BEGIN")
                            transaction_open = True
                        if isinstance(event, Mapping):
                            sample_id = event.get("sample_id")
                            if isinstance(sample_id, str) and sample_id:
                                pending_sample_ids.add(sample_id)
                        self._apply_claim_event(event, line_number=line_number)
                        pending += 1
                        if pending >= _INDEX_BATCH_ROWS:
                            commit_chunk()
                    if not transaction_open:
                        self._index.execute("BEGIN")
                        transaction_open = True
                    commit_chunk()
                except BaseException:
                    if transaction_open or self._index.in_transaction:
                        try:
                            self._index.rollback()
                        except BaseException:
                            pass
                    # ``_apply_claim_event`` updates the in-memory claim map
                    # before SQLite writes. Restore only samples touched by
                    # the rolled-back chunk; reloading the whole active-claim
                    # table here would turn an error path into another large
                    # foreground scan and could mask the original exception.
                    for sample_id in tuple(pending_sample_ids):
                        try:
                            self._load_active_claim(sample_id)
                        except BaseException:
                            pass
                    raise
        except FileNotFoundError:
            return

    def _apply_claim_event(self, event: object, *, line_number: int) -> None:
        if not isinstance(event, Mapping):
            raise TypeError(
                f"cost claim row must be an object: {self._claims_path}:{line_number}"
            )
        operation = event.get("op")
        sample_id = _nonempty_string(event.get("sample_id"), "sample_id")
        token = _nonempty_string(event.get("token"), "claim token")
        if operation == "claim":
            expires_at = _finite_positive_float(
                event.get("expires_at"), "claim expires_at"
            )
            claim = _CostClaim(sample_id, token, expires_at)
            self._claims[sample_id] = claim
            self._index.execute(
                """
                INSERT INTO active_claims(sample_id, token, expires_at)
                VALUES (?, ?, ?)
                ON CONFLICT(sample_id) DO UPDATE SET
                    token = excluded.token,
                    expires_at = excluded.expires_at
                """,
                (claim.sample_id, claim.token, claim.expires_at),
            )
            return
        if operation == "release":
            current = self._claims.get(sample_id)
            if current is not None and current.token == token:
                self._claims.pop(sample_id, None)
                self._index.execute(
                    "DELETE FROM active_claims WHERE sample_id = ? AND token = ?",
                    (sample_id, token),
                )
            return
        raise ValueError(
            f"invalid cost claim operation at {self._claims_path}:{line_number}"
        )

    def _read_shard(
        self,
        shard: Path,
        *,
        fingerprint: StatFingerprint,
        offset: int,
        line_number: int,
    ) -> None:
        """Read complete JSONL rows from ``offset`` to the current EOF."""

        try:
            with shard.open("rb") as handle:
                handle.seek(offset)
                consumed = offset
                pending = 0
                transaction_open = False

                def commit_chunk() -> None:
                    nonlocal fingerprint, pending, transaction_open
                    current_fingerprint = _file_state(shard)
                    if (
                        current_fingerprint is not None
                        and current_fingerprint[2] == consumed
                    ):
                        fingerprint = current_fingerprint
                    state = _ShardState(
                        fingerprint=fingerprint,
                        offset=consumed,
                        line_number=line_number,
                    )
                    self._save_shard_state(shard, state)
                    self._index.commit()
                    self._shard_state[shard] = state
                    pending = 0
                    transaction_open = False

                try:
                    while True:
                        raw_line = handle.readline()
                        if not raw_line:
                            break
                        if not raw_line.endswith(b"\n"):
                            break
                        consumed = handle.tell()
                        line_number += 1
                        raw_line = raw_line[:-1]
                        if not raw_line:
                            continue
                        line = raw_line.decode("utf-8")
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError as error:
                            raise ValueError(
                                f"invalid cost manifest row: {shard}:{line_number}"
                            ) from error
                        if not isinstance(row, Mapping):
                            raise TypeError(
                                "cost manifest row must be an object: "
                                f"{shard}:{line_number}"
                            )
                        sample_id = _nonempty_string(row.get("sample_id"), "sample_id")
                        cost = _positive_int(row.get("cost"), "cost")
                        if not transaction_open:
                            self._index.execute("BEGIN")
                            transaction_open = True
                        self._index_row(sample_id, shard, cost)
                        pending += 1
                        if pending >= _INDEX_BATCH_ROWS:
                            commit_chunk()
                    if not transaction_open:
                        self._index.execute("BEGIN")
                        transaction_open = True
                    commit_chunk()
                except BaseException:
                    if transaction_open or self._index.in_transaction:
                        try:
                            self._index.rollback()
                        except BaseException:
                            pass
                    raise
        except FileNotFoundError:
            return


@runtime_checkable
class CostSource(Protocol):
    """Planner protocol for cost sources needing the sample index."""

    def cost_for(self, index: int, row: Any) -> int: ...


class ManifestCostSource:
    """Consume durable costs while a bounded producer fills manifest misses."""

    cost_row_required = False

    def __init__(
        self,
        manifest: CostManifest,
        cost_fn: Callable[[Any], int],
        sample_id: Callable[[int], str],
        prefetch: Callable[[int], bool] | None = None,
        prefetch_window: int = _DEFAULT_PREFETCH_WINDOW,
        *,
        claim_timeout: float = 300.0,
        wait_timeout: float = _DEFAULT_WAIT_TIMEOUT,
        poll_interval: float = 0.05,
    ) -> None:
        if not isinstance(manifest, CostManifest):
            raise TypeError("manifest must be a CostManifest.")
        if not callable(cost_fn):
            raise TypeError("cost_fn must be callable.")
        if not callable(sample_id):
            raise TypeError("sample_id must be callable.")
        if prefetch is not None and not callable(prefetch):
            raise TypeError("prefetch must be callable or None.")
        if isinstance(prefetch_window, bool) or not isinstance(prefetch_window, int):
            raise TypeError("prefetch_window must be an integer.")
        if prefetch_window < 0:
            raise ValueError("prefetch_window must be non-negative.")
        claim_timeout = positive_float("claim_timeout", claim_timeout)
        wait_timeout = positive_float("wait_timeout", wait_timeout)
        poll_interval = positive_float("poll_interval", poll_interval)
        self.manifest = manifest
        self.cost_fn = cost_fn
        self.sample_id = sample_id
        self._prefetch_submit = prefetch
        self.prefetch_window = prefetch_window
        self.claim_timeout = claim_timeout
        self.wait_timeout = wait_timeout
        self.poll_interval = poll_interval
        self._producer_lock = threading.Lock()
        self._producer_queue: Queue[int] = Queue(maxsize=max(1, prefetch_window))
        self._producer_pending: set[int] = set()
        self._producer_errors: dict[int, BaseException] = {}
        self._producer_thread: threading.Thread | None = None
        self._producer_closed = threading.Event()
        self._cost_row: Callable[[int], Any] | None = None
        self._wait_stats_lock = threading.Lock()
        self._wait_count = 0
        self._wait_total_seconds = 0.0
        self._ready_lock = threading.Lock()
        self._ready_frontier = 0
        self._ready_manifest_revision: int | None = None

    def bind(self, cost_row: Callable[[int], Any]) -> None:
        """Bind the dataset row accessor used by the built-in producer.

        Loading plans call this automatically. The queue and worker thread are
        process-local training work; only published manifest rows are durable.
        """

        if not callable(cost_row):
            raise TypeError("cost_row must be callable.")
        with self._producer_lock:
            if self._producer_closed.is_set():
                raise RuntimeError("ManifestCostSource is closed.")
            if self._cost_row is not None and self._cost_row != cost_row:
                raise RuntimeError(
                    "ManifestCostSource is already bound to another dataset."
                )
            self._cost_row = cost_row

    @property
    def prefetch_enabled(self) -> bool:
        """Whether this source can submit work to a cost producer."""

        return not self._producer_closed.is_set() and self.prefetch_window > 0 and (
            self._prefetch_submit is not None or self._cost_row is not None
        )

    def ready(self, sample_count: int) -> bool:
        """Return whether the durable manifest covers this dataset revision.

        Row count is only a cheap negative gate: stale or unrelated rows cannot
        substitute for a missing expected sample ID. The source verifies the
        current dataset's IDs against the durable random-access index and keeps
        a process-local dense frontier so incomplete warmup epochs only revisit
        the first previously missing suffix.
        """

        expected = _non_negative_int(sample_count, "sample_count")
        with self._ready_lock:
            while True:
                actual = len(self.manifest)
                if actual < expected:
                    return False
                revision = self.manifest._revision
                if self._ready_manifest_revision != revision:
                    self._ready_frontier = 0
                    self._ready_manifest_revision = revision
                if self._ready_frontier > expected:
                    raise RuntimeError(
                        "cost readiness sample_count decreased after coverage was verified."
                    )
                if self._ready_frontier == expected:
                    return True
                start = self._ready_frontier
                covered = self.manifest._covered_prefix(
                    self.sample_id(index) for index in range(start, expected)
                )
                self._ready_frontier += covered
                if self.manifest._revision != revision:
                    self._ready_frontier = 0
                    continue
                return self._ready_frontier == expected

    def cost_for(self, index: int, row: Any) -> int:
        """Wait for and return a producer-published cost.

        ``row`` is accepted for the public ``CostSource`` protocol but is never
        passed to ``cost_fn`` on this foreground consumer path.
        """

        del row
        resolved_index = _non_negative_int(index, "index")
        sample_id = _nonempty_string(self.sample_id(resolved_index), "sample_id")
        started: float | None = None
        deadline = time.monotonic() + self.wait_timeout
        while True:
            try:
                cached = _manifest_call(
                    lambda: _call_manifest_method(
                        self.manifest._lookup,
                        sample_id,
                        blocking=False,
                    )
                )
            except _CostManifestBusy:
                cached = None
            if cached is not None:
                # A producer error is process-local. Another rank may have
                # published the durable row after this rank's worker failed;
                # the durable value is authoritative in that case.
                self._clear_producer_error(resolved_index)
                if started is not None:
                    self._record_wait(resolved_index, time.monotonic() - started)
                return cached
            self._raise_producer_error(resolved_index)
            if not self.prefetch_enabled:
                raise RuntimeError(
                    "cost manifest miss has no producer; pass ManifestCostSource "
                    "to LoadingPlan.costs() so it can bind the dataset producer, "
                    "or configure an explicit prefetch callback."
                )
            if started is None:
                started = time.monotonic()
            self.prefetch_indexes((resolved_index,))
            self._wait_for_cost(
                resolved_index,
                sample_id,
                deadline=deadline,
                started=started,
            )

    def _try_compute(
        self,
        sample_id: str,
        row: Any,
        *,
        blocking: bool,
        deadline: float | None = None,
    ) -> int | None:
        """Compute and publish one miss without waiting for another owner."""

        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        cached = _manifest_call(
            lambda: _call_manifest_method(
                self.manifest._lookup,
                sample_id,
                blocking=blocking,
            )
        )
        if cached is not None:
            return cached
        with _durable_write_gate(
            self.manifest,
            blocking=blocking,
            deadline=deadline,
        ):
            claim = _manifest_call(
                lambda: _call_manifest_method(
                    self.manifest._try_claim,
                    sample_id,
                    lease_seconds=self.claim_timeout,
                    blocking=blocking,
                )
            )
        if claim is None:
            # A concurrent publisher may have completed between the first
            # lookup and the claim transition. Re-read once so that race is
            # reported as a cache hit rather than as a busy sample.
            return _manifest_call(
                lambda: _call_manifest_method(
                    self.manifest._lookup,
                    sample_id,
                    blocking=blocking,
                )
            )
        try:
            cost = _positive_int(self.cost_fn(row), "cost")
            published = self._publish_claim_with_retry(
                claim,
                cost,
                blocking=blocking,
                deadline=deadline,
            )
            return published
        except _CostManifestBusy:
            # Publication can lose the lock after an expensive calculation.
            # The lease may remain visible until it expires; do not turn this
            # normal contention into a producer-fatal error.
            _release_claim_best_effort(
                self.manifest,
                claim,
                blocking=blocking,
            )
            raise
        except BaseException:
            # Keep the original cost-function failure if the best-effort
            # cleanup races with another manifest writer.
            _release_claim_best_effort(
                self.manifest,
                claim,
                blocking=blocking,
            )
            raise

    def _publish_claim_with_retry(
        self,
        claim: _CostClaim,
        cost: int,
        *,
        blocking: bool,
        deadline: float | None,
    ) -> int | None:
        """Publish one computed value without abandoning its ownership claim.

        Durable publication is deliberately serialized by
        :func:`_durable_write_gate`, while the expensive cost calculation stays
        outside that gate.  A blocking producer keeps retrying the same claim
        when SQLite or a file lock is busy, so contention cannot force a
        second expensive computation (or leave an unreleased claim behind).
        """

        while True:
            try:
                with _durable_write_gate(
                    self.manifest,
                    blocking=blocking,
                    deadline=deadline,
                ):
                    return _manifest_call(
                        lambda: _call_manifest_method(
                            self.manifest._publish_claim,
                            claim,
                            cost,
                            blocking=blocking,
                        )
                    )
            except _CostManifestBusy:
                if not blocking or deadline is None:
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise
                time.sleep(min(self.poll_interval, remaining))

    def _publish_claims_with_retry(
        self,
        claim_costs: Iterable[tuple[_CostClaim, int]],
        *,
        blocking: bool,
        deadline: float | None,
    ) -> dict[str, int | None]:
        """Retry one batch publication without recomputing its costs."""

        while True:
            try:
                with _durable_write_gate(
                    self.manifest,
                    blocking=blocking,
                    deadline=deadline,
                ):
                    return _manifest_call(
                        lambda: _call_manifest_method(
                            self.manifest._publish_claims,
                            claim_costs,
                            blocking=blocking,
                        )
                    )
            except _CostManifestBusy:
                if not blocking or deadline is None:
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise
                time.sleep(min(self.poll_interval, remaining))

    def try_compute_if_missing(self, index: int, row: Any) -> int | None:
        """Try one indexed miss without waiting for an active owner.

        A cached or durably published cost is returned as an integer. ``None``
        means that another process currently owns the sample, or that this
        caller lost its lease before it could publish; callers can then move
        on to an independent sample.
        """

        return self._try_compute_index(index, row, blocking=False)

    def _try_compute_index(
        self,
        index: int,
        row: Any,
        *,
        blocking: bool,
    ) -> int | None:
        resolved_index = _non_negative_int(index, "index")
        sample_id = _nonempty_string(self.sample_id(resolved_index), "sample_id")
        try:
            return self._try_compute(sample_id, row, blocking=blocking)
        except _CostManifestBusy:
            return None

    def _wait_for_cost(
        self,
        index: int,
        sample_id: str,
        *,
        deadline: float,
        started: float,
    ) -> None:
        if time.monotonic() >= deadline:
            try:
                cached = _manifest_call(
                    lambda: _call_manifest_method(
                        self.manifest._lookup,
                        sample_id,
                        blocking=False,
                    )
                )
            except _CostManifestBusy:
                cached = None
            if cached is not None:
                self._clear_producer_error(index)
                return
            self._raise_producer_error(index)
            elapsed = time.monotonic() - started
            _write_cost_diagnostic(
                write_warning,
                "timed out waiting for a producer-published cost",
                event="cost_wait_timeout",
                fields={
                    "index": index,
                    "wait_seconds": elapsed,
                    "wait_timeout_seconds": self.wait_timeout,
                    "manifest_path": self.manifest.path,
                    "rank": self.manifest.rank,
                },
            )
            raise TimeoutError(
                "timed out waiting for a producer-published cost: "
                f"index={index}, sample_id={sample_id!r}, "
                f"wait_seconds={elapsed:.3f}."
            )
        delay = self.poll_interval
        delay = min(delay, max(0.0, deadline - time.monotonic()))
        if delay > 0.0:
            time.sleep(delay)

    def prefetch_indexes(self, indexes: Iterable[int]) -> int:
        """Submit up to ``prefetch_window`` available planner indexes."""

        if not self.prefetch_enabled:
            return 0
        accepted = 0
        for index in indexes:
            if accepted >= self.prefetch_window:
                break
            resolved = _non_negative_int(index, "index")
            sample_id = _nonempty_string(self.sample_id(resolved), "sample_id")
            try:
                cached = _manifest_call(
                    lambda: _call_manifest_method(
                        self.manifest._lookup,
                        sample_id,
                        blocking=False,
                    )
                )
                active = _manifest_call(
                    lambda: _call_manifest_method(
                        self.manifest._has_active_claim,
                        sample_id,
                        blocking=False,
                    )
                )
            except _CostManifestBusy:
                continue
            if cached is not None or active:
                continue
            if self._prefetch_submit is not None:
                accepted += int(self._prefetch_submit(resolved))
                continue
            accepted += int(self._submit_internal(resolved))
        return accepted

    def compute_if_missing(self, index: int, row: Any) -> int:
        """Synchronously compute a miss, or wait for the active producer."""

        resolved_index = _non_negative_int(index, "index")
        sample_id = _nonempty_string(self.sample_id(resolved_index), "sample_id")
        deadline = time.monotonic() + self.wait_timeout
        started = time.monotonic()
        waited = False
        while True:
            try:
                published = self._try_compute(
                    sample_id,
                    row,
                    blocking=True,
                    deadline=deadline,
                )
            except _CostManifestBusy:
                published = None
                waited = True
            if published is not None:
                if waited:
                    self._record_wait(resolved_index, time.monotonic() - started)
                return published
            if time.monotonic() >= deadline:
                elapsed = time.monotonic() - started
                _write_cost_diagnostic(
                    write_warning,
                    "timed out waiting to compute or observe a durable cost",
                    event="cost_producer_wait_timeout",
                    fields={
                        "index": resolved_index,
                        "wait_seconds": elapsed,
                        "wait_timeout_seconds": self.wait_timeout,
                        "manifest_path": self.manifest.path,
                        "rank": self.manifest.rank,
                    },
                )
                raise TimeoutError(
                    "timed out waiting to compute or observe a durable cost: "
                    f"index={resolved_index}, sample_id={sample_id!r}, "
                    f"wait_seconds={elapsed:.3f}."
                )
            waited = True
            time.sleep(
                min(self.poll_interval, max(0.0, deadline - time.monotonic()))
            )

    def close(self) -> None:
        """Stop the process-local producer without touching durable costs."""

        self._producer_closed.set()
        with self._producer_lock:
            thread = self._producer_thread
        if thread is not None and thread is not threading.current_thread():
            # A cost function may be in the middle of an expensive call. Wait
            # for it to leave before draining the queue so close() guarantees
            # no background publication can occur after it returns.
            thread.join()
        if thread is not threading.current_thread():
            self._discard_pending_work()

    def _submit_internal(self, index: int) -> bool:
        with self._producer_lock:
            if self._producer_closed.is_set():
                return False
            if index in self._producer_errors or index in self._producer_pending:
                return False
            if self._cost_row is None:
                return False
            if self._producer_thread is None or not self._producer_thread.is_alive():
                self._producer_thread = threading.Thread(
                    target=self._produce,
                    name="anydataset-cost-producer",
                    daemon=True,
                )
                self._producer_thread.start()
            self._producer_pending.add(index)
            try:
                self._producer_queue.put_nowait(index)
            except Full:
                self._producer_pending.remove(index)
                return False
            return True

    def _produce_batch(self, indexes: list[int]) -> dict[int, BaseException]:
        """Compute a FIFO group and publish owned results together."""

        cost_row = self._cost_row
        if cost_row is None:
            raise RuntimeError("cost producer lost its dataset binding.")

        def finish_unclaimed(index: int, sample_id: str) -> BaseException | None:
            """Finish a row that became cached/claimed during batch setup."""

            try:
                cached = _manifest_call(
                    lambda: _call_manifest_method(
                        self.manifest._lookup,
                        sample_id,
                        blocking=True,
                    )
                )
                if cached is not None:
                    return None
                active = _manifest_call(
                    lambda: _call_manifest_method(
                        self.manifest._has_active_claim,
                        sample_id,
                        blocking=True,
                    )
                )
                if active:
                    self.compute_if_missing(index, cost_row(index))
                    return None
                self.compute_if_missing(index, cost_row(index))
                return None
            except BaseException as error:
                return error

        if len(indexes) == 1:
            index = indexes[0]
            sample_id = _nonempty_string(self.sample_id(index), "sample_id")
            error = finish_unclaimed(index, sample_id)
            return {} if error is None else {index: error}

        errors: dict[int, BaseException] = {}
        sample_ids = tuple(
            _nonempty_string(self.sample_id(index), "sample_id") for index in indexes
        )
        if len(set(sample_ids)) != len(sample_ids):
            # A duplicated sample ID cannot be claimed twice in one batch. Keep
            # the established single-item semantics for this unusual mapping.
            for index in indexes:
                try:
                    self.compute_if_missing(index, cost_row(index))
                except BaseException as error:
                    errors[index] = error
            return errors

        deadline = time.monotonic() + self.wait_timeout
        try:
            with _durable_write_gate(
                self.manifest,
                blocking=True,
                deadline=deadline,
            ):
                claims = _manifest_call(
                    lambda: _call_manifest_method(
                        self.manifest._try_claim_many,
                        sample_ids,
                        lease_seconds=self.claim_timeout,
                        blocking=True,
                    )
                )
        except _CostManifestBusy:
            for index in indexes:
                try:
                    self.compute_if_missing(index, cost_row(index))
                except BaseException as error:
                    errors[index] = error
            return errors

        claimed_costs: list[tuple[_CostClaim, int]] = []
        claimed_rows: dict[str, Any] = {}
        for index, sample_id in zip(indexes, sample_ids, strict=True):
            claim = claims.get(sample_id)
            if claim is None:
                error = finish_unclaimed(index, sample_id)
                if error is not None:
                    errors[index] = error
                continue
            try:
                row = cost_row(index)
                claimed_rows[sample_id] = row
                claimed_costs.append((claim, _positive_int(self.cost_fn(row), "cost")))
            except BaseException as error:
                errors[index] = error
                _release_claim_best_effort(self.manifest, claim, blocking=True)

        if not claimed_costs:
            return errors
        claimed_sample_ids = {claim.sample_id for claim, _cost in claimed_costs}
        try:
            published = self._publish_claims_with_retry(
                claimed_costs,
                blocking=True,
                deadline=deadline,
            )
        except BaseException as error:
            for claim, _cost in claimed_costs:
                _release_claim_best_effort(self.manifest, claim, blocking=True)
            for index, sample_id in zip(indexes, sample_ids, strict=True):
                if sample_id in claimed_sample_ids:
                    errors.setdefault(index, error)
            return errors

        for index, sample_id in zip(indexes, sample_ids, strict=True):
            if sample_id not in claimed_sample_ids:
                continue
            result = published.get(sample_id)
            if result is not None:
                continue
            # The lease was replaced while the cost was being calculated. Use
            # the normal single-flight path to observe or reacquire ownership.
            try:
                self.compute_if_missing(index, claimed_rows[sample_id])
            except BaseException as error:
                errors[index] = error
        return errors

    def _produce(self) -> None:
        try:
            while not self._producer_closed.is_set():
                try:
                    index = self._producer_queue.get(
                        timeout=_PRODUCER_QUEUE_POLL_SECONDS
                    )
                except Empty:
                    with self._producer_lock:
                        if self._producer_queue.empty():
                            return
                    continue
                batch = [index]
                while len(batch) < _PRODUCER_BATCH_SIZE:
                    try:
                        batch.append(self._producer_queue.get_nowait())
                    except Empty:
                        break
                errors: dict[int, BaseException]
                try:
                    if self._producer_closed.is_set():
                        errors = {}
                    else:
                        errors = self._produce_batch(batch)
                except BaseException as error:
                    errors = {item: error for item in batch}
                for item in batch:
                    error = errors.get(item)
                    if error is not None:
                        with self._producer_lock:
                            self._producer_errors.setdefault(item, error)
                        try:
                            write_warning(
                                "cost",
                                "background cost producer failed",
                                event="cost_producer_error",
                                fields={
                                    "index": item,
                                    "error_type": type(error).__name__,
                                    "error": str(error)[:500],
                                    "manifest_path": self.manifest.path,
                                    "rank": self.manifest.rank,
                                },
                            )
                        except BaseException:
                            # Logging is diagnostic and must not leave the worker
                            # thread dead with its queue item marked unfinished.
                            pass
                with self._producer_lock:
                    for item in batch:
                        self._producer_pending.discard(item)
                for _item in batch:
                    self._producer_queue.task_done()
        finally:
            with self._producer_lock:
                if self._producer_thread is threading.current_thread():
                    self._producer_thread = None

    def _discard_pending_work(self) -> None:
        """Drop queued process-local work after the worker has stopped."""

        with self._producer_lock:
            self._producer_pending.clear()
            while True:
                try:
                    self._producer_queue.get_nowait()
                except Empty:
                    break
                else:
                    self._producer_queue.task_done()

    def _raise_producer_error(self, index: int) -> None:
        with self._producer_lock:
            error = self._producer_errors.get(index)
        if error is not None:
            raise RuntimeError(
                f"background cost producer failed for index={index}."
            ) from error

    def _clear_producer_error(self, index: int) -> None:
        with self._producer_lock:
            self._producer_errors.pop(index, None)

    def _record_wait(self, index: int, elapsed: float) -> None:
        with self._wait_stats_lock:
            self._wait_count += 1
            self._wait_total_seconds += elapsed
            count = self._wait_count
            total = self._wait_total_seconds
        _write_cost_diagnostic(
            write_info,
            "waited for producer-published costs",
            event="cost_wait",
            fields={
                "index": index,
                "last_wait_seconds": elapsed,
                "total_wait_seconds": total,
                "average_wait_seconds": total / count,
                "wait_count": count,
                "manifest_path": self.manifest.path,
                "rank": self.manifest.rank,
            },
        )

    def __call__(self, row: Any) -> int:
        raise TypeError(
            "ManifestCostSource needs the sample index; pass it to LoadingPlan.costs()."
        )


def _write_cost_diagnostic(
    writer: Callable[..., None],
    message: str,
    *,
    event: str,
    fields: Mapping[str, object],
) -> None:
    """Write cost diagnostics without changing the operation's outcome.

    Cost planning remains correct when the persistent run-log sink is
    unavailable (for example, a read-only ``ANYDATASET_HOME``). Diagnostics
    are useful but must not replace a successful cost or a deliberate timeout
    with a filesystem error.
    """

    try:
        writer("cost", message, event=event, fields=fields)
    except Exception:
        return


@contextmanager
def _durable_write_gate(
    manifest: CostManifest,
    *,
    blocking: bool,
    deadline: float | None = None,
) -> Iterator[None]:
    """Serialize short durable writes for one manifest in this process."""

    if type(blocking) is not bool:
        raise TypeError("blocking must be a boolean.")
    key = str(manifest.path.expanduser().resolve())
    with _DURABLE_WRITE_LOCKS_GUARD:
        gate = _DURABLE_WRITE_LOCKS.setdefault(key, threading.Lock())
    if not blocking:
        acquired = gate.acquire(blocking=False)
    elif deadline is None:
        gate.acquire()
        acquired = True
    else:
        remaining = deadline - time.monotonic()
        acquired = remaining > 0.0 and gate.acquire(timeout=remaining)
    if not acquired:
        raise _CostManifestBusy("cost manifest durable write gate is busy")
    try:
        yield
    finally:
        gate.release()


def _manifest_call(operation: Callable[[], Any]) -> Any:
    """Convert bounded lock contention into a source-local busy signal."""

    try:
        return operation()
    except (FileLockError, TimeoutError) as error:
        raise _CostManifestBusy("cost manifest is busy") from error
    except sqlite3.OperationalError as error:
        if "locked" in str(error).lower():
            raise _CostManifestBusy("cost manifest index is busy") from error
        raise


def _call_manifest_method(
    method: Callable[..., Any],
    *args: Any,
    blocking: bool,
    **kwargs: Any,
) -> Any:
    """Call a manifest operation with compatibility for older test doubles."""

    try:
        return method(*args, blocking=blocking, **kwargs)
    except TypeError as error:
        # ``_try_claim`` and friends are private hooks, but callers/tests may
        # provide a pre-split implementation without the optional keyword.
        # Retry only for that precise signature mismatch; never hide a real
        # TypeError raised by the operation body.
        if "unexpected keyword argument 'blocking'" not in str(error):
            raise
        return method(*args, **kwargs)


def _release_claim_best_effort(
    manifest: CostManifest,
    claim: _CostClaim,
    *,
    blocking: bool = True,
) -> None:
    """Release a claim without masking the operation that owns cleanup."""

    try:
        with _durable_write_gate(manifest, blocking=blocking):
            _call_manifest_method(
                manifest._release_claim,
                claim,
                blocking=blocking,
            )
    except BaseException:
        # This helper is called from an exception handler around the cost
        # function or publication.  Releasing a claim may need to replay a
        # stale suffix, and that replay can fail independently (for example,
        # on a malformed row or a closed SQLite handle).  Never let cleanup
        # replace the exception that explains the failed computation.
        return


def _file_state(path: Path) -> StatFingerprint | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat_fingerprint(stat)


def _repair_incomplete_tail(path: Path) -> None:
    """Drop an unterminated JSONL suffix before appending a new row.

    A malformed tail with no newline can otherwise make repair scan the whole
    append-only log backwards.  Keep this write-side recovery bounded; a
    larger tail belongs in an explicit maintenance repair rather than a
    foreground planner call.
    """

    try:
        with path.open("r+b") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            if size == 0:
                return
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) == b"\n":
                return
            search_end = size
            scanned = 0
            while search_end > 0 and scanned < _MAX_TAIL_REPAIR_BYTES:
                chunk_start = max(
                    0,
                    search_end - min(64 * 1024, _MAX_TAIL_REPAIR_BYTES - scanned),
                )
                handle.seek(chunk_start)
                chunk = handle.read(search_end - chunk_start)
                newline = chunk.rfind(b"\n")
                if newline >= 0:
                    handle.truncate(chunk_start + newline + 1)
                    return
                scanned += search_end - chunk_start
                search_end = chunk_start
            if search_end > 0:
                raise _CostManifestBusy(
                    "incomplete cost-manifest tail exceeds the bounded "
                    f"repair window of {_MAX_TAIL_REPAIR_BYTES} bytes"
                )
            handle.truncate(0)
    except FileNotFoundError:
        return


def _requires_shard_reload(
    previous: _ShardState | _ClaimState,
    fingerprint: StatFingerprint,
    *,
    path: Path,
) -> bool:
    """Return whether an append-only cursor can no longer be trusted.

    A file rewritten in place can grow beyond the old cursor, which is
    indistinguishable from an append using stat metadata alone.  Verify that
    the cursor still lands between complete JSONL records before accepting a
    growing file as an append; otherwise rebuild the shard index from zero.
    """

    _device, inode, size, mtime_ns, ctime_ns = fingerprint
    (
        _previous_device,
        previous_inode,
        previous_size,
        previous_mtime_ns,
        previous_ctime_ns,
    ) = previous.fingerprint
    if inode != previous_inode or size < previous.offset:
        return True
    metadata_changed = (mtime_ns, ctime_ns) != (
        previous_mtime_ns,
        previous_ctime_ns,
    )
    if not metadata_changed:
        return False
    if size <= previous_size:
        return True
    return not _jsonl_cursor_boundary(path, previous.offset, size)


def _jsonl_cursor_boundary(path: Path, offset: int, size: int) -> bool:
    """Return whether ``offset`` is a complete JSONL record boundary."""

    if offset < 0 or offset > size:
        return False
    if offset == 0:
        return True
    try:
        with path.open("rb") as handle:
            handle.seek(offset - 1)
            if handle.read(1) != b"\n":
                return False
            if offset == size:
                return True
            return handle.read(1) == b"{"
    except (FileNotFoundError, OSError):
        return False


def _same_file_version(
    left: StatFingerprint,
    right: StatFingerprint,
) -> bool:
    """Compare a shared file without its host-local device identifier."""

    return left[1:] == right[1:]


def _cursor_matches(
    previous: _ShardState | _ClaimState | None,
    fingerprint: StatFingerprint | None,
) -> bool:
    """Return whether a durable cursor reaches the current file boundary."""

    if previous is None or fingerprint is None:
        return previous is None and fingerprint is None
    return previous.offset == fingerprint[2] and _same_file_version(
        previous.fingerprint,
        fingerprint,
    )


def _rank() -> int:
    try:
        if dist.is_available() and dist.is_initialized():
            return _non_negative_int(dist.get_rank(), "DDP rank")
    except RuntimeError:
        # A process group can be torn down while a child is starting. The
        # launcher environment remains the next reliable identity source.
        pass
    value = os.environ.get("RANK", "0")
    try:
        return _non_negative_int(int(value), "RANK")
    except ValueError as error:
        raise ValueError("RANK must be an integer.") from error


def _nonempty_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(f"{name} must be a non-empty string.")
    return value


def _non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a non-negative integer.")
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return value


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a positive integer.")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _finite_positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number.")
    result = float(value)
    if not isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return result


__all__ = [
    "CostContext",
    "CostManifest",
    "CostManifestMismatch",
    "CostSource",
    "ManifestCostSource",
]
