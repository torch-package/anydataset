"""Persistent, signature-scoped cost metadata for lazy batch planning.

The manifest is deliberately independent from the planner. A planner can use
ManifestCostSource as a normal cost source, while a training runtime may
submit indexed misses to a background producer. Foreground ``cost_for`` calls
use lock-free fallback by default, so an in-flight owner cannot stall a
planner; callers that require single-flight waiting can opt into
``busy_policy="wait"``. ``try_compute_if_missing`` lets a producer skip a busy
sample. A synchronous miss remains correct when no producer is running.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Any, Iterator, Protocol, runtime_checkable

import torch.distributed as dist

from .._io.files import StatFingerprint, atomic_write_text, stat_fingerprint
from .._io.locking import FileLock, FileLockError
from .._io.permissions import make_directory
from .._validation import optional_non_negative_float, positive_float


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


class _CostManifestBusy(RuntimeError):
    """Internal signal for a bounded manifest lock acquisition failure."""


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
    One writer should own each rank shard. A process-wide manifest lock
    serializes writers and protects metadata, cost appends, and short-lived
    in-flight claims. Stable lookups use the SQLite index without taking that
    lock; changed logs are imported while holding it. Different ranks still
    append to independent cost shards, while the claim log is shared so the
    same sample cannot be computed twice during an active lease.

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
        self._lock_path = self.path / ".costs.lock"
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
        self._index.execute(f"PRAGMA busy_timeout={sqlite_timeout_ms}")
        self._shard_state: dict[Path, _ShardState] = {}
        self._claims: dict[str, _CostClaim] = {}
        self._claims_state: _ClaimState | None = None
        # Schema setup is serialized with writers. Historical log import also
        # acquires this lock only when a durable cursor is missing or stale.
        # Manifest creation is a setup boundary. It may race with other DDP
        # ranks creating the same SQLite sidecar, so retain a generous setup
        # wait while keeping foreground claim/publish operations bounded.
        with self._process_lock(wait_timeout=60.0):
            self._ensure_metadata()
            self._ensure_index()
        with self._lock:
            self._load_shard_states()
            self._load_claim_state()
            if not self._allow_scan:
                unindexed_shards = tuple(
                    shard
                    for shard in self.path.glob("costs.rank-*.jsonl")
                    if shard not in self._shard_state
                )
                claims_path = self.path / "claims.jsonl"
                if unindexed_shards or (
                    claims_path.exists() and self._claims_state is None
                ):
                    self._index.close()
                    raise ValueError(
                        "cost manifest contains unindexed legacy logs; "
                        "opening requires allow_scan=True for migration."
                    )
            self._refresh_unlocked()
            self._refresh_claims_unlocked()

    @property
    def shard_path(self) -> Path:
        """Return the append-only shard owned by this manifest instance."""

        return self._shard_path

    def close(self) -> None:
        """Close the local persistent index connection."""

        with self._lock:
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
        with self._lock:
            self._refresh_unlocked()
            return self._lookup_index(sample_id)

    def put(self, sample_id: str, cost: int) -> None:
        """Append one validated row, preserving an existing value."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        cost = _positive_int(cost, "cost")
        with self._lock:
            with self._process_lock():
                self._refresh_unlocked(assume_locked=True)
                self._refresh_claims_unlocked(assume_locked=True)
                existing = self._lookup_index(sample_id)
                if existing is not None:
                    if existing != cost:
                        raise ValueError(
                            f"manifest cost conflict for sample_id={sample_id!r}: "
                            f"existing={existing}, new={cost}."
                        )
                    current = self._claims.get(sample_id)
                    if current is not None:
                        self._release_claim_unlocked(current)
                    return
                self._append_cost_unlocked(sample_id, cost)
                current = self._claims.get(sample_id)
                if current is not None:
                    self._release_claim_unlocked(current)

    def _try_claim(
        self,
        sample_id: str,
        *,
        lease_seconds: float,
    ) -> _CostClaim | None:
        """Claim a missing sample, or return ``None`` when it is busy.

        The process lock covers only the state transition. The caller must do
        the expensive calculation after this method returns.
        """

        sample_id = _nonempty_string(sample_id, "sample_id")
        lease_seconds = positive_float("lease_seconds", lease_seconds)
        with self._lock:
            with self._process_lock():
                self._refresh_unlocked(assume_locked=True)
                self._refresh_claims_unlocked(assume_locked=True)
                if self._lookup_index(sample_id) is not None:
                    return None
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

    def _has_active_claim(self, sample_id: str) -> bool:
        """Return whether another owner currently holds a sample claim."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        with self._lock:
            self._refresh_claims_unlocked()
            claim = self._claims.get(sample_id)
            return claim is not None and claim.expires_at > time.time()

    def _publish_claim(self, claim: _CostClaim, cost: int) -> int | None:
        """Publish a claimed cost if the ownership token is still current.

        ``None`` means the lease was lost before publication; the caller must
        wait for or acquire the current owner rather than returning its stale
        result. An already persisted equal value is safe to return even when a
        late owner has lost its lease.
        """

        if not isinstance(claim, _CostClaim):
            raise TypeError("claim must be a CostManifest claim.")
        cost = _positive_int(cost, "cost")
        with self._lock:
            with self._process_lock():
                self._refresh_unlocked(assume_locked=True)
                self._refresh_claims_unlocked(assume_locked=True)
                existing = self._lookup_index(claim.sample_id)
                current = self._claims.get(claim.sample_id)
                owns_claim = current is not None and current.token == claim.token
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

    def _release_claim(self, claim: _CostClaim) -> None:
        """Release an owned claim after a failed calculation."""

        if not isinstance(claim, _CostClaim):
            raise TypeError("claim must be a CostManifest claim.")
        with self._lock:
            with self._process_lock():
                self._refresh_claims_unlocked(assume_locked=True)
                self._release_claim_unlocked(claim)

    def refresh(self) -> None:
        """Merge rows appended by other ranks or a background producer."""

        with self._lock:
            self._refresh_unlocked()

    def __len__(self) -> int:
        with self._lock:
            self.refresh()
            row = self._index.execute(
                "SELECT cost_count FROM manifest_stats WHERE singleton = 1"
            ).fetchone()
            return 0 if row is None else int(row[0])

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

    def _load_claim_state(self) -> None:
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
    def _process_lock(self, *, wait_timeout: float | None = None) -> Iterator[None]:
        # Foreground operations wait only briefly. A caller that cannot acquire
        # the lock can use the lock-free cost fallback rather than stalling a
        # DDP collective behind a producer on shared storage.
        timeout = self.lock_wait_timeout if wait_timeout is None else wait_timeout
        with FileLock(self._lock_path, wait_timeout=timeout):
            yield

    def _append_cost_unlocked(self, sample_id: str, cost: int) -> None:
        payload = json.dumps(
            {"sample_id": sample_id, "cost": cost},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        _repair_incomplete_tail(self._shard_path)
        with self._shard_path.open("a", encoding="utf-8") as handle:
            handle.write(payload + "\n")
            handle.flush()
        fingerprint = _file_state(self._shard_path)
        if fingerprint is not None:
            previous = self._shard_state.get(self._shard_path)
            state = _ShardState(
                fingerprint=fingerprint,
                offset=fingerprint[2],
                line_number=1 if previous is None else previous.line_number + 1,
            )
            self._index_row(sample_id, self._shard_path, cost)
            self._save_shard_state(self._shard_path, state)
            self._shard_state[self._shard_path] = state
            self._index.commit()

    def _append_claim_event_unlocked(self, event: Mapping[str, object]) -> None:
        payload = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
        _repair_incomplete_tail(self._claims_path)
        with self._claims_path.open("a", encoding="utf-8") as handle:
            handle.write(payload + "\n")
            handle.flush()
        fingerprint = _file_state(self._claims_path)
        if fingerprint is None:
            return
        previous = self._claims_state
        state = _ClaimState(
            fingerprint=fingerprint,
            offset=fingerprint[2],
            line_number=1 if previous is None else previous.line_number + 1,
        )
        self._index.execute("BEGIN")
        try:
            self._apply_claim_event(event, line_number=state.line_number)
            self._save_claim_state(state)
            self._index.commit()
        except BaseException:
            self._index.rollback()
            self._load_claim_state()
            raise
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

    def _refresh_unlocked(self, *, assume_locked: bool = False) -> None:
        snapshots: list[tuple[Path, StatFingerprint]] = []
        for shard in sorted(self.path.glob("costs.rank-*.jsonl")):
            fingerprint = _file_state(shard)
            if fingerprint is not None:
                snapshots.append((shard, fingerprint))
        snapshot_by_shard = dict(snapshots)
        changed = any(
            shard not in snapshot_by_shard
            or not _same_file_version(previous.fingerprint, snapshot_by_shard[shard])
            for shard, previous in self._shard_state.items()
        )
        changed = changed or any(
            shard not in self._shard_state for shard in snapshot_by_shard
        )
        if not changed:
            return
        if not assume_locked:
            with self._process_lock():
                self._refresh_unlocked(assume_locked=True)
            return

        # Another process may already have imported the changed suffix into
        # the shared index while this instance retained an older local cursor.
        self._load_shard_states()
        # Recheck the files after acquiring the process lock. A concurrent
        # writer may have advanced a shard since the initial stat snapshot.
        snapshots = []
        for shard in sorted(self.path.glob("costs.rank-*.jsonl")):
            fingerprint = _file_state(shard)
            if fingerprint is not None:
                snapshots.append((shard, fingerprint))
        snapshot_by_shard = dict(snapshots)
        for shard in tuple(self._shard_state):
            if shard not in snapshot_by_shard:
                self._delete_shard_index(shard)
                self._shard_state.pop(shard, None)

        self._index.commit()
        for shard, fingerprint in snapshots:
            previous = self._shard_state.get(shard)
            if previous is not None and _requires_shard_reload(previous, fingerprint):
                self._delete_shard_index(shard)
                self._shard_state.pop(shard, None)
                self._index.commit()

            previous = self._shard_state.get(shard)
            if previous is not None and _same_file_version(
                previous.fingerprint, fingerprint
            ):
                continue
            self._read_shard(
                shard,
                fingerprint=fingerprint,
                offset=0 if previous is None else previous.offset,
                line_number=0 if previous is None else previous.line_number,
            )
        self._index.commit()

    def _refresh_claims_unlocked(self, *, assume_locked: bool = False) -> None:
        fingerprint = _file_state(self._claims_path)
        previous = self._claims_state
        changed = (
            previous is not None or bool(self._claims)
            if fingerprint is None
            else previous is None
            or not _same_file_version(previous.fingerprint, fingerprint)
        )
        if not changed:
            return
        if not assume_locked:
            with self._process_lock():
                self._refresh_claims_unlocked(assume_locked=True)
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
            if _same_file_version(previous.fingerprint, fingerprint):
                return
            if _requires_shard_reload(previous, fingerprint):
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
                self._index.execute("BEGIN")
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
                        self._apply_claim_event(event, line_number=line_number)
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
                except BaseException:
                    self._index.rollback()
                    self._load_claim_state()
                    raise
        except FileNotFoundError:
            return
        self._claims_state = state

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
                self._index.execute("BEGIN")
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
                        self._index_row(sample_id, shard, cost)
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
                except BaseException:
                    self._index.rollback()
                    raise
        except FileNotFoundError:
            return
        self._shard_state[shard] = state


@runtime_checkable
class CostSource(Protocol):
    """Planner protocol for cost sources needing the sample index."""

    def cost_for(self, index: int, row: Any) -> int: ...


class ManifestCostSource:
    """Compute costs on manifest misses and persist the result."""

    def __init__(
        self,
        manifest: CostManifest,
        cost_fn: Callable[[Any], int],
        sample_id: Callable[[int], str],
        prefetch: Callable[[int], bool] | None = None,
        prefetch_window: int = 0,
        *,
        claim_timeout: float = 300.0,
        wait_timeout: float | None = None,
        poll_interval: float = 0.05,
        # Never let a slow producer stall a foreground planner by default.
        # Callers that require historical single-flight behavior can opt into
        # ``busy_policy="wait"`` explicitly.
        busy_policy: str = "compute",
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
        wait_timeout = optional_non_negative_float("wait_timeout", wait_timeout)
        poll_interval = positive_float("poll_interval", poll_interval)
        if busy_policy not in {"wait", "compute"}:
            raise ValueError("busy_policy must be 'wait' or 'compute'.")
        self.manifest = manifest
        self.cost_fn = cost_fn
        self.sample_id = sample_id
        self._prefetch_submit = prefetch
        self.prefetch_window = prefetch_window
        self.claim_timeout = claim_timeout
        self.wait_timeout = wait_timeout
        self.poll_interval = poll_interval
        self.busy_policy = busy_policy

    @property
    def prefetch_enabled(self) -> bool:
        """Whether this source has a producer callback for prefetching."""

        return self._prefetch_submit is not None

    def cost_for(self, index: int, row: Any) -> int:
        resolved_index = _non_negative_int(index, "index")
        sample_id = _nonempty_string(self.sample_id(resolved_index), "sample_id")
        deadline = (
            None if self.wait_timeout is None else time.monotonic() + self.wait_timeout
        )
        while True:
            try:
                published = self._try_compute(sample_id, row)
            except _CostManifestBusy:
                if self.busy_policy != "compute":
                    raise
                # A producer may be updating the shared manifest on a slow
                # filesystem. Return an exact value without taking its lock;
                # the owner can still publish the durable value later.
                return self._compute_direct(row)
            if published is not None:
                return published
            if self.busy_policy == "compute":
                # The miss is owned by another producer. Do not wait for an
                # arbitrarily slow cost function while every DDP rank is
                # waiting to enter the plan-count collective.
                return self._compute_direct(row)
            # An active owner or a lost lease requires another foreground
            # attempt; never return an uncommitted value from a stale owner.
            self._wait_for_claim(sample_id, deadline=deadline)

    def _try_compute(self, sample_id: str, row: Any) -> int | None:
        """Compute and publish one miss without waiting for another owner."""

        cached = _manifest_call(lambda: self.manifest.lookup(sample_id))
        if cached is not None:
            return cached
        claim = _manifest_call(
            lambda: self.manifest._try_claim(
                sample_id,
                lease_seconds=self.claim_timeout,
            )
        )
        if claim is None:
            # A concurrent publisher may have completed between the first
            # lookup and the claim transition. Re-read once so that race is
            # reported as a cache hit rather than as a busy sample.
            return _manifest_call(lambda: self.manifest.lookup(sample_id))
        try:
            cost = _positive_int(self.cost_fn(row), "cost")
            return _manifest_call(lambda: self.manifest._publish_claim(claim, cost))
        except _CostManifestBusy:
            # Publication can lose the lock after an expensive calculation.
            # The lease may remain visible until it expires; do not turn this
            # normal contention into a producer-fatal error.
            _release_claim_best_effort(self.manifest, claim)
            raise
        except BaseException:
            # Keep the original cost-function failure if the best-effort
            # cleanup races with another manifest writer.
            _release_claim_best_effort(self.manifest, claim)
            raise

    def try_compute_if_missing(self, index: int, row: Any) -> int | None:
        """Try one indexed miss without waiting for an active owner.

        A cached or durably published cost is returned as an integer. ``None``
        means that another process currently owns the sample, or that this
        caller lost its lease before it could publish; callers can then move
        on to an independent sample.
        """

        resolved_index = _non_negative_int(index, "index")
        sample_id = _nonempty_string(self.sample_id(resolved_index), "sample_id")
        try:
            return self._try_compute(sample_id, row)
        except _CostManifestBusy:
            # Lock contention is normal for a best-effort background worker;
            # leave the candidate for a later planner lookup or retry.
            return None

    def _compute_direct(self, row: Any) -> int:
        return _positive_int(self.cost_fn(row), "cost")

    def _wait_for_claim(
        self,
        sample_id: str,
        *,
        deadline: float | None,
    ) -> None:
        if deadline is not None and time.monotonic() >= deadline:
            # A zero-length wait can race with the owner publishing just
            # before this check. Re-read once before reporting a timeout.
            if self.manifest.lookup(sample_id) is not None:
                return
            raise TimeoutError(
                f"timed out waiting for cost claim for sample_id={sample_id!r}."
            )
        delay = self.poll_interval
        if deadline is not None:
            delay = min(delay, max(0.0, deadline - time.monotonic()))
        if delay > 0.0:
            time.sleep(delay)

    def prefetch_indexes(self, indexes: Iterable[int]) -> int:
        """Submit up to ``prefetch_window`` available planner indexes."""

        if self._prefetch_submit is None or self.prefetch_window == 0:
            return 0
        accepted = 0
        for index in indexes:
            if accepted >= self.prefetch_window:
                break
            resolved = _non_negative_int(index, "index")
            sample_id = _nonempty_string(self.sample_id(resolved), "sample_id")
            try:
                cached = _manifest_call(lambda: self.manifest.lookup(sample_id))
                active = _manifest_call(
                    lambda: self.manifest._has_active_claim(sample_id)
                )
            except _CostManifestBusy:
                continue
            if cached is None and not active and self._prefetch_submit(resolved):
                accepted += 1
        return accepted

    def compute_if_missing(self, index: int, row: Any) -> int:
        """Compute a producer miss through the configured indexed operation.

        With the default ``busy_policy="compute"`` this returns an exact
        lock-free fallback when another owner is active. Callers that require
        historical wait-for-owner behavior can pass ``busy_policy="wait"``;
        producers that can move on to another sample should call
        :meth:`try_compute_if_missing` instead.
        """

        return self.cost_for(index, row)

    def __call__(self, row: Any) -> int:
        raise TypeError(
            "ManifestCostSource needs the sample index; pass it to LoadingPlan.costs()."
        )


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


def _release_claim_best_effort(manifest: CostManifest, claim: _CostClaim) -> None:
    """Release a claim without masking the operation that owns cleanup."""

    try:
        manifest._release_claim(claim)
    except (FileLockError, TimeoutError):
        return
    except sqlite3.OperationalError as error:
        if "locked" in str(error).lower():
            return
        raise


def _file_state(path: Path) -> StatFingerprint | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat_fingerprint(stat)


def _repair_incomplete_tail(path: Path) -> None:
    """Drop an unterminated JSONL suffix before appending a new row."""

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
            while search_end > 0:
                chunk_start = max(0, search_end - 64 * 1024)
                handle.seek(chunk_start)
                chunk = handle.read(search_end - chunk_start)
                newline = chunk.rfind(b"\n")
                if newline >= 0:
                    handle.truncate(chunk_start + newline + 1)
                    return
                search_end = chunk_start
            handle.truncate(0)
    except FileNotFoundError:
        return


def _requires_shard_reload(
    previous: _ShardState | _ClaimState,
    fingerprint: StatFingerprint,
) -> bool:
    """Return whether an append-only cursor can no longer be trusted."""

    _device, inode, size, mtime_ns, ctime_ns = fingerprint
    (
        _previous_device,
        previous_inode,
        previous_size,
        previous_mtime_ns,
        previous_ctime_ns,
    ) = previous.fingerprint
    return (
        inode != previous_inode
        or size < previous.offset
        or (
            size <= previous_size
            and (mtime_ns, ctime_ns) != (previous_mtime_ns, previous_ctime_ns)
        )
    )


def _same_file_version(
    left: StatFingerprint,
    right: StatFingerprint,
) -> bool:
    """Compare a shared file without its host-local device identifier."""

    return left[1:] == right[1:]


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
