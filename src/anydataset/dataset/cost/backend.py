"""Internal ID-keyed durable cost storage.

The backend knows nothing about finite scopes, streaming watermarks, payload
retention, or scheduling. Those are facade contracts. This module owns only
identity-bound append-only persistence, a rebuildable SQLite index, batch
publication, and sticky per-ID failures.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Protocol, cast

from ..._io.files import atomic_write_text, fsync_directory
from ..._io.locking import FileLock
from ..._io.permissions import make_directory
from .types import CostFailure, CostIdentity, CostManifestMismatch

_SCHEMA_VERSION = 1
_MAX_SQLITE_BATCH = 900
_HEADER_SLOTS = ("a", "b")


class _DurableCostBackend(Protocol):
    """Unstable ID-keyed persistence contract for cost facades."""

    def get_cost(self, sample_id: str) -> int | None: ...
    def get_costs(self, sample_ids: Sequence[str]) -> dict[str, int]: ...
    def put_cost(self, sample_id: str, cost: int) -> None: ...
    def put_costs(self, costs: Iterable[tuple[str, int]]) -> dict[str, int]: ...
    def get_failure(self, sample_id: str) -> CostFailure | None: ...
    def record_failure(
        self,
        sample_id: str,
        *,
        stage: str,
        error: BaseException | str,
        attempts: int = 1,
    ) -> CostFailure | None: ...
    def record_accesses(
        self, accesses: Iterable[tuple[str, bool, int | None]]
    ) -> None: ...
    def close(self) -> None: ...


class CostBackendCapacityError(OSError):
    """A durable backend update would exceed its metadata-slot quota."""


@dataclass(frozen=True)
class CostAccessStats:
    """Durable history for a stable ID observed by a streaming adapter."""

    sample_id: str
    first_seen_at: float
    last_seen_at: float
    access_count: int
    reload_count: int
    cache_hits: int
    cache_misses: int
    last_source_index: int | None


class DurableCostBackend:
    """Identity-bound append-only cost backend.

    JSONL files are recovery truth and SQLite is a derived index. A crash
    between append and the SQLite commit is repaired by replaying the
    unindexed JSONL suffix on the next open. Header records use a checksummed
    A/B pointer so a torn metadata commit does not invent a generation.
    """

    def __init__(
        self,
        path: str | Path,
        identity: CostIdentity,
        *,
        max_bytes: int | None = None,
        quota_root: str | Path | None = None,
    ) -> None:
        if not isinstance(identity, CostIdentity):
            raise TypeError("identity must be a CostIdentity.")
        if identity.scope_digest is not None:
            raise CostManifestMismatch(
                "durable streaming backend cannot bind a finite scope_digest."
            )
        self.path = Path(path).expanduser().resolve()
        make_directory(self.path, parents=True, exist_ok=True)
        if max_bytes is not None and (
            isinstance(max_bytes, bool) or not isinstance(max_bytes, int)
        ):
            raise TypeError("max_bytes must be a positive integer or None.")
        if max_bytes is not None and max_bytes <= 0:
            raise ValueError("max_bytes must be positive when provided.")
        self.max_bytes = max_bytes
        self.quota_root = (
            self.path if quota_root is None else Path(quota_root).expanduser().resolve()
        )
        try:
            self.path.relative_to(self.quota_root)
        except ValueError as error:
            raise ValueError("quota_root must contain the backend path") from error
        self.identity = identity
        self._header_path = self.path / "header.json"
        self._pointer_path = self.path / "header.pointer"
        self._header_slot_paths = {
            slot: self.path / f"header.{slot}.json" for slot in _HEADER_SLOTS
        }
        self._cost_log = self.path / "costs.jsonl"
        self._failure_log = self.path / "failures.jsonl"
        self._index_path = self.path / "costs.sqlite3"
        self._lock_path = self.path / ".backend.lock"
        self._mutex = threading.RLock()
        self._closed = False
        self._header_slot = "a"
        self._legacy_header_mirror = False
        self._index = sqlite3.connect(
            self._index_path, timeout=5.0, check_same_thread=False
        )
        try:
            self._index.execute("PRAGMA busy_timeout=5000")
            self._prepare_schema()
            self._ensure_header()
            with self._lock():
                self._reconcile_locked()
                self._check_quota_locked()
        except BaseException:
            self._index.close()
            raise

    def get_cost(self, sample_id: str) -> int | None:
        sample_id = _validate_sample_id(sample_id)
        with self._lock():
            self._reconcile_locked()
            row = self._index.execute(
                "SELECT cost FROM costs WHERE sample_id = ?", (sample_id,)
            ).fetchone()
            return None if row is None else _validate_cost(row[0])

    def get_costs(self, sample_ids: Sequence[str]) -> dict[str, int]:
        ids = tuple(_validate_sample_id(value) for value in sample_ids)
        if not ids:
            return {}
        with self._lock():
            self._reconcile_locked()
            output: dict[str, int] = {}
            for start in range(0, len(ids), _MAX_SQLITE_BATCH):
                chunk = ids[start : start + _MAX_SQLITE_BATCH]
                placeholders = ",".join("?" for _ in chunk)
                rows = self._index.execute(
                    "SELECT sample_id, cost FROM costs "
                    f"WHERE sample_id IN ({placeholders})",
                    chunk,
                )
                output.update(
                    {
                        _validate_sample_id(sample_id): _validate_cost(cost)
                        for sample_id, cost in rows
                    }
                )
            return output

    def put_cost(self, sample_id: str, cost: int) -> None:
        self.put_costs(((sample_id, cost),))

    def put_costs(self, costs: Iterable[tuple[str, int]]) -> dict[str, int]:
        rows = _normalize_costs(costs)
        if not rows:
            return {}
        with self._lock():
            self._reconcile_locked()
            existing = self._existing_costs_locked(tuple(s for s, _ in rows))
            to_append: list[tuple[str, int]] = []
            published: dict[str, int] = {}
            for sample_id, cost in rows:
                old = existing.get(sample_id)
                if old is not None and old != cost:
                    raise ValueError(
                        f"durable cost conflict for sample_id={sample_id!r}: "
                        f"existing={old}, new={cost}."
                    )
                published[sample_id] = cost if old is None else old
                if old is None:
                    to_append.append((sample_id, cost))
            if to_append:
                self._append_costs_locked(to_append)
            return published

    def get_failure(self, sample_id: str) -> CostFailure | None:
        sample_id = _validate_sample_id(sample_id)
        with self._lock():
            self._reconcile_locked()
            row = self._index.execute(
                "SELECT sample_id, stage, error_type, message, attempts, created_at "
                "FROM failures WHERE sample_id = ?",
                (sample_id,),
            ).fetchone()
            return None if row is None else _failure_from_row(row)

    def record_access(
        self,
        sample_id: str,
        *,
        cache_hit: bool,
        source_index: int | None = None,
    ) -> None:
        """Persist one streaming append/cache classification."""

        self.record_accesses(((sample_id, cache_hit, source_index),))

    def record_accesses(self, accesses: Iterable[tuple[str, bool, int | None]]) -> None:
        """Persist a batch of streaming append/cache classifications.

        Access history is derived telemetry, not cost truth.  It is updated in
        one SQLite transaction and rolled back if the metadata quota would be
        exceeded, so a cache hit never becomes a training failure merely
        because its audit row cannot fit.
        """

        rows = _normalize_accesses(accesses)
        if not rows:
            return
        with self._lock():
            self._reconcile_locked()
            self._ensure_access_history_schema_locked()
            previous = self._existing_accesses_locked(
                tuple(sample_id for sample_id, _hit, _index in rows)
            )
            now = time.time()
            self._index.execute("BEGIN")
            try:
                for sample_id, cache_hit, source_index in rows:
                    old = previous.get(sample_id)
                    if old is None:
                        self._index.execute(
                            "INSERT INTO access_history(sample_id, first_seen_at, "
                            "last_seen_at, access_count, reload_count, cache_hits, "
                            "cache_misses, last_source_index) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (
                                sample_id,
                                now,
                                now,
                                1,
                                0,
                                int(cache_hit),
                                int(not cache_hit),
                                source_index,
                            ),
                        )
                    else:
                        self._index.execute(
                            "UPDATE access_history SET last_seen_at = ?, "
                            "access_count = ?, reload_count = ?, cache_hits = ?, "
                            "cache_misses = ?, last_source_index = ? "
                            "WHERE sample_id = ?",
                            (
                                now,
                                old.access_count + 1,
                                old.reload_count + 1,
                                old.cache_hits + int(cache_hit),
                                old.cache_misses + int(not cache_hit),
                                source_index,
                                sample_id,
                            ),
                        )
                self._index.commit()
            except BaseException:
                self._index.rollback()
                raise
            try:
                self._check_quota_locked()
            except BaseException:
                self._index.execute("BEGIN")
                for sample_id, _cache_hit, _source_index in rows:
                    old = previous.get(sample_id)
                    if old is None:
                        self._index.execute(
                            "DELETE FROM access_history WHERE sample_id = ?",
                            (sample_id,),
                        )
                    else:
                        self._restore_access_locked(old)
                self._index.commit()
                raise

    def get_access_history(self, sample_id: str) -> CostAccessStats | None:
        """Return durable append/reload/cache telemetry for one stable ID."""

        sample_id = _validate_sample_id(sample_id)
        with self._lock():
            self._reconcile_locked()
            if not self._access_history_exists_locked():
                return None
            row = self._index.execute(
                "SELECT sample_id, first_seen_at, last_seen_at, access_count, "
                "reload_count, cache_hits, cache_misses, last_source_index "
                "FROM access_history WHERE sample_id = ?",
                (sample_id,),
            ).fetchone()
            return None if row is None else _access_from_row(row)

    def record_failure(
        self,
        sample_id: str,
        *,
        stage: str,
        error: BaseException | str,
        attempts: int = 1,
    ) -> CostFailure | None:
        sample_id = _validate_sample_id(sample_id)
        if not isinstance(stage, str) or not stage:
            raise TypeError("failure stage must be a non-empty string.")
        if isinstance(error, BaseException):
            error_type, message = type(error).__name__, str(error)
        elif isinstance(error, str):
            error_type, message = "RuntimeError", error
        else:
            raise TypeError("failure error must be an exception or string.")
        if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts <= 0:
            raise ValueError("failure attempts must be positive.")
        now = time.time()
        with self._lock():
            self._reconcile_locked()
            if self._existing_costs_locked((sample_id,)).get(sample_id) is not None:
                return None
            existing = self._index.execute(
                "SELECT sample_id, stage, error_type, message, attempts, created_at "
                "FROM failures WHERE sample_id = ?",
                (sample_id,),
            ).fetchone()
            if existing is not None:
                return _failure_from_row(existing)
            failure = CostFailure(
                sample_id=sample_id,
                stage=stage,
                error_type=error_type,
                message=message,
                attempts=attempts,
                created_at=now,
            )
            previous_offset = (
                self._failure_log.stat().st_size if self._failure_log.exists() else 0
            )
            encoded_failure = (
                json.dumps(
                    {
                        "sample_id": sample_id,
                        "stage": stage,
                        "error_type": error_type,
                        "message": message,
                        "attempts": attempts,
                        "created_at": now,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            ).encode("utf-8")
            _append_fsync(
                self._failure_log,
                encoded_failure.decode("utf-8"),
            )
            self._index.execute(
                "INSERT INTO failures(sample_id, stage, error_type, message, "
                "attempts, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (sample_id, stage, error_type, message, attempts, now),
            )
            self._set_offset_locked("failure_offset", self._failure_log.stat().st_size)
            self._index.commit()
            try:
                self._check_quota_locked(reserve_bytes=self._header_growth_locked())
            except BaseException:
                self._index.execute("BEGIN")
                self._index.execute(
                    "DELETE FROM failures WHERE sample_id = ?", (sample_id,)
                )
                self._set_offset_locked("failure_offset", previous_offset)
                self._index.commit()
                try:
                    with self._failure_log.open("r+b") as handle:
                        handle.truncate(previous_offset)
                        handle.flush()
                        os.fsync(handle.fileno())
                except OSError:
                    # The durable suffix is still replayable; leave it for
                    # recovery rather than masking the quota error.
                    pass
                raise
            self._refresh_header_locked()
            return failure

    def close(self) -> None:
        with self._mutex:
            if self._closed:
                return
            self._closed = True
            self._index.close()

    def compact(self) -> None:
        """Rewrite recovery logs from the derived index without losing IDs.

        Compaction is an explicit maintenance operation.  Temporary logs live
        beside the backend (outside its quota tree), and offsets are reset
        before replacement so a crash at any point can replay either version.
        """

        with self._lock():
            self._reconcile_locked()
            temp_root = Path(
                tempfile.mkdtemp(
                    prefix=f".{self.path.name}.compact-", dir=self.path.parent
                )
            )
            cost_tmp = temp_root / "costs.jsonl"
            failure_tmp = temp_root / "failures.jsonl"
            try:
                with cost_tmp.open("wb") as handle:
                    rows = self._index.execute(
                        "SELECT sample_id, cost FROM costs ORDER BY sample_id"
                    )
                    for sample_id, cost in rows:
                        handle.write(
                            (
                                json.dumps(
                                    {"sample_id": sample_id, "cost": int(cost)},
                                    sort_keys=True,
                                )
                                + "\n"
                            ).encode("utf-8")
                        )
                    handle.flush()
                    os.fsync(handle.fileno())
                with failure_tmp.open("wb") as handle:
                    rows = self._index.execute(
                        "SELECT sample_id, stage, error_type, message, attempts, created_at "
                        "FROM failures ORDER BY sample_id"
                    )
                    for row in rows:
                        handle.write(
                            (
                                json.dumps(
                                    {
                                        "sample_id": row[0],
                                        "stage": row[1],
                                        "error_type": row[2],
                                        "message": row[3],
                                        "attempts": int(row[4]),
                                        "created_at": float(row[5]),
                                    },
                                    sort_keys=True,
                                )
                                + "\n"
                            ).encode("utf-8")
                        )
                    handle.flush()
                    os.fsync(handle.fileno())
                self._index.execute("BEGIN")
                self._set_offset_locked("cost_offset", 0)
                self._set_offset_locked("failure_offset", 0)
                self._index.commit()
                os.replace(cost_tmp, self._cost_log)
                os.replace(failure_tmp, self._failure_log)
                fsync_directory(self.path)
                self._index.execute("BEGIN")
                self._set_offset_locked("cost_offset", self._cost_log.stat().st_size)
                self._set_offset_locked(
                    "failure_offset", self._failure_log.stat().st_size
                )
                self._index.commit()
                self._check_quota_locked(reserve_bytes=self._header_growth_locked())
                self._refresh_header_locked()
            finally:
                shutil.rmtree(temp_root, ignore_errors=True)

    def __enter__(self) -> DurableCostBackend:
        self._ensure_open()
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _lock(self) -> _BackendLock:
        self._ensure_open()
        return _BackendLock(self)

    def _prepare_schema(self) -> None:
        self._index.executescript(
            """
            CREATE TABLE IF NOT EXISTS backend_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS costs (sample_id TEXT PRIMARY KEY, cost INTEGER NOT NULL CHECK(cost > 0)) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS failures (
                sample_id TEXT PRIMARY KEY, stage TEXT NOT NULL, error_type TEXT NOT NULL,
                message TEXT NOT NULL, attempts INTEGER NOT NULL CHECK(attempts > 0), created_at REAL NOT NULL
            ) WITHOUT ROWID;
            """
        )
        self._index.execute(
            "INSERT OR IGNORE INTO backend_meta(key, value) VALUES ('cost_offset', '0')"
        )
        self._index.execute(
            "INSERT OR IGNORE INTO backend_meta(key, value) VALUES ('failure_offset', '0')"
        )
        self._index.commit()

    def _ensure_access_history_schema_locked(self) -> None:
        if not self._access_history_exists_locked() and self.max_bytes is not None:
            page_size = int(self._index.execute("PRAGMA page_size").fetchone()[0])
            # A fresh WITHOUT ROWID table consumes one SQLite page before its
            # first row.  Reserve that page up front so a rejected audit
            # update leaves the backend reopenable under the same quota.
            self._check_quota_locked(reserve_bytes=page_size)
        self._index.execute(
            """
            CREATE TABLE IF NOT EXISTS access_history (
                sample_id TEXT PRIMARY KEY,
                first_seen_at REAL NOT NULL,
                last_seen_at REAL NOT NULL,
                access_count INTEGER NOT NULL CHECK(access_count > 0),
                reload_count INTEGER NOT NULL CHECK(reload_count >= 0),
                cache_hits INTEGER NOT NULL CHECK(cache_hits >= 0),
                cache_misses INTEGER NOT NULL CHECK(cache_misses >= 0),
                last_source_index INTEGER
            ) WITHOUT ROWID
            """
        )
        self._index.commit()

    def _access_history_exists_locked(self) -> bool:
        row = self._index.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'access_history'"
        ).fetchone()
        return row is not None

    def _ensure_header(self) -> None:
        self._legacy_header_mirror = self._header_path.exists()
        if self._pointer_path.exists():
            actual, slot = self._read_committed_header()
            self._header_slot = slot
            self._validate_header_identity(actual)
            return
        if any(path.exists() for path in self._header_slot_paths.values()):
            actual, slot = self._read_committed_header()
            self._validate_header_identity(actual)
            # A crash after the immutable record landed but before pointer
            # publication is recoverable; republish the selected record.
            self._write_header_commit(actual, slot=slot)
            return
        if self._header_path.exists():
            try:
                actual = json.loads(self._header_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as error:
                raise CostManifestMismatch(
                    "invalid durable cost backend header"
                ) from error
            if (
                actual.get("schema_version") != _SCHEMA_VERSION
                or actual.get("identity") != self.identity.to_dict()
            ):
                raise CostManifestMismatch(
                    "durable cost backend identity does not match persisted header"
                )
            # Explicitly migrate the old single-header form.  We do not infer
            # a newer generation from timestamps or file order.
            body = {
                key: actual[key]
                for key in (
                    "schema_version",
                    "generation",
                    "identity",
                    "published_costs",
                    "published_failures",
                )
            }
            self._write_header_commit(body, slot="a")
            self._header_slot = "a"
            return
        legacy = (
            self.path / "metadata.json",
            self.path / "costs.index.sqlite3",
        )
        if any(path.exists() for path in legacy) or list(
            self.path.glob("costs.rank-*.jsonl")
        ):
            raise CostManifestMismatch(
                "durable cost backend path contains a finite manifest; "
                "migrate it explicitly before opening streaming storage"
            )
        body = {
            "schema_version": _SCHEMA_VERSION,
            "generation": 0,
            "identity": self.identity.to_dict(),
            "published_costs": 0,
            "published_failures": 0,
        }
        self._write_header_commit(body, slot="a")

    def _reconcile_locked(self) -> None:
        self._replay_costs_locked()
        self._replay_failures_locked()

    def _replay_costs_locked(self) -> None:
        offset = self._offset_locked("cost_offset")
        if not self._cost_log.exists():
            return
        with self._cost_log.open("rb") as handle:
            handle.seek(offset)
            end, rows = offset, []
            for raw in handle:
                if not raw.endswith(b"\n"):
                    break
                end += len(raw)
                value = json.loads(raw.decode("utf-8"))
                rows.append(
                    (
                        _validate_sample_id(value["sample_id"]),
                        _validate_cost(value["cost"]),
                    )
                )
            file_end = handle.tell()
        if file_end > end:
            with self._cost_log.open("r+b") as repair:
                repair.truncate(end)
        if not rows:
            return
        self._index.execute("BEGIN")
        for sample_id, cost in rows:
            existing = self._index.execute(
                "SELECT cost FROM costs WHERE sample_id = ?", (sample_id,)
            ).fetchone()
            if existing is not None and int(existing[0]) != cost:
                raise ValueError(f"durable cost conflict for sample_id={sample_id!r}")
            self._index.execute(
                "INSERT OR IGNORE INTO costs(sample_id, cost) VALUES (?, ?)",
                (sample_id, cost),
            )
        self._set_offset_locked("cost_offset", end)
        self._index.commit()
        self._refresh_header_locked()

    def _replay_failures_locked(self) -> None:
        offset = self._offset_locked("failure_offset")
        if not self._failure_log.exists():
            return
        with self._failure_log.open("rb") as handle:
            handle.seek(offset)
            end, rows = offset, []
            for raw in handle:
                if not raw.endswith(b"\n"):
                    break
                end += len(raw)
                rows.append(json.loads(raw.decode("utf-8")))
            file_end = handle.tell()
        if file_end > end:
            with self._failure_log.open("r+b") as repair:
                repair.truncate(end)
        if not rows:
            return
        self._index.execute("BEGIN")
        for value in rows:
            self._index.execute(
                "INSERT OR IGNORE INTO failures(sample_id, stage, error_type, message, attempts, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    _validate_sample_id(value["sample_id"]),
                    value["stage"],
                    value["error_type"],
                    value["message"],
                    value["attempts"],
                    value["created_at"],
                ),
            )
        self._set_offset_locked("failure_offset", end)
        self._index.commit()
        self._refresh_header_locked()

    def _append_costs_locked(self, rows: Sequence[tuple[str, int]]) -> None:
        previous_offset = (
            self._cost_log.stat().st_size if self._cost_log.exists() else 0
        )
        previous_failures = {
            failure.sample_id: failure
            for failure in self._failure_rows_locked(
                tuple(sample_id for sample_id, _ in rows)
            )
        }
        _append_fsync(
            self._cost_log,
            "".join(
                json.dumps({"sample_id": sample_id, "cost": cost}, sort_keys=True)
                + "\n"
                for sample_id, cost in rows
            ),
        )
        self._index.execute("BEGIN")
        for sample_id, cost in rows:
            self._index.execute(
                "INSERT INTO costs(sample_id, cost) VALUES (?, ?)", (sample_id, cost)
            )
            self._index.execute(
                "DELETE FROM failures WHERE sample_id = ?", (sample_id,)
            )
        self._set_offset_locked("cost_offset", self._cost_log.stat().st_size)
        self._index.commit()
        try:
            self._check_quota_locked(reserve_bytes=self._header_growth_locked())
        except BaseException:
            self._index.execute("BEGIN")
            for sample_id, _cost in rows:
                self._index.execute(
                    "DELETE FROM costs WHERE sample_id = ?", (sample_id,)
                )
            for failure in previous_failures.values():
                self._index.execute(
                    "INSERT OR IGNORE INTO failures(sample_id, stage, error_type, message, attempts, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        failure.sample_id,
                        failure.stage,
                        failure.error_type,
                        failure.message,
                        failure.attempts,
                        failure.created_at,
                    ),
                )
            self._set_offset_locked("cost_offset", previous_offset)
            self._index.commit()
            if self._cost_log.exists():
                with self._cost_log.open("r+b") as handle:
                    handle.truncate(previous_offset)
                    handle.flush()
                    os.fsync(handle.fileno())
            raise
        self._refresh_header_locked()

    def _failure_rows_locked(
        self, sample_ids: Sequence[str]
    ) -> tuple[CostFailure, ...]:
        if not sample_ids:
            return ()
        output: list[CostFailure] = []
        for start in range(0, len(sample_ids), _MAX_SQLITE_BATCH):
            chunk = sample_ids[start : start + _MAX_SQLITE_BATCH]
            placeholders = ",".join("?" for _ in chunk)
            rows = self._index.execute(
                "SELECT sample_id, stage, error_type, message, attempts, created_at "
                f"FROM failures WHERE sample_id IN ({placeholders})",
                chunk,
            )
            output.extend(_failure_from_row(row) for row in rows)
        return tuple(output)

    def _existing_costs_locked(self, sample_ids: Sequence[str]) -> dict[str, int]:
        output: dict[str, int] = {}
        for start in range(0, len(sample_ids), _MAX_SQLITE_BATCH):
            chunk = sample_ids[start : start + _MAX_SQLITE_BATCH]
            placeholders = ",".join("?" for _ in chunk)
            rows = self._index.execute(
                f"SELECT sample_id, cost FROM costs WHERE sample_id IN ({placeholders})",
                chunk,
            )
            output.update(
                {
                    _validate_sample_id(sample_id): _validate_cost(cost)
                    for sample_id, cost in rows
                }
            )
        return output

    def _existing_accesses_locked(
        self, sample_ids: Sequence[str]
    ) -> dict[str, CostAccessStats]:
        """Load access-history rows for a batch of stable IDs."""

        output: dict[str, CostAccessStats] = {}
        for start in range(0, len(sample_ids), _MAX_SQLITE_BATCH):
            chunk = sample_ids[start : start + _MAX_SQLITE_BATCH]
            placeholders = ",".join("?" for _ in chunk)
            rows = self._index.execute(
                "SELECT sample_id, first_seen_at, last_seen_at, access_count, "
                "reload_count, cache_hits, cache_misses, last_source_index "
                f"FROM access_history WHERE sample_id IN ({placeholders})",
                chunk,
            )
            output.update(
                {
                    stats.sample_id: stats
                    for stats in (_access_from_row(row) for row in rows)
                }
            )
        return output

    def _restore_access_locked(self, stats: CostAccessStats) -> None:
        """Restore one access row after a quota check fails."""

        self._index.execute(
            "INSERT INTO access_history(sample_id, first_seen_at, last_seen_at, "
            "access_count, reload_count, cache_hits, cache_misses, "
            "last_source_index) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(sample_id) DO UPDATE SET first_seen_at=excluded.first_seen_at, "
            "last_seen_at=excluded.last_seen_at, access_count=excluded.access_count, "
            "reload_count=excluded.reload_count, cache_hits=excluded.cache_hits, "
            "cache_misses=excluded.cache_misses, last_source_index=excluded.last_source_index",
            (
                stats.sample_id,
                stats.first_seen_at,
                stats.last_seen_at,
                stats.access_count,
                stats.reload_count,
                stats.cache_hits,
                stats.cache_misses,
                stats.last_source_index,
            ),
        )

    def _offset_locked(self, key: str) -> int:
        row = self._index.execute(
            "SELECT value FROM backend_meta WHERE key = ?", (key,)
        ).fetchone()
        return 0 if row is None else int(row[0])

    def _set_offset_locked(self, key: str, value: int) -> None:
        self._index.execute(
            "INSERT INTO backend_meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, str(value)),
        )

    def _refresh_header_locked(self) -> None:
        current, slot = self._read_committed_header()
        current = {
            key: current[key]
            for key in (
                "schema_version",
                "generation",
                "identity",
                "published_costs",
                "published_failures",
            )
        }
        current["generation"] = int(cast(int, current["generation"])) + 1
        current["published_costs"] = int(
            self._index.execute("SELECT COUNT(*) FROM costs").fetchone()[0]
        )
        current["published_failures"] = int(
            self._index.execute("SELECT COUNT(*) FROM failures").fetchone()[0]
        )
        next_slot = "b" if slot == "a" else "a"
        self._write_header_commit(current, slot=next_slot)

    def _read_committed_header(self) -> tuple[dict[str, object], str]:
        candidates: list[tuple[dict[str, object], str]] = []
        for slot in _HEADER_SLOTS:
            try:
                record = json.loads(
                    self._header_slot_paths[slot].read_text(encoding="utf-8")
                )
                body = {
                    key: record[key]
                    for key in (
                        "schema_version",
                        "generation",
                        "identity",
                        "published_costs",
                        "published_failures",
                    )
                }
                checksum = record.get("checksum")
                if (
                    record.get("schema_version") == _SCHEMA_VERSION
                    and isinstance(checksum, str)
                    and checksum == _header_checksum(body)
                ):
                    candidates.append((body, slot))
            except (
                OSError,
                UnicodeError,
                json.JSONDecodeError,
                KeyError,
                TypeError,
                ValueError,
            ):
                continue
        try:
            pointer = json.loads(self._pointer_path.read_text(encoding="utf-8"))
            slot = pointer["slot"]
            generation = pointer["generation"]
            checksum = pointer["checksum"]
            if (
                pointer.get("schema_version") != _SCHEMA_VERSION
                or slot not in _HEADER_SLOTS
                or not isinstance(generation, int)
            ):
                raise ValueError("invalid header pointer")
            if not isinstance(checksum, str):
                raise ValueError("invalid header pointer checksum")
            for body, candidate_slot in candidates:
                if (
                    candidate_slot == slot
                    and body["generation"] == generation
                    and _header_checksum(body) == checksum
                ):
                    return body, candidate_slot
        except (
            OSError,
            UnicodeError,
            json.JSONDecodeError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            if not candidates:
                raise CostManifestMismatch(
                    "invalid durable cost backend header pointer"
                ) from error
        if candidates:
            # A torn pointer is recoverable because the inactive A/B record is
            # immutable and checksummed.  Never synthesize a generation.
            return max(
                candidates,
                key=lambda item: int(cast(int, item[0]["generation"])),
            )
        raise CostManifestMismatch("durable cost backend has no valid header record")

    def _validate_header_identity(self, header: Mapping[str, object]) -> None:
        if (
            header.get("schema_version") != _SCHEMA_VERSION
            or header.get("identity") != self.identity.to_dict()
        ):
            raise CostManifestMismatch(
                "durable cost backend identity does not match persisted header"
            )

    def _write_header_commit(self, body: Mapping[str, object], *, slot: str) -> None:
        if slot not in _HEADER_SLOTS:
            raise ValueError("invalid durable cost header slot")
        canonical = dict(body)
        checksum = _header_checksum(canonical)
        record = dict(canonical)
        record["checksum"] = checksum
        atomic_write_text(
            self._header_slot_paths[slot],
            json.dumps(record, sort_keys=True) + "\n",
        )
        atomic_write_text(
            self._pointer_path,
            json.dumps(
                {
                    "schema_version": _SCHEMA_VERSION,
                    "slot": slot,
                    "generation": canonical["generation"],
                    "checksum": checksum,
                },
                sort_keys=True,
            )
            + "\n",
        )
        if self._legacy_header_mirror:
            atomic_write_text(
                self._header_path,
                json.dumps(record, sort_keys=True) + "\n",
            )
        self._header_slot = slot

    def _header_growth_locked(self) -> int:
        """Return the exact file growth needed by the next header commit."""

        current, slot = self._read_committed_header()
        body: dict[str, object] = {
            key: current[key]
            for key in (
                "schema_version",
                "generation",
                "identity",
                "published_costs",
                "published_failures",
            )
        }
        body["generation"] = int(cast(int, body["generation"])) + 1
        body["published_costs"] = int(
            self._index.execute("SELECT COUNT(*) FROM costs").fetchone()[0]
        )
        body["published_failures"] = int(
            self._index.execute("SELECT COUNT(*) FROM failures").fetchone()[0]
        )
        checksum = _header_checksum(body)
        record_size = len(
            (json.dumps({**body, "checksum": checksum}, sort_keys=True) + "\n").encode(
                "utf-8"
            )
        )
        next_slot = "b" if slot == "a" else "a"
        target = self._header_slot_paths[next_slot]
        pointer_size = len(
            (
                json.dumps(
                    {
                        "schema_version": _SCHEMA_VERSION,
                        "slot": next_slot,
                        "generation": body["generation"],
                        "checksum": checksum,
                    },
                    sort_keys=True,
                )
                + "\n"
            ).encode("utf-8")
        )
        growth = max(0, record_size - (target.stat().st_size if target.exists() else 0))
        growth += max(
            0,
            pointer_size
            - (self._pointer_path.stat().st_size if self._pointer_path.exists() else 0),
        )
        if self._legacy_header_mirror:
            growth += max(
                0,
                record_size
                - (
                    self._header_path.stat().st_size
                    if self._header_path.exists()
                    else 0
                ),
            )
        return growth

    def _check_quota_locked(self, *, reserve_bytes: int = 0) -> None:
        if self.max_bytes is None:
            return
        used = _tree_bytes(self.quota_root)
        if used + reserve_bytes > self.max_bytes:
            raise CostBackendCapacityError(
                f"durable cost metadata uses {used} bytes (plus {reserve_bytes} "
                f"bytes commit reserve), exceeding quota {self.max_bytes}"
            )

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("durable cost backend is closed")


class _BackendLock:
    def __init__(self, backend: DurableCostBackend) -> None:
        self.backend, self.lock = backend, None

    def __enter__(self) -> _BackendLock:
        self.backend._ensure_open()
        self.backend._mutex.acquire()
        self.lock = FileLock(
            self.backend._lock_path, wait_timeout=5.0, poll_interval=0.01
        )
        try:
            self.lock.__enter__()
        except BaseException:
            self.backend._mutex.release()
            raise
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        assert self.lock is not None
        try:
            self.lock.__exit__(exc_type, exc, tb)
        finally:
            self.backend._mutex.release()


def _append_fsync(path: Path, payload: str) -> None:
    make_directory(path.parent, parents=True, exist_ok=True)
    with path.open("ab") as handle:
        handle.write(payload.encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())


def _normalize_costs(costs: Iterable[tuple[str, int]]) -> tuple[tuple[str, int], ...]:
    output, seen = [], set()
    for sample_id, cost in costs:
        sample_id, cost = _validate_sample_id(sample_id), _validate_cost(cost)
        if sample_id in seen:
            raise ValueError("durable cost batch requires unique sample IDs.")
        seen.add(sample_id)
        output.append((sample_id, cost))
    return tuple(output)


def _normalize_accesses(
    accesses: Iterable[tuple[str, bool, int | None]],
) -> tuple[tuple[str, bool, int | None], ...]:
    output: list[tuple[str, bool, int | None]] = []
    seen: set[str] = set()
    for record in accesses:
        try:
            sample_id, cache_hit, source_index = record
        except (TypeError, ValueError):
            raise TypeError(
                "accesses must contain (sample_id, cache_hit, source_index) triples."
            ) from None
        sample_id = _validate_sample_id(sample_id)
        if not isinstance(cache_hit, bool):
            raise TypeError("access cache_hit must be a bool.")
        source_index = _validate_source_index(source_index)
        if sample_id in seen:
            raise ValueError("durable access batch requires unique sample IDs.")
        seen.add(sample_id)
        output.append((sample_id, cache_hit, source_index))
    return tuple(output)


def _validate_sample_id(sample_id: object) -> str:
    if not isinstance(sample_id, str) or not sample_id:
        raise TypeError("durable sample_id must be a non-empty string.")
    if sample_id.startswith(("pos:", "index:")):
        raise ValueError(
            "position-only sample IDs cannot be persisted; provide a stable ID."
        )
    return sample_id


def _validate_source_index(source_index: object) -> int | None:
    if source_index is None:
        return None
    if isinstance(source_index, bool) or not isinstance(source_index, int):
        raise TypeError("durable source_index must be a non-negative integer or None.")
    if source_index < 0:
        raise ValueError("durable source_index must be non-negative.")
    return source_index


def _validate_cost(cost: object) -> int:
    if isinstance(cost, bool) or not isinstance(cost, int) or cost <= 0:
        raise ValueError("durable cost must be a positive integer.")
    return cost


def _failure_from_row(row: Sequence[object]) -> CostFailure:
    return CostFailure(
        sample_id=_validate_sample_id(row[0]),
        stage=str(row[1]),
        error_type=str(row[2]),
        message=str(row[3]),
        attempts=int(cast(int | str, row[4])),
        created_at=float(cast(float | int | str, row[5])),
    )


def _access_from_row(row: Sequence[object]) -> CostAccessStats:
    sample_id = _validate_sample_id(row[0])
    first_seen_at = float(cast(float | int | str, row[1]))
    last_seen_at = float(cast(float | int | str, row[2]))
    access_count = int(cast(int | str, row[3]))
    reload_count = int(cast(int | str, row[4]))
    cache_hits = int(cast(int | str, row[5]))
    cache_misses = int(cast(int | str, row[6]))
    source_index = _validate_source_index(row[7])
    if (
        first_seen_at < 0
        or last_seen_at < 0
        or access_count <= 0
        or reload_count < 0
        or cache_hits < 0
        or cache_misses < 0
        or reload_count != access_count - 1
        or cache_hits + cache_misses != access_count
    ):
        raise ValueError("invalid durable access history row")
    return CostAccessStats(
        sample_id=sample_id,
        first_seen_at=first_seen_at,
        last_seen_at=last_seen_at,
        access_count=access_count,
        reload_count=reload_count,
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        last_source_index=source_index,
    )


def _header_checksum(body: Mapping[str, object]) -> str:
    payload = json.dumps(
        dict(body), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _tree_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for entry in path.rglob("*"):
        if entry.is_symlink():
            raise CostManifestMismatch(
                f"symlinks are not allowed in durable cost metadata: {entry}"
            )
        if entry.is_file():
            total += entry.stat().st_size
    return total


__all__ = [
    "CostBackendCapacityError",
    "CostAccessStats",
    "DurableCostBackend",
]
