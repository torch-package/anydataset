"""Durable SQLite/JSONL-backed cost manifest."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from itertools import islice
from math import isfinite
from pathlib import Path
from typing import Any, NoReturn, cast

from ..._io.files import StatFingerprint, atomic_write_text
from ..._io.locking import FileLease, FileLock, FileLockError
from ..._io.permissions import make_directory
from ..._runtime.logging import write_info, write_warning
from ..._validation import positive_float
from ._cost_limits import (
    _active_cost_diagnostic_writer,
    _DEFAULT_LOCK_POLL_INTERVAL,
    _INDEX_BATCH_ROWS,
    _MAX_BUCKET_INDEX_PREVIEW,
    _MAX_COST_ARTIFACT_FILES,
    _MAX_COST_CONFIG_ENTRIES,
    _MAX_COST_SQLITE_CACHE_KIB,
    _MAX_FAILURE_MESSAGE_LENGTH,
    _NONBLOCKING_LOCAL_TIMEOUT,
    _NONBLOCKING_LOCK_TIMEOUT,
    _NONBLOCKING_SQLITE_TIMEOUT_MS,
    _PRODUCER_SESSION_SCHEMA_VERSION,
    _UNSET,
    _bounded_cost_string,
    _bounded_error_message,
    _bounded_error_type_name,
    _bounded_json_int,
    _bounded_jsonl_line,
    _bounded_mapping_copy,
    _bounded_world_size,
    _close_consumed_index_iterator,
    _cost_limit_diagnostic,
    _coverage_scan_limit,
    _coverage_scan_limit_diagnostic,
    _encode_bounded_control_json,
    _encode_bounded_jsonl_row,
    _load_bounded_json,
    _materialize_cost_batch,
    _non_negative_int,
    _nonempty_string,
    _normalize_string_metadata,
    _positive_int,
    _safe_process_max_rss_bytes,
)
from .types import (
    CostContext,
    CostFailure,
    CostIdentity,
    CostManifestMismatch,
    CostProducerPhase,
    CostScopeError,
    LocalShardScope,
    _PRODUCER_SESSION_PHASES,
)
from ._core import (
    _CostGroupIdentity,
    _CostManifestBusy,
    _CoverageGap,
    _ShardState,
    _bounded_artifact_paths,
    _bounded_sqlite_text_set,
    _call_manifest_method,
    _complete_identity,
    _contexts_compatible,
    _cost_failure_from_row,
    _cursor_matches,
    _file_state,
    _group_context,
    _group_identity,
    _identity_with_group,
    _merge_legacy_group_identities,
    _parse_group_identity,
    _rank,
    _rank_from_artifact_name,
    _repair_incomplete_tail,
    _requires_shard_reload,
    _same_file_version,
    _validate_group_identity,
)


def _write_cost_diagnostic(
    writer: Callable[..., None],
    message: str,
    *,
    event: str,
    fields: Mapping[str, object],
) -> None:
    _active_cost_diagnostic_writer()(writer, message, event=event, fields=fields)


_SQLITE_SIGNED_MAX = (1 << 63) - 1
_UINT64_MODULUS = 1 << 64


def _encode_sqlite_uint64(value: int) -> int:
    """Store an unsigned stat field in SQLite's signed INTEGER domain."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("stat fingerprint fields must be integers.")
    if value < 0 or value >= _UINT64_MODULUS:
        raise ValueError("stat fingerprint fields must fit uint64.")
    return value if value <= _SQLITE_SIGNED_MAX else value - _UINT64_MODULUS


def _decode_sqlite_uint64(value: object) -> int:
    decoded = int(cast(int | str | bytes, value))
    return decoded if decoded >= 0 else decoded + _UINT64_MODULUS


class CostManifest:
    """Read and append cost rows in a rank-sharded JSONL manifest.

    A persistent SQLite sidecar indexes sample IDs to costs and shard state, so
    reopening a stable manifest does not rebuild an in-memory index from every
    historical JSONL row. The JSONL shards remain the recovery source of truth.
    One explicit producer owns each rank shard. Initialization uses a manifest
    lock and each rank shard has its own append lock. Stable lookups use the
    SQLite index without taking either lock; changed logs are imported while
    holding only the corresponding shard lock.

    ``allow_scan`` is a migration-only escape hatch. Opening a directory that
    contains legacy JSONL logs but no SQLite sidecar otherwise fails fast,
    rather than replaying complete logs on a foreground request.
    """

    schema_version = 1
    index_schema_version = 1

    def __init__(
        self,
        path: str | Path,
        context: CostContext | CostIdentity,
        *,
        rank: int | None = None,
        allow_scan: bool = False,
        lock_wait_timeout: float = 1.0,
        lock_poll_interval: float | None = None,
    ) -> None:
        supplied_identity = context if isinstance(context, CostIdentity) else None
        if isinstance(context, CostIdentity):
            context = context.to_context()
        if not isinstance(context, CostContext):
            raise TypeError("context must be a CostContext or CostIdentity.")
        self.path = Path(path)
        self.context = context
        resolved_rank = _rank() if rank is None else _non_negative_int(rank, "rank")
        if supplied_identity is not None and resolved_rank != supplied_identity.rank_id:
            raise CostScopeError(
                "cost manifest identity rank does not match manifest rank: "
                f"identity_rank={supplied_identity.rank_id}, rank={resolved_rank}."
            )
        self.rank = resolved_rank
        self.identity = supplied_identity
        if not isinstance(allow_scan, bool):
            raise TypeError("allow_scan must be a boolean.")
        self.lock_wait_timeout = positive_float("lock_wait_timeout", lock_wait_timeout)
        if lock_poll_interval is None:
            configured_poll = os.environ.get("ANYDATASET_COST_LOCK_POLL_SECONDS")
            if configured_poll is None:
                lock_poll_interval = _DEFAULT_LOCK_POLL_INTERVAL
            else:
                try:
                    lock_poll_interval = float(configured_poll)
                except ValueError as error:
                    raise ValueError(
                        "ANYDATASET_COST_LOCK_POLL_SECONDS must be a positive number."
                    ) from error
        self.lock_poll_interval = positive_float(
            "lock_poll_interval",
            lock_poll_interval,
        )
        self._allow_scan = allow_scan
        make_directory(self.path, parents=True, exist_ok=True)
        self._metadata_path = self.path / "metadata.json"
        # ``metadata.json`` predates rank-local producers and may contain only
        # a partial CostContext.  Keep the DDP-wide topology/version commitment
        # in an additive, independently versioned header instead of silently
        # changing that schema in place.
        self._group_identity_path = self.path / "group-identity.json"
        self._identity_path = self.path / f"identity.rank-{self.rank}.json"
        self._identity_lock_path = self.path / f".identity.rank-{self.rank}.lock"
        self._index_path = self.path / "costs.index.sqlite3"
        # SQLite permits only one writer per database file. Rank shards may
        # append independently, but their derived index is shared; this gate
        # keeps those writer transactions from repeatedly colliding in the
        # SQLite busy timeout. It is process-safe (flock); callers keep the
        # gate outside nested index operations rather than acquiring it twice.
        self._index_write_lock_path = self.path / ".costs.index.lock"
        self._shard_path = self.path / f"costs.rank-{self.rank}.jsonl"
        self._manifest_lock_path = self.path / ".manifest.lock"
        self._shard_lock_path = self.path / f".costs.rank-{self.rank}.lock"
        # A producer holds this lease for the lifetime of its live worker.
        # The append lock above is intentionally short-lived and cannot stop
        # two same-rank producers from computing the same local shard.
        self._producer_lease_path = self.path / f".producer.rank-{self.rank}.lock"
        # One atomic control-plane snapshot describes the current producer
        # session for this rank.  It is deliberately separate from the
        # append-only cost/failure logs so readers can distinguish a slow live
        # owner from a producer that exited before publishing its terminal
        # state.
        self._producer_session_path = (
            self.path / f"producer-session.rank-{self.rank}.json"
        )
        # Rebuilding the SQLite sidecar from append-only logs is an
        # intentionally explicit maintenance operation.  Without this guard,
        # opening a legacy manifest on a hot foreground path would parse every
        # historical JSONL row before the first lookup can return.
        legacy_claims_path = self.path / "claims.jsonl"
        if legacy_claims_path.exists():
            raise ValueError(
                "legacy cost claim manifests are no longer supported; migrate "
                "published costs into a fresh manifest and remove claims.jsonl."
            )
        if not self._index_path.exists() and not allow_scan:
            legacy_logs = _bounded_artifact_paths(
                self.path,
                "costs.rank-*.jsonl",
                label="legacy cost shard listing",
            )
            if legacy_logs:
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
        # Readiness and migration paths use connection-local temporary tables
        # for duplicate tracking. Keep those tables on disk and cap SQLite's
        # process-local page cache before any temp table is created; otherwise
        # a large scope can silently move its retention back onto the heap.
        self._index.execute("PRAGMA temp_store=FILE")
        self._index.execute(f"PRAGMA cache_size={-_MAX_COST_SQLITE_CACHE_KIB}")
        self._index.execute("PRAGMA mmap_size=0")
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
        self._covered_prefix_tracking_logged = False
        self._prepare_schema()
        # A context-only opener remains read-only, but once a group header
        # exists it must agree with the caller's root context and selected
        # rank. The first producer creates the header in ``_ensure_identity``.
        self._validate_group_context_if_present()
        with self._lock:
            # Normal rank-local producers/readers only need this handle's
            # cursor.  Loading every rank here makes opening W DDP manifests
            # O(W^2) before any cost work starts.  Manifest-wide maintenance
            # calls load the complete cursor table in ``_refresh_unlocked``.
            local_state = self._load_shard_state(self._shard_path)
            if local_state is not None:
                self._shard_state[self._shard_path] = local_state
            # A normal foreground construction must not replay append-only
            # logs.  A rank can be opening a newly selected loader while a
            # producer has accumulated a large suffix, and doing that replay
            # here would put the first planner window back behind an
            # unbounded scan.  The SQLite sidecar is the bounded point-lookup
            # source. Full log import is kept behind the explicit
            # migration-only ``allow_scan`` switch.
            if self._allow_scan:
                self._refresh_unlocked(blocking=True)
        if supplied_identity is not None:
            # Root metadata is rank-invariant; validate the complete
            # rank-local declaration in its own file after the shared schema
            # is ready.  This lets all ranks open one root concurrently while
            # still rejecting a changed scope/identity on the same rank.
            if supplied_identity.dataset_revision is None:
                # A legacy/partial CostIdentity is useful as an in-memory
                # declaration, but it is not sufficient to commit a DDP group
                # topology. Delay persistence until CostProducer.start adds a
                # concrete LocalShardScope and dataset revision.
                self._validate_identity_context(
                    supplied_identity,
                    label="requested cost identity",
                )
                self.identity = supplied_identity
            else:
                self._ensure_identity(supplied_identity)
        else:
            # A context-only opener may be followed by a producer start.  Do
            # not manufacture a partial identity here, but expose an already
            # persisted declaration for diagnostics when it exists.
            persisted = self._read_identity_file()
            if persisted is not None:
                self._validate_identity_context(
                    persisted,
                    label="persisted cost identity",
                )
                self.identity = persisted

    @property
    def shard_path(self) -> Path:
        """Return the append-only shard owned by this manifest instance."""

        return self._shard_path

    @property
    def shard_lock_path(self) -> Path:
        """Return the lock protecting this rank's append-only cost shard."""

        return self._shard_lock_path

    @property
    def group_identity_path(self) -> Path:
        """Return the rank-invariant DDP identity header path."""

        return self._group_identity_path

    def _read_group_identity(self) -> _CostGroupIdentity | None:
        """Read and validate the additive root-wide identity header."""

        path = self._group_identity_path
        if not path.exists():
            return None
        try:
            value = _load_bounded_json(path, label="cost group identity")
        except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
            raise CostManifestMismatch(
                f"invalid cost group identity header: {path}"
            ) from error
        try:
            return _parse_group_identity(value)
        except (TypeError, ValueError) as error:
            raise CostManifestMismatch(
                "invalid cost group identity header: "
                f"{path}: {_bounded_error_message(error, limit=1000)}"
            ) from error

    def _validate_group_context_if_present(self) -> _CostGroupIdentity | None:
        """Validate a context-only handle against an existing group header."""

        group = self._read_group_identity()
        if group is None:
            return None
        if self.rank >= group.world_size:
            raise CostScopeError(
                "cost manifest rank is outside the committed DDP world: "
                f"rank={self.rank}, world_size={group.world_size}."
            )
        if not _contexts_compatible(
            self.context.to_dict(),
            _group_context(group).to_dict(),
        ):
            raise CostManifestMismatch(
                "cost manifest context conflicts with the committed group identity: "
                f"requested={self.context.to_dict()!r}, "
                f"committed={_group_context(group).to_dict()!r}."
            )
        return group

    def _ensure_group_identity(self, identity: CostIdentity) -> CostIdentity:
        """Atomically create or validate the DDP-wide identity commitment."""

        requested = _group_identity(identity)
        with self._manifest_lock(blocking=True):
            committed = self._read_group_identity()
            if committed is None:
                legacy = self._legacy_group_identity(requested)
                if legacy is not None:
                    committed = legacy
                else:
                    committed = requested
                atomic_write_text(
                    self._group_identity_path,
                    _encode_bounded_control_json(
                        committed.to_dict(),
                        path=self._group_identity_path,
                        label="cost group identity",
                    ),
                    default_mode=0o666,
                )
            _validate_group_identity(committed, requested)
        return _identity_with_group(identity, committed)

    def _legacy_group_identity(
        self,
        requested: _CostGroupIdentity,
    ) -> _CostGroupIdentity | None:
        """Validate an explicit migration from pre-header rank state.

        This method is called while ``.manifest.lock`` is held. A normal
        producer must never infer a shared topology from one rank's old state;
        ``allow_scan=True`` authorizes the bounded identity/header migration
        only when every rank in the declared world is represented and agrees.
        """

        identity_paths = _bounded_artifact_paths(
            self.path,
            "identity.rank-*.json",
            label="legacy cost identity listing",
        )
        raw_shards = {
            path.name
            for path in _bounded_artifact_paths(
                self.path,
                "costs.rank-*.jsonl",
                label="legacy cost shard listing",
            )
            if (_file_state(path) or (0, 0, 0, 0, 0))[2] > 0
        }
        with self._local_lock(blocking=True):
            indexed_shards = _bounded_sqlite_text_set(
                self._index.execute(
                    """
                    SELECT shard FROM cost_rows
                    UNION SELECT shard FROM failure_rows
                    UNION SELECT shard FROM local_failure_rows
                    """
                ),
                label="indexed cost shard listing",
            )
        state_shards = raw_shards | indexed_shards
        if not identity_paths and not state_shards:
            return None
        if not self._allow_scan:
            raise CostManifestMismatch(
                "cost manifest has legacy per-rank identity/rows but no "
                "group-identity.json; reopen with allow_scan=True for an "
                "explicit all-rank identity migration."
            )

        identities: dict[int, CostIdentity] = {}
        for path in identity_paths:
            rank_id = _rank_from_artifact_name(
                path.name,
                prefix="identity.rank-",
                suffix=".json",
                label="cost identity",
            )
            identity = self._read_identity_path(path)
            if identity is None:  # pragma: no cover - path came from glob
                raise CostManifestMismatch(f"cost identity disappeared: {path}")
            if identity.rank_id != rank_id:
                raise CostManifestMismatch(
                    "legacy cost identity rank does not match its filename: "
                    f"path={path}, identity_rank={identity.rank_id}."
                )
            identities[rank_id] = identity

        expected_world_size = requested.world_size
        missing_ranks = [
            rank_id
            for rank_id in range(expected_world_size)
            if rank_id not in identities
        ]
        unexpected_ranks = [
            rank_id
            for rank_id in identities
            if rank_id < 0 or rank_id >= expected_world_size
        ]
        if missing_ranks or unexpected_ranks or len(identities) != expected_world_size:
            raise CostManifestMismatch(
                "cannot migrate cost group identity without every rank header: "
                f"expected_world_size={expected_world_size}, "
                f"missing_ranks={missing_ranks[:_MAX_BUCKET_INDEX_PREVIEW]!r}, "
                f"unexpected_ranks={unexpected_ranks[:_MAX_BUCKET_INDEX_PREVIEW]!r}, "
                f"found_rank_count={len(identities)}."
            )
        for shard_name in state_shards:
            rank_id = _rank_from_artifact_name(
                shard_name,
                prefix="costs.rank-",
                suffix=".jsonl",
                label="cost shard",
            )
            if rank_id not in identities:
                raise CostManifestMismatch(
                    "cannot migrate an unowned cost shard without its rank "
                    f"identity: shard={shard_name!r}."
                )

        return _merge_legacy_group_identities(
            requested,
            tuple(_group_identity(value) for value in identities.values()),
        )

    @property
    def producer_lease_path(self) -> Path:
        """Return the exclusive lease path for this rank's live producer."""

        return self._producer_lease_path

    @property
    def producer_session_path(self) -> Path:
        """Return the rank-local durable producer-session snapshot path."""

        return self._producer_session_path

    def _write_producer_session(self, snapshot: Mapping[str, Any]) -> None:
        """Atomically publish one trusted producer-session snapshot."""

        if not isinstance(snapshot, Mapping):
            raise TypeError("producer session snapshot must be a mapping.")
        bounded_snapshot = _bounded_mapping_copy(
            cast(Mapping[object, object], snapshot),
            label="producer session snapshot",
        )
        atomic_write_text(
            self._producer_session_path,
            _encode_bounded_control_json(
                bounded_snapshot,
                path=self._producer_session_path,
                label="producer session marker",
            ),
            default_mode=0o666,
        )

    def _read_producer_session(
        self,
    ) -> tuple[dict[str, Any], CostIdentity] | None:
        """Read and validate this rank's durable producer-session snapshot.

        The parser intentionally returns the raw snapshot for diagnostics plus
        a validated :class:`CostIdentity`.  Readers use the latter to check
        that a marker cannot be transplanted between cost universes or local
        shards.  Missing state is a normal pre-start condition; malformed or
        inconsistent state is a manifest error and must never degrade into a
        cache miss.
        """

        path = self._producer_session_path
        if not path.exists():
            return None
        try:
            value = _load_bounded_json(path, label="producer session marker")
        except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
            raise CostManifestMismatch(
                f"invalid producer session marker: {path}"
            ) from error
        if not isinstance(value, Mapping):
            raise CostManifestMismatch(f"invalid producer session marker: {path}")
        actual = cast(
            dict[str, Any],
            _bounded_mapping_copy(
                cast(Mapping[object, object], value),
                label="producer session marker",
            ),
        )
        required_fields = {
            "schema_version",
            "session_id",
            "phase",
            "rank_id",
            "world_size",
            "scope_digest",
            "identity",
            "started_at",
            "updated_at",
            "completed_at",
            "total_count",
            "processed_count",
            "published_count",
            "failed_count",
            "next_position",
            "current_index",
            "current_stage",
            "error",
        }
        missing_fields = sorted(required_fields.difference(actual))
        if missing_fields:
            raise CostManifestMismatch(
                "producer session marker is missing required fields: "
                f"path={path}, fields={missing_fields!r}."
            )

        schema_version = actual.get("schema_version")
        if (
            type(schema_version) is not int
            or schema_version != _PRODUCER_SESSION_SCHEMA_VERSION
        ):
            raise CostManifestMismatch(
                "unsupported producer session marker schema: "
                f"path={path}, schema_version={schema_version!r}."
            )
        session_id = actual.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            raise CostManifestMismatch(
                f"invalid producer session marker session_id: {path}"
            )
        phase_value = actual.get("phase")
        if (
            not isinstance(phase_value, str)
            or phase_value not in _PRODUCER_SESSION_PHASES
        ):
            raise CostManifestMismatch(
                "invalid producer session marker phase: "
                f"path={path}, phase={phase_value!r}."
            )
        rank_id = actual.get("rank_id")
        world_size = actual.get("world_size")
        try:
            rank_id = _non_negative_int(rank_id, "producer session rank_id")
            world_size = _bounded_world_size(
                world_size,
                name="producer session world_size",
            )
        except (TypeError, ValueError) as error:
            raise CostManifestMismatch(
                f"invalid producer session marker rank/world_size: {path}"
            ) from error
        if rank_id != self.rank or rank_id >= world_size:
            raise CostManifestMismatch(
                "producer session marker rank/world_size does not match manifest: "
                f"rank_id={rank_id}, world_size={world_size}, manifest_rank={self.rank}."
            )
        scope_digest = actual.get("scope_digest")
        if not isinstance(scope_digest, str) or not scope_digest:
            raise CostManifestMismatch(
                f"invalid producer session marker scope_digest: {path}"
            )

        raw_identity = actual.get("identity")
        if not isinstance(raw_identity, Mapping):
            raise CostManifestMismatch(
                f"invalid producer session marker identity: {path}"
            )
        try:
            metadata = raw_identity.get("metadata", {})
            if not isinstance(metadata, Mapping):
                raise TypeError("identity metadata must be a mapping")
            identity = CostIdentity(
                signature=raw_identity.get("signature"),  # type: ignore[arg-type]
                universe_id=raw_identity.get("universe_id"),  # type: ignore[arg-type]
                rank_id=raw_identity.get("rank_id"),  # type: ignore[arg-type]
                world_size=raw_identity.get("world_size"),  # type: ignore[arg-type]
                dataset_revision=raw_identity.get("dataset_revision"),  # type: ignore[arg-type]
                sharding_version=raw_identity.get("sharding_version", "v1"),  # type: ignore[arg-type]
                scope_digest=raw_identity.get("scope_digest"),  # type: ignore[arg-type]
                cost_row_version=raw_identity.get("cost_row_version"),  # type: ignore[arg-type]
                cost_fn_version=raw_identity.get("cost_fn_version"),  # type: ignore[arg-type]
                metadata=metadata,  # type: ignore[arg-type]
            )
        except (TypeError, ValueError) as error:
            raise CostManifestMismatch(
                f"invalid producer session marker identity: {path}"
            ) from error
        try:
            self._validate_identity_context(identity, label="producer session identity")
        except (CostManifestMismatch, CostScopeError) as error:
            raise CostManifestMismatch(
                f"producer session identity does not match manifest: {path}"
            ) from error
        if (
            identity.rank_id != rank_id
            or identity.world_size != world_size
            or identity.scope_digest != scope_digest
        ):
            raise CostManifestMismatch(
                "producer session marker identity does not match its local fields: "
                f"path={path}."
            )

        # Counters are part of the terminal coverage contract.  Validate them
        # even while a session is running so a torn/manual marker cannot make
        # a detached reader trust impossible coverage.
        for name in (
            "published_count",
            "failed_count",
            "processed_count",
            "next_position",
            "total_count",
        ):
            try:
                count = _non_negative_int(actual.get(name), f"producer session {name}")
            except (TypeError, ValueError) as error:
                raise CostManifestMismatch(
                    f"invalid producer session marker {name}: {path}"
                ) from error
            actual[name] = count
        if (
            actual["processed_count"] > actual["total_count"]
            or actual["next_position"] > actual["total_count"]
            or actual["published_count"] + actual["failed_count"]
            > actual["processed_count"]
        ):
            raise CostManifestMismatch(
                f"producer session marker counters are inconsistent: {path}"
            )
        for name in ("started_at", "updated_at", "completed_at"):
            timestamp = actual.get(name)
            required = name in {"started_at", "updated_at"}
            if (required and timestamp is None) or (
                timestamp is not None
                and (
                    isinstance(timestamp, bool)
                    or not isinstance(timestamp, (int, float))
                    or not isfinite(float(timestamp))
                )
            ):
                raise CostManifestMismatch(
                    f"invalid producer session marker {name}: {path}"
                )
        phase = CostProducerPhase(phase_value)
        if (
            phase
            in {
                CostProducerPhase.STARTING,
                CostProducerPhase.RUNNING,
            }
            and actual["completed_at"] is not None
        ):
            raise CostManifestMismatch(
                f"non-terminal producer session marker has completed_at: {path}"
            )
        if (
            phase
            in {
                CostProducerPhase.COMPLETED,
                CostProducerPhase.CANCELLED,
                CostProducerPhase.FAILED,
            }
            and actual["completed_at"] is None
        ):
            raise CostManifestMismatch(
                f"terminal producer session marker is missing completed_at: {path}"
            )
        if phase in {
            CostProducerPhase.COMPLETED,
            CostProducerPhase.CANCELLED,
            CostProducerPhase.FAILED,
        } and (
            actual["next_position"] != actual["processed_count"]
            or actual["published_count"] + actual["failed_count"]
            != actual["processed_count"]
        ):
            raise CostManifestMismatch(
                f"terminal producer session marker has incomplete counters: path={path}"
            )
        if phase is CostProducerPhase.COMPLETED and (
            actual["processed_count"] != actual["total_count"]
        ):
            raise CostManifestMismatch(
                "completed producer session marker does not cover its whole scope: "
                f"path={path}"
            )
        current_index = actual.get("current_index")
        if current_index is not None:
            try:
                actual["current_index"] = _non_negative_int(
                    current_index,
                    "producer session current_index",
                )
            except (TypeError, ValueError) as error:
                raise CostManifestMismatch(
                    f"invalid producer session marker current_index: {path}"
                ) from error
        current_stage = actual.get("current_stage")
        if current_stage is not None and (
            not isinstance(current_stage, str) or not current_stage
        ):
            raise CostManifestMismatch(
                f"invalid producer session marker current_stage: {path}"
            )
        raw_error = actual.get("error")
        if raw_error is not None:
            if not isinstance(raw_error, Mapping):
                raise CostManifestMismatch(
                    f"invalid producer session marker error: {path}"
                )
            for name in ("stage", "type", "message"):
                if not isinstance(raw_error.get(name), str) or not raw_error.get(name):
                    raise CostManifestMismatch(
                        f"invalid producer session marker error: {path}"
                    )
            if raw_error.get("index") is not None:
                try:
                    _non_negative_int(
                        raw_error.get("index"),
                        "producer session error index",
                    )
                except (TypeError, ValueError) as error:
                    raise CostManifestMismatch(
                        f"invalid producer session marker error index: {path}"
                    ) from error
        if phase is CostProducerPhase.FAILED and raw_error is None:
            raise CostManifestMismatch(
                f"failed producer session marker is missing error: {path}"
            )
        actual["phase"] = phase_value
        actual["rank_id"] = rank_id
        actual["world_size"] = world_size
        actual["scope_digest"] = scope_digest
        actual["session_id"] = session_id
        actual["identity"] = dict(raw_identity)
        return actual, identity

    def _producer_lease_active(self) -> bool:
        """Probe the rank-local producer lease without taking ownership."""

        if not self._producer_lease_path.exists():
            return False
        lease = FileLease(self._producer_lease_path, mode="exclusive")
        try:
            try:
                lease.acquire()
            except FileLockError:
                return True
            return False
        finally:
            lease.close()

    def close(self) -> None:
        """Close the local persistent index connection."""

        with self._local_lock():
            self._index.close()

    def __getstate__(self) -> NoReturn:
        """Reject process transfer of a live SQLite manifest handle."""

        raise TypeError(
            "CostManifest is process-local and cannot be pickled; construct a "
            "fresh handle from its path, context, and rank in the child process."
        )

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

    def _lookup_local(self, sample_id: str, *, blocking: bool) -> int | None:
        """Look up a cost only in this manifest handle's rank shard.

        ``lookup()`` and the historical ``_lookup()`` method intentionally
        retain manifest-wide semantics for maintenance callers.  Producer and
        reader paths use this narrow helper so an equal sample ID published by
        another rank cannot satisfy a local scope accidentally.
        """

        sample_id = _nonempty_string(sample_id, "sample_id")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        with self._local_lock(blocking=blocking):
            # Producer publication commits the JSONL cursor and this point
            # index together.  A scoped reader must not stat/glob unrelated
            # rank shards on every poll: an unindexed suffix on rank N cannot
            # satisfy (or invalidate) a lookup in this rank's namespace.
            return self._lookup_index(sample_id, shard=self._shard_path)

    def _lookup_many(
        self,
        sample_ids: Sequence[str],
        *,
        blocking: bool,
        local: bool,
    ) -> dict[str, int]:
        """Return the currently published subset in bounded SQLite queries."""

        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        if type(local) is not bool:
            raise TypeError("local must be a boolean.")
        normalized = tuple(
            _nonempty_string(sample_id, "sample_id")
            for sample_id in _materialize_cost_batch(
                sample_ids,
                label="cost lookup batch",
            )
        )
        if not normalized:
            return {}
        shard_name = self._shard_path.name if local else None
        found: dict[str, int] = {}
        with self._local_lock(blocking=blocking):
            if not local:
                self._refresh_unlocked(blocking=blocking)
            for start in range(0, len(normalized), _INDEX_BATCH_ROWS):
                chunk = normalized[start : start + _INDEX_BATCH_ROWS]
                placeholders = ",".join("?" for _ in chunk)
                query = (
                    "SELECT sample_id, cost FROM cost_rows "
                    f"WHERE sample_id IN ({placeholders})"
                )
                parameters: tuple[object, ...] = chunk
                if shard_name is not None:
                    query += " AND shard = ?"
                    parameters = (*chunk, shard_name)
                for row in self._index.execute(query, parameters):
                    sample_id = _nonempty_string(row[0], "stored sample_id")
                    cost = _positive_int(row[1], "stored cost")
                    previous = found.get(sample_id)
                    if previous is not None and previous != cost:
                        raise ValueError(
                            "manifest contains conflicting costs for "
                            f"sample_id={sample_id!r}."
                        )
                    found[sample_id] = cost
        return found

    def _lookup_local_result_many(
        self,
        sample_ids: Sequence[str],
        *,
        blocking: bool,
    ) -> dict[str, tuple[int | None, CostFailure | None]]:
        """Read rank-local terminal cost/failure state in bounded SQL batches."""

        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        normalized = tuple(
            _nonempty_string(sample_id, "sample_id")
            for sample_id in _materialize_cost_batch(
                sample_ids,
                label="local cost lookup batch",
            )
        )
        if not normalized:
            return {}
        shard_name = self._shard_path.name
        costs: dict[str, int] = {}
        failures: dict[str, CostFailure] = {}
        with self._local_lock(blocking=blocking):
            for start in range(0, len(normalized), _INDEX_BATCH_ROWS):
                chunk = normalized[start : start + _INDEX_BATCH_ROWS]
                placeholders = ",".join("?" for _ in chunk)
                parameters: tuple[object, ...] = (*chunk, shard_name)
                for row in self._index.execute(
                    "SELECT sample_id, cost FROM cost_rows "
                    f"WHERE sample_id IN ({placeholders}) AND shard = ?",
                    parameters,
                ):
                    sample_id = _nonempty_string(row[0], "stored sample_id")
                    cost = _positive_int(row[1], "stored cost")
                    previous = costs.get(sample_id)
                    if previous is not None and previous != cost:
                        raise ValueError(
                            "manifest contains conflicting costs for "
                            f"sample_id={sample_id!r}."
                        )
                    costs[sample_id] = cost
                try:
                    rows = self._index.execute(
                        "SELECT sample_id, stage, error_type, message, attempts, "
                        "local_index, created_at, metadata "
                        "FROM local_failure_rows "
                        f"WHERE sample_id IN ({placeholders}) AND shard = ?",
                        parameters,
                    )
                except sqlite3.OperationalError as error:
                    if "no such table" in _bounded_error_message(error).lower():
                        rows = ()
                    else:
                        raise
                for row in rows:
                    failure = _cost_failure_from_row(
                        row,
                        label="stored local failure",
                    )
                    failures[failure.sample_id] = failure
        return {
            sample_id: (costs.get(sample_id), None)
            if sample_id in costs
            else (None, failures.get(sample_id))
            for sample_id in normalized
        }

    def _lookup_local_result(
        self,
        sample_id: str,
        *,
        blocking: bool,
    ) -> tuple[int | None, CostFailure | None]:
        """Look up local cost/failure state under one handle lock.

        The continuous producer probes both terminal namespaces for every
        cursor entry. Keeping that pair in one lock scope avoids paying the
        local SQLite handle/PRAGMA transition twice, while preserving the
        rule that a durable cost wins over a stale local failure.
        """

        sample_id = _nonempty_string(sample_id, "sample_id")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")

        # Keep instance/subclass hooks observable. The normal class path uses
        # the combined lock scope below; custom hooks retain the historical
        # split calls so contention injection and test doubles do not silently
        # stop exercising the producer lookup boundary.
        lookup_method = self._lookup_local
        failure_method = self._lookup_failure_local
        if (
            getattr(lookup_method, "__self__", None) is not self
            or getattr(lookup_method, "__func__", None)
            is not CostManifest._lookup_local
            or getattr(failure_method, "__self__", None) is not self
            or getattr(failure_method, "__func__", None)
            is not CostManifest._lookup_failure_local
        ):
            cached = _call_manifest_method(
                lookup_method,
                sample_id,
                blocking=blocking,
            )
            if cached is not None:
                return cached, None
            failure = _call_manifest_method(
                failure_method,
                sample_id,
                blocking=blocking,
            )
            return None, failure

        with self._local_lock(blocking=blocking):
            published = self._lookup_index(sample_id, shard=self._shard_path)
            if published is not None:
                return published, None
            try:
                row = self._index.execute(
                    """
                    SELECT sample_id, stage, error_type, message, attempts,
                           local_index, created_at, metadata
                    FROM local_failure_rows
                    WHERE shard = ? AND sample_id = ?
                    """,
                    (self._shard_path.name, sample_id),
                ).fetchone()
            except sqlite3.OperationalError as error:
                if "no such table" in _bounded_error_message(error).lower():
                    return None, None
                raise
            if row is None:
                return None, None
            return None, _cost_failure_from_row(
                row,
                label="stored local failure",
            )

    def lookup_failure(self, sample_id: str) -> CostFailure | None:
        """Return a durable terminal failure for ``sample_id``, if any."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        return self._lookup_failure(sample_id, blocking=True)

    def _lookup_failure(
        self,
        sample_id: str,
        *,
        blocking: bool,
    ) -> CostFailure | None:
        """Point-lookup a failure without replaying append-only shards."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        with self._local_lock(blocking=blocking):
            try:
                row = self._index.execute(
                    """
                    SELECT sample_id, stage, error_type, message, attempts,
                           local_index, created_at, metadata
                    FROM failure_rows
                    WHERE sample_id = ?
                    """,
                    (sample_id,),
                ).fetchone()
            except sqlite3.OperationalError as error:
                if "no such table" in _bounded_error_message(error).lower():
                    # A concurrently opened legacy sidecar may not have run
                    # the tiny schema migration yet. Treat it as a bounded
                    # miss; the next opener will create the table.
                    return None
                raise
            if row is None:
                return None
            return _cost_failure_from_row(
                row,
                label="stored failure",
            )

    def _lookup_failure_local(
        self,
        sample_id: str,
        *,
        blocking: bool,
    ) -> CostFailure | None:
        """Point-lookup a producer failure in this rank's shard only."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        with self._local_lock(blocking=blocking):
            try:
                # A successful publication is the authoritative terminal
                # result for this rank-local identity.  A producer that
                # A prior failed producer attempt may have left a failure row
                # behind; never let that stale row override a durable cost.
                published = self._index.execute(
                    """
                    SELECT 1 FROM cost_rows
                    WHERE shard = ? AND sample_id = ?
                    LIMIT 1
                    """,
                    (self._shard_path.name, sample_id),
                ).fetchone()
                if published is not None:
                    return None
                row = self._index.execute(
                    """
                    SELECT sample_id, stage, error_type, message, attempts,
                           local_index, created_at, metadata
                    FROM local_failure_rows
                    WHERE shard = ? AND sample_id = ?
                    """,
                    (self._shard_path.name, sample_id),
                ).fetchone()
            except sqlite3.OperationalError as error:
                if "no such table" in _bounded_error_message(error).lower():
                    return None
                raise
            if row is None:
                return None
            return _cost_failure_from_row(
                row,
                label="stored local failure",
            )

    def _record_failure_if_unpublished(
        self,
        sample_id: str,
        *,
        stage: str,
        error: BaseException | str,
        attempts: int = 1,
        index: int | None = None,
        metadata: Mapping[str, str] | None = None,
    ) -> CostFailure | None:
        """Record a local failure unless another owner already published.

        This is the producer-side race boundary for callback failures.  The
        rank shard lock serializes it with publication, so a stale owner that
        finishes after a replacement publisher cannot append a sticky failure
        for an index that is already durably covered.  ``None`` means the
        publication won the race and the caller should treat the index as
        successful.
        """

        sample_id = _nonempty_string(sample_id, "sample_id")
        stage = _nonempty_string(stage, "failure stage")
        attempts = _positive_int(attempts, "attempts")
        if index is not None:
            index = _non_negative_int(index, "failure index")
        if isinstance(error, BaseException):
            error_type = _bounded_error_type_name(error)
            message = _bounded_error_message(error)
        else:
            error_type = "CostProducerError"
            message = _nonempty_string(error, "failure message")
        message = message[:_MAX_FAILURE_MESSAGE_LENGTH]
        normalized_metadata = _normalize_string_metadata(metadata)
        encoded_metadata = json.dumps(
            normalized_metadata,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        shard_name = self._shard_path.name
        # Publication takes local -> index gate -> shard. Keep the same prefix
        # here so a callback failure cannot race a successful append.
        with self._local_lock(blocking=True):
            with self._index_write_lock(blocking=True):
                with self._shard_lock(blocking=True):
                    # Reconcile a suffix that may have been appended by another
                    # manifest handle before deciding whether this failure is
                    # still unpublished. The shard lock makes the refresh and
                    # the terminal-state probe one serialized boundary.
                    self._refresh_owned_shard_for_append(blocking=True)
                    self._index.execute("BEGIN IMMEDIATE")
                    try:
                        published = self._index.execute(
                            """
                            SELECT 1 FROM cost_rows
                            WHERE shard = ? AND sample_id = ?
                            LIMIT 1
                            """,
                            (shard_name, sample_id),
                        ).fetchone()
                        if published is not None:
                            # Remove an older transient row opportunistically.
                            self._index.execute(
                                "DELETE FROM local_failure_rows "
                                "WHERE shard = ? AND sample_id = ?",
                                (shard_name, sample_id),
                            )
                            self._index.commit()
                            return None
                        created_at = time.time()
                        self._index.execute(
                            """
                            INSERT OR IGNORE INTO local_failure_rows(
                                shard, sample_id, local_index, stage, error_type, message,
                                attempts, created_at, metadata
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                shard_name,
                                sample_id,
                                index,
                                stage,
                                error_type,
                                message,
                                attempts,
                                created_at,
                                encoded_metadata,
                            ),
                        )
                        self._index.commit()
                        row = self._index.execute(
                            """
                            SELECT sample_id, stage, error_type, message, attempts,
                                   local_index, created_at, metadata
                            FROM local_failure_rows
                            WHERE shard = ? AND sample_id = ?
                            """,
                            (shard_name, sample_id),
                        ).fetchone()
                    except BaseException:
                        try:
                            self._index.rollback()
                        except sqlite3.Error:
                            pass
                        raise
        if row is None:
            raise RuntimeError("failed to persist cost producer failure")
        return _cost_failure_from_row(
            row,
            label="stored local failure",
        )

    def record_failure(
        self,
        sample_id: str,
        *,
        stage: str,
        error: BaseException | str,
        attempts: int = 1,
        index: int | None = None,
        metadata: Mapping[str, str] | None = None,
        local: bool = False,
    ) -> CostFailure:
        """Persist a sticky per-sample failure and return its first record.

        Failures are stored in the SQLite sidecar because they are point
        looked up by readers and must survive producer restarts.  ``INSERT
        OR IGNORE`` keeps the original cause authoritative when two producers
        race to report the same sample.
        """

        sample_id = _nonempty_string(sample_id, "sample_id")
        if type(local) is not bool:
            raise TypeError("local must be a boolean.")
        if local:
            failure = self._record_failure_if_unpublished(
                sample_id,
                stage=stage,
                error=error,
                attempts=attempts,
                index=index,
                metadata=metadata,
            )
            if failure is None:
                raise ValueError(
                    "cannot record a rank-local failure after durable cost "
                    f"publication for sample_id={sample_id!r}."
                )
            return failure
        stage = _nonempty_string(stage, "failure stage")
        attempts = _positive_int(attempts, "attempts")
        if index is not None:
            index = _non_negative_int(index, "failure index")
        if isinstance(error, BaseException):
            error_type = _bounded_error_type_name(error)
            message = _bounded_error_message(error)
        else:
            error_type = "CostProducerError"
            message = _nonempty_string(error, "failure message")
        message = message[:_MAX_FAILURE_MESSAGE_LENGTH]
        normalized_metadata = _normalize_string_metadata(metadata)
        created_at = time.time()
        encoded_metadata = json.dumps(
            normalized_metadata,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        # Failure rows live in the shared SQLite sidecar just like published
        # costs.  Keep this maintenance write behind the manifest-wide gate so
        # it cannot contend with a rank producer's index transaction.
        with self._local_lock(blocking=True):
            with self._index_write_lock(blocking=True):
                self._index.execute("BEGIN IMMEDIATE")
                try:
                    self._index.execute(
                        """
                        INSERT OR IGNORE INTO failure_rows(
                            sample_id, shard, local_index, stage, error_type, message,
                            attempts, created_at, metadata
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            sample_id,
                            self._shard_path.name,
                            index,
                            stage,
                            error_type,
                            message,
                            attempts,
                            created_at,
                            encoded_metadata,
                        ),
                    )
                    self._index.commit()
                    row = self._index.execute(
                        """
                        SELECT sample_id, stage, error_type, message, attempts,
                               local_index, created_at, metadata
                        FROM failure_rows WHERE sample_id = ?
                        """,
                        (sample_id,),
                    ).fetchone()
                except BaseException:
                    try:
                        self._index.rollback()
                    except sqlite3.Error:
                        pass
                    raise
        if row is None:
            raise RuntimeError("failed to persist cost producer failure")
        return _cost_failure_from_row(
            row,
            label="stored failure",
        )

    def clear_failure(self, sample_id: str, *, local: bool = False) -> None:
        """Explicit maintenance operation to remove a sticky failure."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        if type(local) is not bool:
            raise TypeError("local must be a boolean.")
        with self._local_lock(blocking=True):
            with self._index_write_lock(blocking=True):
                try:
                    if local:
                        # Match the producer lock order (local -> index -> shard)
                        # so clearing a rank-local failure cannot race the
                        # publication/failure CAS boundary.
                        with self._shard_lock(blocking=True):
                            self._index.execute("BEGIN IMMEDIATE")
                            self._index.execute(
                                "DELETE FROM local_failure_rows "
                                "WHERE shard = ? AND sample_id = ?",
                                (self._shard_path.name, sample_id),
                            )
                            self._index.commit()
                    else:
                        self._index.execute("BEGIN IMMEDIATE")
                        self._index.execute(
                            "DELETE FROM failure_rows WHERE sample_id = ?", (sample_id,)
                        )
                        self._index.commit()
                except BaseException:
                    try:
                        self._index.rollback()
                    except sqlite3.Error:
                        pass
                    raise

    def put(self, sample_id: str, cost: int) -> None:
        """Append one validated row, preserving an existing value."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        cost = _positive_int(cost, "cost")
        # Reconcile the manifest-wide view before entering the maintenance
        # lock hierarchy. The local-handle lock is released before acquiring
        # ``.manifest.lock`` so identity migration (manifest -> local) cannot
        # deadlock this path (local -> manifest).
        with self._local_lock():
            self._refresh_unlocked(blocking=True)
        # Public writes are a maintenance/synchronization boundary. Make
        # every known shard current before checking for an existing value;
        # otherwise an unindexed row on another rank could later replay as a
        # conflicting duplicate. This blocking refresh is never used by the
        # foreground planner path. Keep the lock order manifest -> local ->
        # index gate -> rank shard, matching schema/identity maintenance.
        with self._manifest_lock(blocking=True):
            with self._local_lock():
                with self._index_write_lock(blocking=True):
                    with self._shard_lock(blocking=True):
                        self._refresh_owned_shard_for_append(blocking=True)
                        existing = self._lookup_index(sample_id)
                        if existing is not None:
                            if existing != cost:
                                raise ValueError(
                                    f"manifest cost conflict for sample_id={sample_id!r}: "
                                    f"existing={existing}, new={cost}."
                                )
                        else:
                            self._append_cost_unlocked(sample_id, cost)

    def _publish_local(
        self,
        sample_id: str,
        cost: int,
        *,
        blocking: bool = True,
    ) -> int:
        """CAS-publish one row in this rank's producer-owned shard."""

        published = self._publish_local_many(
            ((sample_id, cost),),
            blocking=blocking,
        )
        return published[_nonempty_string(sample_id, "sample_id")]

    def _publish_local_many(
        self,
        costs: Iterable[tuple[str, int]],
        *,
        blocking: bool = True,
    ) -> dict[str, int]:
        """CAS-publish a rank-local batch in one shard/SQLite transaction.

        The explicit ``CostProducer`` holds ``producer_lease_path`` for its
        complete lifetime, so it does not need per-sample ownership state. The
        short shard lock is the cross-process CAS boundary for that rank: equal
        rows are reused, conflicting rows reject the complete batch, and only
        this rank's unindexed suffix is recovered before the append.

        The JSONL append precedes the SQLite transaction. If SQLite fails, the
        complete appended suffix remains the recovery source of truth and is
        replayed before a retry can append anything else.
        """

        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        normalized: list[tuple[str, int]] = []
        seen: set[str] = set()
        entries = _materialize_cost_batch(costs, label="cost publish batch")
        for entry in entries:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise TypeError("cost publish batch entries must be (sample_id, cost).")
            sample_id = _nonempty_string(entry[0], "sample_id")
            cost = _positive_int(entry[1], "cost")
            if sample_id in seen:
                raise ValueError("cost publish batch requires unique sample IDs.")
            seen.add(sample_id)
            normalized.append((sample_id, cost))
        if not normalized:
            return {}

        with self._local_lock(blocking=blocking):
            with self._index_write_lock(blocking=blocking):
                with self._shard_lock(blocking=blocking):
                    self._refresh_owned_shard_for_append(blocking=blocking)
                    published: dict[str, int] = {}
                    to_append: list[tuple[str, int]] = []
                    cleanup_failures: list[tuple[str, str]] = []
                    for sample_id, cost in normalized:
                        existing = self._lookup_index(
                            sample_id,
                            shard=self._shard_path,
                        )
                        if existing is not None and existing != cost:
                            raise ValueError(
                                "manifest cost conflict for rank-local sample_id="
                                f"{sample_id!r}: existing={existing}, new={cost}."
                            )
                        published[sample_id] = cost
                        if existing is None:
                            to_append.append((sample_id, cost))
                        else:
                            # A durable cost is authoritative over an earlier local
                            # failure even when this batch reuses an existing row.
                            cleanup_failures.append((self._shard_path.name, sample_id))

                    if to_append:
                        self._append_costs_unlocked(
                            to_append,
                            cleanup_failures=cleanup_failures,
                        )
                    elif cleanup_failures:
                        self._index.execute("BEGIN IMMEDIATE")
                        self._index.executemany(
                            "DELETE FROM local_failure_rows "
                            "WHERE shard = ? AND sample_id = ?",
                            cleanup_failures,
                        )
                        self._index.commit()
                    return published

    def refresh(self) -> None:
        """Merge rows appended by other ranks or a background producer."""

        with self._local_lock():
            self._refresh_unlocked(blocking=True)

    def __len__(self) -> int:
        return self._count()

    def _count(
        self,
        *,
        local: bool = False,
        shard: Path | str | None = None,
    ) -> int:
        """Return the number of indexed rows in one manifest namespace.

        ``len(manifest)`` is intentionally manifest-wide for historical
        maintenance callers.  Scoped producer/reader code can request the
        rank-local count explicitly so a row from another shard never acts as
        a readiness signal.
        """

        if type(local) is not bool:
            raise TypeError("local must be a boolean.")
        if local and shard is None:
            shard_name = self._shard_path.name
        elif shard is None:
            shard_name = None
        elif isinstance(shard, Path):
            shard_name = shard.name
        elif isinstance(shard, str) and shard:
            shard_name = shard
        else:
            raise TypeError("cost shard must be a non-empty path or string.")
        with self._local_lock():
            if shard_name is None:
                self._refresh_unlocked(blocking=True)
                # Preserve the historical manifest-wide distinct-sample
                # count (a sample may be present in several rank shards).
                row = self._index.execute(
                    "SELECT cost_count FROM manifest_stats WHERE singleton = 1"
                ).fetchone()
            else:
                if shard_name == self._shard_path.name:
                    with self._index_write_lock(blocking=True):
                        with self._shard_lock(blocking=True):
                            self._refresh_owned_shard_for_append(blocking=True)
                else:
                    # Explicit foreign-shard probes are maintenance-only and
                    # retain the manifest-wide reconciliation semantics.
                    self._refresh_unlocked(blocking=True)
                row = self._index.execute(
                    "SELECT COUNT(*) FROM cost_rows WHERE shard = ?",
                    (shard_name,),
                ).fetchone()
            return 0 if row is None else int(row[0])

    def _missing_local_coverage(
        self,
        sample_ids: Iterable[str],
        *,
        preview_limit: int = 8,
        max_entries: int | None = None,
    ) -> _CoverageGap:
        """Return local sample IDs with neither a cost nor a sticky failure.

        Explicit producers call this once at the whole-shard terminal boundary
        as an integrity check.  It is intentionally separate from the normal
        reader point-lookup path. Input IDs are already uniqueness-checked by
        the producer; consume them in bounded chunks and retain only a short
        preview so completion does not materialize an additional whole-shard
        list.
        """

        preview_limit = _non_negative_int(preview_limit, "missing preview limit")
        if preview_limit > _MAX_COST_CONFIG_ENTRIES:
            _cost_limit_diagnostic(
                "missing preview limit exceeds the bounded configuration limit",
                event="cost_config_limit_rejected",
                fields={
                    "field": "missing preview limit",
                    "config_limit": _MAX_COST_CONFIG_ENTRIES,
                    "observed_value": preview_limit,
                    "retention_bounded": True,
                    "memory_retention_bounded": True,
                    "disk_retention_bounded": True,
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                },
            )
            raise ValueError(
                "missing preview limit must not exceed "
                f"{_MAX_COST_CONFIG_ENTRIES} to keep cost buffers bounded."
            )
        scan_limit = _coverage_scan_limit(
            max_entries,
            label="missing local coverage scan",
        )
        iterator: Iterator[object] | None = None
        preview: list[str] = []
        missing_count = 0
        try:
            iterator = iter(sample_ids)
            with self._local_lock(blocking=True):
                # Refresh only this rank's shard. Other ranks may be appending
                # concurrently and cannot affect this producer's local coverage.
                with self._index_write_lock(blocking=True):
                    with self._shard_lock(self._shard_path, blocking=True):
                        self._refresh_owned_shard_for_append(blocking=True)
                shard_name = self._shard_path.name
                # Stay below SQLite's common 999-parameter limit. Probe one
                # extra value at the finite boundary so an infinite stream is
                # rejected before it can grow the temporary query state.
                chunk_size = 500
                scanned = 0
                while True:
                    remaining = scan_limit - scanned
                    raw_chunk = tuple(islice(iterator, min(chunk_size, remaining + 1)))
                    if not raw_chunk:
                        break
                    if len(raw_chunk) > remaining:
                        _coverage_scan_limit_diagnostic(
                            label="missing local coverage scan",
                            limit=scan_limit,
                            observed=scanned + len(raw_chunk),
                            manifest_path=self.path,
                            rank=self.rank,
                        )
                        raise ValueError(
                            "missing local coverage sample-ID stream exceeds the "
                            f"bounded scan limit of {scan_limit} entries."
                        )
                    scanned += len(raw_chunk)
                    chunk = tuple(
                        _nonempty_string(sample_id, "sample_id")
                        for sample_id in raw_chunk
                    )
                    placeholders = ",".join("?" for _ in chunk)
                    parameters = (shard_name, *chunk)
                    rows = self._index.execute(
                        "SELECT sample_id FROM cost_rows "
                        f"WHERE shard = ? AND sample_id IN ({placeholders})",
                        parameters,
                    )
                    covered = {
                        _nonempty_string(row[0], "stored sample_id") for row in rows
                    }
                    failure_rows = self._index.execute(
                        "SELECT sample_id FROM local_failure_rows "
                        f"WHERE shard = ? AND sample_id IN ({placeholders})",
                        parameters,
                    )
                    covered.update(
                        _nonempty_string(row[0], "stored failure sample_id")
                        for row in failure_rows
                    )
                    for sample_id in chunk:
                        if sample_id in covered:
                            continue
                        missing_count += 1
                        if len(preview) < preview_limit:
                            preview.append(sample_id)
        finally:
            _close_consumed_index_iterator(iterator)
        return _CoverageGap(tuple(preview), missing_count)

    def _begin_producer_scope_tracking(self) -> None:
        """Create the connection-local spill table used by one producer."""

        with self._local_lock(blocking=True):
            self._index.execute(
                "CREATE TEMP TABLE IF NOT EXISTS producer_scope_sample_ids ("
                "sample_id TEXT PRIMARY KEY) WITHOUT ROWID"
            )
            self._index.execute("DELETE FROM producer_scope_sample_ids")
            self._index.commit()

    def _record_producer_scope_sample_ids(
        self,
        sample_ids: Iterable[str],
    ) -> None:
        """Spill one bounded sample-ID batch and reject cross-batch duplicates."""

        normalized = tuple(
            _nonempty_string(sample_id, "sample_id")
            for sample_id in _materialize_cost_batch(
                sample_ids,
                label="producer scope sample-ID batch",
            )
        )
        if not normalized:
            return
        if len(set(normalized)) != len(normalized):
            raise CostScopeError(
                "local shard scope maps more than one index to the same sample_id "
                f"within one batch: sample_ids={normalized!r}."
            )
        placeholders = ",".join("?" for _ in normalized)
        with self._local_lock(blocking=True):
            existing = tuple(
                _nonempty_string(row[0], "stored scope sample_id")
                for row in self._index.execute(
                    "SELECT sample_id FROM producer_scope_sample_ids "
                    f"WHERE sample_id IN ({placeholders})",
                    normalized,
                )
            )
            if existing:
                raise CostScopeError(
                    "local shard scope maps more than one index to the same "
                    f"sample_id across batches: sample_ids={existing!r}."
                )
            self._index.executemany(
                "INSERT INTO producer_scope_sample_ids(sample_id) VALUES (?)",
                ((sample_id,) for sample_id in normalized),
            )
            self._index.commit()

    def _iter_producer_scope_sample_ids(self) -> Iterator[str]:
        """Stream tracked scope IDs without materializing a second full list."""

        with self._local_lock(blocking=True):
            rows = self._index.execute(
                "SELECT sample_id FROM producer_scope_sample_ids"
            )
            for row in rows:
                yield _nonempty_string(row[0], "stored scope sample_id")

    def _clear_producer_scope_tracking(self) -> None:
        """Drop the connection-local scope table after terminal validation."""

        with self._local_lock(blocking=True):
            try:
                self._index.execute("DROP TABLE IF EXISTS producer_scope_sample_ids")
                self._index.commit()
            except sqlite3.OperationalError:
                # A failed manifest initialization or already-closed handle
                # must not hide the producer's original terminal error.
                pass

    def _covered_prefix(
        self,
        sample_ids: Iterable[str],
        *,
        local: bool = False,
        shard: Path | str | None = None,
        max_entries: int | None = None,
    ) -> int:
        """Return the contiguous prefix present in the durable index.

        The historical readiness check searched the manifest-wide namespace.
        A scoped reader must instead verify rows in its own rank shard: an
        identically named sample published by another rank is not evidence
        that this rank's local cost is ready.  ``local=True`` selects this
        handle's shard; ``shard`` is an explicit maintenance/testing escape
        hatch and, when supplied, takes precedence over the implicit shard.
        """

        if type(local) is not bool:
            raise TypeError("local must be a boolean.")
        shard_name: str | None
        if shard is None:
            shard_name = self._shard_path.name if local else None
        elif isinstance(shard, Path):
            shard_name = shard.name
        elif isinstance(shard, str) and shard:
            shard_name = shard
        else:
            raise TypeError("cost shard must be a non-empty path or string.")
        if shard_name is not None and not shard_name:
            raise TypeError("cost shard must be a non-empty path or string.")

        # Readiness can inspect a whole rank-local shard. Record the bounded
        # implementation once per handle so operators can distinguish this
        # path from the historical append-only Python set without producing a
        # log line for every readiness probe.
        if not self._covered_prefix_tracking_logged:
            self._covered_prefix_tracking_logged = True
            _write_cost_diagnostic(
                write_info,
                "cost readiness uses disk-backed duplicate tracking",
                event="cost_readiness_tracking_enabled",
                fields={
                    "manifest_path": self.path,
                    "rank": self.rank,
                    "rank_id": self.rank,
                    "consumer_tracking_backend": "sqlite_temp_table",
                    "retention_scope": "disk",
                    "retention_bounded": True,
                    "disk_retention_bounded": False,
                    "memory_retention_bounded": True,
                    "query_chunk_size": _INDEX_BATCH_ROWS,
                    "python_chunk_id_limit": _INDEX_BATCH_ROWS,
                    "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                },
            )

        scan_limit = _coverage_scan_limit(
            max_entries,
            label="covered prefix scan",
        )
        source: Iterator[object] | None = None
        covered = 0
        tracked_id_count = 0
        next_tracking_log = _INDEX_BATCH_ROWS
        try:
            source = iter(sample_ids)
            with self._local_lock():
                if shard_name == self._shard_path.name:
                    with self._index_write_lock(blocking=True):
                        with self._shard_lock(blocking=True):
                            self._refresh_owned_shard_for_append(blocking=True)
                else:
                    self._refresh_unlocked(blocking=True)
                # Duplicate detection used to retain a Python set for the
                # entire readiness stream. Keep the exact check, but spill the
                # seen IDs to a connection-local SQLite temp table so a large
                # dataset does not grow the foreground process heap. Only the
                # current query chunk is materialized in Python.
                self._index.execute("PRAGMA temp_store=FILE")
                self._index.execute(
                    "CREATE TEMP TABLE IF NOT EXISTS _covered_prefix_seen ("
                    "sample_id TEXT PRIMARY KEY) WITHOUT ROWID"
                )
                self._index.execute("DELETE FROM _covered_prefix_seen")
                self._index.commit()
                while True:
                    remaining = scan_limit - tracked_id_count
                    chunk = tuple(islice(source, min(_INDEX_BATCH_ROWS, remaining + 1)))
                    if not chunk:
                        return covered
                    if len(chunk) > remaining:
                        _coverage_scan_limit_diagnostic(
                            label="covered prefix scan",
                            limit=scan_limit,
                            observed=tracked_id_count + len(chunk),
                            manifest_path=self.path,
                            rank=self.rank,
                        )
                        raise ValueError(
                            "cost readiness sample-ID stream exceeds the bounded "
                            f"scan limit of {scan_limit} entries."
                        )
                    normalized = tuple(
                        _nonempty_string(sample_id, "sample_id") for sample_id in chunk
                    )
                    chunk_seen: set[str] = set()
                    duplicate_in_chunk: str | None = None
                    for sample_id in normalized:
                        if sample_id in chunk_seen:
                            duplicate_in_chunk = sample_id
                            break
                        chunk_seen.add(sample_id)
                    try:
                        self._index.executemany(
                            "INSERT INTO _covered_prefix_seen(sample_id) VALUES (?)",
                            ((sample_id,) for sample_id in normalized),
                        )
                    except sqlite3.IntegrityError as error:
                        # Keep the diagnostic itself bounded to the current
                        # chunk; the SQLite constraint also catches repeats
                        # that occur across chunk boundaries.
                        duplicate = duplicate_in_chunk
                        if duplicate is None:
                            duplicate = "<duplicate in a previous chunk>"
                        raise ValueError(
                            "cost readiness requires unique sample IDs; "
                            f"duplicate sample_id={duplicate!r}."
                        ) from error
                    tracked_id_count += len(normalized)
                    if tracked_id_count >= next_tracking_log:
                        while next_tracking_log <= tracked_id_count:
                            next_tracking_log *= 4
                        _write_cost_diagnostic(
                            write_info,
                            "cost readiness duplicate tracker grew on disk",
                            event="cost_readiness_tracking_growth",
                            fields={
                                "manifest_path": self.path,
                                "rank": self.rank,
                                "rank_id": self.rank,
                                "consumer_tracking_backend": "sqlite_temp_table",
                                "retention_scope": "disk",
                                "retention_bounded": True,
                                "disk_retention_bounded": False,
                                "memory_retention_bounded": True,
                                "tracked_id_count": tracked_id_count,
                                "covered_id_count": covered,
                                "query_chunk_size": _INDEX_BATCH_ROWS,
                                "python_chunk_id_limit": _INDEX_BATCH_ROWS,
                                "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                            },
                        )
                    placeholders = ",".join("?" for _ in normalized)
                    query = f"""
                        SELECT sample_id, cost
                        FROM cost_rows
                        WHERE sample_id IN ({placeholders})
                    """
                    params: tuple[object, ...] = normalized
                    if shard_name is not None:
                        query += " AND shard = ?"
                        params = (*normalized, shard_name)
                    rows = self._index.execute(query, params)
                    costs_by_id: dict[str, int] = {}
                    for row in rows:
                        sample_id = _nonempty_string(row[0], "stored sample_id")
                        cost = _positive_int(row[1], "stored cost")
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
        finally:
            _close_consumed_index_iterator(source)
            # The manifest connection is shared by reader/producer threads;
            # keep temporary-table cleanup under the same re-entrant local
            # lock as its queries. Cleanup must not replace a readiness or
            # duplicate error, and the table disappears when the handle
            # closes even if this best-effort drop cannot run.
            with self._local_lock(blocking=True):
                try:
                    self._index.execute("DROP TABLE IF EXISTS _covered_prefix_seen")
                    self._index.commit()
                except sqlite3.Error:
                    try:
                        self._index.rollback()
                    except sqlite3.Error:
                        pass

    def _prepare_schema(self) -> None:
        """Initialize a missing schema without serializing ready openers."""

        deadline = time.monotonic() + self.lock_wait_timeout
        last_contention: TimeoutError | None = None
        while True:
            if self._schema_ready():
                return
            try:
                # Keep schema writes in the same global SQLite writer
                # discipline as producer publication. The lock order is
                # manifest -> index gate -> SQLite transaction; maintenance
                # callers such as ``put`` follow that order too.
                with self._manifest_lock(blocking=False):
                    if self._schema_ready():
                        return
                    with self._index_write_lock(blocking=True):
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
                failures = self._index.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'table' AND name = 'failure_rows'"
                ).fetchone()
                local_failures = self._index.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'table' AND name = 'local_failure_rows'"
                ).fetchone()
            except sqlite3.OperationalError as error:
                detail = _bounded_error_message(error).lower()
                if "no such table" in detail or "locked" in detail:
                    return False
                raise
        finally:
            self._index.execute(f"PRAGMA busy_timeout={self._sqlite_timeout_ms}")

        if (
            current is None
            or stats is None
            or failures is None
            or local_failures is None
        ):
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
                actual = _load_bounded_json(
                    self._metadata_path,
                    label="cost manifest metadata",
                )
            except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
                raise ValueError(
                    f"invalid cost manifest metadata: {self._metadata_path}"
                ) from error
            if not isinstance(actual, Mapping):
                raise ValueError(
                    f"invalid cost manifest metadata: {self._metadata_path}"
                )
            # Optional identity-version fields may have been introduced by a
            # producer after a context-only manifest was initialized (or may
            # be omitted by an older context-only opener).  Compare the
            # immutable signature/universe and all ordinary metadata exactly;
            # reserved version fields are compatible when either side omits
            # them, but a value present on both sides must agree.  Local rank
            # fields are deliberately *not* optional here, so a legacy root
            # that put rank identity into shared metadata fails explicitly.
            actual_context = actual.get("context")
            expected_context = expected["context"]
            compatible = _contexts_compatible(
                expected_context,
                actual_context,
            )
            if actual.get("schema_version") != expected.get("schema_version"):
                compatible = False
            if not compatible:
                raise CostManifestMismatch(
                    "cost manifest context does not match: "
                    f"expected={expected['context']!r}, "
                    f"found={actual.get('context')!r}."
                )
            return
        atomic_write_text(
            self._metadata_path,
            _encode_bounded_control_json(
                expected,
                path=self._metadata_path,
                label="cost manifest metadata",
            ),
            default_mode=0o666,
        )

    def _read_identity_file(self) -> CostIdentity | None:
        """Read this rank's persisted identity without touching append logs."""

        return self._read_identity_path(self._identity_path)

    def _read_identity_path(self, path: Path) -> CostIdentity | None:
        """Read one validated per-rank identity artifact."""

        if not path.exists():
            return None
        try:
            actual = _load_bounded_json(path, label="cost manifest identity")
        except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
            raise CostManifestMismatch(
                f"invalid cost manifest identity: {path}"
            ) from error
        if not isinstance(actual, Mapping):
            raise CostManifestMismatch(f"invalid cost manifest identity: {path}")
        try:
            metadata = actual.get("metadata", {})
            if not isinstance(metadata, Mapping):
                raise TypeError("identity metadata must be a mapping")
            return CostIdentity(
                signature=actual.get("signature"),  # type: ignore[arg-type]
                universe_id=actual.get("universe_id"),  # type: ignore[arg-type]
                rank_id=actual.get("rank_id"),  # type: ignore[arg-type]
                world_size=actual.get("world_size"),  # type: ignore[arg-type]
                dataset_revision=actual.get("dataset_revision"),  # type: ignore[arg-type]
                sharding_version=actual.get("sharding_version", "v1"),  # type: ignore[arg-type]
                scope_digest=actual.get("scope_digest"),  # type: ignore[arg-type]
                cost_row_version=actual.get("cost_row_version"),  # type: ignore[arg-type]
                cost_fn_version=actual.get("cost_fn_version"),  # type: ignore[arg-type]
                metadata=metadata,  # type: ignore[arg-type]
            )
        except (TypeError, ValueError) as error:
            raise CostManifestMismatch(
                f"invalid cost manifest identity: {path}"
            ) from error

    def _ensure_identity(self, identity: CostIdentity) -> CostIdentity:
        """Create or validate the immutable identity for this local shard."""

        if not isinstance(identity, CostIdentity):
            raise TypeError("identity must be a CostIdentity.")
        if identity.rank_id != self.rank:
            raise CostScopeError(
                "cost identity rank does not match manifest rank: "
                f"identity_rank={identity.rank_id}, rank={self.rank}."
            )
        # Commit/validate the rank-invariant topology before touching this
        # rank's identity file. Concurrent first producers therefore either
        # agree on one atomic group header or fail without leaving a divergent
        # per-rank declaration behind.
        identity = self._ensure_group_identity(identity)
        if not _contexts_compatible(
            identity.to_context().to_dict(),
            self.context.to_dict(),
        ):
            raise CostManifestMismatch(
                "cost identity context does not match manifest context: "
                f"identity={identity.to_context().to_dict()!r}, "
                f"manifest={self.context.to_dict()!r}."
            )
        # A per-rank lock prevents two producer processes for the same rank
        # from racing an atomic identity initialization.  Other ranks use
        # different lock files and remain independent.  Reconcile only this
        # rank first: a context-only opener may have skipped an unindexed
        # suffix, but another rank's suffix cannot affect this identity.
        with FileLock(
            self._identity_lock_path,
            wait_timeout=self.lock_wait_timeout,
            poll_interval=self.lock_poll_interval,
        ):
            self._reconcile_owned_shard(blocking=True)
            existing = self._read_identity_file()
            if existing is not None:
                try:
                    selected = _complete_identity(existing, identity)
                except CostManifestMismatch:
                    raise CostManifestMismatch(
                        "cost manifest rank-local identity does not match: "
                        f"rank={self.rank}, expected={identity.to_dict()!r}, "
                        f"found={existing.to_dict()!r}."
                    ) from None
                if selected.to_dict() != existing.to_dict():
                    # A context-only opener may have persisted an identity
                    # before the producer knew its scope/version. Complete
                    # only fields that were explicitly omitted; never replace
                    # a non-empty identity value in place.
                    atomic_write_text(
                        self._identity_path,
                        _encode_bounded_control_json(
                            selected.to_dict(),
                            path=self._identity_path,
                            label="cost manifest identity",
                        ),
                        default_mode=0o666,
                    )
            else:
                legacy_rows = self._index.execute(
                    "SELECT 1 FROM cost_rows WHERE shard = ? LIMIT 1",
                    (self._shard_path.name,),
                ).fetchone()
                if legacy_rows is None:
                    legacy_rows = self._index.execute(
                        "SELECT 1 FROM failure_rows WHERE shard = ? LIMIT 1",
                        (self._shard_path.name,),
                    ).fetchone()
                if legacy_rows is None:
                    legacy_rows = self._index.execute(
                        "SELECT 1 FROM local_failure_rows WHERE shard = ? LIMIT 1",
                        (self._shard_path.name,),
                    ).fetchone()
                if legacy_rows is not None:
                    raise CostManifestMismatch(
                        "cannot initialize rank-local cost identity while "
                        f"persisted rows already exist for rank={self.rank}; "
                        "migrate or remove the legacy rows explicitly."
                    )
                # The SQLite sidecar may legitimately have no row when a
                # previous writer crashed after appending an incomplete JSONL
                # tail (or only a blank line).  Do not bless that byte stream
                # with a new identity: a later refresh could otherwise parse
                # stale data under the newly declared scope.  A non-empty
                # shard requires an explicit maintenance repair/migration.
                raw_shard = _file_state(self._shard_path)
                if raw_shard is not None and raw_shard[2] > 0:
                    raise CostManifestMismatch(
                        "cannot initialize rank-local cost identity while the "
                        f"rank shard is non-empty for rank={self.rank}; "
                        "repair or migrate the shard explicitly."
                    )
                atomic_write_text(
                    self._identity_path,
                    _encode_bounded_control_json(
                        identity.to_dict(),
                        path=self._identity_path,
                        label="cost manifest identity",
                    ),
                    default_mode=0o666,
                )
                selected = identity
        self.identity = selected
        return selected

    def _validate_identity_context(
        self,
        identity: CostIdentity | CostContext,
        *,
        label: str = "cost identity",
    ) -> CostIdentity | CostContext:
        """Validate an identity against the manifest-wide root context.

        A context-only opener deliberately does not create a rank identity
        file.  It can still receive an explicit identity declaration, though,
        and that declaration must not be allowed to turn a cache hit from a
        different cost universe into a successful read.  Rank is the one
        local field that can be checked without a scope: a persisted identity
        for another shard is never valid for this manifest handle.
        """

        if not isinstance(identity, (CostIdentity, CostContext)):
            raise TypeError("identity must be CostIdentity or CostContext.")
        if isinstance(identity, CostIdentity):
            if identity.rank_id != self.rank:
                raise CostScopeError(
                    f"{label} rank does not match manifest rank: "
                    f"identity_rank={identity.rank_id}, manifest_rank={self.rank}."
                )
            context = identity.to_context()
        else:
            context = identity
        if not _contexts_compatible(
            context.to_dict(),
            self.context.to_dict(),
        ):
            raise CostManifestMismatch(
                f"{label} context does not match manifest context."
            )
        return identity

    def _validate_scope_identity(
        self,
        scope: LocalShardScope,
        identity: CostIdentity | CostContext | None = None,
        *,
        require_persisted: bool = False,
        persisted_identity: CostIdentity | None | object = _UNSET,
    ) -> CostIdentity | None:
        """Validate a reader declaration against this rank's identity file.

        Reader construction must remain read-only: it never creates or
        upgrades an identity file.  When a producer has already started, the
        per-rank file is the authority that prevents an old scope/revision
        from being silently reused.  A reader may be declared before startup,
        so an absent file is allowed until a cached row is observed (or the
        caller explicitly asks for a persisted identity).
        """

        if not isinstance(scope, LocalShardScope):
            raise TypeError("scope must be a LocalShardScope.")
        if scope.rank_id != self.rank:
            raise CostScopeError(
                "cost reader scope rank does not match manifest rank: "
                f"scope_rank={scope.rank_id}, manifest_rank={self.rank}."
            )
        if identity is not None and not isinstance(
            identity, (CostIdentity, CostContext)
        ):
            raise TypeError("identity must be CostIdentity, CostContext, or None.")

        requested: CostIdentity | None
        if isinstance(identity, CostContext):
            requested = CostIdentity.from_context(
                identity,
                rank_id=scope.rank_id,
                world_size=scope.world_size,
                dataset_revision=scope.dataset_revision,
                sharding_version=scope.sharding_version,
                scope_digest=scope.digest,
            )
        else:
            requested = identity

        group = self._read_group_identity()
        if group is not None:
            if scope.world_size != group.world_size:
                raise CostScopeError(
                    "cost reader scope world_size conflicts with the committed "
                    f"group identity: scope={scope.world_size}, "
                    f"committed={group.world_size}."
                )
            if requested is not None:
                requested = _identity_with_group(requested, group)

        def validate_values(value: CostIdentity, *, label: str) -> None:
            self._validate_identity_context(value, label=label)
            if value.rank_id != scope.rank_id or value.world_size != scope.world_size:
                raise CostScopeError(f"{label} rank/world_size does not match scope.")
            if (
                value.dataset_revision is not None
                and value.dataset_revision != scope.dataset_revision
            ):
                raise CostScopeError(f"{label} dataset_revision does not match scope.")
            if value.sharding_version != scope.sharding_version:
                raise CostScopeError(f"{label} sharding_version does not match scope.")
            if value.scope_digest is not None and value.scope_digest != scope.digest:
                raise CostScopeError(f"{label} scope_digest does not match scope.")

        if requested is not None:
            validate_values(requested, label="requested cost identity")
        persisted = (
            self._read_identity_file()
            if persisted_identity is _UNSET
            else persisted_identity
        )
        if persisted is None:
            if require_persisted:
                raise CostManifestMismatch(
                    "rank-local cost identity is missing; refusing to read "
                    f"cached rows for rank={self.rank}. Start a producer or "
                    "pass the matching persisted identity."
                )
            return requested

        if not isinstance(persisted, CostIdentity):
            raise CostManifestMismatch("invalid persisted cost identity")
        if group is None:
            raise CostManifestMismatch(
                "rank-local cost identity exists without group-identity.json; "
                "reopen with allow_scan=True and run a matching standalone producer for "
                "an explicit all-rank identity migration."
            )

        persisted = _identity_with_group(persisted, group)
        validate_values(persisted, label="persisted cost identity")
        if requested is not None:
            return _complete_identity(persisted, requested)
        return persisted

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
            -- The WITHOUT ROWID primary key is already ordered by
            -- ``sample_id``. Do not create a second sample-id B-tree: on a
            -- large manifest it doubles index maintenance for every publish
            -- without improving the point-lookup plan.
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
            CREATE TABLE IF NOT EXISTS failure_rows (
                sample_id TEXT PRIMARY KEY,
                shard TEXT NOT NULL,
                local_index INTEGER,
                stage TEXT NOT NULL,
                error_type TEXT NOT NULL,
                message TEXT NOT NULL,
                attempts INTEGER NOT NULL CHECK (attempts > 0),
                created_at REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS failure_rows_by_shard
                ON failure_rows (shard);
            -- Rank-local failures are keyed by the producer-owned shard.
            CREATE TABLE IF NOT EXISTS local_failure_rows (
                shard TEXT NOT NULL,
                sample_id TEXT NOT NULL,
                local_index INTEGER,
                stage TEXT NOT NULL,
                error_type TEXT NOT NULL,
                message TEXT NOT NULL,
                attempts INTEGER NOT NULL CHECK (attempts > 0),
                created_at REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                PRIMARY KEY (shard, sample_id)
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS local_failure_rows_by_sample
                ON local_failure_rows (sample_id);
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
        loaded: dict[Path, _ShardState] = {}
        try:
            for _ in range(_MAX_COST_ARTIFACT_FILES):
                row = rows.fetchone()
                if row is None:
                    self._shard_state = loaded
                    return
                (
                    shard,
                    device,
                    inode,
                    size,
                    mtime_ns,
                    ctime_ns,
                    offset,
                    line_number,
                ) = row
                shard_name = _bounded_cost_string(shard, "stored cost shard")
                # Only the basename is a valid manifest shard identity.  In
                # addition to avoiding path escapes, this keeps malformed
                # database rows from creating arbitrarily many distinct Path
                # keys that bypass the artifact scan bound.
                if Path(shard_name).name != shard_name:
                    raise ValueError("stored cost shard must be a basename.")
                loaded[self.path / shard_name] = _ShardState(
                    fingerprint=(
                        _decode_sqlite_uint64(device),
                        _decode_sqlite_uint64(inode),
                        int(size),
                        int(mtime_ns),
                        int(ctime_ns),
                    ),
                    offset=int(offset),
                    line_number=int(line_number),
                )
            if rows.fetchone() is not None:
                _cost_limit_diagnostic(
                    "stored cost shard state exceeds the bounded artifact limit",
                    event="cost_artifact_count_limit_rejected",
                    fields={
                        "artifact_count_limit": _MAX_COST_ARTIFACT_FILES,
                        "observed_artifact_count": _MAX_COST_ARTIFACT_FILES + 1,
                        "retention_bounded": True,
                        "memory_retention_bounded": True,
                        "disk_retention_bounded": False,
                        "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                    },
                )
                raise ValueError(
                    "stored cost shard state exceeds the bounded artifact count."
                )
            self._shard_state = loaded
        finally:
            try:
                rows.close()
            except BaseException:
                pass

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
                    _decode_sqlite_uint64(row[0]),
                    _decode_sqlite_uint64(row[1]),
                    int(row[2]),
                    int(row[3]),
                    int(row[4]),
                ),
                offset=int(row[5]),
                line_number=int(row[6]),
            )
        )

    def _lookup_index(
        self,
        sample_id: str,
        *,
        shard: Path | str | None = None,
    ) -> int | None:
        # Iterate the point-lookup cursor instead of calling ``fetchall``.
        # A malformed/legacy manifest can contain the same sample in many
        # shards; materializing every matching row here would turn that
        # duplicate count into a transient memory spike on every lookup.
        if shard is None:
            rows = self._index.execute(
                "SELECT cost FROM cost_rows WHERE sample_id = ?",
                (sample_id,),
            )
        else:
            shard_name = shard.name if isinstance(shard, Path) else shard
            if not isinstance(shard_name, str) or not shard_name:
                raise TypeError("cost shard must be a non-empty string.")
            rows = self._index.execute(
                """
                SELECT cost FROM cost_rows
                WHERE sample_id = ? AND shard = ?
                """,
                (sample_id, shard_name),
            )
        try:
            first = rows.fetchone()
            if first is None:
                return None
            cost = int(first[0])
            for row in rows:
                if int(row[0]) != cost:
                    raise ValueError(
                        "manifest contains conflicting costs for "
                        f"sample_id={sample_id!r}."
                    )
            return cost
        finally:
            # Explicitly release the cursor even when a malformed duplicate
            # row raises; otherwise a retained traceback can keep SQLite's
            # result set and connection-side buffers alive.
            close = getattr(rows, "close", None)
            if callable(close):
                close()

    def _index_row(self, sample_id: str, shard: Path, cost: int) -> None:
        shard_name = shard.name
        existing = self._lookup_index(sample_id, shard=shard_name)
        if existing is not None and existing != cost:
            raise ValueError(
                "manifest contains conflicting costs for "
                f"sample_id={sample_id!r}, shard={shard_name!r}."
            )
        self._index.execute(
            """
            INSERT INTO cost_rows(sample_id, shard, cost)
            VALUES (?, ?, ?)
            ON CONFLICT(sample_id, shard) DO UPDATE SET cost = excluded.cost
            """,
            (sample_id, shard_name, cost),
        )
        # A durable cost is authoritative over a sticky local failure. Keep
        # the two terminal states disjoint across reopen and suffix replay.
        self._index.execute(
            "DELETE FROM local_failure_rows WHERE shard = ? AND sample_id = ?",
            (shard_name, sample_id),
        )
        if existing is None:
            # The INSERT above starts (or joins) the SQLite write transaction.
            # Count after it so two ranks inserting the same sample ID cannot
            # both observe a stale pre-transaction miss and over-increment the
            # manifest-wide distinct-sample statistic.
            global_rows = self._index.execute(
                "SELECT COUNT(*) FROM cost_rows WHERE sample_id = ?",
                (sample_id,),
            ).fetchone()
            if global_rows is not None and int(global_rows[0]) == 1:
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
                _encode_sqlite_uint64(device),
                _encode_sqlite_uint64(inode),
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
        with FileLock(
            self._manifest_lock_path,
            wait_timeout=timeout,
            poll_interval=self.lock_poll_interval,
        ):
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
        with FileLock(
            path,
            wait_timeout=timeout,
            poll_interval=self.lock_poll_interval,
        ):
            yield

    def _shard_lock_for(self, shard: Path) -> Path:
        return self.path / f".{shard.stem}.lock"

    @contextmanager
    def _index_write_lock(self, *, blocking: bool = True) -> Iterator[None]:
        """Serialize writes to the shared SQLite sidecar across ranks.

        JSONL shards remain independently owned and are still the recovery
        source of truth. This short-lived gate only protects the derived index
        transaction, preventing otherwise legitimate rank writers from
        repeatedly exhausting SQLite's busy timeout. ``FileLock`` is released
        by the kernel if a process crashes, so lease and replay semantics are
        unchanged.
        """

        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        timeout = self.lock_wait_timeout if blocking else _NONBLOCKING_LOCK_TIMEOUT
        with FileLock(
            self._index_write_lock_path,
            wait_timeout=timeout,
            poll_interval=self.lock_poll_interval,
        ):
            yield

    def _reconcile_owned_shard(self, *, blocking: bool) -> None:
        """Import only this rank's unindexed JSONL suffix into SQLite."""

        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        with self._local_lock(blocking=blocking):
            with self._index_write_lock(blocking=blocking):
                with self._shard_lock(blocking=blocking):
                    self._refresh_owned_shard_for_append(blocking=blocking)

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

    def _append_cost_unlocked(self, sample_id: str, cost: int) -> None:
        self._append_costs_unlocked(((sample_id, cost),))

    def _append_costs_unlocked(
        self,
        costs: Sequence[tuple[str, int]],
        *,
        cleanup_failures: Sequence[tuple[str, str]] = (),
    ) -> None:
        """Append and index a validated batch while the shard lock is held."""

        if not costs:
            return
        normalized_rows: list[tuple[str, int]] = []
        for entry in _materialize_cost_batch(
            costs,
            label="cost manifest row batch",
        ):
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise TypeError("cost manifest rows must be (sample_id, cost) pairs.")
            normalized_rows.append(
                (
                    _nonempty_string(entry[0], "sample_id"),
                    _positive_int(entry[1], "cost"),
                )
            )
        normalized_cleanup: list[tuple[str, str]] = []
        for entry in _materialize_cost_batch(
            cleanup_failures,
            label="cost failure cleanup batch",
        ):
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise TypeError(
                    "cost failure cleanup rows must be (shard, sample_id) pairs."
                )
            normalized_cleanup.append(
                (
                    _nonempty_string(entry[0], "failure shard"),
                    _nonempty_string(entry[1], "sample_id"),
                )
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
        with self._shard_path.open("ab") as handle:
            for sample_id, cost in normalized_rows:
                handle.write(
                    _encode_bounded_jsonl_row(
                        {"sample_id": sample_id, "cost": cost},
                        path=self._shard_path,
                        label="cost manifest row",
                    )
                )
            handle.flush()
        fingerprint = _file_state(self._shard_path)
        if fingerprint is not None:
            state = _ShardState(
                fingerprint=fingerprint,
                offset=fingerprint[2],
                line_number=(0 if previous is None else previous.line_number)
                + len(normalized_rows),
            )
            transaction_started = time.monotonic()
            try:
                # Take SQLite's RESERVED lock before any reads in the write
                # transaction. This avoids a deferred read-to-write upgrade
                # surfacing SQLITE_BUSY after the process already owns the
                # manifest-wide writer gate.
                self._index.execute("BEGIN IMMEDIATE")
                self._index_rows(normalized_rows, self._shard_path)
                if normalized_cleanup:
                    self._index.executemany(
                        "DELETE FROM local_failure_rows "
                        "WHERE shard = ? AND sample_id = ?",
                        normalized_cleanup,
                    )
                if cursor_current:
                    self._save_shard_state(self._shard_path, state)
                self._index.commit()
            except BaseException:
                transaction_elapsed = max(0.0, time.monotonic() - transaction_started)
                _write_cost_diagnostic(
                    write_warning,
                    "cost manifest index transaction failed",
                    event="cost_manifest_index_transaction",
                    fields={
                        "operation": "append",
                        "status": "failed",
                        "rank": self.rank,
                        "rank_id": self.rank,
                        "manifest_path": self.path,
                        "rows_in_transaction": len(normalized_rows),
                        "elapsed_seconds": transaction_elapsed,
                        "elapsed_ms": transaction_elapsed * 1000.0,
                        "sqlite_index_bytes": self._index_size_bytes(),
                    },
                )
                # The append-only row is intentionally retained as the
                # recovery source of truth.  Roll back the cursor/index so a
                # later refresh can replay that row after SQLite contention.
                try:
                    self._index.rollback()
                except BaseException:
                    pass
                raise
            transaction_elapsed = max(0.0, time.monotonic() - transaction_started)
            # Keep the normal path quiet; a slow transaction is precisely the
            # signal needed to diagnose cross-rank SQLite starvation.  The
            # threshold intentionally matches the configured lock budget so a
            # single event identifies transactions capable of exhausting a
            # peer's busy timeout.
            if transaction_elapsed >= max(self.lock_wait_timeout, 0.25):
                _write_cost_diagnostic(
                    write_warning,
                    "cost manifest index transaction is slow",
                    event="cost_manifest_index_transaction",
                    fields={
                        "operation": "append",
                        "status": "committed",
                        "rank": self.rank,
                        "rank_id": self.rank,
                        "manifest_path": self.path,
                        "rows_in_transaction": len(normalized_rows),
                        "elapsed_seconds": transaction_elapsed,
                        "elapsed_ms": transaction_elapsed * 1000.0,
                        "sqlite_index_bytes": self._index_size_bytes(),
                    },
                )
            if cursor_current:
                self._shard_state[self._shard_path] = state
            self._revision += 1

    def _index_size_bytes(self) -> int | None:
        """Return the sidecar size for bounded transaction diagnostics."""

        try:
            return int(self._index_path.stat().st_size)
        except (OSError, ValueError):
            return None

    def _index_rows(self, costs: Sequence[tuple[str, int]], shard: Path) -> None:
        """Index one newly appended batch in the active SQLite transaction."""

        shard_name = shard.name
        self._index.executemany(
            """
            INSERT INTO cost_rows(sample_id, shard, cost)
            VALUES (?, ?, ?)
            ON CONFLICT(sample_id, shard) DO UPDATE SET cost = excluded.cost
            """,
            ((sample_id, shard_name, cost) for sample_id, cost in costs),
        )
        self._index.executemany(
            "DELETE FROM local_failure_rows WHERE shard = ? AND sample_id = ?",
            ((shard_name, sample_id) for sample_id, _cost in costs),
        )
        # The inserts above acquire SQLite's write lock before the global
        # distinct-count probe.  Concurrent ranks therefore cannot both count
        # the same newly introduced sample ID.
        introduced = 0
        sample_ids = tuple(sample_id for sample_id, _cost in costs)
        for start in range(0, len(sample_ids), _INDEX_BATCH_ROWS):
            chunk = sample_ids[start : start + _INDEX_BATCH_ROWS]
            placeholders = ",".join("?" for _ in chunk)
            rows = self._index.execute(
                "SELECT sample_id, COUNT(*) FROM cost_rows "
                f"WHERE sample_id IN ({placeholders}) GROUP BY sample_id",
                chunk,
            ).fetchall()
            introduced += sum(1 for _sample_id, count in rows if int(count) == 1)
        if introduced:
            self._index.execute(
                """
                UPDATE manifest_stats
                SET cost_count = cost_count + ?
                WHERE singleton = 1
                """,
                (introduced,),
            )

    def _refresh_unlocked(
        self,
        *,
        assume_locked: bool = False,
        blocking: bool = True,
    ) -> bool:
        # Refresh imports append-only JSONL rows into the shared SQLite
        # sidecar. Keep that derived-index write path behind the same
        # cross-rank gate as producer publication; otherwise a reader-side
        # refresh can still starve an active producer.
        with self._index_write_lock(blocking=blocking):
            return self._refresh_unlocked_impl(
                assume_locked=assume_locked,
                blocking=blocking,
            )

    def _refresh_unlocked_impl(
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
        for shard in _bounded_artifact_paths(
            self.path,
            "costs.rank-*.jsonl",
            label="cost shard listing",
        ):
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
        for shard in _bounded_artifact_paths(
            self.path,
            "costs.rank-*.jsonl",
            label="cost shard listing",
        ):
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
                        self._index.commit()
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
        for shard in _bounded_artifact_paths(
            self.path,
            "costs.rank-*.jsonl",
            label="cost shard listing",
        ):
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
                        raw_line = _bounded_jsonl_line(
                            handle,
                            shard,
                            line_number=line_number + 1,
                        )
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
                            row = json.loads(line, parse_int=_bounded_json_int)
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
                            self._index.execute("BEGIN IMMEDIATE")
                            transaction_open = True
                        self._index_row(sample_id, shard, cost)
                        pending += 1
                        if pending >= _INDEX_BATCH_ROWS:
                            commit_chunk()
                    if not transaction_open:
                        self._index.execute("BEGIN IMMEDIATE")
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


__all__ = ["CostManifest"]
