"""Durable SQLite/JSONL-backed cost manifest."""

from __future__ import annotations

import json
import sqlite3
import sys
import threading
import time
import uuid
from collections import OrderedDict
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
    _INDEX_BATCH_ROWS,
    _MAX_ACTIVE_CLAIM_CACHE_ENTRIES,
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
    _finite_positive_float,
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
    _ClaimState,
    _CostClaim,
    _CostGroupIdentity,
    _CostManifestBusy,
    _CoverageGap,
    _LegacyFailureDetail,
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
    _legacy_failure_from_row,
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


def _active_claim_cache_limit() -> int:
    module = sys.modules.get("anydataset.dataset.cost")
    value = (
        getattr(module, "_MAX_ACTIVE_CLAIM_CACHE_ENTRIES", None)
        if module is not None
        else None
    )
    if type(value) is int and value > 0:
        return value
    return _MAX_ACTIVE_CLAIM_CACHE_ENTRIES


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
        context: CostContext | CostIdentity,
        *,
        rank: int | None = None,
        allow_scan: bool = False,
        lock_wait_timeout: float = 1.0,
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
        self._shard_path = self.path / f"costs.rank-{self.rank}.jsonl"
        self._claims_path = self.path / "claims.jsonl"
        self._manifest_lock_path = self.path / ".manifest.lock"
        self._claims_lock_path = self.path / ".claims.lock"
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
        if not self._index_path.exists() and not allow_scan:
            legacy_logs = _bounded_artifact_paths(
                self.path,
                "costs.rank-*.jsonl",
                label="legacy cost shard listing",
            )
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
        # These maps are a bounded recent-query cache.  SQLite's
        # ``active_claims``/``local_active_claims`` tables remain authoritative
        # so eviction never changes ownership semantics.
        self._claims: OrderedDict[str, _CostClaim] = OrderedDict()
        self._local_claims: OrderedDict[tuple[str, str], _CostClaim] = OrderedDict()
        self._claim_cache_evicted_count = 0
        self._claim_cache_truncation_logged = False
        self._claims_state: _ClaimState | None = None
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
            if self._allow_scan:
                self._refresh_unlocked(blocking=True)
                self._refresh_claims_unlocked(blocking=True)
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
                    UNION SELECT shard FROM legacy_failure_rows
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

    @property
    def claims_lock_path(self) -> Path:
        """Return the lock protecting the shared claim event log."""

        return self._claims_lock_path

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
                # timed out waiting on a competing claim may have left a
                # transient failure row behind; never let that stale row
                # override (or make the answer depend on the order of) a
                # durable cost lookup.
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

    def _record_legacy_failure(
        self,
        sample_id: str,
        *,
        error: BaseException | str,
        index: int | None = None,
        blocking: bool = True,
        local: bool = False,
    ) -> None:
        """Persist one retryable legacy-worker failure without its traceback.

        The legacy demand path historically kept callback exceptions only in a
        process-local dictionary.  This small SQLite ledger stores just the
        bounded text needed to diagnose an evicted preview entry.  It is kept
        separate from ``failure_rows``/``local_failure_rows`` so a background
        prefetch error does not become a sticky terminal failure for explicit
        ``compute_if_missing`` callers.
        """

        sample_id = _nonempty_string(sample_id, "sample_id")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        if type(local) is not bool:
            raise TypeError("local must be a boolean.")
        if index is not None:
            index = _non_negative_int(index, "legacy failure index")
        if isinstance(error, BaseException):
            error_type = _bounded_error_type_name(error)
            message = _bounded_error_message(error)
        else:
            error_type = "CostProducerError"
            message = _nonempty_string(error, "legacy failure message")
        # Keep durable diagnostics bounded too.  Exception ``__str__`` can
        # otherwise retain arbitrarily large user payloads in the sidecar.
        message = message[:_MAX_FAILURE_MESSAGE_LENGTH]
        created_at = time.time()
        with self._local_lock(blocking=blocking):
            # A callback can fail just as a competing legacy writer publishes
            # the same sample. Never leave a retryable marker behind a
            # durable cost; readers treat the cost as the authoritative state.
            published = self._lookup_index(
                sample_id,
                shard=self._shard_path if local else None,
            )
            if published is not None:
                self._index.execute(
                    "DELETE FROM legacy_failure_rows WHERE shard = ? AND sample_id = ?",
                    (self._shard_path.name, sample_id),
                )
                self._index.commit()
                return
            self._index.execute(
                """
                INSERT INTO legacy_failure_rows(
                    shard, sample_id, local_index, error_type, message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(shard, sample_id) DO UPDATE SET
                    local_index = excluded.local_index,
                    error_type = excluded.error_type,
                    message = excluded.message,
                    created_at = excluded.created_at
                """,
                (
                    self._shard_path.name,
                    sample_id,
                    index,
                    error_type,
                    message,
                    created_at,
                ),
            )
            self._index.commit()

    def _lookup_legacy_failure(
        self,
        sample_id: str,
        *,
        blocking: bool = True,
    ) -> _LegacyFailureDetail | None:
        """Look up a retryable legacy-worker failure by sample ID."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        with self._local_lock(blocking=blocking):
            try:
                row = self._index.execute(
                    """
                    SELECT sample_id, local_index, error_type, message, created_at
                    FROM legacy_failure_rows
                    WHERE shard = ? AND sample_id = ?
                    """,
                    (self._shard_path.name, sample_id),
                ).fetchone()
            except sqlite3.OperationalError as error:
                # Handles opened against a sidecar by an older process may
                # briefly predate this additive table. Treat that as a miss;
                # the next schema opener will create it.
                if "no such table" in _bounded_error_message(error).lower():
                    return None
                raise
        if row is None:
            return None
        return _legacy_failure_from_row(
            row,
            label="stored legacy failure",
        )

    def _clear_legacy_failure(
        self,
        sample_id: str,
        *,
        blocking: bool = True,
    ) -> None:
        """Remove a retryable legacy-worker marker after retry/publication."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        with self._local_lock(blocking=blocking):
            try:
                self._index.execute(
                    "DELETE FROM legacy_failure_rows WHERE shard = ? AND sample_id = ?",
                    (self._shard_path.name, sample_id),
                )
            except sqlite3.OperationalError as error:
                if "no such table" in _bounded_error_message(error).lower():
                    return
                raise
            self._index.commit()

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
        # Publication takes local -> shard -> claims.  Keep the same prefix
        # here so a callback failure cannot race a successful append.
        with self._local_lock(blocking=True):
            with self._shard_lock(blocking=True):
                # Reconcile a suffix that may have been appended by another
                # manifest handle before deciding whether this failure is
                # still unpublished.  The shard lock makes the refresh and
                # the terminal-state probe one serialized boundary.
                self._refresh_owned_shard_for_append(blocking=True)
                published = self._index.execute(
                    """
                    SELECT 1 FROM cost_rows
                    WHERE shard = ? AND sample_id = ?
                    LIMIT 1
                    """,
                    (shard_name, sample_id),
                ).fetchone()
                if published is not None:
                    # Remove an older transient row opportunistically.  The
                    # delete is committed below and is also performed by the
                    # publication path for the normal winner-first order.
                    self._index.execute(
                        "DELETE FROM local_failure_rows WHERE shard = ? AND sample_id = ?",
                        (shard_name, sample_id),
                    )
                    self._index.execute(
                        "DELETE FROM legacy_failure_rows WHERE shard = ? AND sample_id = ?",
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
        with self._local_lock(blocking=True):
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
            if local:
                self._index.execute(
                    "DELETE FROM local_failure_rows WHERE shard = ? AND sample_id = ?",
                    (self._shard_path.name, sample_id),
                )
                self._index.execute(
                    "DELETE FROM legacy_failure_rows WHERE shard = ? AND sample_id = ?",
                    (self._shard_path.name, sample_id),
                )
            else:
                self._index.execute(
                    "DELETE FROM failure_rows WHERE sample_id = ?", (sample_id,)
                )
                # The legacy marker is retryable coordination state and may
                # have been written by any rank that observed the same global
                # sample. Clearing a global sticky failure should unblock all
                # such retry previews, not leave one hidden marker behind.
                self._index.execute(
                    "DELETE FROM legacy_failure_rows WHERE sample_id = ?",
                    (sample_id,),
                )
            self._index.commit()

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
                    # The active-claim cache is bounded; query the indexed
                    # primary key so an evicted claim is still released.
                    current = self._load_active_claim(sample_id)
                    if current is not None:
                        self._release_claim_unlocked(current)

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
        complete lifetime, so it does not need a per-sample claim.  The short
        shard lock remains the cross-process CAS boundary with legacy writers:
        equal rows are reused, conflicting rows reject the complete batch, and
        only this rank's unindexed suffix is recovered before the append.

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
                    self._index.executemany(
                        "DELETE FROM local_failure_rows "
                        "WHERE shard = ? AND sample_id = ?",
                        cleanup_failures,
                    )
                    self._index.executemany(
                        "DELETE FROM legacy_failure_rows "
                        "WHERE shard = ? AND sample_id = ?",
                        cleanup_failures,
                    )
                    self._index.commit()
                return published

    def _try_claim(
        self,
        sample_id: str,
        *,
        lease_seconds: float,
        blocking: bool = True,
        local: bool = False,
    ) -> _CostClaim | None:
        """Claim a missing sample, or return ``None`` when it is busy.

        The process lock covers only the state transition. The caller must do
        the expensive calculation after this method returns.
        """

        sample_id = _nonempty_string(sample_id, "sample_id")
        lease_seconds = positive_float("lease_seconds", lease_seconds)
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        if type(local) is not bool:
            raise TypeError("local must be a boolean.")
        shard_name = self._claim_shard_name() if local else None
        with self._local_lock(blocking=blocking):
            dirty_shards = self._refresh_unlocked(blocking=blocking)
            with self._claims_lock(blocking=blocking):
                self._refresh_claims_for_append(
                    blocking=blocking,
                    sample_id=sample_id,
                    local=local,
                )
                if self._lookup_index(sample_id, shard=shard_name) is not None:
                    return None
                if not blocking and dirty_shards:
                    # A complete row may be visible in another rank's JSONL
                    # shard before its SQLite cursor transaction commits. Do
                    # not append a new claim while that suffix is unindexed;
                    # the caller computes directly outside the manifest.
                    raise _CostManifestBusy("cost manifest has an unindexed shard")
                now = time.time()
                current = self._load_active_claim(sample_id, local=local)
                if current is not None and current.expires_at > now:
                    return None
                claim = _CostClaim(
                    sample_id=sample_id,
                    token=uuid.uuid4().hex,
                    expires_at=now + lease_seconds,
                    shard=shard_name,
                )
                event: dict[str, object] = {
                    "op": "claim",
                    "sample_id": claim.sample_id,
                    "token": claim.token,
                    "expires_at": claim.expires_at,
                }
                if shard_name is not None:
                    event["shard"] = shard_name
                self._append_claim_event_unlocked(event)
                return claim

    def _renew_claim(
        self,
        claim: _CostClaim,
        *,
        lease_seconds: float,
        blocking: bool = True,
    ) -> _CostClaim | None:
        """Extend an owned claim without changing its ownership token.

        A producer may spend longer than its reader wait deadline inside a
        user callback.  Renewal is accepted only while the original token is
        still active, so a late heartbeat can never revive a claim that was
        already taken over by another producer.
        """

        if not isinstance(claim, _CostClaim):
            raise TypeError("claim must be a CostManifest claim.")
        lease_seconds = positive_float("lease_seconds", lease_seconds)
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        local = claim.shard is not None
        if local and claim.shard != self._shard_path.name:
            raise CostScopeError(
                "cost claim shard does not match manifest shard: "
                f"claim_shard={claim.shard!r}, manifest_shard={self._shard_path.name!r}."
            )
        shard_name = claim.shard if local else None
        with self._local_lock(blocking=blocking):
            with self._claims_lock(blocking=blocking):
                self._refresh_claims_for_append(
                    blocking=blocking,
                    sample_id=claim.sample_id,
                    local=local,
                    shard=shard_name,
                )
                current = self._load_active_claim(
                    claim.sample_id,
                    local=local,
                    shard=shard_name,
                )
                now = time.time()
                if (
                    current is None
                    or current.token != claim.token
                    or current.expires_at <= now
                ):
                    return None
                renewed = _CostClaim(
                    sample_id=claim.sample_id,
                    token=claim.token,
                    expires_at=now + lease_seconds,
                    shard=shard_name,
                )
                event: dict[str, object] = {
                    "op": "renew",
                    "sample_id": renewed.sample_id,
                    "token": renewed.token,
                    "expires_at": renewed.expires_at,
                }
                if shard_name is not None:
                    event["shard"] = shard_name
                self._append_claim_event_unlocked(event)
                return renewed

    def _try_claim_many(
        self,
        sample_ids: Iterable[str],
        *,
        lease_seconds: float,
        blocking: bool = True,
        local: bool = False,
    ) -> dict[str, _CostClaim]:
        """Claim several missing samples with one claims-log transaction."""

        normalized = tuple(
            _nonempty_string(sample_id, "sample_id")
            for sample_id in _materialize_cost_batch(
                sample_ids,
                label="cost claim batch",
            )
        )
        if len(set(normalized)) != len(normalized):
            raise ValueError("cost claim batch requires unique sample IDs.")
        lease_seconds = positive_float("lease_seconds", lease_seconds)
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        if type(local) is not bool:
            raise TypeError("local must be a boolean.")
        if not normalized:
            return {}
        shard_name = self._claim_shard_name() if local else None
        with self._local_lock(blocking=blocking):
            dirty_shards = self._refresh_unlocked(blocking=blocking)
            with self._claims_lock(blocking=blocking):
                self._refresh_claims_for_append(blocking=blocking, local=local)
                if not blocking and dirty_shards:
                    raise _CostManifestBusy("cost manifest has an unindexed shard")
                now = time.time()
                claims: dict[str, _CostClaim] = {}
                events: list[dict[str, object]] = []
                for sample_id in normalized:
                    if self._lookup_index(sample_id, shard=shard_name) is not None:
                        continue
                    current = self._load_active_claim(sample_id, local=local)
                    if current is not None and current.expires_at > now:
                        continue
                    claim = _CostClaim(
                        sample_id=sample_id,
                        token=uuid.uuid4().hex,
                        expires_at=now + lease_seconds,
                        shard=shard_name,
                    )
                    claims[sample_id] = claim
                    event: dict[str, object] = {
                        "op": "claim",
                        "sample_id": claim.sample_id,
                        "token": claim.token,
                        "expires_at": claim.expires_at,
                    }
                    if shard_name is not None:
                        event["shard"] = shard_name
                    events.append(event)
                if events:
                    self._append_claim_events_unlocked(events)
                return claims

    def _has_active_claim(
        self,
        sample_id: str,
        *,
        blocking: bool = True,
        local: bool = False,
    ) -> bool:
        """Return whether another owner currently holds a sample claim."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        if type(local) is not bool:
            raise TypeError("local must be a boolean.")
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
                claim = self._load_active_claim(sample_id, local=local)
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
        local = claim.shard is not None
        if local and claim.shard != self._shard_path.name:
            raise CostScopeError(
                "cost claim shard does not match manifest shard: "
                f"claim_shard={claim.shard!r}, manifest_shard={self._shard_path.name!r}."
            )
        shard_name = claim.shard if local else None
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
                        local=local,
                        shard=shard_name,
                    )
                    existing = self._lookup_index(claim.sample_id, shard=shard_name)
                    current = self._load_active_claim(
                        claim.sample_id,
                        local=local,
                        shard=shard_name,
                    )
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
                        # A previous waiter may have recorded a transient
                        # failure before this publication became visible. The
                        # durable cost is authoritative in either namespace.
                        self._index.execute(
                            "DELETE FROM local_failure_rows "
                            "WHERE shard = ? AND sample_id = ?",
                            (self._shard_path.name, claim.sample_id),
                        )
                        self._index.execute(
                            "DELETE FROM legacy_failure_rows "
                            "WHERE shard = ? AND sample_id = ?",
                            (self._shard_path.name, claim.sample_id),
                        )
                        self._index.commit()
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
                    if existing is not None:
                        # ``existing`` bypasses ``_index_row`` above, so make
                        # the terminal cost/failure states mutually exclusive
                        # after the claim release transaction commits.
                        self._index.execute(
                            "DELETE FROM local_failure_rows "
                            "WHERE shard = ? AND sample_id = ?",
                            (self._shard_path.name, claim.sample_id),
                        )
                        self._index.execute(
                            "DELETE FROM legacy_failure_rows "
                            "WHERE shard = ? AND sample_id = ?",
                            (self._shard_path.name, claim.sample_id),
                        )
                        self._index.commit()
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

        entries = _materialize_cost_batch(
            claim_costs,
            label="claimed cost publish batch",
        )
        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        if not entries:
            return {}
        seen: set[str] = set()
        normalized: list[tuple[_CostClaim, int]] = []
        for claim, cost in entries:
            if not isinstance(claim, _CostClaim):
                raise TypeError("claim batch entries must contain CostManifest claims.")
            if claim.shard is not None and claim.shard != self._shard_path.name:
                raise CostScopeError(
                    "cost claim shard does not match manifest shard: "
                    f"claim_shard={claim.shard!r}, manifest_shard={self._shard_path.name!r}."
                )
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
                    cleanup_failures: set[tuple[str, str]] = set()
                    for claim, cost in normalized:
                        local = claim.shard is not None
                        shard_name = claim.shard if local else None
                        existing = self._lookup_index(
                            claim.sample_id,
                            shard=shard_name,
                        )
                        current = self._load_active_claim(
                            claim.sample_id,
                            local=local,
                            shard=shard_name,
                        )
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
                            # Existing rows do not pass through ``_index_row``;
                            # clear both failure ledgers explicitly.  Global
                            # legacy claims belong to this handle's shard.
                            cleanup_failures.add(
                                (self._shard_path.name, claim.sample_id)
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
                        event: dict[str, object] = {
                            "op": "release",
                            "sample_id": claim.sample_id,
                            "token": claim.token,
                        }
                        if shard_name is not None:
                            event["shard"] = shard_name
                        release_events.append(event)
                        if existing is not None:
                            cleanup_failures.add(
                                (self._shard_path.name, claim.sample_id)
                            )
                        results[claim.sample_id] = cost

                    if not to_append and not release_events and not cleanup_failures:
                        return results

                    if not to_append and not release_events:
                        # Existing durable rows do not pass through
                        # ``_index_row``.  Persist cleanup even when this batch
                        # has no append/release event to commit.
                        for shard_name, sample_id in cleanup_failures:
                            self._index.execute(
                                "DELETE FROM local_failure_rows "
                                "WHERE shard = ? AND sample_id = ?",
                                (shard_name, sample_id),
                            )
                            self._index.execute(
                                "DELETE FROM legacy_failure_rows "
                                "WHERE shard = ? AND sample_id = ?",
                                (shard_name, sample_id),
                            )
                        self._index.commit()
                        return results

                    _repair_incomplete_tail(self._shard_path)
                    shard_previous = self._shard_state.get(self._shard_path)
                    shard_before = _file_state(self._shard_path)
                    shard_cursor_current = _cursor_matches(shard_previous, shard_before)
                    if to_append:
                        with self._shard_path.open("ab") as handle:
                            for claim, cost in to_append:
                                handle.write(
                                    _encode_bounded_jsonl_row(
                                        {"sample_id": claim.sample_id, "cost": cost},
                                        path=self._shard_path,
                                        label="cost manifest row",
                                    )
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
                        with self._claims_path.open("ab") as handle:
                            for event in release_events:
                                handle.write(
                                    _encode_bounded_jsonl_row(
                                        event,
                                        path=self._claims_path,
                                        label="cost claim event",
                                    )
                                )
                            handle.flush()
                    claims_fingerprint = _file_state(self._claims_path)

                    affected = {
                        (claim.shard, claim.sample_id) for claim, _ in normalized
                    }
                    try:
                        self._index.execute("BEGIN")
                        for shard_name, sample_id in cleanup_failures:
                            self._index.execute(
                                "DELETE FROM local_failure_rows "
                                "WHERE shard = ? AND sample_id = ?",
                                (shard_name, sample_id),
                            )
                            self._index.execute(
                                "DELETE FROM legacy_failure_rows "
                                "WHERE shard = ? AND sample_id = ?",
                                (shard_name, sample_id),
                            )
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
                                        (
                                            0
                                            if claims_previous is None
                                            else claims_previous.line_number
                                        )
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
                        for shard_name, sample_id in affected:
                            try:
                                self._load_active_claim(
                                    sample_id,
                                    local=shard_name is not None,
                                    shard=shard_name,
                                )
                            except BaseException:
                                pass
                        raise
                    if (
                        to_append
                        and shard_fingerprint is not None
                        and shard_cursor_current
                    ):
                        self._shard_state[self._shard_path] = _ShardState(
                            fingerprint=shard_fingerprint,
                            offset=shard_fingerprint[2],
                            line_number=(
                                0
                                if shard_previous is None
                                else shard_previous.line_number
                            )
                            + len(to_append),
                        )
                    if (
                        release_events
                        and claims_fingerprint is not None
                        and claims_cursor_current
                    ):
                        self._claims_state = _ClaimState(
                            fingerprint=claims_fingerprint,
                            offset=claims_fingerprint[2],
                            line_number=(
                                0
                                if claims_previous is None
                                else claims_previous.line_number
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
        local = claim.shard is not None
        if local and claim.shard != self._shard_path.name:
            # A rank-local claim can only be released by its owning shard.
            return
        with self._local_lock(blocking=blocking):
            with self._claims_lock(blocking=blocking):
                self._refresh_claims_for_append(
                    blocking=blocking,
                    sample_id=claim.sample_id,
                    local=local,
                    shard=claim.shard,
                )
                self._release_claim_unlocked(claim)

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
                failures = self._index.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'table' AND name = 'failure_rows'"
                ).fetchone()
                legacy_failures = self._index.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'table' AND name = 'legacy_failure_rows'"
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
            or legacy_failures is None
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
        with FileLock(self._identity_lock_path, wait_timeout=self.lock_wait_timeout):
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
                if legacy_rows is None:
                    legacy_rows = self._index.execute(
                        "SELECT 1 FROM legacy_failure_rows WHERE shard = ? LIMIT 1",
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
                "reopen with allow_scan=True and start a matching producer for "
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
            -- Rank-local failure/claim namespaces are additive so existing
            -- manifest-wide maintenance APIs and legacy rows remain readable.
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
            -- Process-local legacy demand failures are durable coordination
            -- markers, not sticky user-visible failures.  They let a bounded
            -- in-memory preview recover an evicted exception without causing
            -- duplicate work; explicit ``compute_if_missing`` clears them
            -- before retrying, preserving the legacy retry contract.
            CREATE TABLE IF NOT EXISTS legacy_failure_rows (
                shard TEXT NOT NULL,
                sample_id TEXT NOT NULL,
                local_index INTEGER,
                error_type TEXT NOT NULL,
                message TEXT NOT NULL,
                created_at REAL NOT NULL,
                PRIMARY KEY (shard, sample_id)
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS legacy_failure_rows_by_sample
                ON legacy_failure_rows (sample_id);
            CREATE TABLE IF NOT EXISTS local_active_claims (
                shard TEXT NOT NULL,
                sample_id TEXT NOT NULL,
                token TEXT NOT NULL,
                expires_at REAL NOT NULL,
                PRIMARY KEY (shard, sample_id)
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS local_active_claims_by_sample
                ON local_active_claims (sample_id);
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
                        int(device),
                        int(inode),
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

        # This method is used only by the explicit full-log/migration opener.
        # Still build the maps through the same bounded cache helper: a stale
        # manifest may contain a very large active-claim table and a migration
        # must not turn that table into a second unbounded Python allocation.
        self._claims = OrderedDict[str, _CostClaim]()
        self._local_claims = OrderedDict[tuple[str, str], _CostClaim]()
        now = time.time()
        rows = self._index.execute(
            "SELECT sample_id, token, expires_at FROM active_claims"
        )
        for sample_id, token, expires_at in rows:
            claim = _CostClaim(
                # SQLite rows are normally plain TEXT. Validate and bound
                # them before retaining a claim object so a corrupt sidecar
                # cannot force an oversized ``str(value)`` allocation during
                # the explicit migration/full-log load path.
                sample_id=_bounded_cost_string(sample_id, "stored claim sample_id"),
                token=_bounded_cost_string(token, "stored claim token"),
                expires_at=float(expires_at),
            )
            if claim.expires_at > now:
                self._cache_active_claim(claim)

        local_rows = self._index.execute(
            "SELECT shard, sample_id, token, expires_at FROM local_active_claims"
        )
        for shard, sample_id, token, expires_at in local_rows:
            claim = _CostClaim(
                sample_id=_bounded_cost_string(
                    sample_id,
                    "stored local claim sample_id",
                ),
                token=_bounded_cost_string(token, "stored local claim token"),
                expires_at=float(expires_at),
                shard=_bounded_cost_string(shard, "stored claim shard"),
            )
            if claim.expires_at > now:
                self._cache_active_claim(claim)

    def _cache_active_claim(self, claim: _CostClaim) -> None:
        """Cache one claim while keeping the process-local map bounded."""

        if not isinstance(claim, _CostClaim):
            raise TypeError("claim must be a CostManifest claim.")
        cache_limit = _active_claim_cache_limit()
        if claim.shard is None:
            cache: OrderedDict[Any, _CostClaim] = cast(
                OrderedDict[Any, _CostClaim], self._claims
            )
            key: object = claim.sample_id
        else:
            cache = cast(
                OrderedDict[Any, _CostClaim],
                self._local_claims,
            )
            key = (claim.shard, claim.sample_id)
        cache.pop(key, None)
        cache[key] = claim
        while len(cache) > cache_limit:
            cache.popitem(last=False)
            self._claim_cache_evicted_count += 1
            if not self._claim_cache_truncation_logged:
                self._claim_cache_truncation_logged = True
                _write_cost_diagnostic(
                    write_warning,
                    "cost manifest active-claim cache reached its bounded limit",
                    event="cost_claim_cache_retention_truncated",
                    fields={
                        "manifest_path": self.path,
                        "rank": self.rank,
                        "claim_namespace": (
                            "global" if claim.shard is None else "rank_local"
                        ),
                        "active_claim_cache_limit": cache_limit,
                        "active_claim_cache_total_limit": (
                            2 * cache_limit
                        ),
                        "active_claim_cache_evicted_count": (
                            self._claim_cache_evicted_count
                        ),
                        "retention_bounded": True,
                        "retention_upper_bound": 2 * cache_limit,
                        "process_max_rss_bytes": _safe_process_max_rss_bytes(),
                    },
                )

    def _purge_expired_active_claim(
        self,
        *,
        sample_id: str,
        token: str,
        expires_at: float,
        local: bool,
        shard_name: str | None,
    ) -> None:
        """Best-effortly remove one expired indexed claim.

        Expiry is a logical availability boundary, so deleting this derived
        SQLite row cannot change ownership semantics.  The append-only claim
        log remains the recovery source of truth; a later replay simply
        re-evaluates the timestamp and the next point lookup filters it again.
        Do not commit a caller-owned transaction (claim-log replay may be in
        the middle of one), but commit standalone probe cleanup promptly.
        """

        had_transaction = self._index.in_transaction
        try:
            if local:
                if shard_name is None:
                    return
                self._index.execute(
                    """
                    DELETE FROM local_active_claims
                    WHERE shard = ? AND sample_id = ? AND token = ?
                      AND expires_at <= ?
                    """,
                    (shard_name, sample_id, token, expires_at),
                )
            else:
                self._index.execute(
                    """
                    DELETE FROM active_claims
                    WHERE sample_id = ? AND token = ? AND expires_at <= ?
                    """,
                    (sample_id, token, expires_at),
                )
            if not had_transaction:
                self._index.commit()
        except BaseException as error:
            if not had_transaction:
                try:
                    self._index.rollback()
                except BaseException:
                    pass
            _write_cost_diagnostic(
                write_warning,
                "could not purge expired cost claim cache row",
                event="cost_claim_cache_cleanup_error",
                fields={
                    "manifest_path": self.path,
                    "rank": self.rank,
                    "sample_id": sample_id,
                    "local": local,
                    "error_type": _bounded_error_type_name(error),
                    "error": _bounded_error_message(error, limit=500),
                    "retention_bounded": True,
                },
            )

    def _load_active_claim(
        self,
        sample_id: str,
        *,
        local: bool = False,
        shard: str | None = None,
    ) -> _CostClaim | None:
        """Load one active claim by primary key without scanning the table."""

        if type(local) is not bool:
            raise TypeError("local must be a boolean.")
        if local:
            shard_name = self._claim_shard_name(shard)
            row = self._index.execute(
                """
                SELECT token, expires_at
                FROM local_active_claims
                WHERE shard = ? AND sample_id = ?
                """,
                (shard_name, sample_id),
            ).fetchone()
            key = (shard_name, sample_id)
            if row is None:
                self._local_claims.pop(key, None)
                return None
            claim = _CostClaim(
                sample_id=sample_id,
                token=_nonempty_string(row[0], "stored claim token"),
                expires_at=float(row[1]),
                shard=shard_name,
            )
            if claim.expires_at <= time.time():
                self._local_claims.pop(key, None)
                self._purge_expired_active_claim(
                    sample_id=sample_id,
                    token=claim.token,
                    expires_at=claim.expires_at,
                    local=True,
                    shard_name=shard_name,
                )
                return None
            self._cache_active_claim(claim)
            return claim

        row = self._index.execute(
            "SELECT token, expires_at FROM active_claims WHERE sample_id = ?",
            (sample_id,),
        ).fetchone()
        if row is None:
            self._claims.pop(sample_id, None)
            return None
        claim = _CostClaim(
            sample_id=sample_id,
            token=_nonempty_string(row[0], "stored claim token"),
            expires_at=float(row[1]),
        )
        if claim.expires_at <= time.time():
            self._claims.pop(sample_id, None)
            self._purge_expired_active_claim(
                sample_id=sample_id,
                token=claim.token,
                expires_at=claim.expires_at,
                local=False,
                shard_name=None,
            )
            return None
        self._cache_active_claim(claim)
        return claim

    def _claim_shard_name(self, shard: str | None = None) -> str:
        """Return a validated shard key for the local claim namespace."""

        if shard is None:
            return self._shard_path.name
        return _nonempty_string(shard, "claim shard")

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
        # A durable cost is authoritative over a transient/sticky local
        # failure (for example a claim-wait timeout recorded before a peer
        # finished publishing). Keep the two terminal states disjoint so a
        # later reopen/replay cannot resurrect the stale failure.
        self._index.execute(
            "DELETE FROM local_failure_rows WHERE shard = ? AND sample_id = ?",
            (shard_name, sample_id),
        )
        self._index.execute(
            "DELETE FROM legacy_failure_rows WHERE shard = ? AND sample_id = ?",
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
        self._index.execute(
            "DELETE FROM legacy_failure_rows WHERE shard = ?",
            (shard.name,),
        )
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
        self._index.execute("DELETE FROM local_active_claims")
        self._index.execute("DELETE FROM claim_log_state")
        self._claims.clear()
        self._local_claims.clear()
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

    def _reconcile_owned_shard(self, *, blocking: bool) -> None:
        """Import only this rank's unindexed JSONL suffix into SQLite."""

        if type(blocking) is not bool:
            raise TypeError("blocking must be a boolean.")
        with self._local_lock(blocking=blocking):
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

    def _refresh_claims_for_append(
        self,
        *,
        blocking: bool,
        sample_id: str | None = None,
        local: bool = False,
        shard: str | None = None,
    ) -> None:
        """Make the shared claim cursor exact before appending one event.

        The caller holds ``.claims.lock``.  The durable SQLite state is loaded
        first so a stale instance cannot advance the cursor over another
        process's event.  Remaining JSONL work is replayed only by an explicit
        blocking path; best-effort producers report contention instead.
        """

        if sample_id is not None:
            sample_id = _nonempty_string(sample_id, "sample_id")
        if type(local) is not bool:
            raise TypeError("local must be a boolean.")
        if local:
            shard = self._claim_shard_name(shard)
        elif shard is not None:
            raise TypeError("shard is only valid for local claim refreshes.")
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
                self._load_active_claim(sample_id, local=local, shard=shard)
            return
        if (
            previous is not None
            and previous.offset == fingerprint[2]
            and _same_file_version(previous.fingerprint, fingerprint)
        ):
            if sample_id is not None:
                self._load_active_claim(sample_id, local=local, shard=shard)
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
            self._load_active_claim(sample_id, local=local, shard=shard)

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
            try:
                self._index.execute("BEGIN")
                self._index_rows(normalized_rows, self._shard_path)
                if normalized_cleanup:
                    self._index.executemany(
                        "DELETE FROM local_failure_rows "
                        "WHERE shard = ? AND sample_id = ?",
                        normalized_cleanup,
                    )
                    self._index.executemany(
                        "DELETE FROM legacy_failure_rows "
                        "WHERE shard = ? AND sample_id = ?",
                        normalized_cleanup,
                    )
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
        self._index.executemany(
            "DELETE FROM legacy_failure_rows WHERE shard = ? AND sample_id = ?",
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

    def _append_claim_event_unlocked(self, event: Mapping[str, object]) -> None:
        self._append_claim_events_unlocked((event,))

    def _append_claim_events_unlocked(
        self,
        events: Iterable[Mapping[str, object]],
    ) -> None:
        """Append claim events and advance the claim cursor in one commit."""

        normalized = _materialize_cost_batch(
            events,
            label="cost claim event batch",
        )
        if not normalized:
            return
        # Validate the scalar fields before opening the append file.  Claim
        # events are generated internally, but this boundary is also used by
        # migration/test adapters and must not serialize an unbounded caller
        # supplied sample ID or token.
        validated_events: list[dict[str, object]] = []
        for event in normalized:
            if not isinstance(event, Mapping):
                raise TypeError("cost claim events must be mappings.")
            validated = cast(
                dict[str, object],
                _bounded_mapping_copy(
                    cast(Mapping[object, object], event),
                    label="cost claim event",
                ),
            )
            for field_name in ("op", "sample_id", "token", "shard"):
                if field_name in validated and validated[field_name] is not None:
                    validated[field_name] = _nonempty_string(
                        validated[field_name],
                        f"claim {field_name}",
                    )
            validated_events.append(validated)
        normalized = validated_events
        _repair_incomplete_tail(self._claims_path)
        # As with cost shards, do not let a stale claim cursor jump over an
        # event appended by another process.  The active-claim row can still
        # be updated immediately; the append-only log will be replayed from
        # the old cursor by a later maintenance refresh.
        previous = self._load_claim_cursor()
        self._claims_state = previous
        before = _file_state(self._claims_path)
        cursor_current = _cursor_matches(previous, before)
        with self._claims_path.open("ab") as handle:
            # Serialize and release one event at a time.  The entry count is
            # bounded above, but individual sample metadata can still be large;
            # retaining a parallel tuple of every JSON payload needlessly
            # doubles the batch's peak memory.
            for event in normalized:
                handle.write(
                    _encode_bounded_jsonl_row(
                        event,
                        path=self._claims_path,
                        label="cost claim event",
                    )
                )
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
            affected: set[tuple[str | None, str]] = set()
            for event in normalized:
                sample_id = event.get("sample_id")
                if not isinstance(sample_id, str) or not sample_id:
                    continue
                raw_shard = event.get("shard")
                shard_name = (
                    None
                    if raw_shard is None
                    else self._claim_shard_name(
                        raw_shard if isinstance(raw_shard, str) else None
                    )
                )
                if raw_shard is not None and not isinstance(raw_shard, str):
                    continue
                affected.add((shard_name, sample_id))
            for shard_name, sample_id in affected:
                try:
                    self._load_active_claim(
                        sample_id,
                        local=shard_name is not None,
                        shard=shard_name,
                    )
                except BaseException:
                    pass
            raise
        if cursor_current:
            self._claims_state = state

    def _release_claim_unlocked(self, claim: _CostClaim) -> None:
        local = claim.shard is not None
        if local:
            # ``local`` is derived from the nullable shard field; narrowing it
            # explicitly keeps the tuple-keyed namespace type-safe and avoids
            # allowing a malformed claim to address the global map.
            shard_name = claim.shard
            if shard_name is None:  # pragma: no cover - guarded by ``local``
                return
            current = self._local_claims.get((shard_name, claim.sample_id))
            if current is None:
                current = self._load_active_claim(
                    claim.sample_id,
                    local=True,
                    shard=shard_name,
                )
        else:
            current = self._claims.get(claim.sample_id)
            if current is None:
                current = self._load_active_claim(claim.sample_id)
        if current is None or current.token != claim.token:
            return
        event: dict[str, object] = {
            "op": "release",
            "sample_id": claim.sample_id,
            "token": claim.token,
        }
        if claim.shard is not None:
            event["shard"] = claim.shard
        self._append_claim_event_unlocked(event)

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
            previous is not None or bool(self._claims) or bool(self._local_claims)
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
            if previous is not None or self._claims or self._local_claims:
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
                pending_claim_keys: set[tuple[str | None, str]] = set()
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
                    pending_claim_keys.clear()
                    transaction_open = False

                try:
                    while True:
                        raw_line = _bounded_jsonl_line(
                            handle,
                            self._claims_path,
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
                            event = json.loads(line, parse_int=_bounded_json_int)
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
                                sample_id = _nonempty_string(
                                    sample_id,
                                    "sample_id",
                                )
                                raw_shard = event.get("shard")
                                shard_name = (
                                    None
                                    if raw_shard is None
                                    else self._claim_shard_name(raw_shard)
                                )
                                pending_claim_keys.add((shard_name, sample_id))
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
                    for shard_name, sample_id in tuple(pending_claim_keys):
                        try:
                            self._load_active_claim(
                                sample_id,
                                local=shard_name is not None,
                                shard=shard_name,
                            )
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
        raw_shard = event.get("shard")
        if raw_shard is None:
            shard_name: str | None = None
        else:
            shard_name = self._claim_shard_name(raw_shard)
        if operation == "claim":
            expires_at = _finite_positive_float(
                event.get("expires_at"), "claim expires_at"
            )
            claim = _CostClaim(sample_id, token, expires_at, shard_name)
            if shard_name is None:
                self._cache_active_claim(claim)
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
            else:
                self._cache_active_claim(claim)
                self._index.execute(
                    """
                    INSERT INTO local_active_claims(shard, sample_id, token, expires_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(shard, sample_id) DO UPDATE SET
                        token = excluded.token,
                        expires_at = excluded.expires_at
                    """,
                    (shard_name, claim.sample_id, claim.token, claim.expires_at),
                )
            return
        if operation == "renew":
            expires_at = _finite_positive_float(
                event.get("expires_at"), "claim expires_at"
            )
            if shard_name is None:
                current = self._claims.get(sample_id)
                if current is None:
                    # The in-process cache is intentionally bounded.  Recover
                    # an evicted claim from the indexed primary key before
                    # deciding whether this renewal is owned by the token.
                    current = self._load_active_claim(sample_id)
                if current is not None and current.token == token:
                    renewed = _CostClaim(sample_id, token, expires_at)
                    self._cache_active_claim(renewed)
                    self._index.execute(
                        """
                        UPDATE active_claims
                        SET expires_at = ?
                        WHERE sample_id = ? AND token = ?
                        """,
                        (expires_at, sample_id, token),
                    )
            else:
                current = self._local_claims.get((shard_name, sample_id))
                if current is None:
                    current = self._load_active_claim(
                        sample_id,
                        local=True,
                        shard=shard_name,
                    )
                if current is not None and current.token == token:
                    renewed = _CostClaim(sample_id, token, expires_at, shard_name)
                    self._cache_active_claim(renewed)
                    self._index.execute(
                        """
                        UPDATE local_active_claims
                        SET expires_at = ?
                        WHERE shard = ? AND sample_id = ? AND token = ?
                        """,
                        (expires_at, shard_name, sample_id, token),
                    )
            return
        if operation == "release":
            if shard_name is None:
                current = self._claims.get(sample_id)
                if current is None:
                    current = self._load_active_claim(sample_id)
            else:
                current = self._local_claims.get((shard_name, sample_id))
                if current is None:
                    current = self._load_active_claim(
                        sample_id,
                        local=True,
                        shard=shard_name,
                    )
            if current is not None and current.token == token:
                if shard_name is None:
                    self._claims.pop(sample_id, None)
                    self._index.execute(
                        "DELETE FROM active_claims WHERE sample_id = ? AND token = ?",
                        (sample_id, token),
                    )
                else:
                    self._local_claims.pop((shard_name, sample_id), None)
                    self._index.execute(
                        """
                        DELETE FROM local_active_claims
                        WHERE shard = ? AND sample_id = ? AND token = ?
                        """,
                        (shard_name, sample_id, token),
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


__all__ = ["CostManifest"]
