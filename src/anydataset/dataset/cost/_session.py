"""Private codec for durable producer-session snapshots.

Owns bounded file I/O, schema and local-field validation. The manifest supplies
its identity validator so reuse policy remains owned by the cost namespace.
Missing markers mean the producer has not started; invalid markers are errors.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from math import isfinite
from pathlib import Path
from typing import Any, cast

from ..._io.files import atomic_write_text
from ._cost_limits import (
    _PRODUCER_SESSION_SCHEMA_VERSION,
    _bounded_mapping_copy,
    _bounded_world_size,
    _encode_bounded_control_json,
    _load_bounded_json,
    _non_negative_int,
)
from .types import (
    CostIdentity,
    CostManifestMismatch,
    CostProducerPhase,
    CostScopeError,
    _PRODUCER_SESSION_PHASES,
)


def write(path: Path, snapshot: Mapping[str, Any]) -> None:
    """Atomically publish one trusted producer-session snapshot."""

    if not isinstance(snapshot, Mapping):
        raise TypeError("producer session snapshot must be a mapping.")
    bounded_snapshot = _bounded_mapping_copy(
        cast(Mapping[object, object], snapshot),
        label="producer session snapshot",
    )
    atomic_write_text(
        path,
        _encode_bounded_control_json(
            bounded_snapshot,
            path=path,
            label="producer session marker",
        ),
        default_mode=0o666,
    )


def read(
    path: Path,
    *,
    rank: int,
    validate_identity: Callable[[CostIdentity], object],
) -> tuple[dict[str, Any], CostIdentity] | None:
    """Read and validate this rank's durable producer-session snapshot.

    The parser intentionally returns the raw snapshot for diagnostics plus
    a validated :class:`CostIdentity`.  Readers use the latter to check
    that a marker cannot be transplanted between cost universes or local
    shards.  Missing state is a normal pre-start condition; malformed or
    inconsistent state is a manifest error and must never degrade into a
    cache miss.
    """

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
    if not isinstance(phase_value, str) or phase_value not in _PRODUCER_SESSION_PHASES:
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
    if rank_id != rank or rank_id >= world_size:
        raise CostManifestMismatch(
            "producer session marker rank/world_size does not match manifest: "
            f"rank_id={rank_id}, world_size={world_size}, manifest_rank={rank}."
        )
    scope_digest = actual.get("scope_digest")
    if not isinstance(scope_digest, str) or not scope_digest:
        raise CostManifestMismatch(
            f"invalid producer session marker scope_digest: {path}"
        )

    raw_identity = actual.get("identity")
    if not isinstance(raw_identity, Mapping):
        raise CostManifestMismatch(f"invalid producer session marker identity: {path}")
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
        validate_identity(identity)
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
            raise CostManifestMismatch(f"invalid producer session marker error: {path}")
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
