"""Private append-only decision catalog and source-window contracts."""

from __future__ import annotations

import hashlib
import json
import operator
import os
from ..dataset.metadata import Metadata
from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import chain
from pathlib import Path
from typing import Any, cast

from .._io.files import StatFingerprint, stat_fingerprint
from .._io.locking import FileLock
from ..cache import anydataset_home
from ..dataset._segment import (
    DatasetSegment,
    GrowingSegmentPartitioned,
    SegmentPartitioned,
)
from ..dataset._segment import dataset_segments as owned_dataset_segments
from ..dataset.abc import MapStyleABC
from ..dataset._guards import require_prepared
from ..dataset._identity import resolve_sample_ids
from ..dataset.universe import SampleIdentity
from ..store.jsonio import read_json, write_json
from .._io.permissions import make_directory, use_permissions
from ..permissions import WritePermissions
from ..types.item import Sample
from .cache.generations import (
    FilterGeneration,
    lease_filter_generation,
    lease_current_filter_generation,
    retain_filter_generation,
)
from .cache.identity import (
    filter_identity,
    filter_identity_key,
    filter_path,
    metadata,
)
from .cache.ready import not_ready_reason, ready_filter_generation
from .cache.storage import load_partition_manifest, read_partitions
from ._rule import rule_cache_key, rule_identity
from .types import _Rule


_DECISION_CATALOG_SCHEMA_VERSION = 1
_DECISION_CATALOG_FILENAME = "catalog.json"
_DECISION_CATALOG_LOCK_FILENAME = ".catalog.lock"
_DECISION_LINEAGE_SCHEMA_VERSION = 1
_DECISION_LINEAGE_DIRNAME = "lineage"
_DECISION_LINEAGE_REF_SCHEMA_VERSION = 1
# Catalog publication is retried by the caller/producer. Keep a foreground
# reader from waiting behind a stalled writer for an unbounded interval.
_CATALOG_LOCK_TIMEOUT = 0.5
_CATALOG_LOCK_POLL = 0.2
# Keep default reader/producer lineage work bounded.  A caller that needs
# complete historical validation must opt in explicitly through ``allow_scan``.
_MAX_DECISION_LINEAGE_SAMPLES = 65536
# Catalogs are append-only and replaced atomically. Keep a small process-local
# parse cache so repeated readers/polls only pay a stat call while a snapshot
# is unchanged.
_MAX_PARSED_DECISION_CATALOGS = 8


@dataclass(frozen=True)
class _DecisionCatalogEntry:
    revision: int
    segment_id: str
    start: int
    sample_count: int
    identity_key: str
    rule_key: str
    generation: str
    counts: tuple[tuple[str, int], ...]

    @property
    def stop(self) -> int:
        return self.start + self.sample_count

    def selected_count(self, labels: Sequence[str]) -> int:
        selected = frozenset(labels)
        return sum(count for label, count in self.counts if label in selected)


@dataclass(frozen=True)
class _DecisionCatalog:
    path: Path
    contract: Mapping[str, Any]
    entries: tuple[_DecisionCatalogEntry, ...]


@dataclass(frozen=True)
class _DecisionLineageSync:
    """The immutable lineage sidecars loaded by one index refresh."""

    previous_count: int
    lineages: tuple[tuple[str, ...], ...]


@dataclass
class _DecisionLineageIndex:
    """Process-local index over immutable published lineage sidecars."""

    path: Path | None = None
    entries: tuple[_DecisionCatalogEntry, ...] = ()
    sample_ids: set[str] = field(default_factory=set)

    def clear(self) -> None:
        self.path = None
        self.entries = ()
        self.sample_ids.clear()

    def sync(
        self,
        catalog: _DecisionCatalog,
        *,
        allow_scan: bool = False,
    ) -> _DecisionLineageSync:
        """Load only newly published sidecars and return that read snapshot."""

        if type(allow_scan) is not bool:
            raise TypeError("decision lineage allow_scan must be a boolean.")
        if self.path != catalog.path:
            self.clear()
            self.path = catalog.path
        # Catalog entries are immutable tuples and the hot readers retain the
        # same catalog snapshot while its publication fingerprint is stable.
        # Avoid copying the complete sample-ID set on every status/poll when
        # there is no new publication to validate.
        if self.entries is catalog.entries:
            return _DecisionLineageSync(len(self.entries), ())
        previous_count = len(self.entries)
        current_count = len(catalog.entries)
        if current_count < previous_count:
            raise ValueError("Decision lineage catalog prefix changed between reads.")

        if allow_scan and catalog.entries[:previous_count] != self.entries:
            raise ValueError("Decision lineage catalog prefix changed between reads.")

        # Catalogs are atomically published append-only snapshots.  The v1
        # format has no persisted prefix digest, so the bounded reader checks
        # only immutable boundary entries and trusts the publisher for the
        # interior historical prefix.  Explicit maintenance callers can still
        # request the strict O(history) comparison.
        if previous_count:
            previous_last = self.entries[-1]
            current_last = catalog.entries[previous_count - 1]
            if current_last != previous_last:
                raise ValueError(
                    "Decision lineage catalog prefix changed between reads."
                )
            if catalog.entries[0] != self.entries[0]:
                raise ValueError(
                    "Decision lineage catalog prefix changed between reads."
                )
        if current_count == previous_count:
            if allow_scan and catalog.entries != self.entries:
                raise ValueError(
                    "Decision lineage catalog prefix changed between reads."
                )
            # A fresh process may parse an equivalent immutable publication into
            # a new tuple.  Keep it as the current snapshot without walking the
            # historical prefix on the default path.
            self.entries = catalog.entries
            return _DecisionLineageSync(previous_count, ())

        if (
            previous_count
            and catalog.entries[previous_count].start != self.entries[-1].stop
        ):
            raise ValueError("Decision lineage catalog prefix changed between reads.")

        if not allow_scan:
            new_samples = 0
            for entry_index in range(previous_count, current_count):
                new_samples += catalog.entries[entry_index].sample_count
                if new_samples > _MAX_DECISION_LINEAGE_SAMPLES:
                    raise RuntimeError(
                        "decision lineage refresh exceeded the bounded sample "
                        "budget; pass allow_scan=True."
                    )

        lineages = tuple(
            (
                _read_decision_lineage(catalog, entry, allow_scan=True)
                if allow_scan
                else _read_decision_lineage(catalog, entry)
            )
            for entry in (
                catalog.entries[entry_index]
                for entry_index in range(previous_count, current_count)
            )
        )
        # Validate only the new suffix.  Copying ``self.sample_ids`` on every
        # append made a tiny publication O(total history); the existing set can
        # be updated in place after the bounded duplicate check succeeds.
        new_sample_ids: set[str] = set()
        for lineage_ids in lineages:
            for sample_id in lineage_ids:
                if sample_id in self.sample_ids or sample_id in new_sample_ids:
                    raise ValueError(
                        f"duplicate decision sample_id {sample_id!r} "
                        "across catalog entries."
                    )
                new_sample_ids.add(sample_id)
        self.sample_ids.update(new_sample_ids)
        self.entries = catalog.entries
        return _DecisionLineageSync(previous_count, lineages)

    def validate_append(self, sample_ids: Sequence[str]) -> None:
        duplicates = tuple(
            dict.fromkeys(value for value in sample_ids if value in self.sample_ids)
        )
        if duplicates:
            rendered = ", ".join(repr(value) for value in duplicates)
            raise ValueError(
                "decision sample_ids must be unique across catalog entries; "
                f"repeated ID(s): {rendered}."
            )


@dataclass(frozen=True)
class _CompleteGeneration:
    generation: FilterGeneration
    sample_count: int


@dataclass(frozen=True)
class _SegmentWindow(MapStyleABC):
    """Read one immutable local range without owning the underlying dataset."""

    dataset: MapStyleABC
    start: int
    sample_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, MapStyleABC):
            raise TypeError("segment window dataset must be a MapStyleABC.")
        if not isinstance(self.dataset, SampleIdentity):
            raise TypeError("segment window dataset must provide sample_id().")
        if isinstance(self.start, bool) or not isinstance(self.start, int):
            raise TypeError("segment window start must be an integer.")
        if self.start < 0:
            raise ValueError("segment window start must be non-negative.")
        if isinstance(self.sample_count, bool) or not isinstance(
            self.sample_count,
            int,
        ):
            raise TypeError("segment window sample_count must be an integer.")
        if self.sample_count <= 0:
            raise ValueError("segment window sample_count must be positive.")
        if self.start + self.sample_count > len(self.dataset):
            raise ValueError("segment window exceeds the dataset length.")

    def __len__(self) -> int:
        return self.sample_count

    @property
    def metadata(self) -> Metadata:
        return self.dataset.metadata.select(range(self.start, self.start + len(self)))

    def __getitem__(self, index: int) -> Sample:
        return self.dataset[self.start + _position(index, len(self))]

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        local = tuple(self.start + _position(index, len(self)) for index in indexes)
        getitems = getattr(self.dataset, "__getitems__", None)
        if callable(getitems):
            values = getitems(local)
            if not isinstance(values, Sequence):
                raise TypeError("segment window batch read must return a sequence.")
            if len(values) != len(local):
                raise ValueError("segment window batch read returned the wrong count.")
            return list(cast(Sequence[Sample], values))
        return [self.dataset[index] for index in local]

    def sample_id(self, index: int) -> str:
        identity = cast(SampleIdentity, self.dataset)
        value = identity.sample_id(self.start + _position(index, len(self)))
        if not isinstance(value, str) or not value:
            raise ValueError("segment window sample_id() must be non-empty.")
        return value

    def global_index(self, index: int) -> int:
        return _position(index, len(self))


def _segments(
    dataset: MapStyleABC,
    *,
    input_id: str | None,
    max_new_samples: int,
    allow_scan: bool = False,
    allow_prepare: bool = False,
) -> tuple[DatasetSegment, ...]:
    if type(allow_scan) is not bool:
        raise TypeError("decision segment allow_scan must be a boolean.")
    if type(allow_prepare) is not bool:
        raise TypeError("decision segment allow_prepare must be a boolean.")
    # Resolve the identity only after this side-effect-free check.  The
    # fallback identity uses ``len(dataset)`` and would otherwise prepare an
    # AnyDataset before the caller's bounded-reader policy can reject it.
    require_prepared(
        dataset,
        "decision segments",
        allow_scan=allow_scan,
        allow_prepare=allow_prepare,
    )
    identity = _dataset_segment_id(dataset, input_id=input_id)
    source = owned_dataset_segments(
        dataset,
        fallback_segment_id=identity,
        allow_scan=allow_scan,
    )
    output: list[DatasetSegment] = []
    for segment in source:
        if segment.sample_count <= max_new_samples:
            output.append(segment)
            continue
        local_start = 0
        while local_start < segment.sample_count:
            count = min(max_new_samples, segment.sample_count - local_start)
            output.append(
                DatasetSegment(
                    segment_id=_window_segment_id(segment, local_start, count),
                    start=segment.start + local_start,
                    sample_count=count,
                    dataset=_SegmentWindow(segment.dataset, local_start, count),
                )
            )
            local_start += count
    return tuple(output)


def _validate_segment_prefix(
    previous: Sequence[DatasetSegment],
    current: Sequence[DatasetSegment],
) -> None:
    if len(current) < len(previous):
        raise ValueError("Decision source segment prefix changed between reads.")
    for old, new in zip(previous, current):
        if (
            old.segment_id != new.segment_id
            or old.start != new.start
            or old.sample_count != new.sample_count
        ):
            raise ValueError("Decision source segment prefix changed between reads.")


def _source_is_sealed(dataset: MapStyleABC) -> bool:
    if not isinstance(dataset, GrowingSegmentPartitioned):
        if isinstance(dataset, SegmentPartitioned):
            return True
        sealed = getattr(dataset, "sealed", True)
        if type(sealed) is not bool:
            raise TypeError("source sealed must be a boolean.")
        return sealed
    follows_growth = dataset.follows_segment_growth
    if type(follows_growth) is not bool:
        raise TypeError("source follows_segment_growth must be a boolean.")
    if not follows_growth:
        return True
    sealed = dataset.sealed
    if type(sealed) is not bool:
        raise TypeError("growing source sealed must be a boolean.")
    return sealed


def _window_segment_id(
    segment: DatasetSegment,
    local_start: int,
    sample_count: int,
) -> str:
    payload = json.dumps(
        {
            "schema": "anydataset-decision-window-v2",
            "segment_id": segment.segment_id,
            "segment_samples": segment.sample_count,
            "start": local_start,
            "sample_count": sample_count,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return f"decision-window-v2:{hashlib.sha256(payload).hexdigest()}"


def _dataset_segment_id(dataset: MapStyleABC, *, input_id: str | None) -> str:
    identity = getattr(dataset, "universe_id", None)
    value = identity() if callable(identity) else None
    if value is None:
        value = input_id
    if value is None:
        payload = {
            "type": f"{type(dataset).__module__}.{type(dataset).__qualname__}",
            "sample_count": len(dataset),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        value = f"logical:{hashlib.sha256(encoded).hexdigest()}"
    if not isinstance(value, str) or not value:
        raise ValueError("decision input universe_id must be non-empty or None.")
    return value


def _segment_input_id(base: str | None, segment: DatasetSegment) -> str:
    return _segment_input_id_values(
        base,
        segment_id=segment.segment_id,
        sample_count=segment.sample_count,
    )


def _segment_input_id_values(
    base: str | None,
    *,
    segment_id: str,
    sample_count: int,
) -> str:
    payload = json.dumps(
        {
            "schema": "anydataset-decision-segment-v2",
            "base": base,
            "segment_id": segment_id,
            "sample_count": sample_count,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return f"decision-segment-v2:{hashlib.sha256(payload).hexdigest()}"


def _ready_generation(
    segment: DatasetSegment,
    rule: _Rule,
    *,
    input_id: str | None,
    metrics: bool,
) -> FilterGeneration | None:
    resolved_input_id = _segment_input_id(input_id, segment)
    identity = filter_identity(segment.dataset, input_id=resolved_input_id)
    expected = metadata(identity, segment.sample_count, rule)
    generation, _reason = ready_filter_generation(
        filter_path(rule, identity),
        expected,
        metrics=metrics,
    )
    return generation


def _decision_catalog(
    dataset: MapStyleABC,
    rule: _Rule,
    *,
    input_id: str | None,
    metrics: bool,
    max_new_samples: int,
    entries: Sequence[_DecisionCatalogEntry],
    source: Mapping[str, str | None] | None = None,
) -> _DecisionCatalog:
    contract = _decision_contract(
        dataset,
        rule,
        input_id=input_id,
        metrics=metrics,
        max_new_samples=max_new_samples,
        source=source,
    )
    payload = json.dumps(
        contract,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    key = hashlib.sha256(payload).hexdigest()[:24]
    path = anydataset_home() / "cache" / "decisions" / key / _DECISION_CATALOG_FILENAME
    return _DecisionCatalog(path, contract, tuple(entries))


def _load_decision_catalog(
    dataset: MapStyleABC,
    rule: _Rule,
    *,
    input_id: str | None,
    metrics: bool,
    max_new_samples: int,
    missing_ok: bool,
    source: Mapping[str, str | None] | None = None,
) -> _DecisionCatalog | None:
    expected = _decision_catalog(
        dataset,
        rule,
        input_id=input_id,
        metrics=metrics,
        max_new_samples=max_new_samples,
        entries=(),
        source=source,
    )
    if not expected.path.is_file():
        if missing_ok:
            return None
        raise FileNotFoundError(expected.path)
    fingerprint = stat_fingerprint(expected.path.stat())
    parsed = _parse_decision_catalog(
        str(expected.path),
        fingerprint,
        json.dumps(
            expected.contract,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ),
    )
    return _DecisionCatalog(parsed.path, dict(parsed.contract), parsed.entries)


def _load_referenced_decision_catalog(
    source: Mapping[str, str | None],
    rule: _Rule,
    *,
    metrics: bool,
    max_new_samples: int,
    missing_ok: bool,
) -> _DecisionCatalog | None:
    """Load one committed catalog from its stable source identity."""

    expected = _decision_catalog_from_source(
        source,
        rule,
        metrics=metrics,
        max_new_samples=max_new_samples,
        entries=(),
    )
    if not expected.path.is_file():
        if missing_ok:
            return None
        raise FileNotFoundError(expected.path)
    fingerprint = stat_fingerprint(expected.path.stat())
    parsed = _parse_decision_catalog(
        str(expected.path),
        fingerprint,
        json.dumps(
            expected.contract,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ),
    )
    return _DecisionCatalog(parsed.path, dict(parsed.contract), parsed.entries)


def _load_referenced_complete_generation(
    identity: Mapping[str, object],
    rule: _Rule,
    *,
    metrics: bool,
) -> _CompleteGeneration | None:
    """Open one existing complete filter generation from its logical identity."""

    try:
        generation = lease_current_filter_generation(filter_path(rule, identity))
    except FileNotFoundError:
        return None
    try:
        actual = read_json(generation.path / "rule.json")
        if not isinstance(actual, Mapping):
            raise ValueError("Complete filter generation rule metadata is invalid.")
        base = actual.get("base")
        if not isinstance(base, Mapping):
            raise ValueError("Complete filter generation base metadata is invalid.")
        sample_count = base.get("sample_count")
        if type(sample_count) is not int or sample_count < 0:
            raise ValueError("Complete filter generation sample count is invalid.")
        expected = metadata(identity, sample_count, rule)
        reason = not_ready_reason(
            generation.path,
            expected,
            metrics=metrics,
        )
        if reason is not None:
            raise ValueError("Complete filter generation is not ready: " + reason)
        return _CompleteGeneration(generation, sample_count)
    except BaseException:
        generation.lease.close()
        raise


def _reject_legacy_referenced_generation(
    source: Mapping[str, str | None],
    identity: Mapping[str, object] | None,
    rule: _Rule,
    *,
    metrics: bool,
    max_new_samples: int,
) -> None:
    """Reject an old complete generation before opening a lineage selection.

    Complete generations written before decision catalogs did not persist
    sample IDs, so there is no truthful old-to-new conversion.  Keep this
    probe at the catalog input boundary; selection implementations should only
    receive a current catalog or proceed with the normal missing-prefix path.
    """

    if (
        _load_referenced_decision_catalog(
            source,
            rule,
            metrics=metrics,
            max_new_samples=max_new_samples,
            missing_ok=True,
        )
        is not None
    ):
        return
    if identity is None:
        return
    generation = _load_referenced_complete_generation(
        identity,
        rule,
        metrics=metrics,
    )
    if generation is None:
        return
    generation.generation.lease.close()
    raise ValueError(
        "Complete filter generation has no persisted sample_id lineage; "
        "publish a DecisionView catalog before source-free mapping."
    )


def _read_decision_catalog(
    path: Path,
    expected_contract: Mapping[str, Any],
) -> _DecisionCatalog:
    value = read_json(path)
    if not isinstance(value, Mapping):
        raise TypeError("Decision catalog must be a mapping.")
    if set(value) != {"schema_version", "contract", "entries"}:
        raise ValueError("Decision catalog fields do not match schema v1.")
    if value["schema_version"] != _DECISION_CATALOG_SCHEMA_VERSION:
        raise ValueError("Unsupported decision catalog schema_version.")
    contract = value["contract"]
    if not isinstance(contract, Mapping) or dict(contract) != dict(expected_contract):
        raise ValueError("Decision catalog contract does not match this decision view.")
    raw_entries = value["entries"]
    if not isinstance(raw_entries, list):
        raise TypeError("Decision catalog entries must be a list.")
    entries: list[_DecisionCatalogEntry] = []
    start = 0
    segment_ids: set[str] = set()
    for revision, raw in enumerate(raw_entries):
        entry = _decision_catalog_entry(raw, revision=revision, start=start)
        if entry.segment_id in segment_ids:
            raise ValueError("Decision catalog segment ids must be unique.")
        segment_ids.add(entry.segment_id)
        entries.append(entry)
        start = entry.stop
    return _DecisionCatalog(path, dict(contract), tuple(entries))


@lru_cache(maxsize=_MAX_PARSED_DECISION_CATALOGS)
def _parse_decision_catalog(
    path: str,
    fingerprint: StatFingerprint,
    expected_contract_json: str,
) -> _DecisionCatalog:
    """Decode one immutable catalog snapshot keyed by its file fingerprint."""

    del fingerprint  # The key invalidates the parsed snapshot on replacement.
    expected_contract = json.loads(expected_contract_json)
    if not isinstance(expected_contract, Mapping):
        raise TypeError("Decision catalog contract must be a mapping.")
    return _read_decision_catalog(Path(path), expected_contract)


def _decision_catalog_entry(
    value: object,
    *,
    revision: int,
    start: int,
) -> _DecisionCatalogEntry:
    if not isinstance(value, Mapping) or set(value) != {
        "revision",
        "segment_id",
        "start",
        "sample_count",
        "identity_key",
        "rule_key",
        "generation",
        "counts",
    }:
        raise ValueError("Decision catalog entry fields are invalid.")
    stored_revision = _catalog_integer(value["revision"], "revision", minimum=0)
    stored_start = _catalog_integer(value["start"], "start", minimum=0)
    sample_count = _catalog_integer(
        value["sample_count"],
        "sample_count",
        minimum=1,
    )
    if stored_revision != revision or stored_start != start:
        raise ValueError("Decision catalog entries must form a dense prefix.")
    segment_id = _catalog_string(value["segment_id"], "segment_id")
    identity_key = _catalog_digest(value["identity_key"], "identity_key", length=16)
    rule_key = _catalog_digest(value["rule_key"], "rule_key", length=16)
    generation = _catalog_digest(value["generation"], "generation", length=32)
    raw_counts = value["counts"]
    if not isinstance(raw_counts, Mapping):
        raise TypeError("Decision catalog counts must be a mapping.")
    counts: list[tuple[str, int]] = []
    for label, count in raw_counts.items():
        if not isinstance(label, str) or not label:
            raise ValueError("Decision catalog labels must be non-empty strings.")
        counts.append((label, _catalog_integer(count, f"count {label!r}", minimum=0)))
    if sum(count for _label, count in counts) != sample_count:
        raise ValueError("Decision catalog counts must cover every segment sample.")
    return _DecisionCatalogEntry(
        revision=revision,
        segment_id=segment_id,
        start=start,
        sample_count=sample_count,
        identity_key=identity_key,
        rule_key=rule_key,
        generation=generation,
        counts=tuple(sorted(counts)),
    )


def _decision_contract(
    dataset: MapStyleABC,
    rule: _Rule,
    *,
    input_id: str | None,
    metrics: bool,
    max_new_samples: int,
    source: Mapping[str, str | None] | None = None,
) -> dict[str, Any]:
    return _decision_contract_from_source(
        (_decision_source(dataset, input_id=input_id) if source is None else source),
        rule,
        metrics=metrics,
        max_new_samples=max_new_samples,
    )


def _decision_contract_from_source(
    source: Mapping[str, str | None],
    rule: _Rule,
    *,
    metrics: bool,
    max_new_samples: int,
) -> dict[str, Any]:
    return {
        "source": dict(source),
        "rule": rule_identity(
            rule.name,
            rule.rule_id,
            rule.version,
            rule.content_id,
            rule.oom_reject_limit,
        ),
        "rule_key": rule_cache_key(
            rule.name,
            rule.rule_id,
            rule.version,
            rule.content_id,
            rule.oom_reject_limit,
        ),
        "metrics": metrics,
        "max_new_samples": max_new_samples,
    }


def _decision_catalog_from_source(
    source: Mapping[str, str | None],
    rule: _Rule,
    *,
    metrics: bool,
    max_new_samples: int,
    entries: Sequence[_DecisionCatalogEntry],
) -> _DecisionCatalog:
    contract = _decision_contract_from_source(
        source,
        rule,
        metrics=metrics,
        max_new_samples=max_new_samples,
    )
    payload = json.dumps(
        contract,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    key = hashlib.sha256(payload).hexdigest()[:24]
    path = anydataset_home() / "cache" / "decisions" / key / _DECISION_CATALOG_FILENAME
    return _DecisionCatalog(path, contract, tuple(entries))


def _decision_source(
    dataset: MapStyleABC,
    *,
    input_id: str | None,
) -> dict[str, str | None]:
    catalog_identity = getattr(dataset, "segment_catalog_id", None)
    value = catalog_identity() if callable(catalog_identity) else None
    source_type = f"{type(dataset).__module__}.{type(dataset).__qualname__}"
    if value is not None:
        source_type = "segment-catalog"
    if value is None:
        value = input_id
    if value is None:
        universe_identity = getattr(dataset, "universe_id", None)
        value = universe_identity() if callable(universe_identity) else None
    if value is None:
        value = _dataset_segment_id(dataset, input_id=input_id)
    if not isinstance(value, str) or not value:
        raise ValueError("decision catalog identity must be non-empty.")
    return {
        "type": source_type,
        "catalog_id": value,
        "input_id": input_id,
    }


def _catalog_entry(
    segment: DatasetSegment,
    generation_path: Path,
    counts: Mapping[str, int],
) -> _DecisionCatalogEntry:
    path = Path(generation_path)
    if path.parent.name != "generations":
        raise ValueError("decision generation path is not a filter generation.")
    generation = _catalog_digest(path.name, "generation", length=32)
    rule_root = path.parent.parent
    identity_root = rule_root.parent
    normalized: list[tuple[str, int]] = []
    for label, count in counts.items():
        if not isinstance(label, str) or not label:
            raise ValueError("decision labels must be non-empty strings.")
        normalized.append(
            (label, _catalog_integer(count, f"count {label!r}", minimum=0))
        )
    if sum(count for _label, count in normalized) != segment.sample_count:
        raise ValueError("filter partition counts do not cover the decision segment.")
    return _DecisionCatalogEntry(
        revision=-1,
        segment_id=segment.segment_id,
        start=segment.start,
        sample_count=segment.sample_count,
        identity_key=_catalog_digest(identity_root.name, "identity_key", length=16),
        rule_key=_catalog_digest(rule_root.name, "rule_key", length=16),
        generation=generation,
        counts=tuple(sorted(normalized)),
    )


def _segment_sample_ids(segment: DatasetSegment) -> tuple[str, ...]:
    """Resolve and validate the stable IDs owned by one decision segment."""

    dataset = segment.dataset
    if not isinstance(dataset, SampleIdentity):
        raise TypeError("decision segment dataset must provide sample_id().")
    values = resolve_sample_ids(
        dataset,
        tuple(range(segment.sample_count)),
    )
    if len(set(values)) != len(values):
        raise ValueError("decision segment sample_ids must be unique.")
    return values


def _decision_lineage_path(
    catalog: _DecisionCatalog,
    entry: _DecisionCatalogEntry,
    payload: Mapping[str, Any],
) -> Path:
    prefix = _decision_lineage_prefix(catalog, entry)
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:32]
    return prefix.parent / f"{prefix.name}{digest}.json"


def _decision_lineage_prefix(
    catalog: _DecisionCatalog,
    entry: _DecisionCatalogEntry,
) -> Path:
    encoded = json.dumps(
        {
            "revision": entry.revision,
            "segment_id": entry.segment_id,
            "start": entry.start,
            "sample_count": entry.sample_count,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:32]
    return (
        catalog.path.parent
        / _DECISION_LINEAGE_DIRNAME
        / f"{entry.revision:08d}-{digest}-"
    )


def _lineage_payload(
    entry: _DecisionCatalogEntry,
    sample_ids: Sequence[str],
) -> dict[str, Any]:
    values = tuple(sample_ids)
    if len(values) != entry.sample_count:
        raise ValueError(
            "decision lineage sample count does not match its catalog entry."
        )
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError("decision lineage sample_ids must be non-empty strings.")
    if len(set(values)) != len(values):
        raise ValueError("decision lineage sample_ids must be unique.")
    return {
        "schema_version": _DECISION_LINEAGE_SCHEMA_VERSION,
        "revision": entry.revision,
        "segment_id": entry.segment_id,
        "start": entry.start,
        "sample_count": entry.sample_count,
        "sample_ids": list(values),
    }


def _ensure_decision_lineage(
    catalog: _DecisionCatalog,
    entry: _DecisionCatalogEntry,
    sample_ids: Sequence[str],
    *,
    sidecars: MutableMapping[int, list[Path]] | None = None,
    allow_scan: bool = False,
) -> None:
    """Create or verify one immutable lineage sidecar without touching payloads."""

    expected = _lineage_payload(entry, sample_ids)
    path = _decision_lineage_path(catalog, entry, expected)
    existing = _decision_lineage_paths(
        catalog, entry, sidecars=sidecars, allow_scan=allow_scan
    )
    conflicts = tuple(item for item in existing if item != path)
    if conflicts:
        raise ValueError("Decision lineage sidecar conflicts with its catalog entry.")
    if path.is_file():
        actual = read_json(path)
        if actual != expected:
            raise ValueError(
                "Decision lineage sidecar conflicts with its catalog entry."
            )
        if sidecars is not None and path not in sidecars.get(entry.revision, ()):
            sidecars.setdefault(entry.revision, []).append(path)
        _write_decision_lineage_ref(catalog, entry, path)
        return
    make_directory(path.parent, parents=True, exist_ok=True)
    write_json(path, expected, default_mode=0o666)
    _write_decision_lineage_ref(catalog, entry, path)
    if sidecars is not None and path not in sidecars.get(entry.revision, ()):
        sidecars.setdefault(entry.revision, []).append(path)


def _read_decision_lineage(
    catalog: _DecisionCatalog,
    entry: _DecisionCatalogEntry,
    *,
    allow_scan: bool = False,
) -> tuple[str, ...]:
    """Read one published segment's stable IDs for source-free joins."""

    if type(allow_scan) is not bool:
        raise TypeError("decision lineage allow_scan must be a boolean.")
    paths = _decision_lineage_paths(
        catalog,
        entry,
        sidecars=None,
        allow_scan=allow_scan,
    )
    if not paths:
        raise ValueError(
            "Decision catalog entry has no sample lineage sidecar; "
            "republish the decision prefix before using a source-free read."
        )
    if len(paths) != 1:
        raise ValueError("Decision catalog entry has conflicting lineage sidecars.")
    path = paths[0]
    value = read_json(path)
    if not isinstance(value, Mapping):
        raise TypeError("Decision lineage sidecar must be a mapping.")
    expected = {
        "schema_version",
        "revision",
        "segment_id",
        "start",
        "sample_count",
        "sample_ids",
    }
    if set(value) != expected:
        raise ValueError("Decision lineage sidecar fields are invalid.")
    if value["schema_version"] != _DECISION_LINEAGE_SCHEMA_VERSION:
        raise ValueError("Unsupported decision lineage schema_version.")
    if (
        value["revision"] != entry.revision
        or value["segment_id"] != entry.segment_id
        or value["start"] != entry.start
        or value["sample_count"] != entry.sample_count
    ):
        raise ValueError("Decision lineage sidecar does not match its catalog entry.")
    raw_ids = value["sample_ids"]
    if not isinstance(raw_ids, list):
        raise TypeError("Decision lineage sample_ids must be a list.")
    values = tuple(raw_ids)
    expected = _lineage_payload(entry, values)
    if path != _decision_lineage_path(catalog, entry, expected):
        raise ValueError("Decision lineage sidecar content digest does not match.")
    return values


def _decision_lineage_exists(
    catalog: _DecisionCatalog,
    entry: _DecisionCatalogEntry,
    *,
    sidecars: Mapping[int, Sequence[Path]] | None = None,
) -> bool:
    paths = _decision_lineage_paths(catalog, entry, sidecars=sidecars)
    if len(paths) > 1:
        raise ValueError("Decision catalog entry has conflicting lineage sidecars.")
    return bool(paths)


def _decision_lineage_paths(
    catalog: _DecisionCatalog,
    entry: _DecisionCatalogEntry,
    *,
    sidecars: Mapping[int, Sequence[Path]] | None,
    allow_scan: bool = False,
) -> tuple[Path, ...]:
    if type(allow_scan) is not bool:
        raise TypeError("decision lineage allow_scan must be a boolean.")
    prefix = _decision_lineage_prefix(catalog, entry)
    if sidecars is None:
        referenced = _read_decision_lineage_ref(catalog, entry)
        if referenced is not None:
            return (referenced,)
        if not allow_scan:
            return _bounded_decision_lineage_paths(prefix)
        return tuple(sorted(prefix.parent.glob(f"{prefix.name}*.json")))
    return tuple(
        path
        for path in sidecars.get(entry.revision, ())
        if path.name.startswith(prefix.name)
    )


def _decision_lineage_ref_path(
    catalog: _DecisionCatalog,
    entry: _DecisionCatalogEntry,
) -> Path:
    prefix = _decision_lineage_prefix(catalog, entry)
    return prefix.parent / f"{prefix.name}ref"


def _read_decision_lineage_ref(
    catalog: _DecisionCatalog,
    entry: _DecisionCatalogEntry,
) -> Path | None:
    path = _decision_lineage_ref_path(catalog, entry)
    if not path.is_file():
        return None
    value = read_json(path)
    if not isinstance(value, Mapping):
        raise TypeError("Decision lineage ref must be a mapping.")
    if set(value) != {"schema_version", "filename"}:
        raise ValueError("Decision lineage ref fields are invalid.")
    if value["schema_version"] != _DECISION_LINEAGE_REF_SCHEMA_VERSION:
        raise ValueError("Unsupported decision lineage ref schema_version.")
    filename = value["filename"]
    prefix = _decision_lineage_prefix(catalog, entry)
    if (
        not isinstance(filename, str)
        or not filename
        or Path(filename).name != filename
        or not filename.startswith(prefix.name)
        or not filename.endswith(".json")
    ):
        raise ValueError("Decision lineage ref filename is invalid.")
    target = path.parent / filename
    return target if target.is_file() else None


def _write_decision_lineage_ref(
    catalog: _DecisionCatalog,
    entry: _DecisionCatalogEntry,
    target: Path,
) -> None:
    ref = _decision_lineage_ref_path(catalog, entry)
    write_json(
        ref,
        {
            "schema_version": _DECISION_LINEAGE_REF_SCHEMA_VERSION,
            "filename": target.name,
        },
        default_mode=0o666,
    )


def _bounded_decision_lineage_paths(prefix: Path) -> tuple[Path, ...]:
    """Find a legacy sidecar without allowing an unbounded directory walk."""

    parent = prefix.parent
    if not parent.is_dir():
        return ()
    matches: list[Path] = []
    scanned = 0
    try:
        entries = os.scandir(parent)
    except FileNotFoundError:
        return ()
    with entries:
        for item in entries:
            scanned += 1
            if scanned > _MAX_DECISION_LINEAGE_SAMPLES:
                raise RuntimeError(
                    "decision lineage sidecar lookup exceeded the bounded "
                    "directory budget; pass allow_scan=True."
                )
            name = item.name
            if name.startswith(prefix.name) and name.endswith(".json"):
                matches.append(parent / name)
    return tuple(sorted(matches))


def _decision_lineage_sidecars(
    catalog: _DecisionCatalog,
    *,
    allow_scan: bool = False,
) -> dict[int, tuple[Path, ...]]:
    """Index published lineage files once by catalog revision.

    The normal path follows one ref per catalog entry.  A full directory scan
    is reserved for maintenance and explicit historical validation.
    """

    if type(allow_scan) is not bool:
        raise TypeError("decision lineage allow_scan must be a boolean.")

    directory = catalog.path.parent / _DECISION_LINEAGE_DIRNAME
    if not directory.is_dir():
        return {}
    if not allow_scan:
        grouped: dict[int, tuple[Path, ...]] = {}
        for entry in catalog.entries:
            path = _read_decision_lineage_ref(catalog, entry)
            if path is not None:
                grouped[entry.revision] = (path,)
        return grouped
    try:
        stat = directory.stat()
    except FileNotFoundError:
        return {}
    return _scan_decision_lineage_sidecars(
        directory,
        (
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            len(catalog.entries),
        ),
    )


@lru_cache(maxsize=4)
def _scan_decision_lineage_sidecars(
    directory: Path,
    signature: tuple[int, int, int, int],
) -> dict[int, tuple[Path, ...]]:
    """Scan one immutable directory snapshot; the signature invalidates it."""

    grouped: dict[int, list[Path]] = {}
    for path in directory.glob("*.json"):
        try:
            revision = int(path.name.split("-", 1)[0])
        except (ValueError, IndexError):
            continue
        grouped.setdefault(revision, []).append(path)
    return {revision: tuple(sorted(paths)) for revision, paths in grouped.items()}


def _validate_decision_lineage_prefix(
    catalog: _DecisionCatalog,
    entries: Sequence[_DecisionCatalogEntry],
    segments: Sequence[DatasetSegment],
    *,
    stored_lineages: Sequence[Sequence[str]] | None = None,
    max_samples: int | None = None,
    allow_scan: bool = False,
) -> None:
    if len(entries) > len(segments):
        raise ValueError("Decision lineage exceeds the source segment prefix.")
    if type(allow_scan) is not bool:
        raise TypeError("decision lineage allow_scan must be a boolean.")
    if max_samples is not None:
        if type(max_samples) is not int or max_samples <= 0:
            raise ValueError("decision lineage max_samples must be positive.")
        bounded_entries: list[_DecisionCatalogEntry] = []
        bounded_segments: list[DatasetSegment] = []
        samples = 0
        for entry, segment in zip(entries, segments):
            if entry.sample_count > max_samples:
                break
            if samples and samples + entry.sample_count > max_samples:
                break
            bounded_entries.append(entry)
            bounded_segments.append(segment)
            samples += entry.sample_count
        entries = tuple(bounded_entries)
        segments = tuple(bounded_segments)
        if stored_lineages is not None:
            stored_lineages = tuple(stored_lineages[: len(entries)])
    if stored_lineages is not None and len(stored_lineages) != len(entries):
        raise ValueError("Decision lineage snapshot does not match catalog entries.")
    seen: set[str] = set()
    for index, (entry, segment) in enumerate(zip(entries, segments)):
        stored = (
            (
                _read_decision_lineage(catalog, entry, allow_scan=True)
                if allow_scan
                else _read_decision_lineage(catalog, entry)
            )
            if stored_lineages is None
            else stored_lineages[index]
        )
        current = _segment_sample_ids(segment)
        for offset, (stored_id, current_id) in enumerate(zip(stored, current)):
            source_position = entry.start + offset
            if stored_id in seen:
                raise ValueError(
                    f"duplicate decision sample_id {stored_id!r} across catalog entries."
                )
            if stored_id != current_id:
                raise ValueError(
                    "Decision sample lineage changed at source position "
                    f"{source_position}: catalog sample_id={stored_id!r}, "
                    f"current sample_id={current_id!r}."
                )
            seen.add(stored_id)


def _backfill_decision_lineages(
    catalog: _DecisionCatalog,
    lineages: Iterable[tuple[_DecisionCatalogEntry, Sequence[str]]],
    *,
    permissions: WritePermissions | None = None,
    allow_scan: bool = False,
) -> None:
    """Backfill several missing immutable sidecars from one directory snapshot."""

    iterator = iter(lineages)
    try:
        first = next(iterator)
    except StopIteration:
        return
    pending = chain((first,), iterator)
    if type(allow_scan) is not bool:
        raise TypeError("decision lineage allow_scan must be a boolean.")
    root = catalog.path.parent
    with (
        use_permissions(permissions),
        FileLock(
            root / _DECISION_CATALOG_LOCK_FILENAME,
            wait_timeout=_CATALOG_LOCK_TIMEOUT,
            poll_interval=_CATALOG_LOCK_POLL,
        ),
    ):
        _scan_decision_lineage_sidecars.cache_clear()
        sidecars = {
            revision: list(paths)
            for revision, paths in _decision_lineage_sidecars(
                catalog,
                allow_scan=allow_scan,
            ).items()
        }
        try:
            for entry, sample_ids in pending:
                if _decision_lineage_exists(catalog, entry, sidecars=sidecars):
                    continue
                with use_permissions(permissions):
                    _ensure_decision_lineage(
                        catalog,
                        entry,
                        sample_ids,
                        sidecars=sidecars,
                    )
        finally:
            _scan_decision_lineage_sidecars.cache_clear()


def _publish_decision_entry(
    catalog: _DecisionCatalog,
    entry: _DecisionCatalogEntry,
    *,
    sample_ids: Sequence[str],
    lineage: _DecisionLineageIndex,
    permissions: WritePermissions | None = None,
    allow_scan: bool = False,
) -> _DecisionCatalog:
    if type(allow_scan) is not bool:
        raise TypeError("decision allow_scan must be a boolean.")
    root = catalog.path.parent
    with (
        use_permissions(permissions),
        FileLock(
            root / _DECISION_CATALOG_LOCK_FILENAME,
            wait_timeout=_CATALOG_LOCK_TIMEOUT,
            poll_interval=_CATALOG_LOCK_POLL,
        ),
    ):
        if catalog.path.is_file():
            current = _read_decision_catalog(catalog.path, catalog.contract)
        else:
            current = _DecisionCatalog(catalog.path, catalog.contract, ())
        _sync_lineage_for_publish(lineage, current, allow_scan=allow_scan)
        covered = _covered_samples(current.entries)
        if entry.start < covered:
            existing = next(
                (item for item in current.entries if item.start == entry.start),
                None,
            )
            if existing is not None and existing == _DecisionCatalogEntry(
                revision=existing.revision,
                segment_id=entry.segment_id,
                start=entry.start,
                sample_count=entry.sample_count,
                identity_key=entry.identity_key,
                rule_key=entry.rule_key,
                generation=entry.generation,
                counts=entry.counts,
            ):
                with use_permissions(permissions):
                    _ensure_decision_lineage(
                        catalog, existing, sample_ids, allow_scan=allow_scan
                    )
                return current
            raise ValueError("Decision catalog publication conflicts with its prefix.")
        if entry.start != covered:
            raise ValueError(
                "Decision catalog publication is not the next dense segment."
            )
        lineage.validate_append(sample_ids)
        published = _DecisionCatalogEntry(
            revision=len(current.entries),
            segment_id=entry.segment_id,
            start=entry.start,
            sample_count=entry.sample_count,
            identity_key=entry.identity_key,
            rule_key=entry.rule_key,
            generation=entry.generation,
            counts=entry.counts,
        )
        with use_permissions(permissions):
            _ensure_decision_lineage(
                catalog, published, sample_ids, allow_scan=allow_scan
            )
        retain_filter_generation(
            _generation_path(published),
            permissions=permissions,
        )
        updated = _DecisionCatalog(
            current.path,
            current.contract,
            current.entries + (published,),
        )
        with use_permissions(permissions):
            make_directory(root, parents=True, exist_ok=True)
            write_json(
                updated.path,
                _decision_catalog_dict(updated),
                default_mode=0o666,
            )
        _sync_lineage_for_publish(
            lineage,
            updated,
            allow_scan=allow_scan,
            allow_append=True,
        )
        return updated


def _sync_lineage_for_publish(
    lineage: _DecisionLineageIndex,
    catalog: _DecisionCatalog,
    *,
    allow_scan: bool,
    allow_append: bool = False,
) -> None:
    """Synchronize publication state without an implicit historical scan."""

    if (
        not allow_scan
        and _covered_samples(catalog.entries) > _MAX_DECISION_LINEAGE_SAMPLES
    ):
        # A warm index can append the newly published suffix without opening
        # historical sidecars. A cold process must fail before publishing.
        warm_prefix = lineage.path == catalog.path and (
            _bounded_lineage_prefix_matches(catalog.entries, lineage.entries)
            if allow_append
            else (
                len(catalog.entries) == len(lineage.entries)
                and _bounded_lineage_prefix_matches(
                    catalog.entries,
                    lineage.entries,
                )
            )
        )
        if not warm_prefix:
            raise RuntimeError(
                "publishing decisions requires reading historical sample_id "
                "lineage; pass allow_scan=True or use a warm producer."
            )
    lineage.sync(catalog, allow_scan=allow_scan)


def _bounded_lineage_prefix_matches(
    current: Sequence[_DecisionCatalogEntry],
    previous: Sequence[_DecisionCatalogEntry],
) -> bool:
    """Check an append-only catalog prefix without copying its history.

    v1 catalogs do not carry a hash chain.  Boundary checks are therefore the
    strongest constant-time validation available here; full interior
    validation remains the explicit ``allow_scan=True`` maintenance path.
    """

    previous_count = len(previous)
    if len(current) < previous_count:
        return False
    if previous_count == 0:
        return True
    return (
        current[0] == previous[0]
        and current[previous_count - 1] == previous[previous_count - 1]
    )


def _decision_catalog_dict(catalog: _DecisionCatalog) -> dict[str, Any]:
    return {
        "schema_version": _DECISION_CATALOG_SCHEMA_VERSION,
        "contract": dict(catalog.contract),
        "entries": [
            {
                "revision": entry.revision,
                "segment_id": entry.segment_id,
                "start": entry.start,
                "sample_count": entry.sample_count,
                "identity_key": entry.identity_key,
                "rule_key": entry.rule_key,
                "generation": entry.generation,
                "counts": dict(entry.counts),
            }
            for entry in catalog.entries
        ],
    }


def _generation_path(entry: _DecisionCatalogEntry) -> Path:
    return (
        anydataset_home()
        / "cache"
        / "filters"
        / entry.identity_key
        / entry.rule_key
        / "generations"
        / entry.generation
    )


def _partition_counts(path: Path) -> dict[str, int]:
    return {label: len(indices) for label, indices in read_partitions(path).items()}


def _validate_catalog_prefix(
    entries: Sequence[_DecisionCatalogEntry],
    segments: Sequence[DatasetSegment],
    *,
    rule: _Rule,
    input_id: str | None,
    max_samples: int | None = None,
) -> None:
    if max_samples is not None and (type(max_samples) is not int or max_samples <= 0):
        raise ValueError("decision catalog max_samples must be positive.")
    if len(entries) > len(segments):
        raise ValueError("Decision catalog exceeds the source segment prefix.")
    validated_samples = 0
    for entry, segment in zip(entries, segments):
        if max_samples is not None:
            if entry.sample_count > max_samples:
                break
            if (
                validated_samples
                and validated_samples + entry.sample_count > max_samples
            ):
                break
        identity = filter_identity(
            segment.dataset,
            input_id=_segment_input_id(input_id, segment),
        )
        if (
            entry.segment_id != segment.segment_id
            or entry.start != segment.start
            or entry.sample_count != segment.sample_count
            or entry.identity_key != filter_identity_key(identity)
            or entry.rule_key
            != rule_cache_key(
                rule.name,
                rule.rule_id,
                rule.version,
                rule.content_id,
                rule.oom_reject_limit,
            )
        ):
            raise ValueError("Decision catalog prefix changed between reads.")
        validated_samples += entry.sample_count


def _validate_referenced_catalog(
    entries: Sequence[_DecisionCatalogEntry],
    rule: _Rule,
    *,
    metrics: bool,
    max_new_samples: int,
    max_samples: int | None = None,
) -> None:
    """Validate committed generations without consulting source rows or length."""

    if max_samples is not None and (type(max_samples) is not int or max_samples <= 0):
        raise ValueError("referenced catalog max_samples must be positive.")

    expected_rule_key = rule_cache_key(
        rule.name,
        rule.rule_id,
        rule.version,
        rule.content_id,
        rule.oom_reject_limit,
    )
    validated_samples = 0
    for entry in entries:
        if max_samples is not None:
            if entry.sample_count > max_samples:
                break
            if (
                validated_samples
                and validated_samples + entry.sample_count > max_samples
            ):
                break
        if entry.rule_key != expected_rule_key:
            raise ValueError("Decision catalog rule key does not match.")
        if entry.sample_count > max_new_samples:
            raise ValueError("Decision catalog entry exceeds max_new_samples.")
        generation = lease_filter_generation(_generation_path(entry))
        try:
            actual = read_json(generation.path / "rule.json")
            if not isinstance(actual, Mapping):
                raise ValueError(
                    "Decision generation is not ready: rule metadata is invalid."
                )
            base = actual.get("base")
            if not isinstance(base, Mapping):
                raise ValueError(
                    "Decision generation is not ready: base metadata is invalid."
                )
            identity = base.get("identity")
            if not isinstance(identity, Mapping):
                raise ValueError(
                    "Decision generation is not ready: identity metadata is invalid."
                )
            if (
                base.get("identity_id") != entry.identity_key
                or filter_identity_key(identity) != entry.identity_key
            ):
                raise ValueError(
                    "Decision generation identity does not match its catalog."
                )
            expected = metadata(identity, entry.sample_count, rule)
            reason = not_ready_reason(
                generation.path,
                expected,
                metrics=metrics,
            )
            if reason is not None:
                raise ValueError("Decision generation is not ready: " + reason)
            manifest = load_partition_manifest(generation.path / "partitions.json")
            counts = tuple(
                sorted(
                    (partition.label, partition.count)
                    for partition in manifest.partitions
                )
            )
            if counts != entry.counts:
                raise ValueError(
                    "Decision catalog label counts do not match its generation."
                )
        finally:
            generation.lease.close()
        validated_samples += entry.sample_count


def _covered_samples(entries: Sequence[_DecisionCatalogEntry]) -> int:
    return 0 if not entries else entries[-1].stop


def _catalog_integer(value: object, name: str, *, minimum: int) -> int:
    if type(value) is not int:
        raise TypeError(f"Decision catalog {name} must be an integer.")
    if value < minimum:
        raise ValueError(f"Decision catalog {name} must be at least {minimum}.")
    return value


def _catalog_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"Decision catalog {name} must be a non-empty string.")
    return value


def _catalog_digest(value: object, name: str, *, length: int) -> str:
    output = _catalog_string(value, name)
    if len(output) != length or any(
        character not in "0123456789abcdef" for character in output
    ):
        raise ValueError(f"Decision catalog {name} is invalid.")
    return output


def _position(index: int, length: int) -> int:
    position = operator.index(index)
    if position < 0:
        position += length
    if position < 0 or position >= length:
        raise IndexError("decision selection index out of range")
    return position
