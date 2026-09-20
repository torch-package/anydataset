"""Public production and reading orchestration for filter decisions."""

from __future__ import annotations

import re

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from types import MappingProxyType
from typing import cast

from .._io.locking import FileLease, writer_active
from .._runtime.producer import start_producer
from .._runtime.devices import Devices
from .._io.permissions import use_permissions, validate_permissions
from ..dataset.abc import LiveMapStyleABC, MapStyleABC
from ..dataset.universe import DatasetUniverse
from ..dataset.view import (
    Selection,
    SelectionView,
    _LiveSelectionView,
    live_selection,
)
from ..runtime import ProducerHandle, Runtime
from ..permissions import WritePermissions
from ..types import Spec
from ..dataset._segment import DatasetSegment
from ._catalog import (
    _DecisionCatalog,
    _DecisionCatalogEntry,
    _DecisionLineageIndex,
    _MAX_DECISION_LINEAGE_SAMPLES,
    _backfill_decision_lineages,
    _bounded_lineage_prefix_matches,
    _catalog_entry,
    _covered_samples,
    _decision_catalog,
    _decision_lineage_exists,
    _decision_lineage_sidecars,
    _generation_path,
    _load_decision_catalog,
    _reject_legacy_referenced_generation,
    _partition_counts,
    _publish_decision_entry,
    _read_decision_lineage,
    _ready_generation,
    _segment_input_id,
    _segment_sample_ids,
    _segments,
    _source_is_sealed,
    _validate_catalog_prefix,
    _validate_decision_lineage_prefix,
)
from ._selection import (
    _DecisionSelection,
    _LiveDecisionSelection,
    _ReferencedDecisionSelection,
)
from ._rule import normalized_labels, selection_id
from .cache.generations import lease_filter_generation
from .cache.storage import read_metrics
from .runtime.execution import FilterExecutionSession, apply_filter
from .types import DecisionRecord, FilterLabel, JsonValue, _Rule


_DEFAULT_RUNTIME = Runtime()
_MAX_LINEAGE_VALIDATION_SAMPLES = _MAX_DECISION_LINEAGE_SAMPLES


@dataclass(frozen=True)
class DecisionStatus:
    """Published decision coverage and an advisory writer-lock observation."""

    total_samples: int
    completed_samples: int
    counts: Mapping[str, int]
    sealed: bool = False
    writer_active: bool = False

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        """Preserve the immutable counts mapping across producer processes."""

        return (
            _restore_decision_status,
            (
                self.total_samples,
                self.completed_samples,
                dict(self.counts),
                self.sealed,
                self.writer_active,
            ),
        )


@dataclass(frozen=True)
class DecisionSource:
    """Stable identity shared by decision production and source-free readers."""

    type: str
    catalog_id: str
    spec: Spec | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        for name, value in (("type", self.type), ("catalog_id", self.catalog_id)):
            if not isinstance(value, str) or not value:
                raise ValueError(f"decision source {name} must be a non-empty string.")
        if self.spec is not None:
            if not isinstance(self.spec, Spec):
                raise TypeError("decision source spec must be a Spec or None.")
            if self.spec.id != self.catalog_id:
                raise ValueError("decision source spec id must match its catalog_id.")

    @classmethod
    def dataset(
        cls,
        dataset_type: type[MapStyleABC],
        *,
        catalog_id: str,
        spec: Spec | None = None,
    ) -> DecisionSource:
        if not isinstance(dataset_type, type) or not issubclass(
            dataset_type,
            MapStyleABC,
        ):
            raise TypeError("decision dataset_type must be a map-style dataset type.")
        return cls(
            type=f"{dataset_type.__module__}.{dataset_type.__qualname__}",
            catalog_id=catalog_id,
            spec=spec,
        )

    @classmethod
    def segment_catalog(cls, catalog_id: str) -> DecisionSource:
        """Describe decisions produced from one materialized segment catalog."""

        return cls(type="segment-catalog", catalog_id=catalog_id)

    def contract(self, *, input_id: str | None) -> dict[str, str | None]:
        return {
            "type": self.type,
            "catalog_id": self.catalog_id,
            "input_id": input_id,
        }

    def complete_generation_identity(self) -> dict[str, object] | None:
        """Return the standard physical filter identity when fully described."""

        if self.spec is None:
            return None
        return {
            "kind": "physical",
            "type": self.type,
            "spec_id": self.spec.id,
            "spec": self.spec.to_dict(),
        }


@dataclass
class DecisionView:
    """One filter rule bound to a complete one-to-one sample universe."""

    rule: _Rule
    dataset_factory: Callable[[], MapStyleABC]
    labels: tuple[str, ...] = ("accept",)
    input_id: str | None = None
    metrics: bool = False
    max_new_samples: int = 100_000
    permissions: WritePermissions | None = None
    source: DecisionSource | None = None
    allow_positional_sample_ids: bool = False
    _session: FilterExecutionSession = field(init=False, repr=False, compare=False)
    _lineage: _DecisionLineageIndex = field(
        init=False,
        repr=False,
        compare=False,
        default_factory=_DecisionLineageIndex,
    )
    _catalog_snapshot: _DecisionCatalog | None = field(
        init=False,
        repr=False,
        compare=False,
        default=None,
    )
    _catalog_signature: tuple[int, int, int] | None = field(
        init=False,
        repr=False,
        compare=False,
        default=None,
    )
    _status_entries: tuple[_DecisionCatalogEntry, ...] | None = field(
        init=False,
        repr=False,
        compare=False,
        default=None,
    )
    _status_total_samples: int | None = field(
        init=False,
        repr=False,
        compare=False,
        default=None,
    )
    _status_snapshot: DecisionStatus | None = field(
        init=False,
        repr=False,
        compare=False,
        default=None,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.rule, _Rule):
            raise TypeError("rule must be a FilterRule.")
        if not callable(self.dataset_factory):
            raise TypeError("dataset_factory must be callable.")
        if not isinstance(self.labels, tuple) or not self.labels:
            raise ValueError("decision labels must be a non-empty tuple.")
        if any(not isinstance(label, str) or not label for label in self.labels):
            raise ValueError("decision labels must contain non-empty strings.")
        if self.input_id is not None and (
            not isinstance(self.input_id, str) or not self.input_id
        ):
            raise ValueError("input_id must be non-empty or None.")
        if type(self.metrics) is not bool:
            raise TypeError("metrics must be a boolean.")
        if self.rule.oom_reject_limit is not None and not self.metrics:
            raise ValueError(
                "OOM rejection requires metrics=True for decision auditing."
            )
        if isinstance(self.max_new_samples, bool) or not isinstance(
            self.max_new_samples,
            int,
        ):
            raise TypeError("max_new_samples must be an integer.")
        if self.max_new_samples <= 0:
            raise ValueError("max_new_samples must be positive.")
        if self.source is not None and not isinstance(self.source, DecisionSource):
            raise TypeError("source must be a DecisionSource or None.")
        if type(self.allow_positional_sample_ids) is not bool:
            raise TypeError("allow_positional_sample_ids must be a boolean.")
        self.permissions = validate_permissions(self.permissions)
        self._session = FilterExecutionSession(self.rule)

    def select(self, *labels: FilterLabel) -> DecisionView:
        """Return another terminal-label selection over the same decisions."""

        return DecisionView(
            rule=self.rule,
            dataset_factory=self.dataset_factory,
            labels=normalized_labels(labels),
            input_id=self.input_id,
            metrics=self.metrics,
            max_new_samples=self.max_new_samples,
            permissions=self.permissions,
            source=self.source,
            allow_positional_sample_ids=self.allow_positional_sample_ids,
        )

    @property
    def selection_id(self) -> str:
        """Stable selected-input identity for a downstream materializer."""

        if self.input_id is None:
            raise ValueError(
                "DecisionView.selection_id requires the filter binding input_id."
            )
        return selection_id(
            self.rule.name,
            self.rule.rule_id,
            self.rule.version,
            self.rule.content_id,
            input_id=self.input_id,
            labels=self.labels,
            oom_reject_limit=self.rule.oom_reject_limit,
        )

    def _catalog_source(self) -> Mapping[str, str | None] | None:
        if self.source is None:
            return None
        return self.source.contract(input_id=self.input_id)

    def _load_catalog(self, universe: MapStyleABC) -> _DecisionCatalog | None:
        """Reuse an unchanged catalog file across status/produce polls."""

        cached = self._catalog_snapshot
        if cached is not None:
            expected = _decision_catalog(
                universe,
                self.rule,
                input_id=self.input_id,
                metrics=self.metrics,
                max_new_samples=self.max_new_samples,
                entries=(),
                source=self._catalog_source(),
            )
            if cached.path != expected.path or cached.contract != expected.contract:
                cached = None
            else:
                try:
                    stat = cached.path.stat()
                except FileNotFoundError:
                    cached = None
                else:
                    signature = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
                    if signature == self._catalog_signature:
                        return cached
        catalog = _load_decision_catalog(
            universe,
            self.rule,
            input_id=self.input_id,
            metrics=self.metrics,
            max_new_samples=self.max_new_samples,
            missing_ok=True,
            source=self._catalog_source(),
        )
        self._catalog_snapshot = catalog
        if catalog is None:
            self._catalog_signature = None
        else:
            try:
                stat = catalog.path.stat()
            except FileNotFoundError:
                self._catalog_signature = None
            else:
                self._catalog_signature = (
                    stat.st_ino,
                    stat.st_size,
                    stat.st_mtime_ns,
                )
        return catalog

    def status(self, *, allow_scan: bool = False) -> DecisionStatus:
        """Inspect published decisions without running the rule.

        Lineage integrity validation is bounded by default.  Use
        ``allow_scan=True`` for complete historical validation.
        """

        if type(allow_scan) is not bool:
            raise TypeError("decision allow_scan must be a boolean.")

        source, universe = _source(self.dataset_factory())
        try:
            _reject_unprepared_anydataset(
                universe,
                "DecisionView.status",
                allow_scan=allow_scan,
            )
            segments = _segments(
                universe,
                input_id=self.input_id,
                max_new_samples=self.max_new_samples,
                allow_scan=allow_scan,
            )
            catalog = self._load_catalog(universe)
            if catalog is None:
                self._lineage.clear()
            entries = () if catalog is None else catalog.entries
            _validate_catalog_prefix(
                entries,
                segments,
                rule=self.rule,
                input_id=self.input_id,
                max_samples=(None if allow_scan else _MAX_LINEAGE_VALIDATION_SAMPLES),
            )
            if catalog is not None:
                reuse_lineage = self._lineage.path == catalog.path and len(
                    self._lineage.entries
                ) >= len(entries)
                if allow_scan or reuse_lineage:
                    synced = self._lineage.sync(catalog, allow_scan=allow_scan)
                    lineage_entries = entries[synced.previous_count :]
                    lineage_segments = segments[synced.previous_count :]
                    stored_lineages = synced.lineages
                else:
                    lineage_entries = entries
                    lineage_segments = segments
                    stored_lineages = None
                _validate_decision_lineage_prefix(
                    catalog,
                    lineage_entries,
                    lineage_segments,
                    stored_lineages=stored_lineages,
                    max_samples=(
                        None if allow_scan else _MAX_LINEAGE_VALIDATION_SAMPLES
                    ),
                    allow_scan=allow_scan,
                )
            total_samples = len(universe)
            if (
                self._status_snapshot is not None
                and self._status_entries is entries
                and self._status_total_samples == total_samples
            ):
                return self._observed_status(self._status_snapshot, universe, catalog)
            status = _decision_status(total_samples, entries)
            self._status_entries = entries
            self._status_total_samples = total_samples
            self._status_snapshot = status
            return self._observed_status(status, universe, catalog)
        finally:
            _close(source)

    def _observed_status(
        self,
        status: DecisionStatus,
        universe: MapStyleABC,
        catalog: _DecisionCatalog | None,
    ) -> DecisionStatus:
        if catalog is None:
            catalog = _decision_catalog(
                universe,
                self.rule,
                input_id=self.input_id,
                metrics=self.metrics,
                max_new_samples=self.max_new_samples,
                entries=(),
                source=self._catalog_source(),
            )
        return replace(
            status,
            sealed=_source_is_sealed(universe)
            and status.completed_samples == status.total_samples,
            writer_active=writer_active(catalog.path.parent / ".producer.lock"),
        )

    def produce(
        self,
        *,
        device: Devices = "auto",
        batch_size: int = 1,
        num_workers: int = 2,
        prefetch_factor: int | None = 4,
        commit_samples: int = 100_000,
        max_shard_samples: int | None = 1_000_000,
        write_workers: int = 1,
        write_prefetch: int | None = None,
        worker_timeout: float | None = None,
        runtime: Runtime = _DEFAULT_RUNTIME,
        allow_scan: bool = False,
    ) -> DecisionStatus:
        """Publish at most the next missing committed decision window.

        Historical lineage repair and duplicate validation are bounded by
        default. Pass ``allow_scan=True`` for complete historical validation.
        """

        if type(allow_scan) is not bool:
            raise TypeError("decision allow_scan must be a boolean.")

        with use_permissions(self.permissions):
            return self._produce(
                device=device,
                batch_size=batch_size,
                num_workers=num_workers,
                prefetch_factor=prefetch_factor,
                commit_samples=commit_samples,
                max_shard_samples=max_shard_samples,
                write_workers=write_workers,
                write_prefetch=write_prefetch,
                worker_timeout=worker_timeout,
                runtime=runtime,
                allow_scan=allow_scan,
            )

    def start(
        self,
        *,
        device: Devices = "auto",
        batch_size: int = 1,
        num_workers: int = 2,
        prefetch_factor: int | None = 4,
        commit_samples: int = 100_000,
        max_shard_samples: int | None = 1_000_000,
        write_workers: int = 1,
        write_prefetch: int | None = None,
        worker_timeout: float | None = None,
        runtime: Runtime = _DEFAULT_RUNTIME,
        allow_scan: bool = False,
    ) -> ProducerHandle[DecisionStatus]:
        """Start one bounded decision publication in a background process."""

        return start_producer(
            partial(
                self.produce,
                device=device,
                batch_size=batch_size,
                num_workers=num_workers,
                prefetch_factor=prefetch_factor,
                commit_samples=commit_samples,
                max_shard_samples=max_shard_samples,
                write_workers=write_workers,
                write_prefetch=write_prefetch,
                worker_timeout=worker_timeout,
                runtime=runtime,
                allow_scan=allow_scan,
            ),
            start_method=runtime.process_start_method,
            label="filter",
        )

    def _produce(
        self,
        *,
        device: Devices,
        batch_size: int,
        num_workers: int,
        prefetch_factor: int | None,
        commit_samples: int,
        max_shard_samples: int | None,
        write_workers: int,
        write_prefetch: int | None,
        worker_timeout: float | None,
        runtime: Runtime,
        allow_scan: bool,
    ) -> DecisionStatus:

        source, universe = _source(self.dataset_factory())
        lease: FileLease | None = None
        try:
            universe.refresh()
            address = _decision_catalog(
                universe,
                self.rule,
                input_id=self.input_id,
                metrics=self.metrics,
                max_new_samples=self.max_new_samples,
                entries=(),
                source=self._catalog_source(),
            )
            lease = FileLease(
                address.path.parent / ".producer.lock",
                mode="exclusive",
                permissions=self.permissions,
            ).acquire()
            segments = _segments(
                universe,
                input_id=self.input_id,
                max_new_samples=self.max_new_samples,
                allow_scan=allow_scan,
                # Production is an explicit/background operation and owns
                # source preparation. Keep this separate from ``allow_scan``:
                # preparing a source must not silently authorize unbounded
                # historical lineage validation.
                allow_prepare=True,
            )
            _require_stable_segment_identity(
                segments,
                allow_positional=self.allow_positional_sample_ids,
            )
            catalog = self._load_catalog(universe)
            if catalog is None:
                self._lineage.clear()
                catalog = _decision_catalog(
                    universe,
                    self.rule,
                    input_id=self.input_id,
                    metrics=self.metrics,
                    max_new_samples=self.max_new_samples,
                    entries=(),
                    source=self._catalog_source(),
                )
            entries = catalog.entries
            _validate_catalog_prefix(
                entries,
                segments,
                rule=self.rule,
                input_id=self.input_id,
                max_samples=(None if allow_scan else _MAX_LINEAGE_VALIDATION_SAMPLES),
            )
            history_samples = _covered_samples(entries)
            lineage_warm = (
                self._lineage.path == catalog.path
                and len(self._lineage.entries) <= len(entries)
                and bool(self._lineage.entries)
                and _bounded_lineage_prefix_matches(
                    entries,
                    self._lineage.entries,
                )
            )
            if not allow_scan and history_samples > _MAX_LINEAGE_VALIDATION_SAMPLES:
                if not lineage_warm:
                    raise RuntimeError(
                        "decision production would read historical sample_id "
                        "lineage; pass allow_scan=True or reuse a warm producer."
                    )
            else:
                lineage_sidecars = _decision_lineage_sidecars(
                    catalog,
                    allow_scan=allow_scan,
                )
                missing_lineages = (
                    (
                        entry,
                        _assert_durable_sample_ids(
                            segments[index],
                            _segment_sample_ids(segments[index]),
                            allow_positional=self.allow_positional_sample_ids,
                        ),
                    )
                    for index, entry in enumerate(entries)
                    if not _decision_lineage_exists(
                        catalog,
                        entry,
                        sidecars=lineage_sidecars,
                    )
                )
                _backfill_decision_lineages(
                    catalog,
                    missing_lineages,
                    permissions=self.permissions,
                    allow_scan=allow_scan,
                )
            synced = self._lineage.sync(catalog, allow_scan=allow_scan)
            _validate_decision_lineage_prefix(
                catalog,
                entries[synced.previous_count :],
                segments[synced.previous_count :],
                stored_lineages=synced.lineages,
                max_samples=(None if allow_scan else _MAX_LINEAGE_VALIDATION_SAMPLES),
                allow_scan=allow_scan,
            )
            while len(catalog.entries) < len(segments):
                target = segments[len(catalog.entries)]
                ready = _ready_generation(
                    target,
                    self.rule,
                    input_id=self.input_id,
                    metrics=self.metrics,
                )
                if ready is None:
                    break
                try:
                    entry = _catalog_entry(
                        target,
                        ready.path,
                        _partition_counts(ready.path),
                    )
                finally:
                    ready.lease.close()
                catalog = _publish_decision_entry(
                    catalog,
                    entry,
                    sample_ids=_assert_durable_sample_ids(
                        target,
                        _segment_sample_ids(target),
                        allow_positional=self.allow_positional_sample_ids,
                    ),
                    lineage=self._lineage,
                    permissions=self.permissions,
                    allow_scan=allow_scan,
                )
            if len(catalog.entries) < len(segments):
                target = segments[len(catalog.entries)]
                applied = apply_filter(
                    self._session.rule,
                    input_id=_segment_input_id(self.input_id, target),
                    metrics=self.metrics,
                    device=device,
                    batch_size=batch_size,
                    num_workers=num_workers,
                    prefetch_factor=prefetch_factor,
                    commit_samples=commit_samples,
                    max_shard_samples=max_shard_samples,
                    write_workers=write_workers,
                    write_prefetch=write_prefetch,
                    worker_timeout=worker_timeout,
                    runtime=runtime,
                    rebuild=False,
                    dataset_factory=_OpenedDatasetFactory(target.dataset),
                    allow_logical=True,
                    permissions=self.permissions,
                )
                try:
                    entry = _catalog_entry(
                        target,
                        applied.generation.path,
                        {
                            label: len(indexes)
                            for label, indexes in applied.partitions.items()
                        },
                    )
                    catalog = _publish_decision_entry(
                        catalog,
                        entry,
                        sample_ids=_assert_durable_sample_ids(
                            target,
                            _segment_sample_ids(target),
                            allow_positional=self.allow_positional_sample_ids,
                        ),
                        lineage=self._lineage,
                        permissions=self.permissions,
                        allow_scan=allow_scan,
                    )
                finally:
                    applied.generation.lease.close()
            return replace(
                _decision_status(len(universe), catalog.entries),
                sealed=_source_is_sealed(universe)
                and _covered_samples(catalog.entries) == len(universe),
            )
        finally:
            if lease is not None:
                lease.close()
            _close(source)

    def iter_metrics(self, *, allow_scan: bool = False) -> Iterator[DecisionRecord]:
        """Iterate published metric records in universe order.

        The default reader is bounded by the lineage sample budget. Complete
        metric iteration requires the explicit ``allow_scan=True`` opt-in.
        """

        if not self.metrics:
            raise ValueError("decision metrics were not enabled for this view.")
        if type(allow_scan) is not bool:
            raise TypeError("decision allow_scan must be a boolean.")
        return self._iter_metrics(allow_scan=allow_scan)

    def _iter_metrics(self, *, allow_scan: bool) -> Iterator[DecisionRecord]:
        source, dataset = _source(self.dataset_factory())
        try:
            _reject_unprepared_anydataset(
                dataset,
                "DecisionView.iter_metrics",
                allow_scan=allow_scan,
            )
            segments = _segments(
                dataset,
                input_id=self.input_id,
                max_new_samples=self.max_new_samples,
                allow_scan=allow_scan,
            )
            catalog = _load_decision_catalog(
                dataset,
                self.rule,
                input_id=self.input_id,
                metrics=True,
                max_new_samples=self.max_new_samples,
                missing_ok=True,
                source=self._catalog_source(),
            )
            if catalog is None:
                self._lineage.clear()
            entries = () if catalog is None else catalog.entries
            _validate_catalog_prefix(
                entries,
                segments,
                rule=self.rule,
                input_id=self.input_id,
                max_samples=(None if allow_scan else _MAX_LINEAGE_VALIDATION_SAMPLES),
            )
            if catalog is not None:
                reuse_lineage = self._lineage.path == catalog.path and len(
                    self._lineage.entries
                ) >= len(entries)
                if allow_scan or reuse_lineage:
                    synced = self._lineage.sync(catalog, allow_scan=allow_scan)
                    lineage_entries = entries[synced.previous_count :]
                    lineage_segments = segments[synced.previous_count :]
                    stored_lineages = synced.lineages
                else:
                    lineage_entries = entries
                    lineage_segments = segments
                    stored_lineages = None
                _validate_decision_lineage_prefix(
                    catalog,
                    lineage_entries,
                    lineage_segments,
                    stored_lineages=stored_lineages,
                    max_samples=(
                        None if allow_scan else _MAX_LINEAGE_VALIDATION_SAMPLES
                    ),
                    allow_scan=allow_scan,
                )
            emitted = 0
            for entry in entries:
                if catalog is None:
                    raise RuntimeError(
                        "decision catalog disappeared while reading metrics."
                    )
                if not allow_scan and (
                    entry.sample_count > _MAX_LINEAGE_VALIDATION_SAMPLES
                    or (
                        emitted
                        and emitted + entry.sample_count
                        > _MAX_LINEAGE_VALIDATION_SAMPLES
                    )
                ):
                    raise RuntimeError(
                        "iter_metrics() would scan more than the bounded "
                        "decision prefix; pass allow_scan=True."
                    )
                sample_ids = (
                    _read_decision_lineage(catalog, entry, allow_scan=True)
                    if allow_scan
                    else _read_decision_lineage(catalog, entry)
                )
                generation = lease_filter_generation(_generation_path(entry))
                try:
                    count = 0
                    for local_index, row in enumerate(
                        read_metrics(generation.path / "metrics")
                    ):
                        stored_index = row.get("index")
                        if type(stored_index) is not int or stored_index != local_index:
                            raise ValueError(
                                "decision metric rows must form a dense window prefix."
                            )
                        label = row.get("label")
                        if not isinstance(label, str) or not label:
                            raise ValueError(
                                "decision metric labels must be non-empty strings."
                            )
                        metrics = row.get("metrics")
                        if not isinstance(metrics, Mapping):
                            raise TypeError(
                                "decision metric payload must be a mapping."
                            )
                        yield DecisionRecord(
                            sample_id=sample_ids[local_index],
                            label=label,
                            metrics=cast(Mapping[str, JsonValue], metrics),
                        )
                        count += 1
                    if count != entry.sample_count:
                        raise ValueError(
                            "decision metric rows do not cover the catalog window."
                        )
                    emitted += count
                finally:
                    generation.lease.close()
        finally:
            _close(source)

    def open(self, *, allow_scan: bool = False) -> SelectionView:
        """Open the fixed decision prefix using the configured labels.

        The default validates only a bounded lineage prefix before opening.
        Complete historical validation is available with ``allow_scan=True``.
        """

        if type(allow_scan) is not bool:
            raise TypeError("decision allow_scan must be a boolean.")

        source, universe = _source(self.dataset_factory())
        if live_selection(source) is not None:
            _close(source)
            raise TypeError(
                "DecisionView.open() requires a fixed source selection; use "
                "open_live() with a live source."
            )
        try:
            _reject_unprepared_anydataset(
                universe,
                "DecisionView.open",
                allow_scan=allow_scan,
            )
            segments = _segments(
                universe,
                input_id=self.input_id,
                max_new_samples=self.max_new_samples,
                allow_scan=allow_scan,
            )
            catalog = _load_decision_catalog(
                universe,
                self.rule,
                input_id=self.input_id,
                metrics=self.metrics,
                max_new_samples=self.max_new_samples,
                missing_ok=True,
                source=self._catalog_source(),
            )
            if catalog is None:
                self._lineage.clear()
            entries = () if catalog is None else catalog.entries
            _validate_catalog_prefix(
                entries,
                segments,
                rule=self.rule,
                input_id=self.input_id,
                max_samples=(None if allow_scan else _MAX_LINEAGE_VALIDATION_SAMPLES),
            )
            if catalog is not None:
                reuse_lineage = self._lineage.path == catalog.path and len(
                    self._lineage.entries
                ) >= len(entries)
                if allow_scan or reuse_lineage:
                    synced = self._lineage.sync(catalog, allow_scan=allow_scan)
                    lineage_entries = entries[synced.previous_count :]
                    lineage_segments = segments[synced.previous_count :]
                    stored_lineages = synced.lineages
                else:
                    lineage_entries = entries
                    lineage_segments = segments
                    stored_lineages = None
                _validate_decision_lineage_prefix(
                    catalog,
                    lineage_entries,
                    lineage_segments,
                    stored_lineages=stored_lineages,
                    max_samples=(
                        None if allow_scan else _MAX_LINEAGE_VALIDATION_SAMPLES
                    ),
                    allow_scan=allow_scan,
                )
            covered_samples = _covered_samples(entries)
            if segments and covered_samples == 0:
                raise FileNotFoundError(
                    f"No decision prefix is published for filter {self.rule.name!r}."
                )
            decision_universe = (
                source.universe
                if isinstance(source, SelectionView)
                else DatasetUniverse(universe)
            )
            selection = _DecisionSelection(
                universe=decision_universe,
                entries=entries,
                labels=self.labels,
                covered_samples=covered_samples,
            )
            if isinstance(source, SelectionView):
                return source.select(selection, allow_scan=allow_scan)
            return SelectionView(
                selection.universe,
                (selection,),
                allow_scan=allow_scan,
            )
        except BaseException:
            _close(source)
            raise

    def selection(
        self,
        universe: DatasetUniverse,
        *,
        follow: bool,
        timeout: float | None = None,
        poll_interval: float = 0.1,
        allow_scan: bool = False,
    ) -> Selection:
        """Open an optional fixed/live index map over an aligned universe.

        Mapping starts with a bounded sample-id prefix.  ``allow_scan=True``
        explicitly permits the complete source/target scan required for a
        sparse or reordered target without an indexed lookup contract.
        """

        if not isinstance(universe, DatasetUniverse):
            raise TypeError("decision target must be a DatasetUniverse.")
        if type(follow) is not bool:
            raise TypeError("decision follow must be a boolean.")
        if type(allow_scan) is not bool:
            raise TypeError("decision allow_scan must be a boolean.")
        _reject_unprepared_anydataset(
            universe,
            "DecisionView.selection",
            allow_scan=allow_scan,
        )
        if self.source is None:
            raise ValueError(
                "source-free decision mapping requires a stable DecisionSource."
            )
        source = self.source.contract(input_id=self.input_id)
        if not follow:
            _reject_legacy_referenced_generation(
                source,
                self.source.complete_generation_identity(),
                self.rule,
                metrics=self.metrics,
                max_new_samples=self.max_new_samples,
            )
        return _ReferencedDecisionSelection(
            universe=universe,
            source=source,
            rule=self.rule,
            labels=self.labels,
            metrics=self.metrics,
            max_new_samples=self.max_new_samples,
            follow=follow,
            timeout=timeout,
            poll_interval=poll_interval,
            allow_scan=allow_scan,
        )

    def map_selection(
        self,
        universe: DatasetUniverse,
        *,
        follow: bool,
        timeout: float | None = None,
        poll_interval: float = 0.1,
        allow_scan: bool = False,
    ) -> MapStyleABC:
        selection = self.selection(
            universe,
            follow=follow,
            timeout=timeout,
            poll_interval=poll_interval,
            allow_scan=allow_scan,
        )
        if follow:
            return _LiveSelectionView(
                universe,
                (selection,),
                resources=(universe, selection),
                timeout=timeout,
                poll_interval=poll_interval,
            )
        return SelectionView(universe, (selection,), allow_scan=allow_scan)

    def open_live(
        self,
        *,
        timeout: float | None = None,
        poll_interval: float = 0.1,
        allow_scan: bool = False,
    ) -> LiveMapStyleABC:
        """Open a shared live reader over growing decisions and source rows.

        Catalog lineage validation is bounded by default.  Complete historical
        validation is available only with the explicit ``allow_scan`` opt-in.
        """

        return _open_live_view(
            dataset_factory=self.dataset_factory,
            rule=self.rule,
            labels=self.labels,
            input_id=self.input_id,
            metrics=self.metrics,
            max_new_samples=self.max_new_samples,
            catalog_source=self._catalog_source(),
            timeout=timeout,
            poll_interval=poll_interval,
            allow_scan=allow_scan,
        )


@dataclass(frozen=True)
class _OpenedDatasetFactory:
    dataset: MapStyleABC

    def __call__(self) -> MapStyleABC:
        return self.dataset


def _open_live_view(
    *,
    dataset_factory: Callable[[], MapStyleABC],
    rule: _Rule,
    labels: tuple[str, ...],
    input_id: str | None,
    metrics: bool,
    max_new_samples: int,
    catalog_source: Mapping[str, str | None] | None,
    timeout: float | None,
    poll_interval: float,
    allow_scan: bool = False,
) -> LiveMapStyleABC:
    source, decision_input = _source(dataset_factory())
    source_resource: object = source
    decision: _LiveDecisionSelection | None = None
    try:
        _reject_unprepared_anydataset(
            decision_input,
            "DecisionView.open_live",
            allow_scan=allow_scan,
        )
        source_live = live_selection(source)
        if source_live is not None and not isinstance(
            source_live,
            _LiveSelectionView,
        ):
            raise TypeError("live selection reader returned an invalid view.")
        if isinstance(source, SelectionView):
            universe = source.universe
            upstream: tuple[Selection, ...] = (source,)
        elif source_live is not None:
            universe = source_live.universe
            upstream = (source_live,)
        else:
            universe = DatasetUniverse(decision_input)
            upstream = ()
            source_resource = universe
        decision = _LiveDecisionSelection(
            universe=universe,
            decision_input=decision_input,
            rule=rule,
            labels=labels,
            input_id=input_id,
            metrics=metrics,
            max_new_samples=max_new_samples,
            source=catalog_source,
            timeout=timeout,
            poll_interval=poll_interval,
            allow_scan=allow_scan,
        )
        return _LiveSelectionView(
            universe,
            upstream + (decision,),
            resources=(source_resource, decision),
            timeout=timeout,
            poll_interval=poll_interval,
        )
    except BaseException:
        _close(decision)
        _close(source_resource)
        raise


def _source(dataset: object) -> tuple[MapStyleABC, MapStyleABC]:
    if isinstance(dataset, SelectionView):
        return dataset, dataset.universe.dataset
    selected = live_selection(dataset)
    if selected is not None:
        if not isinstance(selected, _LiveSelectionView):
            raise TypeError("live selection reader returned an invalid view.")
        if not isinstance(dataset, MapStyleABC):
            raise TypeError("live selection readers must be map-style datasets.")
        return dataset, selected.universe.dataset
    if not isinstance(dataset, MapStyleABC):
        raise TypeError("decision inputs require a map-style dataset.")
    return dataset, dataset


_POSITIONAL_SAMPLE_ID_PATTERNS = (
    # ``AnyDataset`` positional fallback: spec ids are 16 hex characters.
    # Both anchors matter: without ``\A`` a native id ending in the
    # positional shape would be rejected as a suffix match.
    re.compile(r"\Aspec:[0-9a-f]{16}:[0-9]+\Z"),
    # Audit-wrapper positional fallback.
    re.compile(r"\Aindex:[0-9]+\Z"),
)


def _assert_durable_sample_ids(
    segment: DatasetSegment,
    ids: Sequence[str],
    *,
    allow_positional: bool,
) -> tuple[str, ...]:
    """Refuse positional fallback IDs at the durable lineage write boundary.

    Delegating wrappers can report stable identity while forwarding a
    positional base, so the persisted values themselves are the authoritative
    check.
    """

    values = tuple(ids)
    if not allow_positional and any(
        pattern.search(value) is not None
        for value in values
        for pattern in _POSITIONAL_SAMPLE_ID_PATTERNS
    ):
        raise RuntimeError(
            "durable decision production requires stable sample identity; "
            f"segment {segment.segment_id!r} resolved positional fallback "
            "sample ids that silently misalign when the physical source "
            "reorders, inserts, or deletes rows. Bind a source with native "
            "sample_id(), or pass allow_positional_sample_ids=True."
        )
    return values


def _require_stable_segment_identity(
    segments: Sequence[DatasetSegment],
    *,
    allow_positional: bool,
) -> None:
    """Refuse durable lineage over positional fallback identity by default."""

    if allow_positional:
        return
    for segment in segments:
        if not segment.dataset.sample_identity_stable:
            raise RuntimeError(
                "durable decision production requires stable sample identity; "
                f"segment {segment.segment_id!r} only provides positional "
                "spec:<id>:<position> keys that silently misalign when the "
                "physical source reorders, inserts, or deletes rows. Bind a "
                "source with native sample_id(), or pass "
                "allow_positional_sample_ids=True."
            )


def _decision_status(
    total_samples: int,
    entries: Sequence[_DecisionCatalogEntry],
) -> DecisionStatus:
    counts: dict[str, int] = {}
    for entry in entries:
        for label, count in entry.counts:
            counts[label] = counts.get(label, 0) + count
    completed_samples = _covered_samples(entries)
    if sum(counts.values()) != completed_samples:
        raise ValueError("decision counts do not match published coverage.")
    return DecisionStatus(
        total_samples=total_samples,
        completed_samples=completed_samples,
        counts=MappingProxyType(dict(sorted(counts.items()))),
    )


def _restore_decision_status(
    total_samples: int,
    completed_samples: int,
    counts: Mapping[str, int],
    sealed: bool = False,
    writer_active: bool = False,
) -> DecisionStatus:
    return DecisionStatus(
        total_samples=total_samples,
        completed_samples=completed_samples,
        counts=MappingProxyType(dict(counts)),
        sealed=sealed,
        writer_active=writer_active,
    )


def _close(dataset: object) -> None:
    close = getattr(dataset, "close", None)
    if callable(close):
        close()


def _reject_unprepared_anydataset(
    dataset: object,
    operation: str,
    *,
    allow_scan: bool,
) -> None:
    """Fail before a foreground reader can implicitly prepare its source."""

    from ..dataset._guards import require_prepared

    require_prepared(dataset, operation, allow_scan=allow_scan)


__all__ = ["DecisionStatus", "DecisionView"]
