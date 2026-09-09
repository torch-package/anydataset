from __future__ import annotations

import os
import sys
import time
import warnings
from bisect import bisect_left
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import islice
from pathlib import Path
from threading import Lock, Thread
from types import TracebackType
from typing import Any, Literal, Optional, cast

from torch.utils.data import DataLoader

from ..._runtime.devices import Devices, resolve_devices
from ..._runtime.logging import run_logs_dir, write_info, write_report, write_warning
from ..._runtime.parallel import (
    ProcessHandle,
    can_select_indexes,
    cost_aware_sample_index_loader,
    cuda_worker_visibility,
    free_port,
    isolated_worker_device,
    iter_shard,
    multiprocessing_context,
    restore_environment,
    resolve_setup_sample_count,
    sample_index_loader,
    selected_index_prefix,
    SourceIndexSampler,
    set_single_worker_environment,
    set_torch_device,
    validate_process_parent,
    validate_process_value,
)
from ..._runtime.performance import (
    BatchCostStats,
    PeriodicPerformanceReporter,
    PipelineWorkerStats,
    aggregate_worker_summaries,
    rate,
    wait_warnings,
)
from ..._runtime.progress import (
    Progress,
    ProgressDashboard,
    watch_workers,
    write_progress_message,
)
from ..._runtime.resume import (
    CompactIndexes,
    dataset_sample_count,
    indexes_complete,
    log_resume_summary,
    missing_indexes,
)
from ..._validation import (
    non_negative_int,
    optional_positive_int,
    positive_int,
)
from ..._io.locking import FileLock
from ..._io.permissions import (
    permissions_value,
    use_permissions,
    validate_permissions,
)
from ...dataset.abc import LiveMapStyleABC, MapStyleABC
from ...dataset.batching import CostBatching
from ...dataset.coverage import CoverageCoordinator, CoverageLease
from ...dataset.universe import DatasetUniverse
from ...dataset.view import SelectionView, _LiveSelectionView, live_selection
from ...runtime import Runtime
from ...permissions import WritePermissions
from ...types._sample import combine as combine_samples
from ...types._sample import select as select_sample
from ...types.item import (
    Modality,
    Role,
    Sample,
    Schema,
    View,
)
from .._identity import (
    materialized_catalog_id,
    materialized_identity_error,
    materialized_identity_mismatches,
    normalize_identity_ignore_keys,
)
from ...view import BatchSampleProvider, Provider, SampleProvider
from .batch import (
    sample_index_batches,
    validate_batch_outputs,
    with_batch_modality_provider,
    with_batch_view_provider,
    with_resilient_batch_provider,
)
from ..config import DEFAULT_MAX_SHARD_BYTES, DEFAULT_MAX_SHARD_SAMPLES
from .._identity import materialized_universe_id
from .fragments import (
    FragmentBatchConfig,
    FragmentBatchWriter,
    FragmentOutputSink,
    ProgressSink,
)
from .identity import (
    callable_id,
    metadata_digest,
    metadata_value,
    optional_semantic_id,
)
from .resume import (
    cleanup_materializer_resume_dir,
    materializer_fragments_dir,
    materializer_lock_path,
    prepare_materializer_resume_dir,
    stored_resume_metadata,
)
from .segments import (
    SegmentPublisher,
    load_catalog,
    open_live_segmented_dataset,
    open_segmented_dataset,
    producer_lock_path,
)
from .worker import FragmentComplete, WorkerConfig, materialize_worker
from .modality import with_modality_provider
from .types import (
    BatchModalityProviderLike,
    BatchViewProviderLike,
    MaterializerProvider,
    ModalityProviderLike,
    output_modality,
)
from .view import with_view_provider
from ..part.commit import (
    commit_store_fragments,
    commit_store_parts,
    compact_completed_fragment_indexes,
)
from ..part.sample_write import inherited_sample_id, sample_id, sample_id_prefix
from ..payload.integrity import IntegrityLevel
from ..writer import DatasetWriter

DatasetFactory = Callable[[], Any]
ProviderFactory = Callable[[str], MaterializerProvider]
InputIdFactory = Callable[[Any], str]
_MaterializerMode = Literal["view", "modality", "sample"]


@dataclass(frozen=True)
class _WorkerDatasetFactory:
    """Reopen and align one DataLoader worker source to the parent prefix."""

    factory: DatasetFactory
    sample_count: int

    def __call__(self) -> Any:
        dataset: Any | None = None
        try:
            dataset = _materialization_input(self.factory())
            _wait_for_materialization_prefix(dataset, self.sample_count)
            return dataset
        except BaseException:
            _close_resources_quietly(dataset)
            raise


_PROGRESS_STAGES = ("reader", "provider", "writer")
_COMMIT_PROGRESS_STAGES = (
    "scan",
    "validate",
    "merge-runs",
    "merge-samples",
    "merge-views",
    "publish-payloads",
)
DEFAULT_FRAGMENT_SAMPLES = 1024
MIN_FRAGMENT_SAMPLES_WARNING = 1000


def _default_materialization_cost_batching() -> CostBatching:
    return CostBatching(ordered=True)


def _include_catalog_prefix(
    completed: CompactIndexes,
    *,
    committed: int,
    expected: int,
) -> CompactIndexes:
    """Treat the catalog's durable prefix as completed resume coverage."""

    if committed < 0 or committed > expected:
        raise ValueError(
            "Materialization catalog sample count exceeds the current source "
            "sample count."
        )
    if completed.expected != expected:
        raise ValueError(
            "Completed indexes expected sample count does not match the current "
            "source sample count."
        )
    if committed == 0 or len(completed) == expected:
        return completed
    # A compact resume snapshot may represent its leading coverage as a
    # virtual prefix.  The catalog is authoritative for every index below
    # ``committed``; retain that fact as another virtual prefix instead of
    # allocating ``range(committed)``.  Only the explicit suffix can affect
    # coverage beyond the catalog watermark.
    if completed.prefix_stop >= committed:
        return completed
    suffix_start = bisect_left(completed._indexes, committed)
    return CompactIndexes.with_prefix(
        expected,
        committed,
        completed._indexes[suffix_start:],
    )


def _parallel_fragment_samples(fragment_samples: int, worker_count: int) -> int:
    """Keep the configured fragment threshold for every device worker."""

    del worker_count
    return fragment_samples


def _run_work_units(value: object, elapsed: float) -> dict[str, object]:
    if not isinstance(value, Mapping):
        return {}
    result: dict[str, object] = {}
    for name, raw in value.items():
        if not isinstance(name, str) or not isinstance(raw, Mapping):
            continue
        total = raw.get("sum")
        if not isinstance(total, (int, float)) or isinstance(total, bool):
            continue
        fields = dict(raw)
        fields["wall_clock_units_per_second"] = rate(total, elapsed)
        result[name] = fields
    return result


@dataclass(frozen=True)
class MaterializationStatus:
    """Sample coverage visible to a materialization caller."""

    output_dir: Path
    expected_samples: int | None
    completed_samples: int
    sealed: bool = False

    @property
    def pending_samples(self) -> int | None:
        if self.expected_samples is None:
            return None
        return self.expected_samples - self.completed_samples

    def to_dict(self) -> dict[str, str | int | bool | None]:
        """Return the stable JSON-compatible status representation."""

        return {
            "output_dir": str(self.output_dir),
            "expected_samples": self.expected_samples,
            "completed_samples": self.completed_samples,
            "pending_samples": self.pending_samples,
            "sealed": self.sealed,
        }


@dataclass
class ViewMaterializer:
    output_dir: str | Path
    split: str | None = None
    max_shard_samples: int = DEFAULT_MAX_SHARD_SAMPLES
    max_shard_bytes: int | None = DEFAULT_MAX_SHARD_BYTES
    batch_size: int = 1
    costs: Sequence[int] | Callable[[Any], int] | None = None
    cost_name: str = "cost"
    max_batch_memory: int | None = None
    cost_batching: CostBatching = field(
        default_factory=_default_materialization_cost_batching
    )
    work_metrics: Mapping[str, Callable[[Any], int | float]] = field(
        default_factory=dict
    )
    fragment_samples: int | None = None
    num_workers: int = 0
    prefetch_factor: int | None = None
    write_workers: int = 1
    write_prefetch: int | None = None
    runtime: Runtime = field(default_factory=Runtime)
    keep_schema: Schema | None = None
    input_id: str | None = None
    input_id_factory: InputIdFactory | None = field(default=None, repr=False)
    provider_id: str | None = None
    output: View | None = None
    schema: Schema | None = None
    staging_dir: str | Path | None = None
    dataset_id: str | None = None
    permissions: WritePermissions | None = None
    cache_permissions: WritePermissions | None = None
    identity_ignore_keys: Collection[str] = ()
    # Keep the generic materializer order-preserving; workflows with a stable
    # random plan (for example machine translation) opt in at their boundary.
    shuffle: bool = False
    seed: int = 0
    payload_integrity_level: IntegrityLevel = "full"

    def __post_init__(self) -> None:
        self.max_shard_samples = positive_int(
            "max_shard_samples",
            self.max_shard_samples,
        )
        self.max_shard_bytes = optional_positive_int(
            "max_shard_bytes",
            self.max_shard_bytes,
        )
        self.batch_size = positive_int("batch_size", self.batch_size)
        if not isinstance(self.cost_name, str) or not self.cost_name.strip():
            raise ValueError("cost_name must be a non-empty string.")
        if self.costs is not None and not callable(self.costs):
            if isinstance(self.costs, (str, bytes, bytearray)) or not isinstance(
                self.costs,
                Sequence,
            ):
                raise TypeError("costs must be a sequence, callable, or None.")
            # Keep the caller's indexed sequence lazy.  Materializers resolve
            # the source length at write time and the cost-aware loader then
            # validates the sequence length before reading any values.  An
            # eager tuple snapshot here would expand compact inputs such as
            # ``range`` (or invoke a custom Sequence iterator) before that
            # bounded validation, doubling resident memory or hanging on a
            # hostile sequence.  The public contract already requires a
            # Sequence, so indexed reads remain deterministic at the planner
            # boundary without retaining a second full copy.
        self.max_batch_memory = optional_positive_int(
            "max_batch_memory",
            self.max_batch_memory,
        )
        if self.costs is not None and self.max_batch_memory is None:
            raise ValueError("max_batch_memory is required when costs are configured.")
        if not isinstance(self.cost_batching, CostBatching):
            raise TypeError("cost_batching must be CostBatching.")
        if self.max_batch_memory is not None and self.cost_batching.drop_oversized:
            raise ValueError(
                "materializers require drop_oversized=False because every "
                "input index must produce a committed output sample."
            )
        if not isinstance(self.work_metrics, Mapping):
            raise TypeError("work_metrics must be a mapping.")
        for name, metric in self.work_metrics.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("work metric names must be non-empty strings.")
            if not callable(metric):
                raise TypeError("work metrics must be callable.")
        self.work_metrics = dict(self.work_metrics)
        if type(self.shuffle) is not bool:
            raise TypeError("shuffle must be a boolean.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer.")
        if self.payload_integrity_level not in {"fast", "normal", "full"}:
            raise ValueError(
                "payload_integrity_level must be 'fast', 'normal', or 'full', "
                f"got {self.payload_integrity_level!r}."
            )
        explicit_fragment_samples = self.fragment_samples is not None
        if self.fragment_samples is None:
            self.fragment_samples = max(self.batch_size, DEFAULT_FRAGMENT_SAMPLES)
        else:
            self.fragment_samples = positive_int(
                "fragment_samples",
                self.fragment_samples,
            )
        if (
            explicit_fragment_samples
            and self.fragment_samples < MIN_FRAGMENT_SAMPLES_WARNING
        ):
            warnings.warn(
                "fragment_samples is below 1000; the resulting materialization "
                "may create many segments and degrade downstream random access. "
                "Increase fragment_samples or pack the output while its producer "
                "lock is free.",
                RuntimeWarning,
                stacklevel=2,
            )
        self.num_workers = non_negative_int("num_workers", self.num_workers)
        self.prefetch_factor = optional_positive_int(
            "prefetch_factor",
            self.prefetch_factor,
        )
        self.write_workers = non_negative_int("write_workers", self.write_workers)
        self.write_prefetch = optional_positive_int(
            "write_prefetch",
            self.write_prefetch,
        )
        self.input_id = optional_semantic_id("input_id", self.input_id)
        if self.input_id_factory is not None and not callable(self.input_id_factory):
            raise TypeError("input_id_factory must be callable or None.")
        if self.input_id is not None and self.input_id_factory is not None:
            raise ValueError("input_id and input_id_factory are mutually exclusive.")
        self.provider_id = optional_semantic_id("provider_id", self.provider_id)
        self.dataset_id = optional_semantic_id("dataset_id", self.dataset_id)
        self.permissions = validate_permissions(self.permissions)
        self.cache_permissions = validate_permissions(self.cache_permissions)
        self.identity_ignore_keys = normalize_identity_ignore_keys(
            self.identity_ignore_keys
        )
        self.staging_dir = _staging_dir(self.output_dir, self.staging_dir)
        self.output, self.schema = _output_contract(self.output, self.schema)

    @property
    def _dataset_id(self) -> str:
        if self.dataset_id is not None:
            return self.dataset_id
        return _dataset_id(self.output_dir)

    @property
    def _provenance(self) -> dict[str, str]:
        return {
            key: value
            for key, value in (
                ("input_id", self.input_id),
                ("provider_id", self.provider_id),
                ("output_id", self._output_id),
            )
            if value is not None
        }

    @property
    def _output_id(self) -> str | None:
        if self.output is None or self.schema is None:
            return None
        digest = metadata_digest(
            {
                "schema_version": 1,
                "output": self.output,
                "schema": self.schema,
            },
            set(),
        )
        return f"view-v1:{digest}"

    def segment_catalog_id(self) -> str | None:
        """Identify this append-only materialization without opening payloads."""

        if self.schema is None:
            return None
        views = _schema_views(self.schema)
        if self.identity_ignore_keys:
            if self.input_id is None and "input_id" not in self.identity_ignore_keys:
                return None
            root = Path(self.output_dir).expanduser()
            from ..paths import dataset_ready_path

            if dataset_ready_path(root).is_file():
                from .._discovery import read_store_manifest

                manifest = read_store_manifest(root, legacy_policy="reject")
                mismatches = materialized_identity_mismatches(
                    expected_dataset_id=self._dataset_id,
                    observed_dataset_id=manifest.dataset_id,
                    expected_split=self.split,
                    observed_split=manifest.split,
                    expected_provenance=self._provenance,
                    observed_provenance=manifest.provenance,
                    ignore_keys=self.identity_ignore_keys,
                )
                if mismatches:
                    raise ValueError(
                        materialized_identity_error("Canonical store", mismatches)
                    )
                return materialized_catalog_id(
                    manifest.dataset_id,
                    manifest.split,
                    manifest.provenance,
                    views,
                )
            catalog = load_catalog(
                root,
                dataset_id=self._dataset_id,
                split=self.split,
                provenance=self._provenance,
                missing_ok=True,
                identity_ignore_keys=self.identity_ignore_keys,
            )
            if catalog is not None:
                return materialized_catalog_id(
                    catalog.dataset_id,
                    catalog.split,
                    catalog.provenance,
                    views,
                )
            return None
        return materialized_catalog_id(
            self._dataset_id,
            self.split,
            self._provenance,
            views,
        )

    def _resolve_input_id(self, dataset: Any) -> None:
        if self.input_id is not None or self.input_id_factory is None:
            return
        self.input_id = optional_semantic_id(
            "input_id_factory output",
            self.input_id_factory(dataset),
        )
        if self.input_id is None:
            raise ValueError("input_id_factory must return a non-empty string.")

    def open(
        self,
        *,
        dataset_factory: DatasetFactory,
        selection_factory: DatasetFactory | None = None,
    ) -> MapStyleABC:
        """Open the fixed materialized prefix visible at this call.

        This consumer path is read-only.  It never constructs a provider,
        acquires a producer lease, or observes catalog updates after opening.
        Reopen it at the next epoch boundary to see a newer prefix.
        """

        return self._open(
            dataset_factory=dataset_factory,
            selection_factory=selection_factory,
            follow=False,
            timeout=None,
            poll_interval=0.1,
        )

    def open_live(
        self,
        *,
        dataset_factory: DatasetFactory | None = None,
        selection_factory: DatasetFactory | None = None,
        timeout: float | None = None,
        poll_interval: float = 0.1,
    ) -> MapStyleABC:
        """Open the growing materialized prefix visible at this call.

        This consumer path is read-only: it never constructs a provider or
        acquires a producer lease. ``len()`` returns the current committed
        length and grows as the producer commits new segments; indexing past
        the committed watermark emits a ``RuntimeWarning`` and blocks until the
        producer commits that position (``timeout`` raises on expiry). A legacy
        ready store is returned as-is (already sealed). ``selection_factory``
        may return a fixed or live selection over the one-to-one source
        universe; it is projected incrementally by stable ``sample_id`` and
        affects only this returned reader, never provider production.
        """

        return self._open(
            dataset_factory=dataset_factory,
            selection_factory=selection_factory,
            follow=True,
            timeout=timeout,
            poll_interval=poll_interval,
        )

    def _open(
        self,
        *,
        dataset_factory: DatasetFactory | None,
        selection_factory: DatasetFactory | None,
        follow: bool,
        timeout: float | None,
        poll_interval: float,
    ) -> MapStyleABC:
        """Open one physical prefix with an optional fixed/live index map."""

        self._validate_online_contract()
        if selection_factory is not None and not callable(selection_factory):
            raise TypeError("selection_factory must be callable or None.")
        dataset: MapStyleABC | None = None
        try:
            if self.input_id is None:
                if dataset_factory is None:
                    raise ValueError(
                        "dataset_factory is required to resolve the materialization "
                        "input_id."
                    )
                self._resolve_ready_input_id(dataset_factory=dataset_factory)
            dataset = self._consumer_dataset(
                follow=follow,
                timeout=timeout,
                poll_interval=poll_interval,
            )
            owned = dataset
            dataset = None
            return _materialization_result(
                owned,
                selection_factory=selection_factory,
                follow=follow,
                timeout=timeout,
                poll_interval=poll_interval,
            )
        except BaseException:
            _close_resources_quietly(dataset)
            raise

    def status(
        self,
        *,
        dataset_factory: DatasetFactory | None = None,
    ) -> MaterializationStatus:
        """Inspect the currently committed consumer prefix without a provider."""

        self._validate_online_contract()
        expected: int | None = None
        source: Any | None = None
        if dataset_factory is not None:
            try:
                source = _materialization_input(dataset_factory())
                _validate_materializable_input(source)
                self._resolve_input_id(_materialization_identity_input(source))
                expected = dataset_sample_count(
                    source,
                    context="materialization status",
                )
            finally:
                _close_resources_quietly(source)
        elif self.input_id is None:
            raise ValueError(
                "materialization status requires an explicit input_id when "
                "dataset_factory is omitted."
            )
        dataset = self._consumer_dataset(
            follow=False,
            timeout=None,
            poll_interval=0.1,
        )
        try:
            count = len(dataset)
            finalized = getattr(dataset, "catalog_sealed", True)
            if type(finalized) is not bool:
                raise TypeError("materialization catalog_sealed must be a boolean.")
            if expected is None and finalized:
                expected = count
            return MaterializationStatus(
                output_dir=Path(self.output_dir).expanduser(),
                expected_samples=expected,
                completed_samples=count,
                sealed=finalized,
            )
        finally:
            _close_resource(dataset)

    def _resolve_ready_input_id(
        self,
        *,
        dataset_factory: DatasetFactory,
    ) -> None:
        if self.input_id is not None:
            return
        source: Any | None = None
        try:
            source = _materialization_input(dataset_factory())
            dataset = source
            _validate_materializable_input(dataset)
            if not can_select_indexes(dataset):
                raise TypeError(
                    "Online materializing views require a map-style source dataset."
                )
            self._resolve_input_id(_materialization_identity_input(dataset))
        except BaseException:
            _close_resources_quietly(source)
            raise
        _close_resource(source)

    def _validate_ready_input_id(self, ready: MapStyleABC) -> None:
        if self.input_id is None:
            raise RuntimeError("ready input identity was not resolved.")
        manifest = cast(Any, ready).manifest
        mismatches = materialized_identity_mismatches(
            expected_dataset_id=manifest.dataset_id,
            observed_dataset_id=manifest.dataset_id,
            expected_split=manifest.split,
            observed_split=manifest.split,
            expected_provenance={**manifest.provenance, "input_id": self.input_id},
            observed_provenance=manifest.provenance,
            ignore_keys=self.identity_ignore_keys,
        )
        if mismatches:
            raise ValueError(materialized_identity_error("Canonical store", mismatches))

    def _validate_online_contract(self) -> None:
        if self._materializer_mode not in {"view", "modality", "sample"}:
            raise TypeError("Unsupported online materializer mode.")
        if self.provider_id is None:
            raise ValueError("Online materialization requires provider_id.")
        if self.output is None or self.schema is None:
            raise ValueError("Online materialization requires output and schema.")
        if self.input_id is None and self.input_id_factory is None:
            raise ValueError(
                "Online materialization requires input_id or input_id_factory."
            )

    def _require_strict_output_identity(self, operation: str) -> None:
        if self.identity_ignore_keys:
            ignored = ", ".join(sorted(self.identity_ignore_keys))
            raise ValueError(
                f"materialization {operation} does not accept identity_ignore_keys; "
                f"configured keys: {ignored}."
            )

    def _ready_dataset(self) -> MapStyleABC | None:
        from ..paths import dataset_ready_path
        from ..reader import StoreDataset, read_store_dataset

        root = Path(self.output_dir).expanduser()
        if not root.exists():
            return None
        if not root.is_dir():
            raise ValueError(f"Canonical store path is not a directory: {root}")
        if not dataset_ready_path(root).is_file():
            if any(root.iterdir()):
                raise ValueError(f"Canonical store exists but is not ready: {root}")
            return None

        dataset: StoreDataset | None = None
        try:
            dataset = read_store_dataset(
                root,
                views=_schema_views(cast(Schema, self.schema)),
                legacy_policy="reject",
                cache_permissions=self.cache_permissions,
            )
            manifest = dataset.manifest
            provenance = manifest.provenance
            mismatches = materialized_identity_mismatches(
                expected_dataset_id=self._dataset_id,
                observed_dataset_id=manifest.dataset_id,
                expected_split=self.split,
                observed_split=manifest.split,
                expected_provenance=self._provenance,
                observed_provenance=provenance,
                ignore_keys=self.identity_ignore_keys,
            )
            if mismatches:
                raise ValueError(
                    materialized_identity_error("Canonical store", mismatches)
                )
            return dataset
        except BaseException:
            if dataset is not None:
                _close_resources_quietly(dataset)
            raise

    def _consumer_dataset(
        self,
        *,
        follow: bool,
        timeout: float | None,
        poll_interval: float,
    ) -> MapStyleABC:
        from ..paths import dataset_ready_path

        root = Path(self.output_dir).expanduser()
        if dataset_ready_path(root).is_file():
            ready = self._ready_dataset()
            if ready is None:
                raise RuntimeError("ready materialization store could not be opened.")
            return ready
        if self.input_id is None:
            raise RuntimeError("materialization input_id was not resolved.")
        schema = self.schema
        if schema is None:
            raise RuntimeError("materialization schema was not resolved.")
        if follow:
            return open_live_segmented_dataset(
                root,
                dataset_id=self._dataset_id,
                split=self.split,
                provenance=self._provenance,
                schema=schema,
                timeout=timeout,
                poll_interval=poll_interval,
                cache_permissions=self.cache_permissions,
                identity_ignore_keys=self.identity_ignore_keys,
            )
        return open_segmented_dataset(
            root,
            dataset_id=self._dataset_id,
            split=self.split,
            provenance=self._provenance,
            schema=schema,
            cache_permissions=self.cache_permissions,
            identity_ignore_keys=self.identity_ignore_keys,
        )

    def produce(
        self,
        *,
        dataset_factory: DatasetFactory,
        provider_factory: ProviderFactory,
        device: Devices = "cpu",
        max_new_samples: int | None = None,
    ) -> MaterializationStatus:
        """Materialize a bounded sample prefix under one producer lease."""

        self._require_strict_output_identity("produce")
        self._validate_online_contract()
        devices = resolve_devices(device)
        if max_new_samples is None:
            max_new_samples = self.fragment_samples
        if max_new_samples is None:
            raise RuntimeError("materializer fragment_samples was not initialized.")
        max_new_samples = positive_int("max_new_samples", max_new_samples)
        if len(devices) > 1 or self.num_workers > 0:
            validate_process_parent(
                context=(
                    f"{type(self).__name__} producer with multiple devices or "
                    "DataLoader workers"
                )
            )
        if len(devices) == 1 and self.runtime.uses_local_device:
            set_torch_device(devices[0])
        with use_permissions(self.permissions):
            with FileLock(producer_lock_path(self.output_dir)):
                return self._produce_locked(
                    dataset_factory=dataset_factory,
                    provider_factory=provider_factory,
                    devices=devices,
                    max_new_samples=max_new_samples,
                )

    def _produce_locked(
        self,
        *,
        dataset_factory: DatasetFactory,
        provider_factory: ProviderFactory,
        devices: tuple[str, ...],
        max_new_samples: int,
    ) -> MaterializationStatus:
        run_started = time.perf_counter()
        worker_summary: Mapping[str, object] | None = None
        worker_fields: Mapping[str, object] | None = None
        dataset: Any | None = None
        provider: MaterializerProvider | None = None
        publisher: SegmentPublisher | None = None
        try:
            if len(devices) > 1:
                validate_process_value(
                    "dataset_factory",
                    dataset_factory,
                    context="multi-device segment production",
                    start_method=self.runtime.process_start_method,
                )
                validate_process_value(
                    "provider_factory",
                    provider_factory,
                    context="multi-device segment production",
                    start_method=self.runtime.process_start_method,
                )
            dataset = _materialization_input(dataset_factory())
            _validate_materializable_input(dataset)
            if not can_select_indexes(dataset):
                raise TypeError("Segment producers require a map-style source dataset.")
            self._resolve_input_id(_materialization_identity_input(dataset))
            expected = dataset_sample_count(dataset, context="segment producer")
            fragments_dir = prepare_materializer_resume_dir(
                self.output_dir,
                self._resume_metadata(
                    dataset,
                    dataset_factory=dataset_factory,
                    provider_factory=provider_factory,
                    expected=expected,
                    use_map_style_loader=True,
                ),
                staging_dir=self.staging_dir,
                allow_input_growth=True,
                allow_output_contents=True,
            )
            schema = self.schema
            if schema is None:
                raise RuntimeError("segment producer schema was not resolved.")
            fragment_samples = self.fragment_samples
            if fragment_samples is None:
                raise RuntimeError("materializer fragment_samples was not initialized.")
            publisher = SegmentPublisher(
                self.output_dir,
                fragments_dir,
                dataset_id=self._dataset_id,
                split=self.split,
                provenance=self._provenance,
                schema=schema,
                max_shard_samples=self.max_shard_samples,
                max_shard_bytes=self.max_shard_bytes,
                # The catalog watermark is durable even when its old staging
                # fragments have already been reclaimed.  Start with an empty
                # snapshot so the constructor can GC that prefix before the
                # remaining staging fragments are compacted below.
                completed=(),
                cache_permissions=self.cache_permissions,
                permissions=self.permissions,
                payload_integrity_level=self.payload_integrity_level,
            )
            committed_before = publisher.sample_count
            completed = compact_completed_fragment_indexes(
                fragments_dir,
                dataset_id=self._dataset_id,
                split=self.split,
                expected=expected,
                validate_lengths=True,
            )
            completed = _include_catalog_prefix(
                completed,
                committed=publisher.sample_count,
                expected=expected,
            )
            publisher.record(completed)
            publisher.publish()
            if publisher.sample_count > committed_before:
                if indexes_complete(completed, expected) and _input_is_sealed(dataset):
                    publisher.seal()
                status = MaterializationStatus(
                    output_dir=Path(self.output_dir).expanduser(),
                    expected_samples=expected,
                    completed_samples=publisher.sample_count,
                    sealed=publisher.catalog.sealed,
                )
                self._log_run_summary(
                    expected=expected,
                    resumed=committed_before,
                    run_samples=status.completed_samples - committed_before,
                    devices=devices,
                    finalize=status.sealed,
                    elapsed=time.perf_counter() - run_started,
                    operation="produce",
                    commit_seconds=publisher.commit_seconds,
                )
                return status
            missing = tuple(
                islice(missing_indexes(completed, expected), max_new_samples)
            )
            if missing:
                log_resume_summary(
                    "materializer",
                    expected=expected,
                    completed_count=len(completed),
                    missing=missing,
                    use_map_style_loader=True,
                )
                if len(devices) == 1:
                    device = devices[0]
                    performance = PipelineWorkerStats(
                        worker=0,
                        operation="provider",
                        operation_name=type(provider_factory).__name__,
                        requested_batch_size=self.batch_size,
                        num_workers=self.num_workers,
                        prefetch_factor=self.prefetch_factor,
                        device=device,
                        batch_cost=self._batch_cost_stats(),
                        work_metrics=self.work_metrics,
                        progress_reporter=PeriodicPerformanceReporter(
                            "materializer",
                            "materializer_performance_progress",
                            worker_id=0,
                            context={
                                "expected_samples": expected,
                                "target_samples": len(missing),
                                "device": device,
                            },
                        ),
                    )
                    if self.runtime.uses_local_device:
                        performance.start_device_memory()
                    worker_status = "complete"
                    error_type: str | None = None
                    try:
                        with ProgressDashboard(
                            desc="produce materialized segments",
                            total=expected,
                            count_stage="writer",
                            initial=len(completed),
                            stages=_PROGRESS_STAGES,
                        ) as progress:
                            setup_started = time.perf_counter()
                            try:
                                provider = provider_factory(device)
                            finally:
                                performance.setup_seconds = (
                                    time.perf_counter() - setup_started
                                )
                            performance.operation_name = type(provider).__name__
                            self._validate_provider_output(provider)
                            if (
                                self.num_workers > 0
                                or self.max_batch_memory is not None
                            ):
                                env = set_single_worker_environment(
                                    device,
                                    device_env="ANYDATASET_MATERIALIZE_DEVICE",
                                )
                                try:
                                    self._write_resumable_loader_batches(
                                        provider,
                                        dataset_factory=dataset_factory,
                                        dataset=dataset,
                                        sample_count=expected,
                                        use_map_style_loader=True,
                                        completed_indexes=completed,
                                        sample_indexes=missing,
                                        fragments_dir=fragments_dir,
                                        expected=expected,
                                        progress=progress,
                                        performance=performance,
                                        on_fragment_complete=publisher.record,
                                    )
                                finally:
                                    restore_environment(env)
                            else:
                                self._write_resumable_indexed_batches(
                                    _missing_sample_batches(
                                        dataset,
                                        missing,
                                        sample_count=expected,
                                        batch_size=self.batch_size,
                                        use_map_style_loader=True,
                                        shuffle=self.shuffle,
                                        seed=self.seed,
                                    ),
                                    provider,
                                    fragments_dir=fragments_dir,
                                    expected=expected,
                                    completed_indexes=completed,
                                    sample_identity=dataset,
                                    progress=progress,
                                    performance=performance,
                                    on_fragment_complete=publisher.record,
                                )
                    except BaseException as exc:
                        worker_status = (
                            "interrupted"
                            if isinstance(exc, (GeneratorExit, KeyboardInterrupt))
                            else "failed"
                        )
                        error_type = type(exc).__name__
                        raise
                    finally:
                        worker_summary = self._log_worker_summary(
                            performance,
                            status=worker_status,
                            error_type=error_type,
                            expected=expected,
                            target=len(missing),
                        )
                    worker_fields = aggregate_worker_summaries(
                        (worker_summary,), operation="provider"
                    )
                else:
                    logs_dir = run_logs_dir()
                    worker_logs_dir = logs_dir / "materializer"
                    logs_dir.mkdir(parents=True, exist_ok=True)
                    worker_fields = self._run_parallel_parts(
                        dataset_factory=dataset_factory,
                        provider_factory=provider_factory,
                        devices=devices,
                        logs_dir=logs_dir,
                        worker_logs_dir=worker_logs_dir,
                        fragments_dir=fragments_dir,
                        expected=expected,
                        use_map_style_loader=True,
                        completed_indexes=completed,
                        completed_count=len(completed),
                        missing_indexes=missing,
                        finalize=False,
                        fragment_samples=_parallel_fragment_samples(
                            fragment_samples,
                            len(devices),
                        ),
                        on_fragment_complete=publisher.record,
                        desc="produce materialized segments",
                    )
            completed = compact_completed_fragment_indexes(
                fragments_dir,
                dataset_id=self._dataset_id,
                split=self.split,
                expected=expected,
            )
            completed = _include_catalog_prefix(
                completed,
                committed=publisher.sample_count,
                expected=expected,
            )
            publisher.record(completed)
            if indexes_complete(completed, expected) and _input_is_sealed(dataset):
                publisher.seal()
            else:
                publisher.publish()
            status = MaterializationStatus(
                output_dir=Path(self.output_dir).expanduser(),
                expected_samples=expected,
                completed_samples=publisher.sample_count,
                sealed=publisher.catalog.sealed,
            )
            self._log_run_summary(
                expected=expected,
                resumed=committed_before,
                run_samples=status.completed_samples - committed_before,
                devices=devices,
                finalize=status.sealed,
                elapsed=time.perf_counter() - run_started,
                worker_fields=worker_fields,
                operation="produce",
                commit_seconds=publisher.commit_seconds,
            )
            return status
        finally:
            active_error = sys.exception() is not None
            try:
                if publisher is not None:
                    publisher.close()
            except BaseException:
                if not active_error:
                    raise
            finally:
                _close_resources_quietly(provider)
                _close_resources_quietly(dataset)

    def write(
        self,
        *,
        dataset_factory: DatasetFactory,
        provider_factory: ProviderFactory,
        devices: Devices = "auto",
        sample_indexes: Sequence[int] | None = None,
        max_new_samples: int | None = None,
        finalize: bool = True,
    ) -> Path | MaterializationStatus:
        self._require_strict_output_identity("write")
        if not isinstance(finalize, bool):
            raise TypeError("finalize must be a boolean.")
        if sample_indexes is not None and max_new_samples is not None:
            raise ValueError(
                "sample_indexes and max_new_samples are mutually exclusive."
            )
        if finalize and (sample_indexes is not None or max_new_samples is not None):
            raise ValueError(
                "sample_indexes and max_new_samples require finalize=False."
            )
        if max_new_samples is not None:
            max_new_samples = positive_int("max_new_samples", max_new_samples)
        resolved = resolve_devices(devices)
        if len(resolved) > 1 or self.num_workers > 0:
            validate_process_parent(
                context=(
                    f"{type(self).__name__} with multiple devices or DataLoader workers"
                )
            )
        with use_permissions(self.permissions):
            with FileLock(materializer_lock_path(self.output_dir)):
                return self._write_resumable(
                    dataset_factory=dataset_factory,
                    provider_factory=provider_factory,
                    devices=resolved,
                    sample_indexes=sample_indexes,
                    max_new_samples=max_new_samples,
                    finalize=finalize,
                )

    def preview(
        self,
        output_dir: str | Path,
        *,
        dataset_factory: DatasetFactory,
        provider_factory: ProviderFactory,
    ) -> Path:
        """Commit the currently completed dense prefix without closing the run."""

        self._require_strict_output_identity("preview")
        target = Path(output_dir).expanduser()
        source = Path(self.output_dir).expanduser()
        if target.resolve() == source.resolve():
            raise ValueError(
                "preview output_dir must differ from materializer output_dir."
            )
        with use_permissions(self.permissions):
            with FileLock(materializer_lock_path(source)):
                return self._preview_locked(
                    target,
                    source,
                    dataset_factory=dataset_factory,
                    provider_factory=provider_factory,
                )

    def _preview_locked(
        self,
        target: Path,
        source: Path,
        *,
        dataset_factory: DatasetFactory,
        provider_factory: ProviderFactory,
    ) -> Path:
        fragments_dir = materializer_fragments_dir(
            source,
            staging_dir=self.staging_dir,
        )
        dataset = _materialization_input(dataset_factory())
        try:
            _validate_materializable_input(dataset)
            self._resolve_input_id(_materialization_identity_input(dataset))
            expected = dataset_sample_count(dataset, context="preview")
            expected_metadata = self._resume_metadata(
                dataset,
                dataset_factory=dataset_factory,
                provider_factory=provider_factory,
                expected=expected,
                use_map_style_loader=can_select_indexes(dataset),
            )
            if stored_resume_metadata(fragments_dir) != expected_metadata:
                raise ValueError(
                    "Segment materializer identity does not match the resume state."
                )
            completed = compact_completed_fragment_indexes(
                fragments_dir,
                dataset_id=self._dataset_id,
                split=self.split,
                expected=expected,
                validate_lengths=True,
            )
            if not completed:
                raise ValueError("No completed materialization samples to preview.")
            if completed[0] != 0 or completed[-1] != len(completed) - 1:
                raise ValueError(
                    "A materialization preview requires a dense completed prefix "
                    "starting at sample index 0."
                )
            return commit_store_fragments(
                target,
                fragments_dir,
                dataset_id=self._dataset_id,
                split=self.split,
                expected_sample_count=len(completed),
                max_shard_samples=self.max_shard_samples,
                max_shard_bytes=self.max_shard_bytes,
                provenance=self._provenance,
                payload_integrity_level=self.payload_integrity_level,
            )
        finally:
            _close_resource(dataset)

    def _write_resumable(
        self,
        *,
        dataset_factory: DatasetFactory,
        provider_factory: ProviderFactory,
        devices: tuple[str, ...],
        sample_indexes: Sequence[int] | None,
        max_new_samples: int | None,
        finalize: bool,
    ) -> Path | MaterializationStatus:
        if len(devices) == 1:
            device = devices[0]
            if self.runtime.uses_local_device:
                set_torch_device(device)
            return self._write_resumable_single(
                dataset_factory=dataset_factory,
                provider_factory=provider_factory,
                device=device,
                sample_indexes=sample_indexes,
                max_new_samples=max_new_samples,
                finalize=finalize,
            )
        return self._write_resumable_devices(
            dataset_factory=dataset_factory,
            provider_factory=provider_factory,
            devices=devices,
            sample_indexes=sample_indexes,
            max_new_samples=max_new_samples,
            finalize=finalize,
        )

    def _write_resumable_devices(
        self,
        *,
        dataset_factory: DatasetFactory,
        provider_factory: ProviderFactory,
        devices: tuple[str, ...],
        sample_indexes: Sequence[int] | None,
        max_new_samples: int | None,
        finalize: bool,
    ) -> Path | MaterializationStatus:
        run_started = time.perf_counter()
        validate_process_value(
            "dataset_factory",
            dataset_factory,
            context="multi-device materialization",
            start_method=self.runtime.process_start_method,
        )
        validate_process_value(
            "provider_factory",
            provider_factory,
            context="multi-device materialization",
            start_method=self.runtime.process_start_method,
        )
        dataset = _materialization_input(dataset_factory())
        _validate_materializable_input(dataset)
        self._resolve_input_id(_materialization_identity_input(dataset))
        expected = dataset_sample_count(dataset, context="resume")
        use_map_style_loader = can_select_indexes(dataset)
        fragments_dir = prepare_materializer_resume_dir(
            self.output_dir,
            self._resume_metadata(
                dataset,
                dataset_factory=dataset_factory,
                provider_factory=provider_factory,
                expected=expected,
                use_map_style_loader=use_map_style_loader,
            ),
            staging_dir=self.staging_dir,
        )
        completed = compact_completed_fragment_indexes(
            fragments_dir,
            dataset_id=self._dataset_id,
            split=self.split,
            expected=expected,
            validate_lengths=True,
        )
        resumed = len(completed)
        missing = self._work_indexes(
            completed,
            expected,
            sample_indexes=sample_indexes,
            max_new_samples=max_new_samples,
            use_map_style_loader=use_map_style_loader,
        )
        if not missing:
            result = self._finish_resumable(
                fragments_dir,
                expected,
                finalize=finalize,
            )
            self._log_run_summary(
                expected=expected,
                resumed=resumed,
                run_samples=0,
                devices=devices,
                finalize=finalize,
                elapsed=time.perf_counter() - run_started,
            )
            return result
        log_resume_summary(
            "materializer",
            expected=expected,
            completed_count=len(completed),
            missing=missing,
            use_map_style_loader=use_map_style_loader,
        )
        logs_dir = run_logs_dir()
        worker_logs_dir = logs_dir / "materializer"
        logs_dir.mkdir(parents=True, exist_ok=True)
        worker_fields = self._run_parallel_parts(
            dataset_factory=dataset_factory,
            provider_factory=provider_factory,
            devices=devices,
            logs_dir=logs_dir,
            worker_logs_dir=worker_logs_dir,
            fragments_dir=fragments_dir,
            expected=expected,
            use_map_style_loader=use_map_style_loader,
            completed_indexes=completed,
            completed_count=len(completed),
            missing_indexes=missing,
            finalize=finalize,
        )
        if not finalize:
            completed = compact_completed_fragment_indexes(
                fragments_dir,
                dataset_id=self._dataset_id,
                split=self.split,
                expected=expected,
            )
            status = self._status(expected, completed)
            self._log_status(status)
            self._log_run_summary(
                expected=expected,
                resumed=resumed,
                run_samples=len(missing),
                devices=devices,
                finalize=False,
                elapsed=time.perf_counter() - run_started,
                worker_fields=worker_fields,
            )
            return status
        result = self._finish_resumable(
            fragments_dir,
            expected,
            finalize=True,
            parts=True,
        )
        self._log_run_summary(
            expected=expected,
            resumed=resumed,
            run_samples=len(missing),
            devices=devices,
            finalize=True,
            elapsed=time.perf_counter() - run_started,
            worker_fields=worker_fields,
        )
        return result

    def _write_resumable_single(
        self,
        *,
        dataset_factory: DatasetFactory,
        provider_factory: ProviderFactory,
        device: str,
        sample_indexes: Sequence[int] | None,
        max_new_samples: int | None,
        finalize: bool,
    ) -> Path | MaterializationStatus:
        run_started = time.perf_counter()
        output_dir = Path(self.output_dir).expanduser()
        dataset = _materialization_input(dataset_factory())
        _validate_materializable_input(dataset)
        self._resolve_input_id(_materialization_identity_input(dataset))
        expected = dataset_sample_count(dataset, context="resume")
        use_map_style_loader = can_select_indexes(dataset)
        fragments_dir = prepare_materializer_resume_dir(
            output_dir,
            self._resume_metadata(
                dataset,
                dataset_factory=dataset_factory,
                provider_factory=provider_factory,
                expected=expected,
                use_map_style_loader=use_map_style_loader,
            ),
            staging_dir=self.staging_dir,
        )
        completed = compact_completed_fragment_indexes(
            fragments_dir,
            dataset_id=self._dataset_id,
            split=self.split,
            expected=expected,
            validate_lengths=True,
        )
        resumed = len(completed)
        missing = self._work_indexes(
            completed,
            expected,
            sample_indexes=sample_indexes,
            max_new_samples=max_new_samples,
            use_map_style_loader=use_map_style_loader,
        )
        if not missing:
            result = self._finish_resumable(
                fragments_dir,
                expected,
                finalize=finalize,
            )
            self._log_run_summary(
                expected=expected,
                resumed=resumed,
                run_samples=0,
                devices=(device,),
                finalize=finalize,
                elapsed=time.perf_counter() - run_started,
            )
            return result
        log_resume_summary(
            "materializer",
            expected=expected,
            completed_count=len(completed),
            missing=missing,
            use_map_style_loader=use_map_style_loader,
        )
        performance = PipelineWorkerStats(
            worker=0,
            operation="provider",
            operation_name=type(provider_factory).__name__,
            requested_batch_size=self.batch_size,
            num_workers=self.num_workers,
            prefetch_factor=self.prefetch_factor,
            device=device,
            batch_cost=self._batch_cost_stats(),
            work_metrics=self.work_metrics,
            progress_reporter=PeriodicPerformanceReporter(
                "materializer",
                "materializer_performance_progress",
                worker_id=0,
                context={
                    "expected_samples": expected,
                    "target_samples": len(missing),
                    "device": device,
                },
            ),
        )
        if self.runtime.uses_local_device:
            performance.start_device_memory()
        worker_status = "complete"
        error_type: str | None = None
        worker_summary: Mapping[str, object] | None = None
        try:
            with ProgressDashboard(
                desc="materialize views",
                total=expected,
                count_stage="writer",
                initial=len(completed),
                stages=_PROGRESS_STAGES,
            ) as progress:
                setup_started = time.perf_counter()
                try:
                    provider = provider_factory(device)
                finally:
                    performance.setup_seconds = time.perf_counter() - setup_started
                performance.operation_name = type(provider).__name__
                self._validate_provider_output(provider)
                if self.num_workers > 0 or self.max_batch_memory is not None:
                    env = set_single_worker_environment(
                        device,
                        device_env="ANYDATASET_MATERIALIZE_DEVICE",
                    )
                    try:
                        self._write_resumable_loader_batches(
                            provider,
                            dataset_factory=dataset_factory,
                            dataset=dataset,
                            sample_count=expected,
                            use_map_style_loader=use_map_style_loader,
                            completed_indexes=completed,
                            sample_indexes=missing,
                            fragments_dir=fragments_dir,
                            expected=expected,
                            progress=progress,
                            performance=performance,
                        )
                    finally:
                        restore_environment(env)
                else:
                    self._write_resumable_indexed_batches(
                        _missing_sample_batches(
                            dataset,
                            missing,
                            sample_count=expected,
                            batch_size=self.batch_size,
                            use_map_style_loader=use_map_style_loader,
                            shuffle=self.shuffle,
                            seed=self.seed,
                        ),
                        provider,
                        fragments_dir=fragments_dir,
                        expected=expected,
                        completed_indexes=completed,
                        sample_identity=dataset,
                        progress=progress,
                        performance=performance,
                    )
        except BaseException as exc:
            worker_status = (
                "interrupted"
                if isinstance(exc, (GeneratorExit, KeyboardInterrupt))
                else "failed"
            )
            error_type = type(exc).__name__
            raise
        finally:
            worker_summary = self._log_worker_summary(
                performance,
                status=worker_status,
                error_type=error_type,
                expected=expected,
                target=len(missing),
            )
        result = self._finish_resumable(
            fragments_dir,
            expected,
            finalize=finalize,
        )
        self._log_run_summary(
            expected=expected,
            resumed=resumed,
            run_samples=len(missing),
            devices=(device,),
            finalize=finalize,
            elapsed=time.perf_counter() - run_started,
            worker_fields=(
                None
                if worker_summary is None
                else aggregate_worker_summaries((worker_summary,), operation="provider")
            ),
        )
        return result

    def _work_indexes(
        self,
        completed: Collection[int],
        expected: int,
        *,
        sample_indexes: Sequence[int] | None,
        max_new_samples: int | None,
        use_map_style_loader: bool,
    ) -> Sequence[int]:
        if sample_indexes is not None:
            if not use_map_style_loader:
                raise TypeError("sample_indexes requires a map-style dataset.")
            selected = _validate_sample_indexes(sample_indexes, expected)
            return tuple(index for index in selected if index not in completed)
        missing = missing_indexes(completed, expected)
        if max_new_samples is not None:
            if not use_map_style_loader:
                raise TypeError("max_new_samples requires a map-style dataset.")
            return missing[:max_new_samples]
        return missing

    def _finish_resumable(
        self,
        fragments_dir: Path,
        expected: int,
        *,
        finalize: bool,
        parts: bool = False,
    ) -> Path | MaterializationStatus:
        completed = compact_completed_fragment_indexes(
            fragments_dir,
            dataset_id=self._dataset_id,
            split=self.split,
            expected=expected,
        )
        if not indexes_complete(completed, expected):
            if finalize:
                raise RuntimeError(
                    "Materialization is incomplete; call write(finalize=False) "
                    "for staged work or provide the remaining samples. "
                    f"{expected - len(completed)} samples remain."
                )
            status = self._status(expected, completed)
            self._log_status(status)
            return status
        if not finalize:
            status = self._status(expected, completed)
            self._log_status(status)
            return status
        commit_started = time.perf_counter()
        if parts:
            path = self._commit_parts(fragments_dir / ".parts")
        else:
            path = self._commit_fragments(fragments_dir, expected)
        self._log_committed(
            path,
            expected=expected,
            parts=parts,
            commit_seconds=time.perf_counter() - commit_started,
        )
        return path

    def _status(
        self,
        expected: int,
        completed: Collection[int],
    ) -> MaterializationStatus:
        return MaterializationStatus(
            output_dir=Path(self.output_dir).expanduser(),
            expected_samples=expected,
            completed_samples=len(completed),
        )

    def _log_status(self, status: MaterializationStatus) -> None:
        write_info(
            "materializer",
            "materialization staged: "
            f"output_dir={status.output_dir!s} expected={status.expected_samples} "
            f"completed={status.completed_samples} pending={status.pending_samples}",
            event="materializer_staged",
            fields={
                "materializer": type(self).__name__,
                "output_dir": status.output_dir,
                "split": self.split,
                "dataset_id": self._dataset_id,
                "expected": status.expected_samples,
                "completed": status.completed_samples,
                "pending": status.pending_samples,
                "finalized": status.sealed,
                "batch_size": self.batch_size,
                **(
                    {}
                    if self.max_batch_memory is None
                    else {
                        "cost_name": self.cost_name,
                        "max_batch_memory": self.max_batch_memory,
                        **self._cost_batching_fields(),
                    }
                ),
                "work_metric_names": sorted(self.work_metrics),
                "fragment_samples": self.fragment_samples,
                "shuffle": self.shuffle,
                "seed": self.seed,
                "max_shard_bytes": self.max_shard_bytes,
                "num_workers": self.num_workers,
                "write_workers": self.write_workers,
            },
        )

    def _log_run_summary(
        self,
        *,
        expected: int,
        resumed: int,
        run_samples: int,
        devices: Sequence[str],
        finalize: bool,
        elapsed: float,
        worker_fields: Mapping[str, object] | None = None,
        operation: str = "write",
        commit_seconds: float | None = None,
    ) -> None:
        worker_count = (
            0 if worker_fields is None else cast(int, worker_fields["worker_count"])
        )
        fields: dict[str, object] = {
            "status": "complete",
            "operation": operation,
            "materializer": type(self).__name__,
            "output_dir": Path(self.output_dir).expanduser(),
            "split": self.split,
            "dataset_id": self._dataset_id,
            "expected_samples": expected,
            "resumed_samples": resumed,
            "target_samples": run_samples,
            "completed_samples": resumed + run_samples,
            "devices": list(devices),
            "worker_count": worker_count,
            "batch_size": self.batch_size,
            **(
                {}
                if self.max_batch_memory is None
                else {
                    "cost_name": self.cost_name,
                    "max_batch_memory": self.max_batch_memory,
                    **self._cost_batching_fields(),
                }
            ),
            "fragment_samples": self.fragment_samples,
            "shuffle": self.shuffle,
            "seed": self.seed,
            "num_workers": self.num_workers,
            "prefetch_factor": self.prefetch_factor,
            "write_workers": self.write_workers,
            "write_prefetch": self.write_prefetch,
            "work_metric_names": sorted(self.work_metrics),
            "finalize": finalize,
            "elapsed_seconds": elapsed,
            **({} if commit_seconds is None else {"commit_seconds": commit_seconds}),
            "wall_clock_samples_per_second": (
                run_samples / elapsed if elapsed > 0 else 0.0
            ),
            **({} if worker_fields is None else worker_fields),
        }
        fields["work_units"] = _run_work_units(
            fields.get("work_units"),
            elapsed,
        )
        if not fields["work_units"]:
            del fields["work_units"]
        performance_warnings = wait_warnings(fields)
        fields["performance_warnings"] = list(performance_warnings)
        report_path = write_report(
            "materializer",
            "run-summary",
            fields,
        )
        fields["report_path"] = report_path
        write_info(
            "materializer",
            "materializer run summary: "
            f"status='complete' run={run_samples} workers={worker_count} "
            f"elapsed={elapsed:.3f}s",
            event="materializer_run_summary",
            fields=fields,
        )
        for warning in performance_warnings:
            write_warning(
                "materializer",
                cast(str, warning["message"]),
                event="materializer_performance_warning",
                fields=warning,
            )

    def _log_worker_summary(
        self,
        performance: PipelineWorkerStats,
        *,
        status: str,
        error_type: str | None,
        expected: int,
        target: int,
    ) -> dict[str, object]:
        fields = performance.fields(status=status, error_type=error_type)
        fields.update(
            {
                "expected_samples": expected,
                "target_samples": target,
                "fragment_samples": self.fragment_samples,
                "shuffle": self.shuffle,
                "seed": self.seed,
                "write_workers": self.write_workers,
                "write_prefetch": self.write_prefetch,
                **self._cost_batching_fields(),
            }
        )
        elapsed = cast(float, fields["elapsed_seconds"])
        message = (
            "materializer worker summary: "
            f"worker={performance.worker} status={status!r} "
            f"samples={performance.processed_samples} "
            f"provider_calls={performance.operation_calls.calls} "
            f"elapsed={elapsed:.3f}s"
        )
        write = write_info if status == "complete" else write_warning
        write(
            "materializer",
            message,
            event="materializer_worker_summary",
            fields=fields,
        )
        return fields

    def _log_committed(
        self,
        path: Path,
        *,
        expected: int,
        parts: bool,
        commit_seconds: float,
    ) -> None:
        write_info(
            "materializer",
            "committed materialized store: "
            f"path={path!s} expected={expected} parts={parts}",
            event="materializer_committed",
            fields={
                "materializer": type(self).__name__,
                "path": path,
                "output_dir": Path(self.output_dir).expanduser(),
                "split": self.split,
                "dataset_id": self._dataset_id,
                "expected": expected,
                "parts": parts,
                "commit_seconds": commit_seconds,
                "batch_size": self.batch_size,
                "fragment_samples": self.fragment_samples,
                "shuffle": self.shuffle,
                "seed": self.seed,
                "max_shard_bytes": self.max_shard_bytes,
                "num_workers": self.num_workers,
                "write_workers": self.write_workers,
            },
        )

    def _commit_fragments(
        self,
        fragments_dir: str | Path,
        expected: int,
    ) -> Path:
        if expected == 0:
            path = DatasetWriter(
                self.output_dir,
                dataset_id=self._dataset_id,
                split=self.split,
                max_shard_samples=self.max_shard_samples,
                max_shard_bytes=self.max_shard_bytes,
                provenance=self._provenance,
                permissions=self.permissions,
            ).write(())
            cleanup_materializer_resume_dir(
                self.output_dir,
                staging_dir=self.staging_dir,
            )
            return path
        with ProgressDashboard(
            desc="commit materialized views",
            total=expected,
            count_stage="merge-samples",
            stages=_COMMIT_PROGRESS_STAGES,
            stage_totals=dict.fromkeys(_COMMIT_PROGRESS_STAGES),
        ) as progress:
            path = commit_store_fragments(
                self.output_dir,
                fragments_dir,
                dataset_id=self._dataset_id,
                split=self.split,
                expected_sample_count=expected,
                max_shard_samples=self.max_shard_samples,
                max_shard_bytes=self.max_shard_bytes,
                provenance=self._provenance,
                payload_integrity_level=self.payload_integrity_level,
                progress=_commit_progress(progress),
            )
        cleanup_materializer_resume_dir(
            self.output_dir,
            staging_dir=self.staging_dir,
        )
        return path

    def _commit_parts(self, parts_dir: str | Path) -> Path:
        with ProgressDashboard(
            desc="commit materialized views",
            total=None,
            count_stage="merge-samples",
            stages=_COMMIT_PROGRESS_STAGES,
            stage_totals=dict.fromkeys(_COMMIT_PROGRESS_STAGES),
        ) as progress:
            path = commit_store_parts(
                self.output_dir,
                parts_dir,
                dataset_id=self._dataset_id,
                split=self.split,
                provenance=self._provenance,
                progress=_commit_progress(progress),
            )
        cleanup_materializer_resume_dir(
            self.output_dir,
            staging_dir=self.staging_dir,
        )
        return path

    def _write_resumable_loader_batches(
        self,
        provider: MaterializerProvider,
        *,
        dataset_factory: DatasetFactory,
        dataset: Any | None = None,
        sample_count: int | None = None,
        use_map_style_loader: bool | None = None,
        completed_indexes: Collection[int] | None = None,
        sample_indexes: Sequence[int] | None = None,
        fragments_dir: Path,
        expected: int,
        progress: ProgressSink | None = None,
        worker_id: int = 0,
        performance: PipelineWorkerStats | None = None,
        on_fragment_complete: Callable[[tuple[int, ...]], None] | None = None,
    ) -> None:
        batches = self._loader(
            dataset_factory=dataset_factory,
            dataset=dataset,
            sample_count=sample_count,
            use_map_style_loader=use_map_style_loader,
            sample_indexes=sample_indexes,
            performance=performance,
        )
        self._write_resumable_indexed_batches(
            _ordered_indexed_batches(batches),
            provider,
            fragments_dir=fragments_dir,
            expected=expected,
            completed_indexes=completed_indexes,
            sample_identity=dataset,
            progress=progress,
            worker_id=worker_id,
            performance=performance,
            on_fragment_complete=on_fragment_complete,
        )

    def _loader(
        self,
        *,
        dataset_factory: DatasetFactory,
        dataset: Any | None = None,
        sample_count: int | None = None,
        use_map_style_loader: bool | None = None,
        sample_indexes: Sequence[int] | None = None,
        performance: PipelineWorkerStats | None = None,
    ) -> DataLoader:
        worker_factory = (
            _WorkerDatasetFactory(dataset_factory, sample_count)
            if (
                self.num_workers > 0
                and sample_count is not None
                and use_map_style_loader is not False
            )
            else dataset_factory
        )
        if self.max_batch_memory is not None:
            return cost_aware_sample_index_loader(
                worker_factory,
                costs=self.costs,
                max_batch_memory=self.max_batch_memory,
                max_batch_samples=self.batch_size,
                cost_batching=self.cost_batching,
                dataset=dataset,
                sample_count=sample_count,
                sample_indexes=sample_indexes,
                shuffle=self.shuffle,
                seed=self.seed,
                num_workers=self.num_workers,
                prefetch_factor=self.prefetch_factor,
                start_method=self.runtime.reader_worker_start_method,
                plan_observer=(
                    None if performance is None else performance.record_plan
                ),
            )
        return sample_index_loader(
            worker_factory,
            dataset=dataset,
            sample_count=sample_count,
            sample_indexes=sample_indexes,
            use_map_style_loader=use_map_style_loader,
            shuffle=self.shuffle,
            seed=self.seed,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            prefetch_factor=self.prefetch_factor,
            start_method=self.runtime.reader_worker_start_method,
        )

    def _batch_cost_stats(self) -> BatchCostStats | None:
        if self.max_batch_memory is None:
            return None
        return BatchCostStats(self.cost_name, self.max_batch_memory)

    def _cost_batching_fields(self) -> dict[str, object]:
        if self.max_batch_memory is None:
            return {}
        return self.cost_batching.fields()

    def _run_parallel_parts(
        self,
        *,
        dataset_factory: DatasetFactory,
        provider_factory: ProviderFactory,
        devices: tuple[str, ...],
        logs_dir: Path,
        worker_logs_dir: Path,
        fragments_dir: Path,
        expected: int,
        use_map_style_loader: bool,
        completed_count: int,
        missing_indexes: Sequence[int],
        completed_indexes: Sequence[int] | None = None,
        finalize: bool = True,
        fragment_samples: int | None = None,
        on_fragment_complete: Callable[[tuple[int, ...]], None] | None = None,
        desc: str = "materialize views",
    ) -> Mapping[str, object]:
        default_fragment_samples = self.fragment_samples
        if default_fragment_samples is None:
            raise RuntimeError("materializer fragment_samples was not initialized.")
        if fragment_samples is None:
            fragment_samples = default_fragment_samples
        else:
            fragment_samples = positive_int("fragment_samples", fragment_samples)
        context = multiprocessing_context(self.runtime.process_start_method)
        progress = context.Queue()
        barrier = context.Barrier(len(devices))
        master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
        # Resolve the environment override before allocating a free port;
        # ``dict.get`` would evaluate ``free_port()`` eagerly.
        master_port = os.environ.get("MASTER_PORT") or free_port()
        worker_completed_indexes = () if use_map_style_loader else completed_indexes
        worker_materializer = MaterializerWorker(
            replace(
                self,
                fragment_samples=fragment_samples,
                input_id_factory=None,
            )
        )
        validate_process_value(
            "materializer",
            worker_materializer,
            context="multi-device materialization",
            start_method=self.runtime.process_start_method,
        )
        worker_devices = tuple(
            isolated_worker_device(device, self.runtime.process_start_method)
            if self.runtime.uses_local_device
            else device
            for device in devices
        )
        workers = [
            context.Process(
                target=materialize_worker,
                args=(
                    WorkerConfig(
                        split=self.split,
                        provenance=self._provenance,
                        max_shard_samples=self.max_shard_samples,
                        max_shard_bytes=self.max_shard_bytes,
                        batch_size=self.batch_size,
                        cost_name=self.cost_name,
                        max_batch_memory=self.max_batch_memory,
                        cost_batching=self.cost_batching,
                        work_metrics=self.work_metrics,
                        shuffle=self.shuffle,
                        seed=self.seed,
                        fragment_samples=fragment_samples,
                        num_workers=self.num_workers,
                        prefetch_factor=self.prefetch_factor,
                        write_workers=self.write_workers,
                        write_prefetch=self.write_prefetch,
                        permissions=self.permissions,
                        runtime=self.runtime,
                        use_map_style_loader=use_map_style_loader,
                        completed_indexes=worker_completed_indexes,
                        missing_indexes=missing_indexes,
                        fragments_dir=fragments_dir,
                        parts_dir=fragments_dir / ".parts",
                        expected=expected,
                        logs_dir=logs_dir,
                        worker_logs_dir=worker_logs_dir,
                        device=device,
                        worker_device=worker_device,
                        num_shards=len(devices),
                        shard_id=shard_id,
                        master_addr=master_addr,
                        master_port=master_port,
                        finalize=finalize,
                        report_fragments=on_fragment_complete is not None,
                    ),
                    worker_materializer,
                    dataset_factory,
                    provider_factory,
                    progress,
                    barrier,
                ),
                name=f"anydataset-materialize-{shard_id}",
                daemon=False,
            )
            for shard_id, (device, worker_device) in enumerate(
                zip(devices, worker_devices, strict=True)
            )
        ]
        started: list[ProcessHandle] = []
        completed = False
        try:
            for worker, device in zip(workers, devices, strict=True):
                if self.runtime.uses_local_device:
                    with cuda_worker_visibility(device):
                        worker.start()
                else:
                    worker.start()
                started.append(worker)

            def handle_message(message: object) -> None:
                if on_fragment_complete is not None and isinstance(
                    message, FragmentComplete
                ):
                    on_fragment_complete(message.indexes)

            summaries = watch_workers(
                workers,
                progress,
                desc=desc,
                early_exit_message="View materialization worker exited early.",
                failure_prefix="View materialization worker",
                total=expected,
                count_stage="writer",
                initial=completed_count,
                stages=_PROGRESS_STAGES,
                on_message=handle_message,
            )
            completed = True
        finally:
            if not completed:
                for worker in started:
                    if worker.is_alive():
                        worker.terminate()
            for worker in started:
                worker.join()

        failed = [worker for worker in workers if worker.exitcode != 0]
        if failed:
            details = ", ".join(
                f"{worker.name} exited {worker.exitcode}" for worker in failed
            )
            raise RuntimeError(f"View materialization workers failed: {details}.")
        return aggregate_worker_summaries(summaries, operation="provider")

    @property
    def _materializer_mode(self) -> _MaterializerMode:
        return "view"

    @property
    def _materializer_roles(self) -> frozenset[Role] | None:
        return None

    def _resume_metadata(
        self,
        dataset: Any,
        *,
        dataset_factory: DatasetFactory,
        provider_factory: ProviderFactory,
        expected: int,
        use_map_style_loader: bool,
    ) -> dict[str, object]:
        if _is_selected_input(dataset) and self.input_id is None:
            raise ValueError(
                "Materializing a selected dataset requires a concrete input_id so "
                "the selected-input identity is part of transform provenance."
            )
        identity_input = _materialization_identity_input(dataset)
        return {
            "schema_version": 8,
            "materializer": {
                "mode": self._materializer_mode,
                "dataset_id": self._dataset_id,
                "split": self.split,
                "max_shard_samples": self.max_shard_samples,
                "max_shard_bytes": self.max_shard_bytes,
                "keep_schema": metadata_value(self.keep_schema),
                "output": metadata_value(self.output),
                "schema": metadata_value(self.schema),
                "output_id": self._output_id,
                "roles": metadata_value(self._materializer_roles),
                "permissions": permissions_value(self.permissions),
            },
            "input": {
                "type": (
                    f"{type(identity_input).__module__}."
                    f"{type(identity_input).__qualname__}"
                ),
                "factory": _resume_factory_identity(dataset_factory, self.input_id),
                "semantic_id": self.input_id,
                "sample_count": expected,
                "use_map_style_loader": use_map_style_loader,
                "store": _store_input_metadata(identity_input),
            },
            "provider": {
                "factory": _resume_factory_identity(
                    provider_factory,
                    self.provider_id,
                ),
                "semantic_id": self.provider_id,
            },
        }

    def _sample_with_provider(
        self,
        sample: Sample,
        provider: MaterializerProvider,
    ) -> Sample:
        return self._output_sample(
            sample,
            with_view_provider(sample, cast(Provider, provider)),
        )

    def _write_resumable_indexed_batches(
        self,
        batches: Iterable[Sequence[tuple[int, Sample]]],
        provider: MaterializerProvider,
        *,
        fragments_dir: Path,
        expected: int,
        completed_indexes: Collection[int] | None = None,
        sample_identity: object | None = None,
        progress: ProgressSink | None = None,
        worker_id: int = 0,
        performance: PipelineWorkerStats | None = None,
        on_fragment_complete: Callable[[tuple[int, ...]], None] | None = None,
    ) -> None:
        completed = completed_indexes
        if completed is None:
            completed = compact_completed_fragment_indexes(
                fragments_dir,
                dataset_id=self._dataset_id,
                split=self.split,
                expected=expected,
            )
        writer = FragmentBatchWriter(
            strategy=_FragmentStrategy(self),
            config=self._fragment_config(),
            fragments_dir=fragments_dir,
            completed=completed,
            provider=provider,
            sample_identity=sample_identity,
            progress=progress,
            worker_id=worker_id,
            performance=performance,
            on_fragment_complete=on_fragment_complete,
        )
        writer.write(batches)

    def _fragment_config(self) -> FragmentBatchConfig:
        fragment_samples = self.fragment_samples
        if fragment_samples is None:
            raise RuntimeError("materializer fragment_samples was not initialized.")
        return FragmentBatchConfig(
            dataset_id=self._dataset_id,
            split=self.split,
            provenance=self._provenance,
            max_shard_samples=self.max_shard_samples,
            max_shard_bytes=self.max_shard_bytes,
            fragment_samples=fragment_samples,
            write_workers=self.write_workers,
            write_prefetch=self.write_prefetch,
            writer_start_method=self.runtime.writer_worker_start_method,
            permissions=self.permissions,
        )

    def _samples_with_batch_provider(
        self,
        samples: Sequence[Sample],
        provider: MaterializerProvider,
    ) -> Iterator[Sample]:
        return self._output_samples(
            samples,
            with_batch_view_provider(samples, cast(BatchViewProviderLike, provider)),
        )

    def _output_sample(self, source: Sample, output: Sample) -> Sample:
        combined = output
        if self.keep_schema is not None:
            kept = _select_sample(source, self.keep_schema)
            combined = _combine_output_sample(kept, output)
        if self.schema is not None:
            return _select_sample(combined, self.schema)
        return combined

    def _output_samples(
        self,
        sources: Sequence[Sample],
        outputs: Iterator[Sample],
    ) -> Iterator[Sample]:
        if self.keep_schema is None and self.schema is None:
            yield from outputs
            return
        for source, output in zip(sources, outputs, strict=True):
            yield self._output_sample(source, output)

    def _resilient_samples_with_batch_provider(
        self,
        samples: Sequence[Sample],
        provider: MaterializerProvider,
        *,
        worker_id: int = 0,
        performance: PipelineWorkerStats | None = None,
    ) -> Iterator[Sample]:
        provider_calls = 0
        oom_count = 0

        def call(batch: Sequence[Sample]) -> tuple[Sample, ...]:
            nonlocal provider_calls
            provider_calls += 1
            started = time.perf_counter()
            try:
                return tuple(self._samples_with_batch_provider(batch, provider))
            finally:
                if performance is not None:
                    performance.record_operation(
                        len(batch),
                        time.perf_counter() - started,
                    )

        def on_oom(batch_size: int, left_size: int, right_size: int) -> None:
            nonlocal oom_count
            oom_count += 1
            if performance is not None:
                performance.oom_count += 1
            split_call_ratio = rate(oom_count, provider_calls)
            write_progress_message(
                "materialize views",
                "provider OOM: "
                f"worker={worker_id} provider={type(provider).__name__} "
                f"batch_size={batch_size}; retrying as {left_size}+{right_size} "
                "after cache cleanup; "
                f"oom_count={oom_count} "
                f"provider_calls={provider_calls} "
                f"split/call={split_call_ratio:.6f}",
            )
            write_warning(
                "materializer",
                "provider OOM split: "
                f"worker={worker_id} provider={type(provider).__name__} "
                f"batch_size={batch_size} retry={left_size}+{right_size} "
                f"oom_count={oom_count} "
                f"provider_calls={provider_calls} "
                f"split/call={split_call_ratio:.6f}",
                event="materializer_provider_oom_split",
                fields={
                    "worker": worker_id,
                    "provider": type(provider).__name__,
                    "batch_size": batch_size,
                    "left_size": left_size,
                    "right_size": right_size,
                    "oom_count": oom_count,
                    "provider_calls": provider_calls,
                    "split_call_ratio": split_call_ratio,
                },
            )

        yield from with_resilient_batch_provider(
            samples,
            call,
            on_oom=on_oom,
        )

    def _uses_batch_provider(self, provider: MaterializerProvider) -> bool:
        return self.batch_size > 1 or bool(getattr(provider, "batch_only", False))

    def _validate_provider_output(self, provider: MaterializerProvider) -> None:
        if self.output is None:
            return
        actual = getattr(provider, "output", None)
        if actual != self.output:
            raise ValueError(
                "Materializer provider output does not match the configured "
                f"output: expected {self.output!r}, got {actual!r}."
            )


@dataclass
class MaterializingViewDataset(MapStyleABC):
    """Single-process online view with complete input background coverage.

    Foreground access claims the requested indexes first when possible. A
    background sweep independently covers every remaining source index, so
    sampler behavior cannot reduce coverage of the supplied input dataset.
    Completed staging indexes suppress duplicate persistence but are recomputed
    when a caller needs their value because partial staging is never readable.
    The dataset owns its source, provider, background sink and materializer lock
    until ``close()``; closing waits for dense background coverage.
    """

    _source: Any = field(repr=False)
    _provider: Provider = field(repr=False)
    _materializer: ViewMaterializer = field(repr=False)
    _sink: FragmentOutputSink = field(repr=False)
    _lock: FileLock = field(repr=False)
    _owner_pid: int = field(repr=False)
    _owns_source: bool = field(default=True, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)
    _coverage: CoverageCoordinator = field(init=False, repr=False)
    _operation_lock: Any = field(init=False, repr=False)
    _start_lock: Any = field(init=False, repr=False)
    _sweep_thread: Thread = field(init=False, repr=False)
    _sweep_started: bool = field(default=False, init=False, repr=False)
    _sweep_error: BaseException | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._coverage = CoverageCoordinator(
            len(self._source),
            completed=self._sink.completed,
        )
        self._operation_lock = Lock()
        self._start_lock = Lock()
        self._sweep_thread = Thread(
            target=self._run_full_sweep,
            name=f"anydataset-materialize-{self._materializer._dataset_id}",
            daemon=True,
        )

    def __len__(self) -> int:
        self._ensure_accessible()
        return len(self._source)

    def _planning_length(self) -> int:
        self._ensure_accessible()
        planning = getattr(self._source, "_planning_length", None)
        if callable(planning):
            value = planning()
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    "materialization source _planning_length() must return an integer."
                )
            if value < 0:
                raise ValueError(
                    "materialization source _planning_length() must be non-negative."
                )
            return value
        return len(self._source)

    def wait_until(self, count: int, *, timeout: float | None = None) -> None:
        self._ensure_accessible()
        method = getattr(self._source, "wait_until", None)
        if not callable(method):
            raise TypeError("materialization source does not provide wait_until().")
        if timeout is None:
            method(count)
        else:
            method(count, timeout=timeout)

    @property
    def sealed(self) -> bool:
        self._ensure_accessible()
        value = getattr(self._source, "sealed", True)
        if type(value) is not bool:
            raise TypeError(
                "materialization source sealed must be a boolean when provided."
            )
        return value

    def __getitem__(self, index: int) -> Sample:
        self._ensure_accessible()
        normalized = self._index(index)
        lease = self._coverage.claim(normalized, require_value=True)
        if lease.owner:
            try:
                self._materialize_owned((lease,))
            finally:
                self._start_sweep()
        else:
            self._start_sweep()
        return cast(Sample, lease.wait())

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        self._ensure_accessible()
        normalized = tuple(self._index(index) for index in indexes)
        if not normalized:
            return []
        batch = self._coverage.claim_batch(normalized, require_value=True)
        if batch.owners:
            try:
                self._materialize_owned(batch.owners)
            finally:
                self._start_sweep()
        else:
            self._start_sweep()
        return list(cast(tuple[Sample, ...], batch.wait()))

    def cost_row(self, index: int) -> Any:
        self._ensure_accessible()
        normalized = self._index(index)
        cost_row = getattr(self._source, "cost_row", None)
        if callable(cost_row):
            return cost_row(normalized)
        raise NotImplementedError(
            f"{type(self).__qualname__} cannot provide cost_row() because "
            f"materializer source {type(self._source).__qualname__} has no "
            "explicit cost_row capability"
        )

    def sample_id(self, index: int) -> str:
        normalized = self._index(index)
        source_sample_id = inherited_sample_id(self._source, normalized)
        if source_sample_id is not None:
            return source_sample_id
        return sample_id(
            sample_id_prefix(self._materializer._dataset_id),
            normalized,
        )

    def global_index(self, index: int) -> int:
        normalized = self._index(index)
        global_index = getattr(self._source, "global_index", None)
        if not callable(global_index):
            return normalized
        value = global_index(normalized)
        if type(value) is not int:
            raise TypeError("global_index() must return an integer.")
        return value

    def universe_id(self) -> str:
        schema = self._materializer.schema
        if schema is None:
            raise RuntimeError("online materialization requires a complete schema.")
        value = materialized_universe_id(
            self._materializer._dataset_id,
            self._materializer.split,
            self._materializer._provenance,
            len(self._source),
            _schema_views(schema),
        )
        if value is None:
            raise RuntimeError(
                "online materialization provenance is incomplete for universe identity."
            )
        return value

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        self._ensure_accessible()
        source_shuffle = cast(
            Optional[Callable[..., Iterable[Sequence[int]]]],
            getattr(self._source, "_shuffle", None),
        )
        if callable(source_shuffle):
            yield from source_shuffle(
                shuffle=shuffle,
                seed=seed,
                epoch=epoch,
                num_replicas=num_replicas,
                rank=rank,
            )
            return
        yield from super()._shuffle(
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            num_replicas=num_replicas,
            rank=rank,
        )

    @property
    def closed(self) -> bool:
        return self._closed

    def flush(self) -> None:
        self._ensure_accessible()
        self._start_sweep()
        with self._operation_lock:
            self._sink.flush()
        self._raise_sweep_error()

    @property
    def coverage_complete(self) -> bool:
        return self._coverage.complete

    @property
    def completed_count(self) -> int:
        return self._coverage.completed_count

    def wait(self) -> None:
        """Wait until the background transform and staging writes are complete."""

        self._ensure_owner()
        self._start_sweep()
        try:
            self._coverage.wait_complete()
        finally:
            self._sweep_thread.join()
        self._raise_sweep_error()

    def close(self) -> None:
        self._ensure_owner()
        if self._closed:
            self._sink.close()
            return

        error: BaseException | None = None
        try:
            self.wait()
        except BaseException as exc:
            error = exc
        try:
            self._coverage.close()
        except BaseException as exc:
            if error is None:
                error = exc
        try:
            self._sink.close()
        except BaseException as exc:
            if error is None:
                error = exc
        resources = (
            (self._provider, self._source) if self._owns_source else (self._provider,)
        )
        for resource in resources:
            try:
                _close_resource(resource)
            except BaseException as exc:
                if error is None:
                    error = exc
        try:
            self._lock.__exit__(None, None, None)
        except BaseException as exc:
            if error is None:
                error = exc
        self._closed = True
        if error is not None:
            raise error

    def __enter__(self) -> MaterializingViewDataset:
        self._ensure_accessible()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __getstate__(self) -> dict[str, Any]:
        raise RuntimeError(
            "MaterializingViewDataset cannot be pickled; use DataLoader(num_workers=0)."
        )

    def _index(self, index: int) -> int:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("dataset index must be an integer.")
        length = len(self._source)
        if index < 0:
            index += length
        if index < 0 or index >= length:
            raise IndexError("materializing view dataset index out of range.")
        return index

    def _run_full_sweep(self) -> None:
        pending: list[CoverageLease] = []
        try:
            for lease in self._coverage.full_sweep():
                pending.append(lease)
                if len(pending) >= self._materializer.batch_size:
                    self._materialize_owned(tuple(pending))
                    pending.clear()
            if pending:
                self._materialize_owned(tuple(pending))
            self._coverage.wait_complete()
            with self._operation_lock:
                self._sink.flush()
        except BaseException as exc:
            self._sweep_error = exc
            self._coverage.abort(exc)

    def _start_sweep(self) -> None:
        with self._start_lock:
            if self._sweep_started:
                return
            self._sweep_started = True
            self._sweep_thread.start()

    def _materialize_owned(
        self,
        leases: Sequence[CoverageLease],
    ) -> tuple[Sample, ...]:
        if not leases:
            return ()
        indexes = tuple(lease.index for lease in leases)
        try:
            with self._operation_lock:
                sources = self._source_samples(indexes)
                batch_transform = getattr(self._provider, "batch_transform_fn", True)
                if batch_transform is not None and callable(
                    getattr(self._provider, "call_batch", None)
                ):
                    outputs = tuple(
                        self._materializer._resilient_samples_with_batch_provider(
                            sources,
                            self._provider,
                        )
                    )
                else:
                    outputs = tuple(
                        self._materializer._sample_with_provider(
                            sample,
                            self._provider,
                        )
                        for sample in sources
                    )
                validate_batch_outputs(outputs, len(sources))
                self._sink.submit(tuple(zip(indexes, outputs, strict=True)))
            for lease, output in zip(leases, outputs, strict=True):
                lease.complete(output)
            return outputs
        except BaseException as exc:
            for lease in leases:
                try:
                    lease.fail(exc)
                except BaseException:
                    pass
            self._coverage.abort(exc)
            raise

    def _source_samples(self, indexes: Sequence[int]) -> tuple[Sample, ...]:
        getitems = getattr(self._source, "__getitems__", None)
        if callable(getitems):
            samples = tuple(cast(Iterable[Sample], getitems(indexes)))
            validate_batch_outputs(samples, len(indexes))
            return samples
        return tuple(self._source[index] for index in indexes)

    def _raise_sweep_error(self) -> None:
        if self._sweep_error is not None:
            raise self._sweep_error

    def _ensure_owner(self) -> None:
        if os.getpid() != self._owner_pid:
            raise RuntimeError(
                "MaterializingViewDataset cannot be used from a forked process; "
                "use DataLoader(num_workers=0)."
            )

    def _ensure_accessible(self) -> None:
        self._ensure_owner()
        if self._closed:
            raise RuntimeError("MaterializingViewDataset is closed.")
        self._raise_sweep_error()


@dataclass(frozen=True)
class _FragmentStrategy:
    materializer: ViewMaterializer

    def uses_batch_provider(self, provider: MaterializerProvider) -> bool:
        return self.materializer._uses_batch_provider(provider)

    def materialize_sample(
        self,
        sample: Sample,
        provider: MaterializerProvider,
    ) -> Sample:
        return self.materializer._sample_with_provider(sample, provider)

    def materialize_batch(
        self,
        samples: Sequence[Sample],
        provider: MaterializerProvider,
        *,
        worker_id: int,
        performance: PipelineWorkerStats | None,
    ) -> Sequence[Sample]:
        return tuple(
            self.materializer._resilient_samples_with_batch_provider(
                samples,
                provider,
                worker_id=worker_id,
                performance=performance,
            )
        )


@dataclass
class SampleMaterializer(ViewMaterializer):
    """Resumably materialize complete output samples from input samples.

    Unlike ViewMaterializer and ModalityMaterializer, this class delegates the
    whole sample transform to the provider. It is intended for dependent
    pipelines where a committable unit must include multiple generated fields
    from the same source sample.
    """

    @property
    def _materializer_mode(self) -> _MaterializerMode:
        return "sample"

    def _sample_with_provider(
        self,
        sample: Sample,
        provider: MaterializerProvider,
    ) -> Sample:
        return self._output_sample(
            sample,
            _validated_sample_provider_output(
                cast(SampleProvider, provider)(sample),
            ),
        )

    def _samples_with_batch_provider(
        self,
        samples: Sequence[Sample],
        provider: MaterializerProvider,
    ) -> Iterator[Sample]:
        try:
            call_batch = cast(BatchSampleProvider, provider).call_batch
        except AttributeError as exc:
            raise TypeError(
                "batch_size > 1 requires sample provider.call_batch()."
            ) from exc
        outputs = tuple(
            _validated_sample_provider_output(output) for output in call_batch(samples)
        )
        validate_batch_outputs(outputs, len(samples))
        yield from self._output_samples(samples, iter(outputs))


@dataclass
class ModalityMaterializer(ViewMaterializer):
    roles: frozenset[Role] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.roles is not None:
            if not isinstance(self.roles, (set, frozenset, tuple, list)):
                raise TypeError("roles must be a collection of Role values or None.")
            normalized = frozenset(self.roles)
            if not normalized:
                raise ValueError("roles must not be empty.")
            if any(not isinstance(role, Role) for role in normalized):
                raise TypeError("roles must contain at least one Role value.")
            self.roles = normalized

    @property
    def _materializer_roles(self) -> frozenset[Role] | None:
        return self.roles

    @property
    def _materializer_mode(self) -> _MaterializerMode:
        return "modality"

    def _sample_with_provider(
        self,
        sample: Sample,
        provider: MaterializerProvider,
    ) -> Sample:
        return self._output_sample(
            sample,
            with_modality_provider(
                sample,
                cast(ModalityProviderLike, provider),
                roles=self.roles,
            ),
        )

    def _samples_with_batch_provider(
        self,
        samples: Sequence[Sample],
        provider: MaterializerProvider,
    ) -> Iterator[Sample]:
        return self._output_samples(
            samples,
            with_batch_modality_provider(
                samples,
                cast(BatchModalityProviderLike, provider),
                selected_roles=self.roles,
            ),
        )


@dataclass(frozen=True)
class MaterializerWorker:
    """Explicit adapter used by materializer subprocess entry points."""

    materializer: ViewMaterializer

    @property
    def dataset_id(self) -> str:
        return self.materializer._dataset_id

    def write_batches(
        self,
        provider: MaterializerProvider,
        *,
        dataset_factory: DatasetFactory,
        sample_count: int,
        use_map_style_loader: bool,
        completed_indexes: Sequence[int] | None,
        sample_indexes: Sequence[int],
        fragments_dir: Path,
        expected: int,
        progress: ProgressSink,
        worker_id: int,
        performance: PipelineWorkerStats | None = None,
        on_fragment_complete: Callable[[tuple[int, ...]], None] | None = None,
    ) -> None:
        self.materializer._validate_provider_output(provider)
        dataset = _materialization_input(dataset_factory())
        try:
            _wait_for_materialization_prefix(dataset, sample_count)
            self.materializer._write_resumable_loader_batches(
                provider,
                dataset_factory=dataset_factory,
                dataset=dataset,
                sample_count=sample_count,
                use_map_style_loader=use_map_style_loader,
                completed_indexes=completed_indexes,
                sample_indexes=sample_indexes,
                fragments_dir=fragments_dir,
                expected=expected,
                progress=progress,
                worker_id=worker_id,
                performance=performance,
                on_fragment_complete=on_fragment_complete,
            )
        finally:
            _close_resource(dataset)


def _wait_for_materialization_prefix(dataset: Any, sample_count: int) -> None:
    """Make one worker observe the source prefix captured by its parent."""

    visible = dataset_sample_count(dataset, context="materialization worker setup")
    if visible >= sample_count:
        return

    candidate = dataset
    seen: set[int] = set()
    wait_until: Callable[[int], None] | None = None
    while id(candidate) not in seen:
        seen.add(id(candidate))
        if isinstance(candidate, LiveMapStyleABC):
            wait_until = candidate.wait_until
            break
        follows_growth = getattr(candidate, "follows_segment_growth", None)
        if follows_growth is not None:
            if type(follows_growth) is not bool:
                raise TypeError(
                    "source follows_segment_growth must be a boolean when provided."
                )
            if follows_growth:
                method = getattr(candidate, "wait_until", None)
                if not callable(method):
                    raise TypeError(
                        "growing materialization source must provide wait_until()."
                    )
                wait_until = cast(Callable[[int], None], method)
                break
        nested = getattr(candidate, "dataset", None)
        if nested is None or nested is candidate:
            break
        candidate = nested

    if wait_until is None:
        raise RuntimeError(
            "materialization worker source is shorter than the parent prefix: "
            f"expected at least {sample_count}, observed {visible}."
        )
    wait_until(sample_count)
    visible = dataset_sample_count(dataset, context="materialization worker setup")
    if visible < sample_count:
        raise RuntimeError(
            "live materialization source did not expose the parent prefix after "
            f"wait_until({sample_count}): observed {visible}."
        )


def _materialization_input(
    source: Any,
) -> Any:
    """Return the exact dataset whose dense positions the provider consumes."""

    selected = live_selection(source)
    if selected is not None:
        if not isinstance(selected, _LiveSelectionView):
            raise TypeError("live selection reader returned an invalid view.")
    return source


def _selection_input(
    source: Any,
) -> tuple[Any, SelectionView | _LiveSelectionView | None]:
    """Separate a reader-only selection from its projection universe."""

    if isinstance(source, SelectionView):
        return source.universe, source
    selected = live_selection(source)
    if selected is not None:
        if not isinstance(selected, _LiveSelectionView):
            raise TypeError("live selection reader returned an invalid view.")
        return selected.universe, selected
    if isinstance(source, DatasetUniverse):
        return source, SelectionView(source)
    return source, None


def _is_selected_input(dataset: Any) -> bool:
    return isinstance(dataset, SelectionView) or live_selection(dataset) is not None


def _materialization_identity_input(dataset: Any) -> Any:
    if isinstance(dataset, DatasetUniverse):
        return dataset.dataset
    return dataset


def _materialization_physical_input(dataset: Any) -> Any:
    if isinstance(dataset, SelectionView):
        dataset = dataset.universe
    else:
        selected = live_selection(dataset)
        if selected is not None:
            if not isinstance(selected, _LiveSelectionView):
                raise TypeError("live selection reader returned an invalid view.")
            dataset = selected.universe
    if isinstance(dataset, DatasetUniverse):
        return dataset.dataset
    return dataset


def _materialization_result(
    dataset: MapStyleABC,
    *,
    selection_factory: DatasetFactory | None,
    follow: bool,
    timeout: float | None,
    poll_interval: float,
) -> MapStyleABC:
    if selection_factory is None:
        return dataset
    universe: DatasetUniverse | None = None
    source: Any | None = None
    try:
        universe = DatasetUniverse(dataset)
        mapper = getattr(selection_factory, "map_selection", None)
        if callable(mapper):
            result = mapper(
                universe,
                follow=follow,
                timeout=timeout,
                poll_interval=poll_interval,
            )
            if not isinstance(result, MapStyleABC):
                raise TypeError("selection mapper must return a map-style dataset.")
            universe = None
            return result
        source = selection_factory()
        _, source_view = _selection_input(source)
        if source_view is None:
            raise TypeError(
                "selection_factory must return a SelectionView, "
                "a live selection view, or DatasetUniverse."
            )
        if follow or isinstance(source_view, _LiveSelectionView):
            result = _LiveSelectionView.projected(
                source_view,
                universe,
                timeout=timeout,
                poll_interval=poll_interval,
            )
        else:
            result = source_view.project(universe)
        source = None
        universe = None
        return result
    except BaseException:
        _close_resources_quietly(source, universe)
        raise


def _validated_sample_provider_output(output: object) -> Sample:
    if not isinstance(output, Mapping):
        raise TypeError("sample provider output must be a sample mapping.")
    return cast(Sample, output)


def _input_is_sealed(dataset: object) -> bool:
    identity_input = _materialization_identity_input(dataset)
    candidate = identity_input
    seen: set[int] = set()
    while id(candidate) not in seen:
        seen.add(id(candidate))
        catalog_sealed = getattr(candidate, "catalog_sealed", None)
        if catalog_sealed is not None:
            if type(catalog_sealed) is not bool:
                raise TypeError(
                    "source dataset catalog_sealed must be a boolean when provided."
                )
            return catalog_sealed
        sealed = getattr(candidate, "sealed", None)
        if sealed is not None:
            if type(sealed) is not bool:
                raise TypeError(
                    "source dataset sealed must be a boolean when provided."
                )
            if not sealed:
                return False
        nested = getattr(candidate, "dataset", None)
        if nested is None or nested is candidate:
            break
        candidate = nested
    return True


def _missing_sample_batches(
    dataset: Any,
    indexes: Sequence[int],
    *,
    sample_count: int | None = None,
    batch_size: int,
    use_map_style_loader: bool,
    shuffle: bool = False,
    seed: int = 0,
) -> Iterator[tuple[tuple[int, Sample], ...]]:
    if use_map_style_loader:
        source_shuffle = callable(getattr(dataset, "_shuffle", None))
        resolved_count = sample_count
        if sample_count is not None or (shuffle and source_shuffle):
            resolved_count = resolve_setup_sample_count(dataset, sample_count)
            if sample_count != resolved_count:
                indexes = selected_index_prefix(
                    indexes,
                    resolved_count,
                    changed=True,
                )
        getitems = getattr(dataset, "__getitems__", None)
        groups: Iterable[Iterable[int]] = (indexes,)
        if shuffle and source_shuffle:
            if resolved_count is None:
                raise RuntimeError(
                    "source shuffle planning did not resolve a sample count."
                )
            groups = SourceIndexSampler(
                dataset,
                indexes,
                sample_count=resolved_count,
                num_shards=1,
                shard_id=0,
                seed=seed,
            ).index_groups()
        for group in groups:
            iterator = iter(group)
            while positions := tuple(sorted(islice(iterator, batch_size))):
                if callable(getitems):
                    samples = tuple(cast(Iterable[Sample], getitems(positions)))
                else:
                    samples = tuple(dataset[index] for index in positions)
                validate_batch_outputs(samples, len(positions))
                yield tuple(zip(positions, samples, strict=True))
        return
    yield from sample_index_batches(iter_shard(dataset, 1, 0), batch_size)


def _ordered_indexed_batches(
    batches: Iterable[Sequence[tuple[int, Sample]]],
) -> Iterator[tuple[tuple[int, Sample], ...]]:
    for batch in batches:
        yield tuple(sorted(batch, key=lambda item: item[0]))


def _validate_materializable_input(dataset: Any) -> None:
    from ...dataset.abc import AnyDataset
    from ...types import Source
    from ..manifest.schema import STORE_SCHEMA_VERSION
    from ..reader import StoreDataset, read_store_manifest

    dataset = _materialization_physical_input(dataset)
    if isinstance(dataset, StoreDataset):
        if dataset.manifest.schema_version != STORE_SCHEMA_VERSION:
            raise ValueError(
                f"Store schema_version {dataset.manifest.schema_version} is legacy "
                "and lacks provenance. Rematerialize or migrate the store before "
                "using it as materializer input."
            )
        return
    if isinstance(dataset, AnyDataset) and dataset.spec.source == Source.STORE:
        read_store_manifest(dataset.spec.path, legacy_policy="reject")


def _store_input_metadata(dataset: Any) -> dict[str, object] | None:
    from ...dataset.abc import AnyDataset
    from ...types import Source
    from ..reader import StoreDataset

    dataset = _materialization_physical_input(dataset)
    store: StoreDataset | None
    if isinstance(dataset, StoreDataset):
        store = dataset
    elif isinstance(dataset, AnyDataset) and dataset.spec.source == Source.STORE:
        prepared = dataset.dataset
        if not isinstance(prepared, StoreDataset):
            raise TypeError("store AnyDataset must prepare to StoreDataset.")
        store = prepared
    else:
        store = None
    if store is None:
        return None
    return {
        "schema_version": store.manifest.schema_version,
        "provenance": dict(store.manifest.provenance),
    }


def _select_sample(sample: Sample, schema: Schema) -> Sample:
    return select_sample(sample, schema)


def _combine_output_sample(left: Sample, right: Sample) -> Sample:
    return combine_samples(left, right, context="Materialized sample")


def _schema_views(schema: Schema) -> tuple[tuple[Role, Modality, View], ...]:
    views = (
        (role, modality, view)
        for (role, modality), requirement in schema.items()
        for view in requirement.views
    )
    return tuple(
        sorted(
            views,
            key=lambda item: (item[0].value, item[1].value, item[2].value),
        )
    )


def _resume_factory_identity(
    factory: object,
    semantic_id: str | None,
) -> object:
    if semantic_id is None:
        return callable_id(factory)
    return {
        "kind": "semantic",
        "id": semantic_id,
    }


def _close_resource(resource: object | None) -> None:
    if resource is None:
        return
    close = getattr(resource, "close", None)
    if callable(close):
        close()


def _close_resources_quietly(*resources: object | None) -> None:
    """Attempt every cleanup while preserving the active setup failure."""

    for resource in resources:
        try:
            _close_resource(resource)
        except BaseException:
            pass


def _abort_online_open(
    sink: FragmentOutputSink | None,
    provider: object | None,
    source: object | None,
    lock: FileLock | None,
) -> None:
    """Release partial online resources while preserving the setup failure."""

    if sink is not None:
        try:
            sink.abort()
        except BaseException:
            pass
    _close_resources_quietly(provider, source)
    if lock is not None:
        try:
            lock.__exit__(None, None, None)
        except BaseException:
            pass


def _commit_progress(dashboard: ProgressDashboard) -> Callable[[str, int], None]:
    def put(stage: str, count: int) -> None:
        dashboard.put(Progress(0, count, False, None, stage=stage))

    return put


def _dataset_id(output_dir: str | Path) -> str:
    return Path(output_dir).expanduser().name or "dataset"


def _staging_dir(
    output_dir: str | Path,
    staging_dir: str | Path | None,
) -> Path | None:
    if staging_dir is None:
        return None
    output = Path(output_dir).expanduser().resolve()
    staging = Path(staging_dir).expanduser().resolve()
    if output == staging or output in staging.parents or staging in output.parents:
        raise ValueError(
            "staging_dir and output_dir must be separate, non-nested paths."
        )
    return staging


def _output_contract(
    output: View | None,
    schema: Schema | None,
) -> tuple[View | None, Schema | None]:
    if (output is None) != (schema is None):
        raise ValueError("output and schema must be configured together.")
    if output is None or schema is None:
        return None, None
    modality = output_modality(output)
    if not isinstance(schema, Mapping):
        raise TypeError("schema must be a mapping or None.")
    normalized = dict(schema)
    if not normalized:
        raise ValueError("schema must not be empty.")
    for reference, requirement in normalized.items():
        if (
            not isinstance(reference, tuple)
            or len(reference) != 2
            or not isinstance(reference[0], Role)
            or not isinstance(reference[1], Modality)
        ):
            raise TypeError("schema keys must be (Role, Modality) tuples.")
        if not isinstance(requirement, reference[1].requirement_type()):
            raise TypeError(
                "schema requirement type must match its reference modality."
            )
    if not any(
        reference[1] is modality and output in requirement.views
        for reference, requirement in normalized.items()
    ):
        raise ValueError("schema must include the configured output view.")
    return output, normalized


def _validate_sample_indexes(
    indexes: Sequence[int],
    expected: int,
) -> tuple[int, ...]:
    if isinstance(indexes, (str, bytes, bytearray)) or not isinstance(
        indexes,
        Sequence,
    ):
        raise TypeError("sample_indexes must be a sequence of integers.")
    result: list[int] = []
    previous = -1
    for position, index in enumerate(indexes):
        if type(index) is not int:
            raise TypeError(f"sample_indexes[{position}] must be an integer.")
        if index <= previous:
            raise ValueError("sample_indexes must be strictly increasing.")
        if index < 0 or index >= expected:
            raise ValueError(
                f"sample_indexes[{position}] is outside the dataset: {index}."
            )
        result.append(index)
        previous = index
    return tuple(result)
