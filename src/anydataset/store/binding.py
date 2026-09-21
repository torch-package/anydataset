"""Immutable bindings for one-to-one materialized dataset views."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import auto
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from ..dataset.metadata import Field, Row
from ..dataset.cost.source import validate_cost_source
from .._runtime.producer import start_producer
from .._io.locking import FileLease
from .._io.permissions import validate_permissions
from .._runtime.devices import Devices
from .._validation import optional_positive_float, positive_float
from ..dataset.batching import CostBatching
from ..runtime import ProducerHandle, Runtime
from ..permissions import WritePermissions
from ..types import Role, Schema, View
from ..types.item import Sample
from ..types._enum import _StrEnum
from ._identity import normalize_identity_ignore_keys
from .config import DEFAULT_MAX_SHARD_BYTES, DEFAULT_MAX_SHARD_SAMPLES
from .materialize.materializer import (
    MaterializationStatus,
    ModalityMaterializer,
    SampleMaterializer,
    ViewMaterializer,
)
from .payload.integrity import IntegrityLevel


if TYPE_CHECKING:
    from ..dataset.cost.source import CostSource
    from ..dataset._costs import CostFn


_MaterializerT = TypeVar("_MaterializerT", bound=ViewMaterializer)


def _default_materialization_cost_batching() -> CostBatching:
    return CostBatching(ordered=True)


class MaterializedViewAccess(_StrEnum):
    """Permission role held by one materialized-view binding."""

    READ = auto()
    WRITE = auto()


@dataclass(frozen=True)
class ViewMaterializationOptions:
    """Execution-only options for a materialized view operation."""

    max_shard_samples: int = DEFAULT_MAX_SHARD_SAMPLES
    max_shard_bytes: int | None = DEFAULT_MAX_SHARD_BYTES
    batch_size: int = 1
    costs: CostSource | CostFn | None = None
    cost_name: str = "cost"
    max_batch_memory: int | None = None
    cost_batching: CostBatching = field(
        default_factory=_default_materialization_cost_batching
    )
    work_metrics: Mapping[str, Callable[[Any], int | float]] = field(
        default_factory=dict
    )
    metadata_fields: tuple[Field, ...] | None = None
    metadata_fn: Callable[[Sample], Row] | None = None
    metadata_block_samples: int = 8192
    inherit_metadata: bool = True
    # Resume onto a catalog committed without capture: backfill the prefix
    # metadata by re-reading committed payloads before live capture. Without
    # it, resuming a declared schema over a metadata-less catalog fails.
    metadata_backfill: bool = False
    # Rebind even when a catalog snapshot already exists (stale or wrong facts).
    metadata_backfill_replace: bool = False
    fragment_samples: int | None = None
    num_workers: int = 2
    prefetch_factor: int | None = 4
    write_workers: int = 1
    write_prefetch: int | None = None
    runtime: Runtime = field(default_factory=Runtime)
    # Generic materialization preserves append-only source order unless a
    # workflow opts into source-owned shuffling explicitly.
    shuffle: bool = False
    seed: int = 0
    payload_integrity_level: IntegrityLevel = "full"

    def __post_init__(self) -> None:
        validate_cost_source(self.costs)


@dataclass(frozen=True)
class _MaterializedBinding:
    """Shared permission and lifecycle contract for one materialization.

    Constructing a binding and reading status never construct the provider.
    Every operation creates a fresh internal materializer so resolving an
    ``input_id_factory`` cannot mutate the logical resource object.
    """

    output_dir: str | Path
    access: MaterializedViewAccess
    dataset_factory: Callable[[], Any] = field(repr=False, compare=False)
    provider_id: str
    output: View
    schema: Schema
    provider_factory: Callable[[str], Any] | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    split: str | None = None
    dataset_id: str | None = None
    keep_schema: Schema | None = None
    input_id: str | None = None
    input_id_factory: Callable[[Any], str] | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    selection_factory: Callable[[], Any] | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    staging_dir: str | Path | None = None
    access_wait_timeout: float | None = None
    access_poll_interval: float = 0.2
    permissions: WritePermissions | None = None
    cache_permissions: WritePermissions | None = None
    identity_ignore_keys: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not isinstance(self.access, MaterializedViewAccess):
            raise TypeError("materialization access must be MaterializedViewAccess.")
        if not callable(self.dataset_factory):
            raise TypeError("materialization dataset_factory must be callable.")
        if self.provider_factory is not None and not callable(self.provider_factory):
            raise TypeError(
                "materialization provider_factory must be callable or None."
            )
        if self.access is MaterializedViewAccess.READ:
            if self.provider_factory is not None:
                raise ValueError(
                    "read materialization bindings cannot configure provider_factory."
                )
        elif self.provider_factory is None:
            raise ValueError("write materialization bindings require provider_factory.")
        if not isinstance(self.identity_ignore_keys, frozenset):
            raise TypeError("identity_ignore_keys must be a frozenset of strings.")
        ignored = normalize_identity_ignore_keys(self.identity_ignore_keys)
        if self.access is MaterializedViewAccess.WRITE and ignored:
            raise ValueError(
                "write materialization bindings cannot ignore identity keys."
            )
        if self.selection_factory is not None and not callable(self.selection_factory):
            raise TypeError(
                "materialization selection_factory must be callable or None."
            )
        optional_positive_float("access_wait_timeout", self.access_wait_timeout)
        positive_float("access_poll_interval", self.access_poll_interval)
        validate_permissions(self.permissions)
        validate_permissions(self.cache_permissions)
        self._materializer()

    def _materializer(
        self,
        options: ViewMaterializationOptions | None = None,
    ) -> ViewMaterializer:
        raise NotImplementedError

    def _build_materializer(
        self,
        materializer: type[_MaterializerT],
        options: ViewMaterializationOptions | None,
        **kwargs: Any,
    ) -> _MaterializerT:
        selected = ViewMaterializationOptions() if options is None else options
        if not isinstance(selected, ViewMaterializationOptions):
            raise TypeError(
                "materialization options must be ViewMaterializationOptions."
            )
        return materializer(
            self.output_dir,
            split=self.split,
            max_shard_samples=selected.max_shard_samples,
            max_shard_bytes=selected.max_shard_bytes,
            batch_size=selected.batch_size,
            costs=selected.costs,
            cost_name=selected.cost_name,
            max_batch_memory=selected.max_batch_memory,
            cost_batching=selected.cost_batching,
            work_metrics=selected.work_metrics,
            shuffle=selected.shuffle,
            seed=selected.seed,
            payload_integrity_level=selected.payload_integrity_level,
            metadata_fields=selected.metadata_fields,
            metadata_fn=selected.metadata_fn,
            metadata_block_samples=selected.metadata_block_samples,
            inherit_metadata=selected.inherit_metadata,
            metadata_backfill=selected.metadata_backfill,
            metadata_backfill_replace=selected.metadata_backfill_replace,
            fragment_samples=selected.fragment_samples,
            num_workers=selected.num_workers,
            prefetch_factor=selected.prefetch_factor,
            write_workers=selected.write_workers,
            write_prefetch=selected.write_prefetch,
            runtime=selected.runtime,
            keep_schema=self.keep_schema,
            input_id=self.input_id,
            input_id_factory=self.input_id_factory,
            provider_id=self.provider_id,
            output=self.output,
            schema=self.schema,
            staging_dir=self.staging_dir,
            dataset_id=self.dataset_id,
            permissions=self.permissions,
            cache_permissions=self.cache_permissions,
            identity_ignore_keys=self.identity_ignore_keys,
            **kwargs,
        )

    def open(
        self,
        options: ViewMaterializationOptions | None = None,
    ) -> Any:
        self._require(MaterializedViewAccess.READ, "open")
        return self._materializer(options).open(
            dataset_factory=self.dataset_factory,
            selection_factory=self.selection_factory,
        )

    def segment_catalog_id(self) -> str | None:
        """Identify the bound append-only catalog without opening its store."""

        return self._materializer().segment_catalog_id()

    def open_live(
        self,
        options: ViewMaterializationOptions | None = None,
        *,
        timeout: float | None = None,
        poll_interval: float = 0.1,
    ) -> Any:
        self._require(MaterializedViewAccess.READ, "open_live")
        return self._materializer(options).open_live(
            dataset_factory=self.dataset_factory,
            selection_factory=self.selection_factory,
            timeout=timeout,
            poll_interval=poll_interval,
        )

    def status(
        self,
        options: ViewMaterializationOptions | None = None,
    ) -> MaterializationStatus:
        if self.access is MaterializedViewAccess.READ:
            return self._materializer(options).status()
        return self._materializer(options).status(dataset_factory=self.dataset_factory)

    def produce(
        self,
        options: ViewMaterializationOptions | None = None,
        *,
        device: Devices = "cpu",
        max_new_samples: int | None = None,
    ) -> MaterializationStatus:
        self._require(MaterializedViewAccess.WRITE, "produce")
        provider_factory = self.provider_factory
        if provider_factory is None:
            raise RuntimeError("write materialization provider_factory is missing.")
        with self._lease():
            return self._materializer(options).produce(
                dataset_factory=self.dataset_factory,
                provider_factory=provider_factory,
                device=device,
                max_new_samples=max_new_samples,
            )

    def start(
        self,
        options: ViewMaterializationOptions | None = None,
        *,
        device: Devices = "cpu",
        max_new_samples: int | None = None,
    ) -> ProducerHandle[MaterializationStatus]:
        """Start one bounded producer call in a background process."""

        self._require(MaterializedViewAccess.WRITE, "start")
        provider_factory = self.provider_factory
        if provider_factory is None:
            raise RuntimeError("write materialization provider_factory is missing.")
        selected = ViewMaterializationOptions() if options is None else options
        if not isinstance(selected, ViewMaterializationOptions):
            raise TypeError(
                "materialization options must be ViewMaterializationOptions."
            )
        return start_producer(
            partial(
                self.produce,
                selected,
                device=device,
                max_new_samples=max_new_samples,
            ),
            start_method=selected.runtime.process_start_method,
            label="materialization",
        )

    def write(
        self,
        options: ViewMaterializationOptions | None = None,
        *,
        devices: Devices = "auto",
        sample_indexes: Sequence[int] | None = None,
        max_new_samples: int | None = None,
        finalize: bool = True,
    ) -> Path | MaterializationStatus:
        """Run one complete or explicitly bounded write under WRITE access."""

        self._require(MaterializedViewAccess.WRITE, "write")
        provider_factory = self.provider_factory
        if provider_factory is None:
            raise RuntimeError("write materialization provider_factory is missing.")
        with self._lease():
            return self._materializer(options).write(
                dataset_factory=self.dataset_factory,
                provider_factory=provider_factory,
                devices=devices,
                sample_indexes=sample_indexes,
                max_new_samples=max_new_samples,
                finalize=finalize,
            )

    def _require(self, access: MaterializedViewAccess, operation: str) -> None:
        if self.access is access:
            return
        raise PermissionError(
            f"Materialization {operation}() requires {access.value!r} access; "
            f"binding has {self.access.value!r} access."
        )

    def _lease(self) -> FileLease:
        return FileLease(
            _access_lock_path(self.output_dir, self.access),
            mode=(
                "shared" if self.access is MaterializedViewAccess.READ else "exclusive"
            ),
            wait_timeout=self.access_wait_timeout,
            poll_interval=self.access_poll_interval,
            permissions=self.permissions,
        )


@dataclass(frozen=True)
class MaterializedViewBinding(_MaterializedBinding):
    """Permission-bound materialization of one derived view."""

    def _materializer(
        self,
        options: ViewMaterializationOptions | None = None,
    ) -> ViewMaterializer:
        return self._build_materializer(ViewMaterializer, options)


@dataclass(frozen=True)
class MaterializedSampleBinding(_MaterializedBinding):
    """Permission-bound materialization of complete provider output samples."""

    def _materializer(
        self,
        options: ViewMaterializationOptions | None = None,
    ) -> SampleMaterializer:
        return self._build_materializer(SampleMaterializer, options)


@dataclass(frozen=True)
class MaterializedModalityBinding(_MaterializedBinding):
    """Permission-bound materialization of one modality for selected roles."""

    roles: frozenset[Role] | None = None

    def __post_init__(self) -> None:
        if self.roles is not None:
            if not isinstance(self.roles, frozenset):
                raise TypeError("materialization roles must be a frozenset or None.")
            if not self.roles:
                raise ValueError("materialization roles must not be empty.")
            if any(not isinstance(role, Role) for role in self.roles):
                raise TypeError("materialization roles must contain only Role values.")
        super().__post_init__()

    def _materializer(
        self,
        options: ViewMaterializationOptions | None = None,
    ) -> ModalityMaterializer:
        return self._build_materializer(
            ModalityMaterializer,
            options,
            roles=self.roles,
        )


def _access_lock_path(
    output_dir: str | Path,
    access: MaterializedViewAccess,
) -> Path:
    root = Path(output_dir).expanduser().resolve()
    return root.parent / f".{root.name}.access-{access.value}.lock"


__all__ = [
    "MaterializedViewAccess",
    "MaterializedModalityBinding",
    "MaterializedSampleBinding",
    "MaterializedViewBinding",
    "ViewMaterializationOptions",
]
