"""Immutable bindings for one-to-one materialized dataset views."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import auto
from pathlib import Path
from typing import Any, TypeVar

from .._io.locking import FileLease
from .._io.permissions import validate_permissions
from .._runtime.devices import Devices
from .._validation import optional_positive_float, positive_float
from ..dataset.batching import CostBatching
from ..permissions import WritePermissions
from ..runtime import Runtime
from ..types import Role, Schema, View
from ..types._enum import _StrEnum
from ._resources import own_materialization_resource
from .config import DEFAULT_MAX_SHARD_BYTES, DEFAULT_MAX_SHARD_SAMPLES
from .materialize.materializer import (
    MaterializationStatus,
    ModalityMaterializer,
    SampleMaterializer,
    ViewMaterializer,
)

_MaterializerT = TypeVar("_MaterializerT", bound=ViewMaterializer)


class MaterializedViewAccess(_StrEnum):
    """Permission role held by one materialized-view binding."""

    READ = auto()
    WRITE = auto()


class _NoopFileLease:
    """Lifecycle-compatible lease for readers on immutable read-only stores."""

    def acquire(self) -> _NoopFileLease:
        return self

    def __enter__(self) -> _NoopFileLease:  # noqa: PYI034
        return self.acquire()

    def __exit__(self, *_args: object) -> None:
        self.close()

    def close(self) -> None:
        return None

    def ensure_active(self) -> None:
        return None


@dataclass(frozen=True)
class ViewMaterializationOptions:
    """Execution-only options for a materialized view operation."""

    max_shard_samples: int = DEFAULT_MAX_SHARD_SAMPLES
    max_shard_bytes: int | None = DEFAULT_MAX_SHARD_BYTES
    batch_size: int = 1
    costs: Sequence[int] | Callable[[Any], int] | None = None
    cost_name: str = "cost"
    max_batch_memory: int | None = None
    cost_batching: CostBatching = field(default_factory=CostBatching)
    work_metrics: Mapping[str, Callable[[Any], int | float]] = field(
        default_factory=dict
    )
    fragment_samples: int | None = None
    num_workers: int = 0
    prefetch_factor: int | None = None
    write_workers: int = 1
    write_prefetch: int | None = None
    runtime: Runtime = field(default_factory=Runtime)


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
    access_lease: bool = True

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
        if self.selection_factory is not None and not callable(self.selection_factory):
            raise TypeError(
                "materialization selection_factory must be callable or None."
            )
        optional_positive_float("access_wait_timeout", self.access_wait_timeout)
        positive_float("access_poll_interval", self.access_poll_interval)
        validate_permissions(self.permissions)
        validate_permissions(self.cache_permissions)
        if type(self.access_lease) is not bool:
            raise TypeError("materialization access_lease must be a boolean.")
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
            raise TypeError("materialization options must be ViewMaterializationOptions.")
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
            **kwargs,
        )

    def open(
        self,
        options: ViewMaterializationOptions | None = None,
    ) -> Any:
        self._require(MaterializedViewAccess.READ, "open")
        lease = self._lease()
        lease.acquire()
        try:
            dataset = self._materializer(options).open(
                dataset_factory=self.dataset_factory,
                selection_factory=self.selection_factory,
            )
            return own_materialization_resource(dataset, lease)
        except BaseException:
            lease.close()
            raise

    def open_live(
        self,
        options: ViewMaterializationOptions | None = None,
        *,
        timeout: float | None = None,
        poll_interval: float = 0.1,
    ) -> Any:
        self._require(MaterializedViewAccess.READ, "open_live")
        lease = self._lease()
        lease.acquire()
        try:
            dataset = self._materializer(options).open_live(
                dataset_factory=self.dataset_factory,
                selection_factory=self.selection_factory,
                timeout=timeout,
                poll_interval=poll_interval,
            )
            return own_materialization_resource(dataset, lease)
        except BaseException:
            lease.close()
            raise

    def status(
        self,
        options: ViewMaterializationOptions | None = None,
    ) -> MaterializationStatus:
        with self._lease():
            return self._materializer(options).status(
                dataset_factory=self.dataset_factory
            )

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

    def _lease(self) -> FileLease | _NoopFileLease:
        if self.access is MaterializedViewAccess.READ and not self.access_lease:
            return _NoopFileLease()
        return FileLease(
            _access_lock_path(self.output_dir, self.access),
            mode=(
                "shared"
                if self.access is MaterializedViewAccess.READ
                else "exclusive"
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
    "MaterializedModalityBinding",
    "MaterializedSampleBinding",
    "MaterializedViewAccess",
    "MaterializedViewBinding",
    "ViewMaterializationOptions",
]
