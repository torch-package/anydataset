"""Immutable bindings for one-to-one materialized dataset views."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..dataset.batching import CostBatching
from ..runtime import Runtime
from ..types import Schema, View
from .config import DEFAULT_MAX_SHARD_BYTES, DEFAULT_MAX_SHARD_SAMPLES
from .materialize.materializer import MaterializationStatus, ViewMaterializer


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
class MaterializedViewBinding:
    """Complete lazy contract for one canonical materialized view.

    Constructing the binding and reading status never construct the provider.
    Every operation creates a fresh ``ViewMaterializer`` so resolving an
    ``input_id_factory`` cannot mutate the logical resource object.
    """

    output_dir: str | Path
    dataset_factory: Callable[[], Any] = field(repr=False, compare=False)
    provider_factory: Callable[[str], Any] = field(repr=False, compare=False)
    provider_id: str
    output: View
    schema: Schema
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

    def __post_init__(self) -> None:
        if not callable(self.dataset_factory):
            raise TypeError("materialized view dataset_factory must be callable.")
        if not callable(self.provider_factory):
            raise TypeError("materialized view provider_factory must be callable.")
        if self.selection_factory is not None and not callable(self.selection_factory):
            raise TypeError("materialized view selection_factory must be callable or None.")
        self.materializer()

    def materializer(
        self,
        options: ViewMaterializationOptions | None = None,
    ) -> ViewMaterializer:
        selected = ViewMaterializationOptions() if options is None else options
        if not isinstance(selected, ViewMaterializationOptions):
            raise TypeError("materialized view options must be ViewMaterializationOptions.")
        return ViewMaterializer(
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
        )

    def open(
        self,
        options: ViewMaterializationOptions | None = None,
    ) -> Any:
        return self.materializer(options).open(
            dataset_factory=self.dataset_factory,
            selection_factory=self.selection_factory,
        )

    def open_live(
        self,
        options: ViewMaterializationOptions | None = None,
        *,
        timeout: float | None = None,
        poll_interval: float = 0.1,
    ) -> Any:
        return self.materializer(options).open_live(
            dataset_factory=self.dataset_factory,
            selection_factory=self.selection_factory,
            timeout=timeout,
            poll_interval=poll_interval,
        )

    def status(
        self,
        options: ViewMaterializationOptions | None = None,
    ) -> MaterializationStatus:
        return self.materializer(options).status(dataset_factory=self.dataset_factory)

    def produce(
        self,
        options: ViewMaterializationOptions | None = None,
        *,
        device: str | Sequence[str] = "cpu",
        max_new_samples: int | None = None,
    ) -> MaterializationStatus:
        return self.materializer(options).produce(
            dataset_factory=self.dataset_factory,
            provider_factory=self.provider_factory,
            device=device,
            max_new_samples=max_new_samples,
        )


__all__ = ["MaterializedViewBinding", "ViewMaterializationOptions"]
