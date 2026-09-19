from __future__ import annotations

import operator
import os
from importlib import import_module
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast, runtime_checkable
from uuid import uuid4

from torch.utils.data import Dataset, IterableDataset, get_worker_info

from .._io.permissions import use_permissions, validate_permissions
from .._runtime.sharding import (
    Shard,
    iter_map_style_range,
    iter_map_style_shard,
    runtime_shard,
    validate_range,
    validate_shard,
    validated_range_rows,
)
from ..permissions import WritePermissions
from .._validation import positive_int
from ..resolver import resolve_spec, split_name_and_split
from ..types import Preset, Source, Spec, source_key
from ..types._sample import select as select_sample
from ..types.item import Modality, Role, View
from ._ddp import broadcast_rank_length, minimum_rank_length
from ._identity import SampleIdentity, resolve_sample_ids
from ._shuffle import (
    active_shuffle_prefix,
    contiguous_rank_range,
    index_groups,
    planned_shuffle_length,
    rank_local_shuffle_groups,
)
from .audit import audit_enabled, audit_event
from .loading import LoadingPlan

if TYPE_CHECKING:
    from ..cache import CacheManager
    from ..types.item import Sample, Schema, Transforms
    from .source.protocol import DatasetSource, DirectDatasetSource


_DEFAULT_MAX_SHARD_SAMPLES = 100_000
_DEFAULT_SHUFFLE_GROUP_SAMPLES = 4096


@runtime_checkable
class _IndexGrouped(Protocol):
    def iter_index_groups(self) -> Iterator[Sequence[int]]: ...


@runtime_checkable
class _IndexedRange(Protocol):
    def iter_indexed_range(
        self,
        start: int,
        stop: int,
    ) -> Iterable[tuple[int, Any]]: ...


class _RuntimeSharded(Protocol):
    def iter_runtime_shard(self, shard: Shard) -> Iterator[Sample]: ...


@runtime_checkable
class _StoreViewsSource(Protocol):
    views: tuple[tuple[Role, Modality, View], ...] | None


class _DatasetOperations:
    def __iter__(self) -> Iterator[Sample]:
        shard = runtime_shard()
        dataset = cast(_RuntimeSharded, self)
        yield from dataset.iter_runtime_shard(shard)

    def _default_write_split(self) -> str | None:
        return None

    def write(
        self,
        output_dir: str | Path,
        *,
        dataset_id: str | None = None,
        split: str | None = None,
        views: tuple[tuple[Role, Modality, View], ...] | None = None,
        max_shard_samples: int = _DEFAULT_MAX_SHARD_SAMPLES,
        max_shard_bytes: int | None = None,
        num_shards: int = 1,
        num_workers: int = 0,
        prefetch_factor: int | None = None,
        dataset_factory: Callable[[], Any] | None = None,
        permissions: WritePermissions | None = None,
    ) -> Path:
        return _write_dataset(
            self,
            output_dir,
            dataset_id=dataset_id,
            split=self._default_write_split() if split is None else split,
            views=views,
            max_shard_samples=max_shard_samples,
            max_shard_bytes=max_shard_bytes,
            num_shards=num_shards,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            dataset_factory=dataset_factory,
            permissions=permissions,
        )


class _Base(_DatasetOperations, ABC):
    def __init__(
        self,
        spec: str | Spec,
        parse_fn: Callable[[Any], Sample] | None = None,
        transforms: Transforms | None = None,
        *,
        cache_permissions: WritePermissions | None = None,
    ) -> None:
        _reject_preset_input(spec)
        self.spec = resolve_spec(spec)
        self._cache_manager = None
        self._dataset = None
        self._scoped_pid: int | None = None
        self._scoped_cache: Path | None = None
        self._scoped_closed = False
        self._scoped_max_bytes: int | None = None
        self._source: DatasetSource | DirectDatasetSource | None = None
        self.cache_permissions = validate_permissions(cache_permissions)
        if parse_fn is not None and not callable(parse_fn):
            raise TypeError("parse_fn must be callable or None.")
        self.parse_fn = _identity_sample if parse_fn is None else parse_fn
        self.transforms = None if transforms is None else dict(transforms)

    def prepare(self) -> Any:
        if self._scoped_pid is not None:
            if self._scoped_pid != os.getpid():
                raise RuntimeError("scoped datasets cannot cross process boundaries")
            if self._scoped_closed:
                raise RuntimeError("scoped dataset is closed")
        if self._dataset is not None:
            return self._dataset

        operation_id = f"dataset-prepare-{uuid4().hex}"
        source_name = source_key(self.spec.source)
        execution_scope = "worker" if get_worker_info() is not None else "foreground"
        blocks_train_loop = execution_scope == "foreground"
        started = time.perf_counter_ns()
        audit_event(
            "prepare_start",
            dataset=self.spec.id,
            source=source_name,
            operation_id=operation_id,
            execution_scope=execution_scope,
            blocks_train_loop=blocks_train_loop,
        )
        try:
            # Source resolution can import a backend or validate its factory.
            # Keep it inside the span so registry/import failures have a
            # terminal prepare_error record just like cache/open failures.
            source = self.source
            with use_permissions(self.cache_permissions):
                from .source.protocol import DirectDatasetSource, ScopedDatasetSource

                if self._scoped_cache is not None:
                    if not isinstance(source, ScopedDatasetSource):
                        raise TypeError("source does not support scoped preparation")
                    self._dataset = source.prepare_scoped(
                        self.spec, self._scoped_cache, max_bytes=self._scoped_max_bytes
                    )
                elif isinstance(source, DirectDatasetSource):
                    self._dataset = source.open(self.spec)
                else:
                    cache = self.cache_manager.prepare(self.spec)
                    self._dataset = source.prepare(self.spec, cache.cache_path)
        except BaseException as error:
            audit_event(
                "prepare_error",
                dataset=self.spec.id,
                source=source_name,
                operation_id=operation_id,
                execution_scope=execution_scope,
                blocks_train_loop=blocks_train_loop,
                latency_ms=(time.perf_counter_ns() - started) / 1_000_000.0,
                error_type=type(error).__name__,
                error=str(error)[:500],
            )
            raise
        audit_event(
            "prepare_done",
            dataset=self.spec.id,
            source=source_name,
            operation_id=operation_id,
            execution_scope=execution_scope,
            blocks_train_loop=blocks_train_loop,
            latency_ms=(time.perf_counter_ns() - started) / 1_000_000.0,
        )
        return self._dataset

    @property
    def cache_manager(self) -> CacheManager:
        if self._cache_manager is None:
            from ..cache import CacheManager

            self._cache_manager = CacheManager(cache_permissions=self.cache_permissions)
        return self._cache_manager

    @property
    def dataset(self) -> Any:
        return self.prepare()

    @property
    def source(self) -> DatasetSource | DirectDatasetSource:
        if self._source is None:
            from .source.registry import create_source

            self._source = create_source(self.spec.source)
        return self._source

    def __getstate__(self) -> dict[str, Any]:
        if self._scoped_pid is not None:
            raise TypeError("scoped datasets cannot be pickled or sent to workers")
        state = dict(self.__dict__)
        state["_cache_manager"] = None
        # Physical datasets are reopened in the process that unpickles this
        # object (for example a ``spawn`` DataLoader worker).  Remember whether
        # the source had already been prepared so wrapper guards can distinguish
        # an intentional worker reopen from a foreground wrapper built around a
        # never-prepared source.  The actual cached dataset remains omitted from
        # the pickle as before.
        state["_prepared_before_pickle"] = self._dataset is not None
        state["_dataset"] = None
        state["_source"] = self.source
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        vars(self).update(state)
        self.cache_permissions = validate_permissions(state.get("cache_permissions"))
        self._cache_manager = None
        self._dataset = None
        self._scoped_pid = None
        self._scoped_cache = None
        self._scoped_closed = False
        self._scoped_max_bytes = None
        prepared_before_pickle = state.get("_prepared_before_pickle", False)
        if type(prepared_before_pickle) is not bool:
            raise TypeError("_prepared_before_pickle must be a boolean when provided.")
        # Legacy pickles do not carry this marker and therefore retain the
        # conservative fail-fast behavior for an unprepared source.
        self._prepared_before_pickle = prepared_before_pickle

    def transform_sample(self, sample: Sample) -> Sample:
        if self.transforms is None:
            return sample
        transformed = dict(sample)
        for reference, transform in self.transforms.items():
            transformed[reference] = transform(sample[reference])
        return transformed

    def _default_write_split(self) -> str | None:
        return self.spec.split

    @staticmethod
    def resolve_sample(sample: Sample, schema: Schema) -> Sample:
        return select_sample(sample, schema)

    def _iter_native_source_shard(
        self,
        dataset: object,
        *,
        num_shards: int,
        shard_id: int,
        sample_count: int | None,
    ) -> Iterator[tuple[int, Sample]] | None:
        from .source.protocol import _native_shard

        rows = _native_shard(
            self.source,
            dataset,
            num_shards=num_shards,
            shard_id=shard_id,
            sample_count=sample_count,
        )
        if rows is None:
            return None
        return self._iter_sample_rows(rows)

    def _iter_sample_rows(
        self,
        rows: Iterator[tuple[int, Any]],
    ) -> Iterator[tuple[int, Sample]]:
        for index, row in rows:
            yield index, self.transform_sample(self.parse_fn(row))


class IterableAnyDataset(_Base, IterableDataset):
    def iter_rows(self) -> Iterator[Any]:
        yield from self.dataset

    def iter_runtime_shard(self, shard: Shard) -> Iterator[Sample]:
        # A modulo fallback makes every worker consume the complete stream.
        # Keep it available only to callers that explicitly opt in, and fail
        # fast for the runtime path where it would multiply I/O and delay the
        # first batch on higher shard indexes. The single-shard path intentionally
        # calls the public method without the newer keyword so older subclasses
        # overriding ``iter_shard(num_shards, shard_id)`` keep working.
        if shard.count > 1:
            from .source.protocol import ShardingSource

            source = self.source
            if not isinstance(source, ShardingSource):
                raise RuntimeError(self._runtime_shard_error(shard))
            native = self._iter_native_source_shard(
                self.dataset,
                num_shards=shard.count,
                shard_id=shard.index,
                sample_count=None,
            )
            if native is None:
                raise RuntimeError(self._runtime_shard_error(shard))
            for _index, sample in native:
                yield sample
            return

        # A single runtime shard is the ordinary full-stream iteration. It is
        # safe to opt into the sequential fallback here because no sibling
        # worker would duplicate the scan. Preserve legacy subclass overrides
        # that do not accept the optional keyword.
        if type(self).iter_shard is IterableAnyDataset.iter_shard:
            rows = self.iter_shard(
                shard.count,
                shard.index,
                allow_scan_fallback=True,
            )
        else:
            rows = self.iter_shard(shard.count, shard.index)
        for _index, sample in rows:
            yield sample

    @staticmethod
    def _runtime_shard_error(shard: Shard) -> str:
        return (
            "IterableAnyDataset requires a source-native shard for runtime "
            f"sharding ({shard.count=}, {shard.index=}); modulo scan fallback "
            "is available only through explicit iter_shard(..., "
            "allow_scan_fallback=True)."
        )

    def iter_shard(
        self,
        num_shards: int,
        shard_id: int,
        *,
        allow_scan_fallback: bool = False,
    ) -> Iterator[tuple[int, Sample]]:
        validate_shard(num_shards, shard_id)
        if not isinstance(allow_scan_fallback, bool):
            raise TypeError("allow_scan_fallback must be a bool.")
        if not allow_scan_fallback:
            from .source.protocol import ShardingSource

            # Check the source contract before evaluating ``self.dataset``.
            # Source preparation may itself build a complete cache, which is
            # precisely the blocking work strict runtime sharding must avoid
            # when no native shard can ever be provided.
            if not isinstance(self.source, ShardingSource):
                raise RuntimeError(
                    self._runtime_shard_error(Shard(count=num_shards, index=shard_id))
                )
        native = self._iter_native_source_shard(
            self.dataset,
            num_shards=num_shards,
            shard_id=shard_id,
            sample_count=None,
        )
        if native is not None:
            yield from native
            return

        if not allow_scan_fallback:
            raise RuntimeError(
                self._runtime_shard_error(Shard(count=num_shards, index=shard_id))
            )

        for index, row in enumerate(self.iter_rows()):
            if index % num_shards == shard_id:
                yield index, self.transform_sample(self.parse_fn(row))


class MapStyleABC(_DatasetOperations, Dataset, ABC):
    @abstractmethod
    def __len__(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def __getitem__(self, index: int) -> Sample:
        raise NotImplementedError

    @property
    def sample_identity_stable(self) -> bool:
        """Whether ``sample_id`` values are stable source-native lineage keys.

        Durable artifacts (decision catalogs, cost manifests) reject datasets
        whose identity can silently change; override this to report ``False``
        when ``sample_id()`` may degrade to positional keys.
        """

        return callable(getattr(self, "sample_id", None))

    def loading(self, preset: str = "sequential") -> LoadingPlan:
        """Return a configurable loading plan builder for this dataset."""

        return LoadingPlan.create(self, preset=preset)

    def cost_row(self, index: int) -> Any:
        """Return the lightweight row passed to callable dataloader costs.

        A cost row is an explicit capability.  Falling back to ``self[index]``
        here is unsafe because ``__getitem__`` may decode a large payload (and
        can even have side effects).  Dataset implementations that want
        callable costs must provide a cheap, stable row accessor explicitly.
        """

        del index
        raise NotImplementedError(
            f"{type(self).__qualname__} does not provide cost_row(); "
            "implement cost_row() or use an explicit indexed CostSource"
        )

    def refresh(self) -> DatasetGrowth | None:
        """Refresh a dataset view before planning, returning append-only growth."""

        return None

    def _planning_length(self) -> int:
        """Return the fixed sample prefix used by one loader plan."""

        return len(self)

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        prefix = active_shuffle_prefix()
        sample_count = (
            self._planning_length()
            if prefix is None
            else planned_shuffle_length(len(self))
        )
        if not shuffle:
            yield contiguous_rank_range(sample_count, num_replicas, rank)
            return
        yield from rank_local_shuffle_groups(
            index_groups(sample_count, _DEFAULT_SHUFFLE_GROUP_SAMPLES),
            sample_count=sample_count,
            shuffle=True,
            seed=seed,
            epoch=epoch,
            num_replicas=num_replicas,
            rank=rank,
        )

    def iter_shard(
        self,
        num_shards: int,
        shard_id: int,
    ) -> Iterator[tuple[int, Sample]]:
        yield from iter_map_style_shard(self, num_shards, shard_id)

    def iter_indexed_range(
        self,
        start: int,
        stop: int,
    ) -> Iterator[tuple[int, Sample]]:
        yield from iter_map_style_range(self, start, stop)

    def iter_runtime_shard(self, shard: Shard) -> Iterator[Sample]:
        usable = len(self) // shard.rank_count * shard.rank_count
        if shard.flat_count > 1:
            for index, sample in self.iter_shard(
                shard.flat_count,
                shard.flat_index,
            ):
                if index < usable:
                    yield sample
            return

        for _index, sample in self.iter_indexed_range(0, usable):
            yield sample


@dataclass(frozen=True)
class DatasetGrowth:
    """One append-only logical length transition."""

    previous_length: int
    current_length: int

    def __post_init__(self) -> None:
        for name, value in (
            ("previous_length", self.previous_length),
            ("current_length", self.current_length),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value < 0:
                raise ValueError(f"{name} must be non-negative.")
        if self.current_length <= self.previous_length:
            raise ValueError("dataset growth must append at least one sample.")

    @property
    def added_length(self) -> int:
        return self.current_length - self.previous_length


class AppendOnlyMapStyleABC(MapStyleABC, ABC):
    """Map-style dataset whose accepted updates preserve every existing index."""

    def refresh(self) -> DatasetGrowth | None:
        previous_length = len(self)
        self._refresh_impl()
        current_length = len(self)
        if current_length < previous_length:
            raise RuntimeError("append-only dataset length decreased during refresh.")
        if current_length == previous_length:
            return None
        return DatasetGrowth(previous_length, current_length)

    def _planning_length(self) -> int:
        return minimum_rank_length(len(self))

    def _position(self, index: int) -> int:
        position = operator.index(index)
        length = len(self)
        if position >= length:
            self.refresh()
            length = len(self)
        return _map_position(position, length)

    @abstractmethod
    def _refresh_impl(self) -> None:
        """Atomically install an append-only successor, if one is available."""

        raise NotImplementedError


class LiveMapStyleABC(AppendOnlyMapStyleABC, ABC):
    """Public lifecycle contract for append-only live dataset readers."""

    def _planning_length(self) -> int:
        """Broadcast one setup-time committed prefix to every DDP rank."""

        return broadcast_rank_length(len(self))

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        """Reuse one captured live prefix and wait for lagging readers."""

        prefix = active_shuffle_prefix()
        if prefix is None:
            yield from super()._shuffle(
                shuffle=shuffle,
                seed=seed,
                epoch=epoch,
                num_replicas=num_replicas,
                rank=rank,
            )
            return
        current = len(self)
        if current < prefix:
            self.wait_until(prefix)
            current = len(self)
        sample_count = planned_shuffle_length(current)
        if not shuffle:
            yield contiguous_rank_range(sample_count, num_replicas, rank)
            return
        yield from rank_local_shuffle_groups(
            index_groups(sample_count, _DEFAULT_SHUFFLE_GROUP_SAMPLES),
            sample_count=sample_count,
            shuffle=True,
            seed=seed,
            epoch=epoch,
            num_replicas=num_replicas,
            rank=rank,
        )

    @property
    @abstractmethod
    def sealed(self) -> bool:
        """Whether the reader can no longer publish additional samples."""

        raise NotImplementedError

    @abstractmethod
    def wait_until(self, count: int, *, timeout: float | None = None) -> None:
        """Wait until at least ``count`` samples are visible."""

        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Release resources owned by the live reader."""

        raise NotImplementedError


class AnyDataset(_Base, MapStyleABC):
    @contextmanager
    def prepared(
        self, cache_dir: str | Path, *, max_bytes: int | None = None
    ) -> Iterator[AnyDataset]:
        """Open fresh, process-local rows in caller-owned temporary storage.

        The cache stays partitioned by physical Spec identity. This context
        closes rows, but never deletes the caller's files or imposes a quota.
        VirtualDisk staging owns both when used through ``stage.prepare``.
        Rows/raw handles must not escape the context. The dataset cannot be
        reopened (including implicitly in workers) after leaving this scope.
        """
        from .source.protocol import ScopedDatasetSource

        if self._dataset is not None or self._scoped_pid is not None:
            raise RuntimeError("scoped preparation requires a fresh dataset")
        if not isinstance(self.source, ScopedDatasetSource):
            raise TypeError("source does not support scoped preparation")
        self._scoped_max_bytes = (
            None if max_bytes is None else positive_int("max_bytes", max_bytes)
        )
        self._scoped_cache = (
            Path(cache_dir).expanduser().resolve() / self.spec.cache_relpath
        )
        self._scoped_pid = os.getpid()
        try:
            self.prepare()
            yield self
        finally:
            self.close()

    @property
    def sample_identity_stable(self) -> bool:
        # The positional ``spec:<id>:<position>`` fallback changes silently
        # when the physical source reorders, inserts, or deletes rows.  Only
        # a prepared source with a native ``sample_id`` provides durable
        # lineage keys.
        dataset = self._dataset
        return dataset is not None and callable(getattr(dataset, "sample_id", None))

    @property
    def selected_store_views(
        self,
    ) -> tuple[tuple[Role, Modality, View], ...] | None:
        if self.spec.source != Source.STORE:
            return None
        source = self.source
        if not isinstance(source, _StoreViewsSource):
            raise TypeError("store datasets require a source with selected views.")
        return source.views

    def close(self) -> None:
        """Release resources held by the prepared physical dataset, if any."""

        if self._scoped_pid is not None and self._scoped_pid != os.getpid():
            raise RuntimeError("scoped datasets cannot cross process boundaries")
        dataset = self._dataset
        try:
            close = getattr(dataset, "close", None)
            if callable(close):
                close()
        finally:
            if self._scoped_pid is not None:
                self._dataset = None
                self._scoped_closed = True

    def __enter__(self) -> AnyDataset:
        self.prepare()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    @classmethod
    def from_store(
        cls,
        path: str | Path,
        split: str | None = None,
        *,
        views: tuple[tuple[Role, Modality, View], ...] | None = None,
        transforms: Transforms | None = None,
        legacy_policy: str = "reject",
        unsafe_pickle_payloads: bool = False,
        file_mode: Literal["path", "bytes"] = "bytes",
        max_cached_groups: int = 2,
        cache_permissions: WritePermissions | None = None,
    ) -> AnyDataset:
        """Open a canonical store while loading only the selected views."""

        if views is not None and not isinstance(views, tuple):
            raise TypeError("views must be a tuple or None.")
        if type(unsafe_pickle_payloads) is not bool:
            raise TypeError("unsafe_pickle_payloads must be a boolean.")
        if not isinstance(file_mode, str):
            raise TypeError("file_mode must be a string.")
        if file_mode not in {"path", "bytes"}:
            raise ValueError("file_mode must be 'path' or 'bytes'.")
        if isinstance(max_cached_groups, bool) or not isinstance(
            max_cached_groups, int
        ):
            raise TypeError("max_cached_groups must be an integer.")
        if max_cached_groups <= 0:
            raise ValueError("max_cached_groups must be positive.")
        from .source.registry import create_source

        load_options: dict[str, object] = {}
        if legacy_policy != "reject":
            load_options["legacy_policy"] = legacy_policy
        if unsafe_pickle_payloads:
            load_options["unsafe_pickle_payloads"] = True
        if file_mode != "bytes":
            load_options["file_mode"] = file_mode
        if max_cached_groups != 2:
            load_options["max_cached_groups"] = max_cached_groups
        dataset = cls(
            Spec(
                source=Source.STORE,
                path=str(path),
                split=split,
                load_options=load_options,
            ),
            transforms=transforms,
            cache_permissions=cache_permissions,
        )
        source = create_source(Source.STORE)
        if not isinstance(source, _StoreViewsSource):
            raise TypeError("store datasets require a source with selected views.")
        source.views = views
        dataset._source = source
        return dataset

    @classmethod
    def preset(
        cls,
        preset: str | Preset,
        split: str | None = None,
        *,
        transforms: Transforms | None = None,
        cache_permissions: WritePermissions | None = None,
        **load_options: Any,
    ) -> AnyDataset:
        from ..presets.registry import _create_map_preset

        return _create_map_preset(
            Preset(preset),
            split=split,
            transforms=transforms,
            cache_permissions=cache_permissions,
            **load_options,
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def iter_runtime_shard(self, shard: Shard) -> Iterator[Sample]:
        """Iterate one runtime shard without an upfront map-length probe.

        ``MapStyleABC.iter_runtime_shard`` computes the distributed tail
        boundary from ``len(self)`` before asking a source-native shard for its
        first row.  For an ``AnyDataset`` that length call can be a remote
        cardinality query even when the source can already stream an indexed
        shard.  Prefer the native source contract and defer the final length
        (and tail) check until the native iterator is exhausted.  Sources
        without a native shard retain the established map-style path.
        """

        from .source.protocol import ShardingSource

        if isinstance(self.source, ShardingSource):
            dataset = self.dataset
            native = self._iter_native_shard_for_runtime(
                shard.flat_count,
                shard.flat_index,
            )
            if native is not None:
                yield from _iter_runtime_native_shard_rows(
                    native,
                    dataset=dataset,
                    shard=shard,
                )
                return
        yield from super().iter_runtime_shard(shard)

    def _iter_native_shard_for_runtime(
        self,
        num_shards: int,
        shard_id: int,
    ) -> Iterator[tuple[int, Sample]] | None:
        """Return source-native rows without a cardinality probe.

        The parallel runtime can call this private capability directly so it
        does not route through ``iter_shard`` and perform a second deferred
        tail validation.  Returning ``None`` keeps non-native sources on the
        established map-style fallback path.
        """

        # A subclass may provide its own public shard semantics. Do not let
        # the runtime's private fast path silently bypass that override.
        if type(self).iter_shard is not AnyDataset.iter_shard:
            return None
        from .source.protocol import ShardingSource

        if not isinstance(self.source, ShardingSource):
            return None
        return self._iter_native_source_shard(
            self.dataset,
            num_shards=num_shards,
            shard_id=shard_id,
            sample_count=None,
        )

    def __getitem__(self, index: int) -> Sample:
        if not audit_enabled():
            self.global_index(index)
            raw = self.dataset[index]
            return self.transform_sample(self.parse_fn(raw))

        global_index = self.global_index(index)
        dataset_access_id = uuid4().hex
        raw_operation_id = f"{dataset_access_id}:raw"
        parse_operation_id = f"{dataset_access_id}:parse"
        execution_scope = "worker" if get_worker_info() is not None else "foreground"
        blocks_train_loop = execution_scope == "foreground"
        raw_started = time.perf_counter_ns()
        audit_event(
            "raw_read_start",
            dataset=self.spec.id,
            source=source_key(self.spec.source),
            index=index,
            global_index=global_index,
            dataset_access_id=dataset_access_id,
            operation_id=raw_operation_id,
            execution_scope=execution_scope,
            blocks_train_loop=blocks_train_loop,
        )
        try:
            raw = self.dataset[index]
        except BaseException as error:
            audit_event(
                "raw_read_error",
                dataset=self.spec.id,
                source=source_key(self.spec.source),
                index=index,
                global_index=global_index,
                dataset_access_id=dataset_access_id,
                operation_id=raw_operation_id,
                execution_scope=execution_scope,
                blocks_train_loop=blocks_train_loop,
                latency_ms=(time.perf_counter_ns() - raw_started) / 1_000_000.0,
                error_type=type(error).__name__,
                error=str(error)[:500],
            )
            raise
        audit_event(
            "raw_read_done",
            dataset=self.spec.id,
            source=source_key(self.spec.source),
            index=index,
            global_index=global_index,
            dataset_access_id=dataset_access_id,
            operation_id=raw_operation_id,
            execution_scope=execution_scope,
            blocks_train_loop=blocks_train_loop,
            latency_ms=(time.perf_counter_ns() - raw_started) / 1_000_000.0,
        )

        parse_started = time.perf_counter_ns()
        audit_event(
            "parse_start",
            dataset=self.spec.id,
            index=index,
            global_index=global_index,
            dataset_access_id=dataset_access_id,
            operation_id=parse_operation_id,
            execution_scope=execution_scope,
            blocks_train_loop=blocks_train_loop,
        )
        try:
            sample = self.transform_sample(self.parse_fn(raw))
        except BaseException as error:
            audit_event(
                "parse_error",
                dataset=self.spec.id,
                index=index,
                global_index=global_index,
                dataset_access_id=dataset_access_id,
                operation_id=parse_operation_id,
                execution_scope=execution_scope,
                blocks_train_loop=blocks_train_loop,
                latency_ms=(time.perf_counter_ns() - parse_started) / 1_000_000.0,
                error_type=type(error).__name__,
                error=str(error)[:500],
            )
            raise
        audit_event(
            "parse_done",
            dataset=self.spec.id,
            index=index,
            global_index=global_index,
            dataset_access_id=dataset_access_id,
            operation_id=parse_operation_id,
            execution_scope=execution_scope,
            blocks_train_loop=blocks_train_loop,
            latency_ms=(time.perf_counter_ns() - parse_started) / 1_000_000.0,
        )
        return sample

    def sample_id(self, index: int) -> str:
        position = _map_position(index, len(self))
        sample_id = getattr(self.dataset, "sample_id", None)
        if callable(sample_id):
            value = sample_id(position)
            if not isinstance(value, str) or not value:
                raise ValueError("sample_id() must return a non-empty string.")
            return value
        return f"spec:{self.spec.id}:{position}"

    def sample_ids(self, indexes: Sequence[int]) -> tuple[str, ...]:
        raw = tuple(operator.index(index) for index in indexes)
        if not raw:
            # An empty identity batch has no positions to validate or resolve.
            # Keep it lazy so callers can construct empty projections without
            # implicitly preparing a physical source.
            return ()
        positions = raw
        if any(index < 0 for index in raw):
            length = len(self)
            positions = tuple(_map_position(index, length) for index in raw)
        dataset = self.dataset
        if isinstance(dataset, SampleIdentity):
            return resolve_sample_ids(dataset, positions)
        length = len(self)
        normalized = tuple(_map_position(index, length) for index in positions)
        return tuple(f"spec:{self.spec.id}:{index}" for index in normalized)

    def global_index(self, index: int) -> int:
        position = _map_position(index, len(self))
        global_index = getattr(self.dataset, "global_index", None)
        if not callable(global_index):
            return position
        value = global_index(position)
        if type(value) is not int:
            raise TypeError("global_index() must return an integer.")
        return value

    def universe_id(self) -> str | None:
        identity = getattr(self.dataset, "universe_id", None)
        if not callable(identity):
            return None
        value = identity()
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError("universe_id() must return a non-empty string or None.")
        return value

    def cost_row(self, index: int) -> Any:
        """Return the cheap cost-planning row without parsing.

        A physical source without a dedicated ``cost_row`` still exposes its
        unparsed row: running ``parse_fn`` here materializes large tensors
        and was a UniST / HF warm bottleneck, so the fallback deliberately
        returns the raw physical row instead.
        """

        dataset = self.dataset
        cost_row = getattr(dataset, "cost_row", None)
        if callable(cost_row):
            return cost_row(index)
        return dataset[index]

    def cost_rows(self, indexes: Sequence[int]) -> tuple[Any, ...]:
        """Batch form of :meth:`cost_row` for windowed cost production.

        Forwards to the physical source's batch accessor when it has one
        (store readers read row groups in order); otherwise degrades to the
        per-row ``cost_row`` contract without parsing.
        """

        dataset = self.dataset
        batch = getattr(dataset, "cost_rows", None)
        if callable(batch):
            read_rows = cast(Callable[[Sequence[int]], Iterable[Any]], batch)
            return tuple(read_rows(indexes))
        return tuple(self.cost_row(index) for index in indexes)

    def refresh(self) -> DatasetGrowth | None:
        dataset = self.dataset
        refresh = getattr(dataset, "refresh", None)
        if not callable(refresh):
            return None
        return cast(DatasetGrowth | None, refresh())

    def _planning_length(self) -> int:
        dataset = self.dataset
        planning = getattr(dataset, "_planning_length", None)
        if callable(planning):
            value = planning()
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError("dataset _planning_length() must return an integer.")
            if value < 0:
                raise ValueError("dataset _planning_length() must be non-negative.")
            return value
        return len(dataset)

    def wait_until(self, count: int, *, timeout: float | None = None) -> None:
        method = getattr(self.dataset, "wait_until", None)
        if not callable(method):
            raise TypeError("dataset does not provide wait_until().")
        if timeout is None:
            method(count)
        else:
            method(count, timeout=timeout)

    @property
    def sealed(self) -> bool:
        value = getattr(self.dataset, "sealed", True)
        if type(value) is not bool:
            raise TypeError("dataset sealed must be a boolean when provided.")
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
        dataset = self.dataset
        if isinstance(dataset, MapStyleABC):
            yield from dataset._shuffle(
                shuffle=shuffle,
                seed=seed,
                epoch=epoch,
                num_replicas=num_replicas,
                rank=rank,
            )
            return
        if isinstance(dataset, _IndexGrouped):
            prefix = active_shuffle_prefix()
            sample_count = (
                self._planning_length()
                if prefix is None
                else planned_shuffle_length(len(self))
            )
            yield from rank_local_shuffle_groups(
                dataset.iter_index_groups(),
                shuffle=shuffle,
                sample_count=sample_count,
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

    def iter_indexed_range(
        self,
        start: int,
        stop: int,
    ) -> Iterator[tuple[int, Sample]]:
        validate_range(len(self), start, stop)
        dataset = self.dataset
        if isinstance(dataset, _IndexedRange):
            rows = validated_range_rows(
                dataset.iter_indexed_range(start, stop),
                start=start,
                stop=stop,
                label="Prepared dataset range",
            )
            for index, row in rows:
                yield index, self.transform_sample(self.parse_fn(row))
            return
        for index, row in iter_map_style_range(dataset, start, stop):
            yield index, self.transform_sample(self.parse_fn(row))

    def iter_shard(
        self,
        num_shards: int,
        shard_id: int,
    ) -> Iterator[tuple[int, Sample]]:
        validate_shard(num_shards, shard_id)
        dataset = self.dataset
        native = self._iter_native_shard_for_runtime(
            num_shards=num_shards,
            shard_id=shard_id,
        )
        if native is not None:
            yield from _validated_native_map_shard_rows(
                native,
                dataset=dataset,
                num_shards=num_shards,
                shard_id=shard_id,
            )
            return

        for index, row in iter_map_style_shard(dataset, num_shards, shard_id):
            yield index, self.transform_sample(self.parse_fn(row))


def _validated_native_map_shard_rows(
    rows: Iterator[tuple[int, Sample]],
    *,
    dataset: object,
    num_shards: int,
    shard_id: int,
) -> Iterator[tuple[int, Sample]]:
    """Validate a native map shard without an upfront length probe.

    ``_native_shard`` validates the dense index sequence, but checking that a
    shard covers the complete dataset traditionally required calling
    ``len(dataset)`` before iteration.  A map-style backend may implement that
    length operation by querying a remote catalog or otherwise walking all
    rows.  Keep the first native row available immediately and perform the
    final coverage check only once the source iterator is exhausted.
    """

    validate_shard(num_shards, shard_id)
    expected = shard_id
    last_index: int | None = None
    for index, sample in rows:
        # ``_native_shard`` has already checked density.  Tracking the same
        # expected position here lets us report a useful tail error after the
        # deferred cardinality probe without retaining any samples.
        if index != expected:
            raise ValueError(
                "Source shard must yield dense global sample indexes: "
                f"expected {expected}, got {index}."
            )
        yield index, sample
        last_index = index
        expected += num_shards

    sample_count = len(cast(Any, dataset))
    if last_index is not None and last_index >= sample_count:
        raise ValueError(
            "Source shard must stop before sample index "
            f"{sample_count}; got extra index {last_index}."
        )
    if expected < sample_count:
        raise ValueError(
            "Source shard must cover global shard indexes below "
            f"{sample_count}; stopped before index {expected}."
        )


def _iter_runtime_native_shard_rows(
    rows: Iterator[tuple[int, Sample]],
    *,
    dataset: object,
    shard: Shard,
) -> Iterator[Sample]:
    """Yield a native runtime shard while deferring its cardinality probe.

    Only the final native row can fall into the distributed tail because the
    source indexes advance by ``shard.flat_count`` and the dropped tail is
    shorter than ``shard.rank_count``.  Keep that one row pending for
    multi-rank runs; a single-rank run has no dropped tail and can yield every
    row immediately.  The source length is consulted only after exhaustion.
    """

    expected = shard.flat_index
    last_index: int | None = None
    pending: tuple[int, Sample] | None = None
    for index, sample in rows:
        if index != expected:
            raise ValueError(
                "Source shard must yield dense global sample indexes: "
                f"expected {expected}, got {index}."
            )
        if shard.rank_count == 1:
            yield sample
        else:
            if pending is not None:
                # For a valid native shard this row is known not to be in the
                # final distributed tail once a successor has arrived.
                yield pending[1]
            pending = (index, sample)
        last_index = index
        expected += shard.flat_count

    # The final length probe is intentionally after all safely-yieldable rows.
    sample_count = len(cast(Any, dataset))
    if last_index is not None and last_index >= sample_count:
        raise ValueError(
            "Source shard must stop before sample index "
            f"{sample_count}; got extra index {last_index}."
        )
    if expected < sample_count:
        raise ValueError(
            "Source shard must cover global shard indexes below "
            f"{sample_count}; stopped before index {expected}."
        )
    if pending is not None:
        usable = sample_count // shard.rank_count * shard.rank_count
        if pending[0] < usable:
            yield pending[1]


def _map_position(index: int, length: int) -> int:
    position = operator.index(index)
    if position < 0:
        position += length
    if position < 0 or position >= length:
        raise IndexError("dataset index out of range")
    return position


def _identity_sample(row: Any) -> Sample:
    return row


def _reject_preset_input(spec: str | Spec) -> None:
    preset: Preset | None = None
    if isinstance(spec, Preset):
        preset = spec
    elif isinstance(spec, str) and "://" not in spec:
        name, _split = split_name_and_split(spec)
        try:
            preset = Preset(name)
        except ValueError:
            pass
    if preset is not None:
        raise TypeError(
            "Preset inputs require AnyDataset.preset(...); pass "
            "preset.spec() explicitly to use only the physical Spec."
        )


def _write_dataset(
    dataset: Any,
    output_dir: str | Path,
    *,
    dataset_id: str | None,
    split: str | None,
    views: tuple[tuple[Role, Modality, View], ...] | None,
    max_shard_samples: int,
    max_shard_bytes: int | None,
    num_shards: int,
    num_workers: int,
    prefetch_factor: int | None,
    dataset_factory: Callable[[], Any] | None,
    permissions: WritePermissions | None,
) -> Path:
    # ``store.reader`` subclasses ``MapStyleABC`` from this module, so a
    # static writer import would close an import cycle; resolve it lazily
    # like the optional wrappers in ``_guards``.
    writer = import_module("anydataset.store.writer").DatasetWriter(
        output_dir,
        dataset_id=dataset_id,
        split=split,
        views=views,
        max_shard_samples=max_shard_samples,
        max_shard_bytes=max_shard_bytes,
        num_shards=num_shards,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        permissions=permissions,
    )
    if dataset_factory is not None:
        return writer.write(dataset_factory=dataset_factory)
    return writer.write(dataset)
