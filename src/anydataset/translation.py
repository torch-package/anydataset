"""Sequential translation sources with concurrent language branches."""

from __future__ import annotations

import operator
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from ._runtime.devices import Devices, resolve_devices
from ._runtime.parallel import (
    multiprocessing_context,
    validate_process_parent,
    validate_process_value,
)
from .cache import FileLock
from .dataset import (
    CostBatching,
    DatasetSegment,
    DatasetUniverse,
    SegmentedDataset,
    SelectionView,
)
from .dataset.abc import MapStyleABC
from .dataset.universe import SampleIdentity
from .provider import TranslationProviderFactory, translation_request
from .runtime import Runtime
from .store import MaterializationStatus, TranslationMaterializer
from .store.config import DEFAULT_MAX_SHARD_BYTES, DEFAULT_MAX_SHARD_SAMPLES
from .store.jsonio import read_json, write_json
from .types import (
    Lang,
    Modality,
    Role,
    Sample,
    TextItem,
    TextMeta,
    TextView,
    remap_lang,
)


DatasetFactory = Callable[[], Any]
Costs = Sequence[int] | Callable[[Any], int] | None
WorkMetric = Callable[[Any], int | float]

_CATALOG_SCHEMA_VERSION = 1
_CATALOG_FILENAME = "sources.json"
_CATALOG_LOCK_FILENAME = ".sources.lock"


class _DatasetAdapter(MapStyleABC):
    """Own one mapped dataset while preserving loading and lineage contracts."""

    def __init__(self, dataset: MapStyleABC) -> None:
        if not isinstance(dataset, MapStyleABC):
            raise TypeError("dataset must be a map-style dataset.")
        if not isinstance(dataset, SampleIdentity):
            raise TypeError("dataset must provide stable sample_id().")
        self._dataset = dataset
        self._closed = False

    @property
    def dataset(self) -> MapStyleABC:
        self._ensure_open()
        return self._dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        positions = tuple(_position(index, len(self)) for index in indexes)
        getitems = getattr(self.dataset, "__getitems__", None)
        if callable(getitems):
            values = getitems(positions)
            if not isinstance(values, Sequence):
                raise TypeError("dataset batch read must return a sequence.")
            if len(values) != len(positions):
                raise ValueError("dataset batch read returned the wrong sample count.")
            return list(cast(Sequence[Sample], values))
        return [self.dataset[index] for index in positions]

    def sample_id(self, index: int) -> str:
        identity = cast(SampleIdentity, self.dataset)
        value = identity.sample_id(_position(index, len(self)))
        if not isinstance(value, str) or not value:
            raise ValueError("sample_id() must return a non-empty string.")
        return value

    def global_index(self, index: int) -> int:
        position = _position(index, len(self))
        method = getattr(self.dataset, "global_index", None)
        if not callable(method):
            return position
        value = method(position)
        if type(value) is not int:
            raise TypeError("global_index() must return an integer.")
        return value

    def cost_row(self, index: int) -> Any:
        return self.dataset.cost_row(_position(index, len(self)))

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ):
        yield from self.dataset._shuffle(
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            num_replicas=num_replicas,
            rank=rank,
        )

    @property
    def sealed(self) -> bool:
        value = getattr(self.dataset, "sealed", True)
        if type(value) is not bool:
            raise TypeError("dataset sealed must be a boolean when provided.")
        return value

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        _close(self._dataset)

    def __enter__(self) -> _DatasetAdapter:
        self._ensure_open()
        enter = getattr(self.dataset, "__enter__", None)
        if callable(enter):
            enter()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("dataset is closed.")


class _TranslationRequestDataset(_DatasetAdapter):
    def __init__(
        self,
        dataset: MapStyleABC,
        *,
        source_role: Role,
        target_role: Role,
        target_language: Lang,
        input_id: str,
    ) -> None:
        super().__init__(dataset)
        self.source_role = source_role
        self.target_role = target_role
        self.target_language = target_language
        self.input_id = input_id

    def __getitem__(self, index: int) -> Sample:
        return self._request(self.dataset[_position(index, len(self))])

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        return [self._request(sample) for sample in super().__getitems__(indexes)]

    def universe_id(self) -> str:
        return self.input_id

    def _request(self, sample: Sample) -> Sample:
        source_ref = (self.source_role, Modality.TEXT)
        source = _source_item(sample, self.source_role)
        return translation_request(
            {source_ref: source},
            self.target_language,
            source_role=self.source_role,
            target_role=self.target_role,
        )


class _QualifiedDataset(_DatasetAdapter):
    def __init__(self, dataset: MapStyleABC, *, branch_id: str) -> None:
        super().__init__(dataset)
        self.branch_id = branch_id

    def __getitem__(self, index: int) -> Sample:
        return self.dataset[_position(index, len(self))]

    def sample_id(self, index: int) -> str:
        return f"{self.branch_id}:{super().sample_id(index)}"

    def universe_id(self) -> str:
        return f"machine-translation-branch-v3:{self.branch_id}:{len(self)}"


@dataclass(frozen=True)
class _MaterializerOptions:
    split: str | None
    max_shard_samples: int
    max_shard_bytes: int | None
    batch_size: int
    cost_batching: CostBatching
    fragment_samples: int | None
    num_workers: int
    prefetch_factor: int | None
    write_workers: int
    write_prefetch: int | None
    runtime: Runtime


@dataclass(frozen=True)
class _MachineTranslationConfig:
    output_dir: Path
    staging_dir: Path | None
    dataset_id: str
    provider_factory: TranslationProviderFactory = field(repr=False)
    provider_id: str
    output_file_mode: int
    options: _MaterializerOptions


@dataclass(frozen=True)
class _SourceConfig:
    source_id: str
    dataset_factory: DatasetFactory = field(repr=False)


@dataclass(frozen=True)
class _BranchConfig:
    source: _SourceConfig = field(repr=False)
    branch_id: str
    source_role: Role
    target_role: Role
    target_language: Lang
    selection_factory: DatasetFactory | None = field(default=None, repr=False)
    costs: Costs = field(default=None, repr=False)
    cost_name: str = "cost"
    max_batch_memory: int | None = None
    work_metrics: Mapping[str, WorkMetric] = field(default_factory=dict, repr=False)

    @property
    def qualified_id(self) -> str:
        return f"{self.source.source_id}:{self.branch_id}"


@dataclass(frozen=True)
class _CatalogBranch:
    branch_id: str
    source_role: Role
    target_role: Role
    target_language: Lang


@dataclass(frozen=True)
class _CatalogSource:
    source_id: str
    branches: tuple[_CatalogBranch, ...] = ()
    sealed: bool = False


@dataclass(frozen=True)
class _SourceCatalog:
    dataset_id: str
    sources: tuple[_CatalogSource, ...] = ()


@dataclass(frozen=True)
class _TranslationRequestFactory:
    branch: _BranchConfig
    dataset_factory: DatasetFactory = field(repr=False)

    @property
    def input_id(self) -> str:
        value = self.branch
        return (
            "translation-request-v3:"
            f"{value.source.source_id}:"
            f"{value.source_role.value}>"
            f"{value.target_role.value}:{value.target_language.value}"
        )

    def __call__(self) -> DatasetUniverse | SelectionView:
        source: Any | None = None
        try:
            source = self.dataset_factory()
            result = _request_dataset(source, self.branch, self.input_id)
            source = None
            return result
        finally:
            _close(source)


@dataclass(frozen=True)
class TranslationBranch:
    """One independently materialized language branch within a source."""

    _config: _MachineTranslationConfig = field(repr=False)
    _branch: _BranchConfig = field(repr=False)

    @property
    def branch_id(self) -> str:
        return self._branch.branch_id

    @property
    def qualified_id(self) -> str:
        return self._branch.qualified_id

    @property
    def source_id(self) -> str:
        return self._branch.source.source_id

    @property
    def source_role(self) -> Role:
        return self._branch.source_role

    @property
    def target_role(self) -> Role:
        return self._branch.target_role

    @property
    def target_language(self) -> Lang:
        return self._branch.target_language

    @property
    def output_dir(self) -> Path:
        return (
            self._config.output_dir
            / "sources"
            / self.source_id
            / "branches"
            / self.branch_id
        )

    @property
    def request_factory(self) -> _TranslationRequestFactory:
        return _TranslationRequestFactory(
            self._branch,
            self._branch.source.dataset_factory,
        )

    @property
    def selection_factory(self) -> _TranslationRequestFactory:
        factory = self._branch.selection_factory
        if factory is None:
            return self.request_factory
        return _TranslationRequestFactory(self._branch, factory)

    def materializer(self) -> TranslationMaterializer:
        options = self._config.options
        staging = self._config.staging_dir
        return TranslationMaterializer(
            self.output_dir,
            split=options.split,
            max_shard_samples=options.max_shard_samples,
            max_shard_bytes=options.max_shard_bytes,
            batch_size=options.batch_size,
            costs=self._branch.costs,
            cost_name=self._branch.cost_name,
            max_batch_memory=self._branch.max_batch_memory,
            cost_batching=options.cost_batching,
            work_metrics=self._branch.work_metrics,
            fragment_samples=options.fragment_samples,
            num_workers=options.num_workers,
            prefetch_factor=options.prefetch_factor,
            write_workers=options.write_workers,
            write_prefetch=options.write_prefetch,
            runtime=options.runtime,
            source_role=self.source_role,
            target_role=self.target_role,
            input_id=self.request_factory.input_id,
            provider_id=self._config.provider_id,
            staging_dir=(
                None
                if staging is None
                else staging / "sources" / self.source_id / "branches" / self.branch_id
            ),
            dataset_id=f"{self._config.dataset_id}:{self.qualified_id}",
        )

    def produce(
        self,
        *,
        device: Devices = "cpu",
        max_new_samples: int | None = None,
    ) -> MaterializationStatus:
        return self.materializer().produce(
            dataset_factory=self.request_factory,
            provider_factory=self._config.provider_factory.with_roles(
                source_role=self.source_role,
                target_role=self.target_role,
            ),
            device=device,
            max_new_samples=max_new_samples,
        )

    def open(self) -> MapStyleABC:
        return self.materializer().open(
            dataset_factory=self.request_factory,
            selection_factory=self.selection_factory,
        )

    def open_live(
        self,
        *,
        timeout: float | None = None,
        poll_interval: float = 0.1,
    ) -> MapStyleABC:
        """Open the complete growing branch without selection projection."""

        return self.materializer().open_live(
            timeout=timeout,
            poll_interval=poll_interval,
        )

    def status(self) -> MaterializationStatus:
        return self.materializer().status(dataset_factory=self.request_factory)


class TranslationSource:
    """One factory-backed source whose language branches may run concurrently."""

    def __init__(self, owner: MachineTranslation, source_id: str) -> None:
        self._owner = owner
        self.source_id = source_id

    def lang(
        self,
        language: Lang | str,
        *,
        from_role: Role = Role.DEFAULT,
        into: Role = Role.TARGET,
        branch_id: str | None = None,
        selection_factory: DatasetFactory | None = None,
        costs: Costs = None,
        cost_name: str = "cost",
        max_batch_memory: int | None = None,
        work_metrics: Mapping[str, WorkMetric] | None = None,
    ) -> TranslationSource:
        """Register one generated language branch on the current source."""

        target = remap_lang(language)
        if target is Lang.UND:
            raise ValueError("target language must be a declared Lang value.")
        if not isinstance(from_role, Role) or not isinstance(into, Role):
            raise TypeError("translation roles must be Role values.")
        if from_role is into:
            raise ValueError("translation source and target roles must differ.")
        name = target.value if branch_id is None else branch_id
        if (
            costs is not None
            and not callable(costs)
            and not isinstance(costs, Sequence)
        ):
            raise TypeError("costs must be a sequence, callable, or None.")
        if isinstance(costs, (str, bytes, bytearray)):
            raise TypeError("costs must not be a string-like sequence.")
        if not isinstance(cost_name, str) or not cost_name.strip():
            raise ValueError("cost_name must be a non-empty string.")
        if work_metrics is not None and not isinstance(work_metrics, Mapping):
            raise TypeError("work_metrics must be a mapping or None.")
        metrics = {} if work_metrics is None else dict(work_metrics)
        for metric_name, metric in metrics.items():
            if not isinstance(metric_name, str) or not metric_name.strip():
                raise ValueError("work metric names must be non-empty strings.")
            if not callable(metric):
                raise TypeError("work metrics must be callable.")
        if selection_factory is not None and not callable(selection_factory):
            raise TypeError("selection_factory must be callable or None.")
        if max_batch_memory is not None:
            _positive_int("max_batch_memory", max_batch_memory)
        source = self._owner._runtime_source(self.source_id)
        self._owner._register_branch(
            _BranchConfig(
                source=source,
                branch_id=_path_id("branch_id", name),
                source_role=from_role,
                target_role=into,
                target_language=target,
                selection_factory=selection_factory,
                costs=costs,
                cost_name=cost_name,
                max_batch_memory=max_batch_memory,
                work_metrics=metrics,
            )
        )
        return self

    @property
    def branches(self) -> tuple[TranslationBranch, ...]:
        return self._owner._source_branches(self.source_id)

    @property
    def sealed(self) -> bool:
        return self._owner._catalog_source(self.source_id).sealed

    def branch(self, value: str | Lang) -> TranslationBranch:
        return self._owner._resolve_source_branch(self.source_id, value)

    def produce(
        self,
        *,
        assignments: Mapping[str | Lang, Devices],
        max_new_samples: int | None = None,
    ) -> dict[str, MaterializationStatus]:
        self._owner._assert_active_source(self.source_id)
        return _produce_branches(
            self.branches,
            assignments=assignments,
            max_new_samples=max_new_samples,
            runtime=self._owner._config.options.runtime,
        )

    def status(self) -> dict[str, MaterializationStatus]:
        return {branch.branch_id: branch.status() for branch in self.branches}

    def seal(self) -> None:
        statuses = self.status()
        if not statuses:
            raise ValueError("translation source must declare at least one language.")
        incomplete = [name for name, status in statuses.items() if not status.sealed]
        if incomplete:
            raise RuntimeError(
                "translation source has unsealed branches: " + ", ".join(incomplete)
            )
        self._owner._seal_source(self.source_id, tuple(statuses))

    def open(self) -> SegmentedDataset:
        return self._owner._open_sources((self.source_id,))


class MachineTranslation:
    """An append-only collection of sequential translation sources."""

    def __init__(self, config: _MachineTranslationConfig) -> None:
        self._config = config
        self._sources: dict[str, _SourceConfig] = {}
        self._branches: dict[tuple[str, str], _BranchConfig] = {}

    def add_source(
        self,
        source_id: str,
        dataset_factory: DatasetFactory,
    ) -> TranslationSource:
        """Bind one replayable factory after every earlier source is sealed."""

        name = _path_id("source_id", source_id)
        if not callable(dataset_factory):
            raise TypeError("dataset_factory must be callable.")
        if name in self._sources:
            raise ValueError(f"translation source {name!r} is already bound.")
        with self._catalog_lock():
            catalog = self._load_catalog(missing_ok=True)
            match = next(
                (source for source in catalog.sources if source.source_id == name),
                None,
            )
            if match is None:
                if catalog.sources and not catalog.sources[-1].sealed:
                    raise RuntimeError(
                        "finish and seal source "
                        f"{catalog.sources[-1].source_id!r} before adding {name!r}."
                    )
                match = _CatalogSource(name)
                catalog = _SourceCatalog(
                    catalog.dataset_id,
                    (*catalog.sources, match),
                )
                self._write_catalog(catalog)
        self._sources[name] = _SourceConfig(name, dataset_factory)
        return TranslationSource(self, name)

    def source(self, source_id: str) -> TranslationSource:
        name = _path_id("source_id", source_id)
        self._runtime_source(name)
        return TranslationSource(self, name)

    def open(self) -> SegmentedDataset:
        catalog = self._required_catalog()
        return self._open_sources(tuple(source.source_id for source in catalog.sources))

    def status(self) -> dict[str, dict[str, MaterializationStatus]]:
        catalog = self._required_catalog()
        return {
            source.source_id: self.source(source.source_id).status()
            for source in catalog.sources
        }

    def _register_branch(self, branch: _BranchConfig) -> None:
        key = (branch.source.source_id, branch.branch_id)
        if key in self._branches:
            raise ValueError(
                f"translation branch {branch.qualified_id!r} is already bound."
            )
        expected = _catalog_branch(branch)
        with self._catalog_lock():
            catalog = self._load_catalog(missing_ok=False)
            position, source = _find_catalog_source(catalog, branch.source.source_id)
            existing = next(
                (
                    value
                    for value in source.branches
                    if value.branch_id == branch.branch_id
                ),
                None,
            )
            if existing is not None:
                if existing != expected:
                    raise ValueError(
                        f"translation branch {branch.qualified_id!r} conflicts "
                        "with its persisted definition."
                    )
            else:
                if source.sealed:
                    raise RuntimeError(
                        f"sealed source {source.source_id!r} cannot add languages."
                    )
                if position != len(catalog.sources) - 1:
                    raise RuntimeError("only the current source may add languages.")
                updated = _CatalogSource(
                    source.source_id,
                    (*source.branches, expected),
                    sealed=False,
                )
                sources = list(catalog.sources)
                sources[position] = updated
                self._write_catalog(_SourceCatalog(catalog.dataset_id, tuple(sources)))
        self._branches[key] = branch

    def _seal_source(self, source_id: str, branch_ids: tuple[str, ...]) -> None:
        with self._catalog_lock():
            catalog = self._load_catalog(missing_ok=False)
            position, source = _find_catalog_source(catalog, source_id)
            if source.sealed:
                return
            if position != len(catalog.sources) - 1:
                raise RuntimeError("only the current source can be sealed.")
            persisted = tuple(branch.branch_id for branch in source.branches)
            if persisted != branch_ids:
                raise RuntimeError(
                    "translation source languages changed while sealing; retry."
                )
            sources = list(catalog.sources)
            sources[position] = _CatalogSource(
                source.source_id,
                source.branches,
                sealed=True,
            )
            self._write_catalog(_SourceCatalog(catalog.dataset_id, tuple(sources)))

    def _assert_active_source(self, source_id: str) -> None:
        catalog = self._required_catalog()
        position, source = _find_catalog_source(catalog, source_id)
        if source.sealed:
            raise RuntimeError(f"translation source {source_id!r} is sealed.")
        if position != len(catalog.sources) - 1:
            raise RuntimeError(f"translation source {source_id!r} is not current.")

    def _runtime_source(self, source_id: str) -> _SourceConfig:
        try:
            return self._sources[source_id]
        except KeyError as exc:
            raise KeyError(
                f"translation source {source_id!r} is not bound in this process."
            ) from exc

    def _source_branches(self, source_id: str) -> tuple[TranslationBranch, ...]:
        source = self._catalog_source(source_id)
        values: list[TranslationBranch] = []
        missing: list[str] = []
        for persisted in source.branches:
            key = (source_id, persisted.branch_id)
            branch = self._branches.get(key)
            if branch is None:
                missing.append(persisted.branch_id)
                continue
            values.append(TranslationBranch(self._config, branch))
        if missing:
            raise RuntimeError(
                f"source {source_id!r} has unbound language branches: "
                + ", ".join(missing)
            )
        return tuple(values)

    def _resolve_source_branch(
        self,
        source_id: str,
        value: str | Lang,
    ) -> TranslationBranch:
        branches = self._source_branches(source_id)
        if isinstance(value, Lang):
            matches = tuple(
                branch for branch in branches if branch.target_language is value
            )
            if len(matches) != 1:
                raise KeyError(
                    f"target language {value.value!r} resolves to "
                    f"{len(matches)} branches in source {source_id!r}."
                )
            return matches[0]
        if not isinstance(value, str):
            raise TypeError("branch must be identified by a string or Lang value.")
        for branch in branches:
            if branch.branch_id == value:
                return branch
        raise KeyError(f"translation branch {source_id!r}:{value!r} is not configured.")

    def _open_sources(self, source_ids: Sequence[str]) -> SegmentedDataset:
        catalog = self._required_catalog()
        selected = tuple(
            self._catalog_source(value, catalog=catalog) for value in source_ids
        )
        opened: list[MapStyleABC] = []
        segments: list[DatasetSegment] = []
        start = 0
        sealed = all(source.sealed for source in selected)
        try:
            for source in selected:
                for branch in self._source_branches(source.source_id):
                    dataset = branch.open()
                    opened.append(dataset)
                    sealed = sealed and _sealed(dataset)
                    count = len(dataset)
                    if count == 0:
                        continue
                    qualified = _QualifiedDataset(
                        dataset,
                        branch_id=branch.qualified_id,
                    )
                    opened.pop()
                    segments.append(
                        DatasetSegment(branch.qualified_id, start, count, qualified)
                    )
                    start += count
            result = SegmentedDataset(
                segments,
                sealed=sealed,
                universe_id=self._universe_id(selected, start),
            )
            opened.clear()
            return result
        except BaseException:
            for dataset in reversed(opened):
                _close(dataset)
            for segment in reversed(segments):
                _close(segment.dataset)
            raise
        finally:
            for dataset in reversed(opened):
                _close(dataset)

    def _universe_id(
        self,
        sources: Sequence[_CatalogSource],
        sample_count: int,
    ) -> str:
        names = ",".join(source.source_id for source in sources)
        return (
            f"machine-translation-v3:{self._config.dataset_id}:{names}:{sample_count}"
        )

    def _required_catalog(self) -> _SourceCatalog:
        catalog = self._load_catalog(missing_ok=True)
        if not catalog.sources:
            raise ValueError("configure at least one translation source.")
        return catalog

    def _catalog_source(
        self,
        source_id: str,
        *,
        catalog: _SourceCatalog | None = None,
    ) -> _CatalogSource:
        value = self._required_catalog() if catalog is None else catalog
        return _find_catalog_source(value, source_id)[1]

    def _catalog_lock(self) -> FileLock:
        return FileLock(
            self._config.output_dir / _CATALOG_LOCK_FILENAME,
            wait_timeout=30.0,
        )

    def _load_catalog(self, *, missing_ok: bool) -> _SourceCatalog:
        path = self._config.output_dir / _CATALOG_FILENAME
        if not path.exists():
            if missing_ok:
                return _SourceCatalog(self._config.dataset_id)
            raise FileNotFoundError(
                f"translation source catalog does not exist: {path}"
            )
        catalog = _parse_catalog(read_json(path))
        if catalog.dataset_id != self._config.dataset_id:
            raise ValueError(
                "translation source catalog dataset_id does not match this collection."
            )
        return catalog

    def _write_catalog(self, catalog: _SourceCatalog) -> None:
        write_json(
            self._config.output_dir / _CATALOG_FILENAME,
            _catalog_value(catalog),
            file_mode=self._config.output_file_mode,
        )


def machine_translation(
    *,
    output_dir: str | Path,
    provider_factory: TranslationProviderFactory,
    provider_id: str,
    dataset_id: str | None = None,
    split: str | None = None,
    staging_dir: str | Path | None = None,
    max_shard_samples: int = DEFAULT_MAX_SHARD_SAMPLES,
    max_shard_bytes: int | None = DEFAULT_MAX_SHARD_BYTES,
    batch_size: int = 1,
    cost_batching: CostBatching | None = None,
    fragment_samples: int | None = None,
    num_workers: int = 0,
    prefetch_factor: int | None = None,
    write_workers: int = 1,
    write_prefetch: int | None = None,
    output_file_mode: int = 0o666,
    runtime: Runtime | None = None,
) -> MachineTranslation:
    """Configure an append-only collection of translation sources."""

    if not isinstance(provider_factory, TranslationProviderFactory):
        raise TypeError("provider_factory must be a TranslationProviderFactory.")
    if cost_batching is not None and not isinstance(cost_batching, CostBatching):
        raise TypeError("cost_batching must be CostBatching or None.")
    if type(output_file_mode) is not int:
        raise TypeError("output_file_mode must be an integer.")
    if output_file_mode < 0 or output_file_mode > 0o7777:
        raise ValueError("output_file_mode must be between 0 and 0o7777.")
    output = Path(output_dir).expanduser()
    logical_id = output.name or "machine-translation"
    if dataset_id is not None:
        logical_id = _semantic_id("dataset_id", dataset_id)
    config = _MachineTranslationConfig(
        output_dir=output,
        staging_dir=(None if staging_dir is None else Path(staging_dir).expanduser()),
        dataset_id=logical_id,
        provider_factory=provider_factory,
        provider_id=_semantic_id("provider_id", provider_id),
        output_file_mode=output_file_mode,
        options=_MaterializerOptions(
            split=split,
            max_shard_samples=max_shard_samples,
            max_shard_bytes=max_shard_bytes,
            batch_size=batch_size,
            cost_batching=CostBatching() if cost_batching is None else cost_batching,
            fragment_samples=fragment_samples,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            write_workers=write_workers,
            write_prefetch=write_prefetch,
            runtime=Runtime() if runtime is None else runtime,
        ),
    )
    return MachineTranslation(config)


def _produce_branches(
    branches: Sequence[TranslationBranch],
    *,
    assignments: Mapping[str | Lang, Devices],
    max_new_samples: int | None,
    runtime: Runtime,
) -> dict[str, MaterializationStatus]:
    if not branches:
        raise ValueError("translation source must declare at least one language.")
    devices = _assignments(assignments, branches)
    if len(branches) == 1:
        branch = branches[0]
        return {
            branch.branch_id: branch.produce(
                device=devices[branch.branch_id],
                max_new_samples=max_new_samples,
            )
        }

    validate_process_parent(context="concurrent translation language branches")
    for branch in branches:
        validate_process_value(
            "translation branch",
            branch,
            context="concurrent translation language branches",
            start_method=runtime.process_start_method,
        )
    results: dict[str, MaterializationStatus] = {}
    context = multiprocessing_context(runtime.process_start_method)
    workers = []
    try:
        for branch in branches:
            receiver, sender = context.Pipe(duplex=False)
            worker = context.Process(
                target=_produce_branch_worker,
                args=(
                    branch,
                    devices[branch.branch_id],
                    max_new_samples,
                    sender,
                ),
                name=f"anydataset-translation-{branch.qualified_id}",
                daemon=False,
            )
            worker.start()
            sender.close()
            workers.append((branch, worker, receiver))

        for branch, worker, receiver in workers:
            try:
                kind, value = receiver.recv()
            except EOFError as exc:
                raise RuntimeError(
                    f"translation branch {branch.qualified_id!r} exited early."
                ) from exc
            finally:
                receiver.close()
            worker.join()
            if kind == "error":
                raise RuntimeError(
                    f"translation branch {branch.qualified_id!r} failed:\n{value}"
                )
            if kind != "complete" or not isinstance(value, MaterializationStatus):
                raise RuntimeError(
                    f"translation branch {branch.qualified_id!r} returned "
                    "an invalid result."
                )
            if worker.exitcode != 0:
                raise RuntimeError(
                    f"translation branch {branch.qualified_id!r} exited "
                    f"with code {worker.exitcode}."
                )
            results[branch.branch_id] = value
    finally:
        for _branch, worker, receiver in workers:
            receiver.close()
            if worker.is_alive():
                worker.terminate()
            worker.join()
    return {branch.branch_id: results[branch.branch_id] for branch in branches}


def _request_dataset(
    source: object,
    branch: _BranchConfig,
    input_id: str,
) -> DatasetUniverse | SelectionView:
    def request(dataset: MapStyleABC) -> _TranslationRequestDataset:
        return _TranslationRequestDataset(
            dataset,
            source_role=branch.source_role,
            target_role=branch.target_role,
            target_language=branch.target_language,
            input_id=input_id,
        )

    if isinstance(source, SelectionView):
        target = DatasetUniverse(request(source.universe))
        return source.rebase(target)
    if isinstance(source, DatasetUniverse):
        return DatasetUniverse(request(source))
    if not isinstance(source, MapStyleABC):
        raise TypeError("dataset_factory must return a map-style dataset.")
    return DatasetUniverse(request(source))


def _source_item(sample: Sample, role: Role) -> TextItem:
    item = sample.get((role, Modality.TEXT))
    if not isinstance(item, TextItem):
        raise TypeError(f"translation role {role.value!r} must contain text.")
    text = item.views.get(TextView.TEXT)
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"translation role {role.value!r} text must be non-empty.")
    language = item.meta.get(TextMeta.LANG)
    if not isinstance(language, Lang) or language is Lang.UND:
        raise ValueError(
            f"translation role {role.value!r} text requires a declared language."
        )
    return item


def _assignments(
    values: Mapping[str | Lang, Devices],
    branches: Sequence[TranslationBranch],
) -> dict[str, tuple[str, ...]]:
    if not isinstance(values, Mapping):
        raise TypeError("assignments must be a branch-to-devices mapping.")
    result: dict[str, tuple[str, ...]] = {}
    for key, devices in values.items():
        branch_id = _assignment_branch_id(key, branches)
        if branch_id in result:
            raise ValueError(f"duplicate assignment for {branch_id!r}.")
        result[branch_id] = resolve_devices(devices)
    expected = {branch.branch_id for branch in branches}
    missing = [
        branch.branch_id for branch in branches if branch.branch_id not in result
    ]
    extra = sorted(set(result) - expected)
    if missing:
        raise ValueError(f"missing device assignments for: {', '.join(missing)}.")
    if extra:
        raise ValueError(f"unexpected device assignments for: {', '.join(extra)}.")
    return result


def _assignment_branch_id(
    key: str | Lang,
    branches: Sequence[TranslationBranch],
) -> str:
    if isinstance(key, str):
        return key
    if not isinstance(key, Lang):
        raise TypeError("assignment keys must be branch strings or Lang values.")
    matches = tuple(
        branch.branch_id for branch in branches if branch.target_language is key
    )
    if len(matches) != 1:
        raise ValueError(
            f"target language {key.value!r} resolves to {len(matches)} branches; "
            "assign devices by branch_id."
        )
    return matches[0]


def _produce_branch_worker(
    branch: TranslationBranch,
    devices: tuple[str, ...],
    max_new_samples: int | None,
    sender: Any,
) -> None:
    try:
        status = branch.produce(device=devices, max_new_samples=max_new_samples)
    except BaseException:
        sender.send(("error", traceback.format_exc()))
        raise
    else:
        sender.send(("complete", status))
    finally:
        sender.close()


def _catalog_branch(branch: _BranchConfig) -> _CatalogBranch:
    return _CatalogBranch(
        branch.branch_id,
        branch.source_role,
        branch.target_role,
        branch.target_language,
    )


def _find_catalog_source(
    catalog: _SourceCatalog,
    source_id: str,
) -> tuple[int, _CatalogSource]:
    for index, source in enumerate(catalog.sources):
        if source.source_id == source_id:
            return index, source
    raise KeyError(f"translation source {source_id!r} is not registered.")


def _catalog_value(catalog: _SourceCatalog) -> dict[str, Any]:
    return {
        "schema_version": _CATALOG_SCHEMA_VERSION,
        "dataset_id": catalog.dataset_id,
        "sources": [
            {
                "source_id": source.source_id,
                "sealed": source.sealed,
                "branches": [
                    {
                        "branch_id": branch.branch_id,
                        "source_role": branch.source_role.value,
                        "target_role": branch.target_role.value,
                        "target_language": branch.target_language.value,
                    }
                    for branch in source.branches
                ],
            }
            for source in catalog.sources
        ],
    }


def _parse_catalog(value: Any) -> _SourceCatalog:
    root = _mapping(value, "translation source catalog")
    _keys(root, {"schema_version", "dataset_id", "sources"}, "catalog")
    version = root["schema_version"]
    if version != _CATALOG_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported translation source catalog schema_version {version!r}."
        )
    dataset_id = _semantic_id("catalog dataset_id", root["dataset_id"])
    raw_sources = _sequence(root["sources"], "catalog sources")
    sources: list[_CatalogSource] = []
    seen: set[str] = set()
    found_unsealed = False
    for index, raw_source in enumerate(raw_sources):
        source_value = _mapping(raw_source, f"catalog sources[{index}]")
        _keys(
            source_value,
            {"source_id", "sealed", "branches"},
            f"catalog sources[{index}]",
        )
        source_id = _path_id("catalog source_id", source_value["source_id"])
        if source_id in seen:
            raise ValueError(f"duplicate catalog source_id {source_id!r}.")
        seen.add(source_id)
        sealed = source_value["sealed"]
        if type(sealed) is not bool:
            raise TypeError("catalog source sealed must be a boolean.")
        if found_unsealed:
            raise ValueError("only the last translation source may be unsealed.")
        found_unsealed = not sealed
        raw_branches = _sequence(
            source_value["branches"],
            f"catalog source {source_id!r} branches",
        )
        branches: list[_CatalogBranch] = []
        branch_ids: set[str] = set()
        for branch_index, raw_branch in enumerate(raw_branches):
            branch_value = _mapping(
                raw_branch,
                f"catalog source {source_id!r} branches[{branch_index}]",
            )
            _keys(
                branch_value,
                {"branch_id", "source_role", "target_role", "target_language"},
                f"catalog source {source_id!r} branches[{branch_index}]",
            )
            branch_id = _path_id("catalog branch_id", branch_value["branch_id"])
            if branch_id in branch_ids:
                raise ValueError(
                    f"duplicate branch_id {branch_id!r} in source {source_id!r}."
                )
            branch_ids.add(branch_id)
            source_role = Role(branch_value["source_role"])
            target_role = Role(branch_value["target_role"])
            if source_role is target_role:
                raise ValueError("catalog translation roles must differ.")
            target_language = remap_lang(branch_value["target_language"])
            if target_language is Lang.UND:
                raise ValueError("catalog target language must be declared.")
            branches.append(
                _CatalogBranch(
                    branch_id,
                    source_role,
                    target_role,
                    target_language,
                )
            )
        if sealed and not branches:
            raise ValueError("sealed translation sources must contain branches.")
        sources.append(_CatalogSource(source_id, tuple(branches), sealed))
    return _SourceCatalog(dataset_id, tuple(sources))


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping.")
    if any(not isinstance(key, str) for key in value):
        raise TypeError(f"{name} keys must be strings.")
    return cast(Mapping[str, Any], value)


def _sequence(value: Any, name: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence.")
    return cast(Sequence[Any], value)


def _keys(value: Mapping[str, Any], expected: set[str], name: str) -> None:
    actual = set(value)
    if actual != expected:
        missing = ", ".join(sorted(expected - actual))
        extra = ", ".join(sorted(actual - expected))
        details = []
        if missing:
            details.append(f"missing {missing}")
        if extra:
            details.append(f"unexpected {extra}")
        raise ValueError(f"{name} has invalid fields ({'; '.join(details)}).")


def _sealed(dataset: object) -> bool:
    value = getattr(dataset, "sealed", True)
    if type(value) is not bool:
        raise TypeError("dataset sealed must be a boolean when provided.")
    return value


def _path_id(name: str, value: Any) -> str:
    result = _semantic_id(name, value)
    if result in {".", ".."} or "/" in result or "\\" in result or "\0" in result:
        raise ValueError(f"{name} must be one path-safe component.")
    return result


def _semantic_id(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _close(value: object | None) -> None:
    if value is None:
        return
    close = getattr(value, "close", None)
    if callable(close):
        close()


def _position(index: int, length: int) -> int:
    position = operator.index(index)
    if position < 0:
        position += length
    if position < 0 or position >= length:
        raise IndexError("dataset index out of range")
    return position


__all__ = [
    "MachineTranslation",
    "TranslationBranch",
    "TranslationSource",
    "machine_translation",
]
