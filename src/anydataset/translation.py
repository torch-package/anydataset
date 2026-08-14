"""Sequential translation sources with concurrent language branches."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from ._io.permissions import validate_permissions
from ._runtime.devices import Devices
from ._translation.catalog import (
    CatalogBranch,
    CatalogSource,
    CatalogStore,
    path_id,
    semantic_id,
)
from ._translation.dataset import (
    BranchConfig,
    Costs,
    DatasetFactory,
    QualifiedDataset,
    SourceConfig,
    TranslationRequestFactory,
    WorkMetric,
    close_dataset,
    dataset_sealed,
)
from ._translation.execution import produce_branches
from .dataset import (
    CostBatching,
    DatasetSegment,
    SegmentedDataset,
)
from .dataset.abc import MapStyleABC
from .permissions import WritePermissions
from .provider import TranslationProviderFactory
from .runtime import Runtime
from .store import (
    MaterializationStatus,
    MaterializedSampleBinding,
    MaterializedViewAccess,
    ViewMaterializationOptions,
)
from .store.config import DEFAULT_MAX_SHARD_BYTES, DEFAULT_MAX_SHARD_SAMPLES
from .types import (
    Lang,
    Modality,
    Role,
    Schema,
    TextMeta,
    TextReq,
    TextView,
    remap_lang,
)


@dataclass(frozen=True)
class _MachineTranslationConfig:
    output_dir: Path
    staging_dir: Path | None
    split: str | None
    dataset_id: str
    provider_factory: TranslationProviderFactory | None = field(repr=False)
    provider_id: str
    options: ViewMaterializationOptions
    permissions: WritePermissions | None
    cache_permissions: WritePermissions | None
    read_access_lease: bool


@dataclass(frozen=True)
class TranslationBranch:
    """One independently materialized language branch within a source."""

    _config: _MachineTranslationConfig = field(repr=False)
    _branch: BranchConfig = field(repr=False)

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
    def request_factory(self) -> TranslationRequestFactory:
        return TranslationRequestFactory(
            self._branch,
            self._branch.source.dataset_factory,
        )

    @property
    def selection_factory(self) -> TranslationRequestFactory:
        factory = self._branch.selection_factory
        if factory is None:
            return self.request_factory
        return TranslationRequestFactory(self._branch, factory)

    def _options(self) -> ViewMaterializationOptions:
        """Apply branch-specific costs to the shared execution options."""

        return replace(
            self._config.options,
            costs=self._branch.costs,
            cost_name=self._branch.cost_name,
            max_batch_memory=self._branch.max_batch_memory,
            work_metrics=self._branch.work_metrics,
        )

    def _binding(
        self,
        access: MaterializedViewAccess,
        *,
        selection: bool = False,
    ) -> MaterializedSampleBinding:
        provider_factory = self._config.provider_factory
        if access is MaterializedViewAccess.WRITE:
            if provider_factory is None:
                raise RuntimeError(
                    "translation production requires a TranslationProviderFactory; "
                    "read-only collections may omit provider_factory."
                )
            provider_factory = provider_factory.with_roles(
                source_role=self.source_role,
                target_role=self.target_role,
            )
        elif provider_factory is not None:
            provider_factory = None
        staging = self._config.staging_dir
        return MaterializedSampleBinding(
            output_dir=self.output_dir,
            access=access,
            split=self._config.split,
            dataset_id=f"{self._config.dataset_id}:{self.qualified_id}",
            dataset_factory=self.request_factory,
            provider_factory=provider_factory,
            input_id=self.request_factory.input_id,
            provider_id=self._config.provider_id,
            output=TextView.TEXT,
            keep_schema=_translation_source_schema(self.source_role),
            schema=_translation_schema(
                source_role=self.source_role,
                target_role=self.target_role,
            ),
            selection_factory=self.selection_factory if selection else None,
            staging_dir=(
                None
                if staging is None
                else staging / "sources" / self.source_id / "branches" / self.branch_id
            ),
            permissions=self._config.permissions,
            cache_permissions=self._config.cache_permissions,
            access_lease=self._config.read_access_lease,
        )

    def produce(
        self,
        *,
        device: Devices = "cpu",
        max_new_samples: int | None = None,
    ) -> MaterializationStatus:
        return self._binding(MaterializedViewAccess.WRITE).produce(
            self._options(),
            device=device,
            max_new_samples=max_new_samples,
        )

    def open(self) -> MapStyleABC:
        return self._binding(
            MaterializedViewAccess.READ,
            selection=True,
        ).open(self._options())

    def open_complete(self) -> MapStyleABC:
        """Open the complete fixed branch without selection projection."""

        return self._binding(MaterializedViewAccess.READ).open(self._options())

    def open_live(
        self,
        *,
        timeout: float | None = None,
        poll_interval: float = 0.1,
    ) -> MapStyleABC:
        """Open the complete growing branch without selection projection."""

        return self._binding(MaterializedViewAccess.READ).open_live(
            self._options(),
            timeout=timeout,
            poll_interval=poll_interval,
        )

    def status(self) -> MaterializationStatus:
        return self._binding(MaterializedViewAccess.READ).status(self._options())


def _translation_source_schema(source_role: Role) -> Schema:
    if not isinstance(source_role, Role):
        raise TypeError("translation source_role must be a Role.")
    return {
        (source_role, Modality.TEXT): TextReq(
            views=frozenset({TextView.TEXT}),
            meta=frozenset({TextMeta.LANG}),
        )
    }


def _translation_schema(*, source_role: Role, target_role: Role) -> Schema:
    if not isinstance(target_role, Role):
        raise TypeError("translation target_role must be a Role.")
    if source_role is target_role:
        raise ValueError("translation source_role and target_role must differ.")
    requirement = TextReq(
        views=frozenset({TextView.TEXT}),
        meta=frozenset({TextMeta.LANG}),
    )
    return {
        **_translation_source_schema(source_role),
        (target_role, Modality.TEXT): requirement,
    }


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

        branch = self._branch_config(
            language,
            from_role=from_role,
            into=into,
            branch_id=branch_id,
            selection_factory=selection_factory,
            costs=costs,
            cost_name=cost_name,
            max_batch_memory=max_batch_memory,
            work_metrics=work_metrics,
        )
        self._owner._register_branch(branch)
        return self

    def attach_lang(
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
        """Bind an existing catalog branch without mutating its catalog."""

        branch = self._branch_config(
            language,
            from_role=from_role,
            into=into,
            branch_id=branch_id,
            selection_factory=selection_factory,
            costs=costs,
            cost_name=cost_name,
            max_batch_memory=max_batch_memory,
            work_metrics=work_metrics,
        )
        persisted = self._owner._catalog.source(self.source_id)
        catalog_branch = next(
            (value for value in persisted.branches if value.branch_id == branch.branch_id),
            None,
        )
        if catalog_branch is None:
            raise KeyError(
                f"translation branch {self.source_id!r}:{branch.branch_id!r} "
                "is not registered."
            )
        if (
            catalog_branch.source_role is not branch.source_role
            or catalog_branch.target_role is not branch.target_role
            or catalog_branch.target_language is not branch.target_language
        ):
            raise ValueError(
                f"translation branch {self.source_id!r}:{branch.branch_id!r} "
                "conflicts with its persisted definition."
            )
        self._owner._attach_branch(branch)
        return self

    def _branch_config(
        self,
        language: Lang | str,
        *,
        from_role: Role,
        into: Role,
        branch_id: str | None,
        selection_factory: DatasetFactory | None,
        costs: Costs,
        cost_name: str,
        max_batch_memory: int | None,
        work_metrics: Mapping[str, WorkMetric] | None,
    ) -> BranchConfig:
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
        return BranchConfig(
            source=source,
            branch_id=path_id("branch_id", name),
            source_role=from_role,
            target_role=into,
            target_language=target,
            selection_factory=selection_factory,
            costs=costs,
            cost_name=cost_name,
            max_batch_memory=max_batch_memory,
            work_metrics=metrics,
        )

    @property
    def branches(self) -> tuple[TranslationBranch, ...]:
        return self._owner._source_branches(self.source_id)

    @property
    def sealed(self) -> bool:
        return self._owner._catalog.source(self.source_id).sealed

    def branch(self, value: str | Lang) -> TranslationBranch:
        return self._owner._resolve_source_branch(self.source_id, value)

    def produce(
        self,
        *,
        assignments: Mapping[str | Lang, Devices],
        max_new_samples: int | None = None,
    ) -> dict[str, MaterializationStatus]:
        self._owner._assert_active_source(self.source_id)
        return produce_branches(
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
        self._catalog = CatalogStore(
            config.output_dir,
            config.dataset_id,
            config.permissions,
        )
        self._sources: dict[str, SourceConfig] = {}
        self._branches: dict[tuple[str, str], BranchConfig] = {}

    def add_source(
        self,
        source_id: str,
        dataset_factory: DatasetFactory,
    ) -> TranslationSource:
        """Bind one replayable factory after every earlier source is sealed."""

        name = path_id("source_id", source_id)
        if not callable(dataset_factory):
            raise TypeError("dataset_factory must be callable.")
        if name in self._sources:
            raise ValueError(f"translation source {name!r} is already bound.")
        self._catalog.add_source(name)
        self._sources[name] = SourceConfig(name, dataset_factory)
        return TranslationSource(self, name)

    def attach_source(
        self,
        source_id: str,
        dataset_factory: DatasetFactory,
    ) -> TranslationSource:
        """Bind an existing source for reads without changing its catalog."""

        name = path_id("source_id", source_id)
        if not callable(dataset_factory):
            raise TypeError("dataset_factory must be callable.")
        if name in self._sources:
            raise ValueError(f"translation source {name!r} is already bound.")
        self._catalog.source(name)
        self._sources[name] = SourceConfig(name, dataset_factory)
        return TranslationSource(self, name)

    def source(self, source_id: str) -> TranslationSource:
        name = path_id("source_id", source_id)
        self._runtime_source(name)
        return TranslationSource(self, name)

    def open(self) -> SegmentedDataset:
        catalog = self._catalog.required()
        return self._open_sources(tuple(source.source_id for source in catalog.sources))

    def status(self) -> dict[str, dict[str, MaterializationStatus]]:
        catalog = self._catalog.required()
        return {
            source.source_id: self.source(source.source_id).status()
            for source in catalog.sources
        }

    def _register_branch(self, branch: BranchConfig) -> None:
        key = (branch.source.source_id, branch.branch_id)
        if key in self._branches:
            raise ValueError(
                f"translation branch {branch.qualified_id!r} is already bound."
            )
        self._catalog.register_branch(
            branch.source.source_id,
            CatalogBranch(
                branch.branch_id,
                branch.source_role,
                branch.target_role,
                branch.target_language,
            ),
        )
        self._branches[key] = branch

    def _attach_branch(self, branch: BranchConfig) -> None:
        key = (branch.source.source_id, branch.branch_id)
        existing = self._branches.get(key)
        if existing is not None and existing != branch:
            raise ValueError(
                f"translation branch {branch.qualified_id!r} is already bound "
                "with different options."
            )
        self._branches[key] = branch

    def _seal_source(self, source_id: str, branch_ids: tuple[str, ...]) -> None:
        self._catalog.seal_source(source_id, branch_ids)

    def _assert_active_source(self, source_id: str) -> None:
        self._catalog.assert_active_source(source_id)

    def _runtime_source(self, source_id: str) -> SourceConfig:
        try:
            return self._sources[source_id]
        except KeyError as exc:
            raise KeyError(
                f"translation source {source_id!r} is not bound in this process."
            ) from exc

    def _source_branches(self, source_id: str) -> tuple[TranslationBranch, ...]:
        source = self._catalog.source(source_id)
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
        catalog = self._catalog.required()
        selected = tuple(
            self._catalog.source(value, catalog=catalog) for value in source_ids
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
                    sealed = sealed and dataset_sealed(dataset)
                    count = len(dataset)
                    if count == 0:
                        continue
                    qualified = QualifiedDataset(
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
                close_dataset(dataset)
            for segment in reversed(segments):
                close_dataset(segment.dataset)
            raise
        finally:
            for dataset in reversed(opened):
                close_dataset(dataset)

    def _universe_id(
        self,
        sources: Sequence[CatalogSource],
        sample_count: int,
    ) -> str:
        names = ",".join(source.source_id for source in sources)
        return (
            f"machine-translation-v3:{self._config.dataset_id}:{names}:{sample_count}"
        )

def machine_translation(
    *,
    output_dir: str | Path,
    provider_id: str,
    provider_factory: TranslationProviderFactory | None = None,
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
    permissions: WritePermissions | None = None,
    cache_permissions: WritePermissions | None = None,
    read_access_lease: bool = True,
) -> MachineTranslation:
    """Configure an append-only collection of translation sources."""

    if provider_factory is not None and not isinstance(
        provider_factory,
        TranslationProviderFactory,
    ):
        raise TypeError(
            "provider_factory must be a TranslationProviderFactory or None."
        )
    if cost_batching is not None and not isinstance(cost_batching, CostBatching):
        raise TypeError("cost_batching must be CostBatching or None.")
    if type(output_file_mode) is not int:
        raise TypeError("output_file_mode must be an integer.")
    if output_file_mode < 0 or output_file_mode > 0o7777:
        raise ValueError("output_file_mode must be between 0 and 0o7777.")
    if type(read_access_lease) is not bool:
        raise TypeError("read_access_lease must be a boolean.")
    output = Path(output_dir).expanduser()
    logical_id = output.name or "machine-translation"
    if dataset_id is not None:
        logical_id = semantic_id("dataset_id", dataset_id)
    config = _MachineTranslationConfig(
        output_dir=output,
        staging_dir=(None if staging_dir is None else Path(staging_dir).expanduser()),
        dataset_id=logical_id,
        provider_factory=provider_factory,
        provider_id=semantic_id("provider_id", provider_id),
        split=split,
        options=ViewMaterializationOptions(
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
        permissions=validate_permissions(permissions),
        cache_permissions=validate_permissions(cache_permissions),
        read_access_lease=read_access_lease,
    )
    return MachineTranslation(config)


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


__all__ = [
    "MachineTranslation",
    "TranslationBranch",
    "TranslationSource",
    "machine_translation",
]
