"""Durable source and branch catalog for machine translation workflows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from .._io.locking import FileLock
from .._io.permissions import use_permissions, validate_permissions
from ..permissions import WritePermissions
from ..store.jsonio import read_json, write_json
from ..types import Lang, Role, remap_lang

_SCHEMA_VERSION = 1
_FILENAME = "sources.json"
_LOCK_FILENAME = ".sources.lock"


@dataclass(frozen=True)
class CatalogBranch:
    branch_id: str
    source_role: Role
    target_role: Role
    target_language: Lang


@dataclass(frozen=True)
class CatalogSource:
    source_id: str
    branches: tuple[CatalogBranch, ...] = ()
    sealed: bool = False


@dataclass(frozen=True)
class SourceCatalog:
    dataset_id: str
    sources: tuple[CatalogSource, ...] = ()


class CatalogStore:
    """Serialize all catalog mutation under one collection-scoped lock."""

    def __init__(
        self,
        output_dir: Path,
        dataset_id: str,
        permissions: WritePermissions | None = None,
    ) -> None:
        self.output_dir = output_dir
        self.dataset_id = semantic_id("dataset_id", dataset_id)
        self.permissions = validate_permissions(permissions)

    def add_source(self, source_id: str) -> CatalogSource:
        catalog = self._load(missing_ok=True)
        match = next(
            (source for source in catalog.sources if source.source_id == source_id),
            None,
        )
        if match is not None:
            return match
        with use_permissions(self.permissions), self._lock():
            catalog = self._load(missing_ok=True)
            match = next(
                (source for source in catalog.sources if source.source_id == source_id),
                None,
            )
            if match is not None:
                return match
            if catalog.sources and not catalog.sources[-1].sealed:
                raise RuntimeError(
                    "finish and seal source "
                    f"{catalog.sources[-1].source_id!r} before adding {source_id!r}."
                )
            match = CatalogSource(source_id)
            self._publish(
                SourceCatalog(
                    catalog.dataset_id,
                    (*catalog.sources, match),
                )
            )
            return match

    def bind_source(self, source_id: str) -> CatalogSource:
        """Require one existing source without acquiring the mutation lock."""

        catalog = self._load(missing_ok=False)
        return find_source(catalog, source_id)[1]

    def register_branch(self, source_id: str, branch: CatalogBranch) -> None:
        catalog = self._load(missing_ok=False)
        _, source = find_source(catalog, source_id)
        if _branch_is_registered(source_id, source, branch):
            return
        with use_permissions(self.permissions), self._lock():
            catalog = self._load(missing_ok=False)
            position, source = find_source(catalog, source_id)
            if _branch_is_registered(source_id, source, branch):
                return
            if source.sealed:
                raise RuntimeError(
                    f"sealed source {source.source_id!r} cannot add languages."
                )
            if position != len(catalog.sources) - 1:
                raise RuntimeError("only the current source may add languages.")
            updated = CatalogSource(
                source.source_id,
                (*source.branches, branch),
                sealed=False,
            )
            sources = list(catalog.sources)
            sources[position] = updated
            self._publish(SourceCatalog(catalog.dataset_id, tuple(sources)))

    def bind_branch(self, source_id: str, branch: CatalogBranch) -> None:
        """Require one existing branch without acquiring the mutation lock."""

        catalog = self._load(missing_ok=False)
        _, source = find_source(catalog, source_id)
        if _branch_is_registered(source_id, source, branch):
            return
        raise KeyError(
            f"translation branch {source_id!r}:{branch.branch_id!r} is not registered."
        )

    def seal_source(self, source_id: str, branch_ids: tuple[str, ...]) -> None:
        with use_permissions(self.permissions), self._lock():
            catalog = self._load(missing_ok=False)
            position, source = find_source(catalog, source_id)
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
            sources[position] = CatalogSource(
                source.source_id,
                source.branches,
                sealed=True,
            )
            self._publish(SourceCatalog(catalog.dataset_id, tuple(sources)))

    def assert_active_source(self, source_id: str) -> None:
        catalog = self.required()
        position, source = find_source(catalog, source_id)
        if source.sealed:
            raise RuntimeError(f"translation source {source_id!r} is sealed.")
        if position != len(catalog.sources) - 1:
            raise RuntimeError(f"translation source {source_id!r} is not current.")

    def required(self) -> SourceCatalog:
        catalog = self._load(missing_ok=True)
        if not catalog.sources:
            raise ValueError("configure at least one translation source.")
        return catalog

    def source(
        self,
        source_id: str,
        *,
        catalog: SourceCatalog | None = None,
    ) -> CatalogSource:
        value = self.required() if catalog is None else catalog
        return find_source(value, source_id)[1]

    def _lock(self) -> FileLock:
        return FileLock(
            self.output_dir / _LOCK_FILENAME,
            wait_timeout=30.0,
        )

    def _load(self, *, missing_ok: bool) -> SourceCatalog:
        path = self.output_dir / _FILENAME
        if not path.exists():
            if missing_ok:
                return SourceCatalog(self.dataset_id)
            raise FileNotFoundError(
                f"translation source catalog does not exist: {path}"
            )
        catalog = _parse(read_json(path))
        if catalog.dataset_id != self.dataset_id:
            raise ValueError(
                "translation source catalog dataset_id does not match this collection."
            )
        return catalog

    def _publish(self, catalog: SourceCatalog) -> None:
        with use_permissions(self.permissions):
            write_json(
                self.output_dir / _FILENAME,
                _value(catalog),
                default_mode=0o666,
            )


def _branch_is_registered(
    source_id: str,
    source: CatalogSource,
    branch: CatalogBranch,
) -> bool:
    existing = next(
        (value for value in source.branches if value.branch_id == branch.branch_id),
        None,
    )
    if existing is None:
        return False
    if existing != branch:
        qualified_id = f"{source_id}:{branch.branch_id}"
        raise ValueError(
            f"translation branch {qualified_id!r} conflicts "
            "with its persisted definition."
        )
    return True


def find_source(
    catalog: SourceCatalog,
    source_id: str,
) -> tuple[int, CatalogSource]:
    for index, source in enumerate(catalog.sources):
        if source.source_id == source_id:
            return index, source
    raise KeyError(f"translation source {source_id!r} is not registered.")


def path_id(name: str, value: Any) -> str:
    result = semantic_id(name, value)
    if result in {".", ".."} or "/" in result or "\\" in result or "\0" in result:
        raise ValueError(f"{name} must be one path-safe component.")
    return result


def semantic_id(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _value(catalog: SourceCatalog) -> dict[str, Any]:
    return {
        "schema_version": _SCHEMA_VERSION,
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


def _parse(value: Any) -> SourceCatalog:
    root = _mapping(value, "translation source catalog")
    _keys(root, {"schema_version", "dataset_id", "sources"}, "catalog")
    version = root["schema_version"]
    if version != _SCHEMA_VERSION:
        raise ValueError(
            f"unsupported translation source catalog schema_version {version!r}."
        )
    dataset_id = semantic_id("catalog dataset_id", root["dataset_id"])
    raw_sources = _sequence(root["sources"], "catalog sources")
    sources: list[CatalogSource] = []
    seen: set[str] = set()
    found_unsealed = False
    for index, raw_source in enumerate(raw_sources):
        source_value = _mapping(raw_source, f"catalog sources[{index}]")
        _keys(
            source_value,
            {"source_id", "sealed", "branches"},
            f"catalog sources[{index}]",
        )
        source_id = path_id("catalog source_id", source_value["source_id"])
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
        branches: list[CatalogBranch] = []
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
            branch_id = path_id("catalog branch_id", branch_value["branch_id"])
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
                CatalogBranch(
                    branch_id,
                    source_role,
                    target_role,
                    target_language,
                )
            )
        if sealed and not branches:
            raise ValueError("sealed translation sources must contain branches.")
        sources.append(CatalogSource(source_id, tuple(branches), sealed))
    return SourceCatalog(dataset_id, tuple(sources))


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


__all__ = [
    "CatalogBranch",
    "CatalogSource",
    "CatalogStore",
    "SourceCatalog",
    "find_source",
    "path_id",
    "semantic_id",
]
