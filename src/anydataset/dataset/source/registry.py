from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass
from importlib import import_module
from typing import cast

from ..._source_identity import register_source_identity
from ...types import Source, SourceKey, source_key
from .protocol import DatasetSource, DirectDatasetSource

__all__ = ["register_source"]

DatasetSourceFactory = Callable[[], DatasetSource | DirectDatasetSource]
_FACTORIES: dict[str, DatasetSourceFactory] = {}


@dataclass(frozen=True)
class _LazySourceFactory:
    module: str
    name: str

    def __call__(self) -> DatasetSource | DirectDatasetSource:
        module = import_module(self.module, __package__)
        source_type = getattr(module, self.name)
        return cast(DatasetSource | DirectDatasetSource, source_type())


def register_source(
    source: SourceKey,
    factory: DatasetSourceFactory,
    *,
    operational_load_options: Collection[str] = (),
) -> None:
    key = source_key(source)
    if key in _FACTORIES:
        raise ValueError(f"Dataset source {key!r} is already registered.")
    if not callable(factory):
        raise TypeError("Dataset source factory must be callable.")
    register_source_identity(key, operational_load_options)
    _FACTORIES[key] = factory


def create_source(source: SourceKey) -> DatasetSource | DirectDatasetSource:
    key = source_key(source)
    factory = _FACTORIES.get(key)
    if factory is None:
        raise KeyError(f"Unknown dataset source: {key!r}.")
    instance = factory()
    if isinstance(instance, type) or not isinstance(
        instance,
        (DatasetSource, DirectDatasetSource),
    ):
        raise TypeError(
            f"Dataset source factory for {key!r} must return a DatasetSource "
            "or DirectDatasetSource."
        )
    return instance


def source_exists(source: SourceKey) -> bool:
    return source_key(source) in _FACTORIES


def _register_builtin_sources() -> None:
    register_source(
        Source.HF,
        _LazySourceFactory(".huggingface", "HuggingFaceSource"),
    )
    register_source(
        Source.HF_DISK,
        _LazySourceFactory(".huggingface", "HuggingFaceDiskSource"),
    )
    register_source(
        Source.HF_FILES,
        _LazySourceFactory(".hf_files", "HuggingFaceFilesSource"),
    )
    register_source(
        Source.STORE,
        _LazySourceFactory(".store", "StoreSource"),
        operational_load_options=("file_mode", "max_cached_groups"),
    )
    register_source(
        "sharded_csv",
        _LazySourceFactory(".sharded_csv", "ShardedCsvSource"),
    )
    register_source(
        "tsv",
        _LazySourceFactory(".tsv", "TsvSource"),
        operational_load_options=("root_field",),
    )


_register_builtin_sources()
