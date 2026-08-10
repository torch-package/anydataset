from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass
from importlib import import_module
from typing import ClassVar, cast

from ..._source_identity import register_source_identity
from ...types import Source, SourceKey, source_key
from .protocol import DatasetSource

DatasetSourceFactory = Callable[[], DatasetSource]


@dataclass(frozen=True)
class _LazySourceFactory:
    module: str
    name: str

    def __call__(self) -> DatasetSource:
        module = import_module(self.module, __package__)
        source_type = getattr(module, self.name)
        return cast(DatasetSource, source_type())


class SourceFactory:
    _factories: ClassVar[dict[str, DatasetSourceFactory]] = {}

    @classmethod
    def register(
        cls,
        source: SourceKey,
        factory: DatasetSourceFactory,
        *,
        operational_load_options: Collection[str] = (),
    ) -> None:
        key = source_key(source)
        if key in cls._factories:
            raise ValueError(f"Dataset source {key!r} is already registered.")
        if not callable(factory):
            raise TypeError("Dataset source factory must be callable.")
        register_source_identity(key, operational_load_options)
        cls._factories[key] = factory

    @classmethod
    def create(cls, source: SourceKey) -> DatasetSource:
        key = source_key(source)
        factory = cls._factories.get(key)
        if factory is None:
            raise KeyError(f"Unknown dataset source: {key!r}.")
        instance = factory()
        if isinstance(instance, type) or not isinstance(instance, DatasetSource):
            raise TypeError(
                f"Dataset source factory for {key!r} must return a DatasetSource."
            )
        return instance

    @classmethod
    def exist(cls, source: SourceKey) -> bool:
        return source_key(source) in cls._factories


def register_source(
    source: SourceKey,
    factory: DatasetSourceFactory,
    *,
    operational_load_options: Collection[str] = (),
) -> None:
    SourceFactory.register(
        source,
        factory,
        operational_load_options=operational_load_options,
    )


def create_source(source: SourceKey) -> DatasetSource:
    return SourceFactory.create(source)


def source_exists(source: SourceKey) -> bool:
    return SourceFactory.exist(source)


def _register_builtin_sources() -> None:
    SourceFactory.register(
        Source.HF,
        _LazySourceFactory(".huggingface", "HuggingFaceSource"),
    )
    SourceFactory.register(
        Source.HF_DISK,
        _LazySourceFactory(".huggingface", "HuggingFaceDiskSource"),
    )
    SourceFactory.register(
        Source.HF_FILES,
        _LazySourceFactory(".hf_files", "HuggingFaceFilesSource"),
    )
    SourceFactory.register(
        Source.STORE,
        _LazySourceFactory(".store", "StoreSource"),
        operational_load_options=("file_mode",),
    )
    SourceFactory.register(
        "sharded_csv",
        _LazySourceFactory(".sharded_csv", "ShardedCsvSource"),
    )
    SourceFactory.register(
        "tsv",
        _LazySourceFactory(".tsv", "TsvSource"),
        operational_load_options=("root_field",),
    )


_register_builtin_sources()
