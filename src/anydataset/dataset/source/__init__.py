from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .protocol import DatasetSource, ShardingSource
from .registry import register_source

if TYPE_CHECKING:
    from .hf_files import HuggingFaceFilesSource
    from .huggingface import HuggingFaceDiskSource, HuggingFaceSource
    from .sharded_csv import ShardedCsvSource
    from .store import StoreSource
    from .tsv import TsvSource

_EXPORTS = {
    "HuggingFaceDiskSource": (".huggingface", "HuggingFaceDiskSource"),
    "HuggingFaceFilesSource": (".hf_files", "HuggingFaceFilesSource"),
    "HuggingFaceSource": (".huggingface", "HuggingFaceSource"),
    "ShardedCsvSource": (".sharded_csv", "ShardedCsvSource"),
    "StoreSource": (".store", "StoreSource"),
    "TsvSource": (".tsv", "TsvSource"),
}

__all__ = [
    "DatasetSource",
    "HuggingFaceDiskSource",
    "HuggingFaceFilesSource",
    "HuggingFaceSource",
    "ShardedCsvSource",
    "ShardingSource",
    "StoreSource",
    "TsvSource",
    "register_source",
]


def __getattr__(name: str) -> Any:
    try:
        module_name, export_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(
            f"module 'anydataset.dataset.source' has no attribute {name!r}"
        ) from exc
    value = getattr(import_module(module_name, __package__), export_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()).union(__all__))
