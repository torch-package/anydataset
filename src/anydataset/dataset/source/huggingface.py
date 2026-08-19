from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from ..._runtime.sharding import iter_map_style_shard
from ...types import Spec


class HuggingFaceSource:
    def prepare(self, spec: Spec, cache_path: Path) -> Any:
        return _prepare_hf(spec, cache_path)

    def iter_shard(
        self,
        dataset: Any,
        *,
        num_shards: int,
        shard_id: int,
    ) -> Iterator[tuple[int, Any]]:
        yield from iter_map_style_shard(dataset, num_shards, shard_id)


class HuggingFaceDiskSource:
    def prepare(self, spec: Spec, cache_path: Path) -> Any:
        _ = cache_path
        return self.open(spec)

    def open(self, spec: Spec) -> Any:
        return _prepare_hf_disk(spec)

    def iter_shard(
        self,
        dataset: Any,
        *,
        num_shards: int,
        shard_id: int,
    ) -> Iterator[tuple[int, Any]]:
        yield from iter_map_style_shard(dataset, num_shards, shard_id)


def _prepare_hf(spec: Spec, cache_path: Path) -> Any:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "HuggingFace datasets support requires `pip install anydataset[huggingface]`."
        ) from exc

    if spec.split is None:
        raise ValueError("huggingface source requires Spec.split.")
    # Specs freeze nested mappings for immutability. Hugging Face Datasets
    # distinguishes a plain dict from other Mapping implementations when it
    # sanitizes ``data_files``; thaw the options before crossing that boundary.
    load_kwargs = _thaw_load_options(spec.load_options)
    if "data_files" in load_kwargs:
        load_kwargs["data_files"] = _normalize_data_files(load_kwargs["data_files"])
    streaming = load_kwargs.pop("streaming", False)
    if streaming is not False:
        raise ValueError(
            "Hugging Face streaming is not supported. Omit `streaming` or set "
            "`streaming=False`, or use Source.HF_DISK for local map-style data."
        )
    config_name = load_kwargs.pop("config_name", None)
    if config_name is not None:
        if "name" in load_kwargs:
            raise ValueError("Use either `config_name` or `name`, not both.")
        load_kwargs["name"] = config_name
    return load_dataset(
        spec.path,
        split=spec.split,
        cache_dir=str(cache_path),
        **load_kwargs,
    )


def _thaw_load_options(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return Hugging Face load options with immutable mappings thawed."""

    return {key: _thaw_load_option(child) for key, child in value.items()}


def _thaw_load_option(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_load_option(child) for key, child in value.items()}
    if isinstance(value, tuple):
        return tuple(_thaw_load_option(child) for child in value)
    if isinstance(value, frozenset):
        return frozenset(_thaw_load_option(child) for child in value)
    return value


def _normalize_data_files(value: Any) -> Any:
    """Use plain dict/list containers accepted by datasets' pattern sanitizer."""

    if isinstance(value, Mapping):
        return {key: _normalize_data_files(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [_normalize_data_files(child) for child in value]
    return value


def _prepare_hf_disk(spec: Spec) -> Any:
    try:
        from datasets import DatasetDict, load_from_disk
    except ImportError as exc:
        raise ImportError(
            "HuggingFace datasets support requires `pip install anydataset[huggingface]`."
        ) from exc

    dataset = load_from_disk(spec.path, **dict(spec.load_options))
    if not isinstance(dataset, DatasetDict):
        if spec.split is not None:
            raise ValueError(
                "huggingface_disk split is only supported for DatasetDict inputs."
            )
        return dataset

    if spec.split is None:
        raise ValueError("huggingface_disk DatasetDict specs must set split.")
    if spec.split not in dataset:
        raise KeyError(f"HuggingFace disk dataset is missing split {spec.split!r}.")
    return dataset[spec.split]
