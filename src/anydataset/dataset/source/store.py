from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from ...store.reader import StoreDataset, read_store_dataset
from ..._io.permissions import active_permissions
from ...types import Spec
from ...types.item import Modality, Role, Sample, View
from .protocol import _validate_load_options


class StoreSource:
    def __init__(
        self,
        views: tuple[tuple[Role, Modality, View], ...] | None = None,
    ) -> None:
        if views is not None and not isinstance(views, tuple):
            raise TypeError("store views must be a tuple or None.")
        self.views = views

    def prepare(self, spec: Spec, cache_path: Path) -> StoreDataset:
        _ = cache_path
        return self.open(spec)

    def open(self, spec: Spec) -> StoreDataset:
        _validate_load_options(
            spec,
            (
                "legacy_policy",
                "unsafe_pickle_payloads",
                "file_mode",
                "max_cached_groups",
            ),
            source="store",
        )
        legacy_policy = spec.load_options.get("legacy_policy", "reject")
        unsafe_pickle_payloads = spec.load_options.get("unsafe_pickle_payloads", False)
        file_mode = spec.load_options.get("file_mode", "bytes")
        max_cached_groups = spec.load_options.get("max_cached_groups", 2)
        if type(unsafe_pickle_payloads) is not bool:
            raise TypeError(
                "store unsafe_pickle_payloads load option must be a boolean."
            )
        dataset = read_store_dataset(
            spec.path,
            views=self.views,
            legacy_policy=legacy_policy,
            unsafe_pickle_payloads=unsafe_pickle_payloads,
            file_mode=file_mode,
            max_cached_groups=max_cached_groups,
            cache_permissions=active_permissions(),
        )
        if spec.split is not None and dataset.manifest.split != spec.split:
            dataset.close()
            raise ValueError(
                f"Store dataset split {dataset.manifest.split!r} does not match "
                f"requested split {spec.split!r}."
            )
        return dataset

    def iter_shard(
        self,
        dataset: StoreDataset,
        *,
        num_shards: int,
        shard_id: int,
    ) -> Iterator[tuple[int, Sample]]:
        yield from dataset.iter_shard(num_shards, shard_id)
