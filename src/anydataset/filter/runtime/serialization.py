"""Compatibility pickle entry points for filtered datasets."""

from __future__ import annotations

from pathlib import Path

from ..api import (
    FilteredDataset,
    _FilterCache,
    _restore_filter_cache,
    _restore_filtered_dataset,
    _unavailable_filter_factory,
)
from ..types import DatasetFactory, FilterPredicate


def restore_filter_cache(
    dataset_factory: DatasetFactory,
    rule_name: str,
    cache_path: Path,
    metrics_path: Path | None,
    input_id: str | None,
    rule_id: str | None = None,
    version: str | None = None,
    content_id: str | None = None,
) -> _FilterCache:
    return _restore_filter_cache(
        dataset_factory,
        rule_name,
        cache_path,
        metrics_path,
        input_id,
        rule_id,
        version,
        content_id,
    )


def restore_filtered_dataset(
    cache: _FilterCache,
    labels: tuple[str, ...],
) -> FilteredDataset:
    return _restore_filtered_dataset(cache, labels)


def unavailable_filter_factory() -> FilterPredicate:
    return _unavailable_filter_factory()
