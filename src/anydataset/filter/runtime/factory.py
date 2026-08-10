"""Compatibility factory entry points for filtered datasets."""

from __future__ import annotations

from pathlib import Path

from ..api import (
    FilteredDatasetFactory,
    FilterRule,
    _make_filtered_dataset_factory,
    _restore_filtered_dataset_factory,
)
from ..types import DatasetFactory


def make_filtered_dataset_factory(
    base: DatasetFactory,
    rule: FilterRule,
    labels: tuple[str, ...],
    cache_path: Path,
    metrics_path: Path | None,
    input_id: str | None,
) -> FilteredDatasetFactory:
    return _make_filtered_dataset_factory(
        base,
        rule,
        labels,
        cache_path,
        metrics_path,
        input_id,
    )


def restore_filtered_dataset_factory(
    base: DatasetFactory,
    rule_name: str,
    labels: tuple[str, ...],
    cache_path: Path,
    metrics_path: Path | None,
    input_id: str | None,
    rule_id: str | None = None,
    version: str | None = None,
    content_id: str | None = None,
) -> FilteredDatasetFactory:
    return _restore_filtered_dataset_factory(
        base,
        rule_name,
        labels,
        cache_path,
        metrics_path,
        input_id,
        rule_id,
        version,
        content_id,
    )
