"""Internal helpers for composing cached filter partitions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .cache.storage import merged_index
from .types import _Index


def selected_index(
    partitions: Mapping[str, _Index],
    labels: Sequence[str],
) -> _Index:
    indexes = tuple(partitions[key] for key in labels if key in partitions)
    if len(indexes) == 1:
        return indexes[0]
    return merged_index(indexes)


__all__ = ["selected_index"]
