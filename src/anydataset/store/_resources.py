"""Lifecycle ownership for materialized-view reader resources."""

from __future__ import annotations

from ..dataset.abc import MapStyleABC
from ..dataset.view import SelectionView, _LiveSelectionView
from ._lifecycle import LifecycleResource
from .materialize.segments import FixedSegmentDataset, LiveSegmentDataset
from .reader import StoreDataset


def own_materialization_resource(
    dataset: object,
    resource: LifecycleResource,
) -> MapStyleABC:
    """Attach a lifecycle resource without changing the reader's public shape."""

    if isinstance(dataset, _LiveSelectionView):
        own_materialization_resource(dataset.universe.dataset, resource)
        return dataset
    if isinstance(dataset, SelectionView):
        own_materialization_resource(dataset.universe.dataset, resource)
        return dataset
    if isinstance(dataset, FixedSegmentDataset):
        dataset._resources.add(resource)
        return dataset
    if isinstance(dataset, LiveSegmentDataset):
        dataset._resources.add(resource)
        return dataset
    if isinstance(dataset, StoreDataset):
        dataset._resources.add(resource)
        return dataset
    close = getattr(dataset, "close", None)
    if callable(close):
        close()
    raise TypeError(
        "Materialized view reader does not support lifecycle resource ownership."
    )
