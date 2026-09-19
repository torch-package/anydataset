"""Persistent cost metadata public API.

Implementation dependencies are one-way: shared storage primitives -> manifest
-> reader/producer -> source adapter. Public names are explicitly exported;
internal diagnostics and test seams belong to their implementation modules.
"""

from __future__ import annotations

from .types import (
    CostBucketError as CostBucketError,
    CostContext as CostContext,
    CostFailure as CostFailure,
    CostIdentity as CostIdentity,
    CostManifestMismatch as CostManifestMismatch,
    CostProducerCancelled as CostProducerCancelled,
    CostProducerError as CostProducerError,
    CostProducerPhase as CostProducerPhase,
    CostProducerStatus as CostProducerStatus,
    CostProductionError as CostProductionError,
    CostReaderStatus as CostReaderStatus,
    CostReaderWaitEvent as CostReaderWaitEvent,
    CostReuse as CostReuse,
    CostSpec as CostSpec,
    CostScopeError as CostScopeError,
    CostStageStats as CostStageStats,
    LocalShardScope as LocalShardScope,
)

from .manifest import (
    CostManifest as CostManifest,
)

from .source import (
    CostSource as CostSource,
    ManifestCostSource as ManifestCostSource,
)

from .streaming import (
    StreamingCostAdapter as StreamingCostAdapter,
    StreamingCostError as StreamingCostError,
    StreamingCostFailure as StreamingCostFailure,
    StreamingCostStatus as StreamingCostStatus,
    StreamingMapWindow as StreamingMapWindow,
    StreamingQueueFull as StreamingQueueFull,
    StreamingSampleExpired as StreamingSampleExpired,
)

from ._core import (
    CostReader as CostReader,
)

__all__ = [
    "CostBucketError",
    "CostContext",
    "CostFailure",
    "CostIdentity",
    "CostManifest",
    "CostManifestMismatch",
    "CostProducerCancelled",
    "CostProducerError",
    "CostProducerPhase",
    "CostProducerStatus",
    "CostProductionError",
    "CostReader",
    "CostReaderStatus",
    "CostReaderWaitEvent",
    "CostReuse",
    "CostSpec",
    "CostScopeError",
    "CostSource",
    "CostStageStats",
    "LocalShardScope",
    "ManifestCostSource",
    "StreamingCostAdapter",
    "StreamingCostError",
    "StreamingCostFailure",
    "StreamingCostStatus",
    "StreamingMapWindow",
    "StreamingQueueFull",
    "StreamingSampleExpired",
]

# Preserve the qualified names used by public pickles.
for _name in __all__:
    _value = globals()[_name]
    try:
        _value.__module__ = __name__
    except (AttributeError, TypeError):
        pass
