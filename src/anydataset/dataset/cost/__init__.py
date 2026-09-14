"""Persistent cost metadata public API.

The implementation is split by stable responsibility while this package keeps
the ``anydataset.dataset.cost`` import path and private diagnostic hooks
available across the split.
"""

from __future__ import annotations

import sys as _sys
from types import ModuleType as _ModuleType
from typing import Any as _Any

from . import _core as _core
from . import _cost_limits as _cost_limits
from . import manifest as _manifest
from . import producer_process as _producer_process
from . import source as _source
from . import streaming as _streaming
from . import types as _types

# Keep the private control-plane names that sibling planner modules import from
# ``dataset.cost`` explicit. These declarations let static analyzers see the
# stable split-module owners instead of treating the package as dynamic-only.
_CONSUMER_REPORT_RECENT_ENTRIES = _cost_limits._CONSUMER_REPORT_RECENT_ENTRIES
_MAX_CONSUMER_REPORT_NO_PROGRESS_CHUNKS = (
    _cost_limits._MAX_CONSUMER_REPORT_NO_PROGRESS_CHUNKS
)
_MAX_CONSUMER_REPORT_SCAN_ENTRIES = _cost_limits._MAX_CONSUMER_REPORT_SCAN_ENTRIES
_MAX_COST_BATCH_ENTRIES = _cost_limits._MAX_COST_BATCH_ENTRIES
_MAX_COST_BUCKET_RESIDENT_ENTRIES = _cost_limits._MAX_COST_BUCKET_RESIDENT_ENTRIES
_MAX_COST_CONFIG_ENTRIES = _cost_limits._MAX_COST_CONFIG_ENTRIES
_MAX_COST_VALUE_BYTES = _cost_limits._MAX_COST_VALUE_BYTES
_bounded_cost_integer = _cost_limits._bounded_cost_integer
_materialize_cost_batch = _cost_limits._materialize_cost_batch
_planner_group_identity = _core._planner_group_identity
_write_cost_diagnostic = _core._write_cost_diagnostic

# Public names remain owned by their focused implementation modules.  They are
# rebound to this package name so values pickled before the split continue to
# resolve through the historical qualified path.
CostBucketError = _core.CostBucketError
CostContext = _core.CostContext
CostFailure = _core.CostFailure
CostIdentity = _core.CostIdentity
CostProducer = _core.CostProducer
CostProducerCancelled = _core.CostProducerCancelled
CostProducerError = _core.CostProducerError
CostProducerPhase = _core.CostProducerPhase
CostProducerStatus = _core.CostProducerStatus
CostProductionError = _core.CostProductionError
CostReader = _core.CostReader
CostReaderStatus = _core.CostReaderStatus
CostReaderWaitEvent = _core.CostReaderWaitEvent
CostScopeError = _core.CostScopeError
CostSpec = _core.CostSpec
CostStageStats = _core.CostStageStats
LocalShardScope = _core.LocalShardScope
CostManifest = _manifest.CostManifest
CostSource = _source.CostSource
ManifestCostSource = _source.ManifestCostSource
CostManifestMismatch = _types.CostManifestMismatch
SubprocessCostProducer = _producer_process.SubprocessCostProducer
run_cost_producer = _producer_process.run_cost_producer
StreamingCostAdapter = _streaming.StreamingCostAdapter
StreamingCostError = _streaming.StreamingCostError
StreamingCostFailure = _streaming.StreamingCostFailure
StreamingCostStatus = _streaming.StreamingCostStatus
StreamingMapWindow = _streaming.StreamingMapWindow
StreamingQueueFull = _streaming.StreamingQueueFull
StreamingSampleExpired = _streaming.StreamingSampleExpired

__all__ = [
    "CostBucketError",
    "CostContext",
    "CostFailure",
    "CostIdentity",
    "CostManifest",
    "CostManifestMismatch",
    "CostProducer",
    "CostProducerCancelled",
    "CostProducerError",
    "CostProducerPhase",
    "CostProducerStatus",
    "CostProductionError",
    "CostReader",
    "CostReaderStatus",
    "CostReaderWaitEvent",
    "CostSpec",
    "CostScopeError",
    "CostSource",
    "CostStageStats",
    "LocalShardScope",
    "ManifestCostSource",
    "SubprocessCostProducer",
    "run_cost_producer",
    "StreamingCostAdapter",
    "StreamingCostError",
    "StreamingCostFailure",
    "StreamingCostStatus",
    "StreamingMapWindow",
    "StreamingQueueFull",
    "StreamingSampleExpired",
]

_IMPLEMENTATION_MODULES = (_core, _cost_limits, _manifest, _source, _types, _streaming)

# A few sibling modules and diagnostics use private implementation names through
# this package. Keep those split-module reads available without widening the
# public API in ``__all__`` above.
for _module in _IMPLEMENTATION_MODULES:
    for _name, _value in vars(_module).items():
        if _name.startswith("__"):
            continue
        globals().setdefault(_name, _value)

for _name in __all__:
    _value = globals()[_name]
    try:
        _value.__module__ = __name__
    except (AttributeError, TypeError):
        pass

# The reader/producer implementation refers to CostManifest at runtime for
# type checks and compatibility dispatch. Inject the concrete classes only
# after their modules have loaded, avoiding a module import cycle.
_core.CostManifest = CostManifest
_core.CostSource = CostSource
_core.ManifestCostSource = ManifestCostSource
_source.CostManifest = CostManifest


class _CostPackageModule(_ModuleType):
    """Forward package-level diagnostic monkeypatches to implementations."""

    def __setattr__(self, name: str, value: _Any) -> None:
        super().__setattr__(name, value)
        for _module in _IMPLEMENTATION_MODULES:
            if name in vars(_module):
                setattr(_module, name, value)


_sys.modules[__name__].__class__ = _CostPackageModule


def __dir__() -> list[str]:
    return sorted(set(globals()).union(__all__))
