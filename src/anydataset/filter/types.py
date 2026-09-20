from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Protocol, Union, runtime_checkable

from ..types.item import Sample

# Runtime validation keeps array elements recursive without making valid
# ``list[str]`` values fail static checks because mutable lists are invariant.
JsonValue = Union[
    None,
    bool,
    int,
    float,
    str,
    list[Any],
    Mapping[str, "JsonValue"],
]
FilterLabel = Union[bool, str, Enum]
_Index = Sequence[int]


def validate_metrics(metrics: object) -> dict[str, JsonValue]:
    if not isinstance(metrics, Mapping):
        raise TypeError("filter decision metrics must be a mapping.")
    output: dict[str, JsonValue] = {}
    for key, value in metrics.items():
        if not isinstance(key, str):
            raise TypeError("filter decision metrics keys must be strings.")
        output[key] = _json_value(value)
    return output


def _json_value(value: object) -> JsonValue:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(
                "filter decision metrics must not contain NaN or infinity."
            )
        return value
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, Mapping):
        return validate_metrics(value)
    raise TypeError("filter decision metrics must be JSON-serializable.")


@dataclass(frozen=True)
class FilterDecision:
    label: FilterLabel
    metrics: Mapping[str, JsonValue]

    def __post_init__(self) -> None:
        validate_metrics(self.metrics)


@dataclass(frozen=True)
class DecisionRecord:
    """One published decision metric row resolved to stable sample lineage."""

    sample_id: str
    label: str
    metrics: Mapping[str, JsonValue]

    def __post_init__(self) -> None:
        if not isinstance(self.sample_id, str) or not self.sample_id:
            raise ValueError("decision record sample_id must be non-empty.")
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("decision record label must be non-empty.")
        validate_metrics(self.metrics)


FilterOutput = Union[FilterLabel, FilterDecision]
FilterPredicate = Callable[[Sample], FilterOutput]
FilterFactory = Callable[[], FilterPredicate]
FilterChunkObserver = Callable[["_FilterChunk"], None]


@runtime_checkable
class _Rule(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def factory(self) -> FilterFactory: ...

    @property
    def rule_id(self) -> str: ...

    @property
    def version(self) -> str | None: ...

    @property
    def content_id(self) -> str | None: ...

    @property
    def oom_reject_limit(self) -> int | None: ...


@dataclass(frozen=True)
class _RuleValue:
    name: str
    factory: FilterFactory
    rule_id: str
    version: str | None = None
    content_id: str | None = None
    oom_reject_limit: int | None = None


@runtime_checkable
class BatchFilterPredicate(Protocol):
    def __call__(self, sample: Sample) -> FilterOutput: ...

    def call_batch(self, samples: Sequence[Sample]) -> Sequence[FilterOutput]: ...


@runtime_checkable
class PreparedBatchFilterPredicate(BatchFilterPredicate, Protocol):
    """Optional CPU-preparation boundary for a batched filter predicate.

    After the initial main-thread call, prepare_batch runs on one background
    thread while the same instance executes score_prepared on the worker
    thread. It must keep look-ahead work CPU-side and be safe to overlap with
    scoring and, during OOM fallback, another preparation call. The returned
    value is opaque to the runtime and is consumed only by score_prepared.
    """

    def prepare_batch(self, samples: Sequence[Sample]) -> object: ...

    def score_prepared(self, prepared: object) -> Sequence[FilterOutput]: ...


_DatasetFactory = Callable[[], Any]


@dataclass(frozen=True)
class _FilterMetricsRow:
    index: int
    label: str
    metrics: Mapping[str, JsonValue]


@dataclass(frozen=True)
class _FilterDecision:
    label: str
    metrics: Mapping[str, JsonValue] | None


@dataclass(frozen=True)
class _FilterChunk:
    partitions: Mapping[str, Sequence[int]]
    metrics: Sequence[_FilterMetricsRow]
