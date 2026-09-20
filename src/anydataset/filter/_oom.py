"""Opt-in, auditable singleton OOM rejection at the predicate boundary."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .._runtime.devices import clear_cuda_cache, release_exception
from .._runtime.logging import write_warning
from .._runtime.oom import is_oom_error
from ..types.item import Sample
from .types import (
    BatchFilterPredicate,
    FilterDecision,
    FilterFactory,
    FilterOutput,
    FilterPredicate,
    PreparedBatchFilterPredicate,
)


@dataclass(frozen=True)
class OomFilterFactory:
    factory: FilterFactory
    limit: int

    def __call__(self) -> FilterPredicate:
        predicate = self.factory()
        if not callable(predicate):
            raise TypeError("filter factory must return a callable predicate.")
        if isinstance(predicate, PreparedBatchFilterPredicate):
            return _Prepared(predicate, self.limit)
        if isinstance(predicate, BatchFilterPredicate):
            return _Batch(predicate, self.limit)
        return _Scalar(predicate, self.limit)


class _Scalar:
    def __init__(self, predicate: FilterPredicate, limit: int) -> None:
        self.predicate = predicate
        self.limit = limit
        self.consecutive = 0

    def __call__(self, sample: Sample) -> FilterOutput:
        try:
            output = self.predicate(sample)
        except Exception as exc:
            return self._reject(exc)
        return self._success(output)

    def _success(self, output: FilterOutput) -> FilterDecision:
        self.consecutive = 0
        return (
            output if isinstance(output, FilterDecision) else FilterDecision(output, {})
        )

    def _reject(self, exc: Exception) -> FilterDecision:
        if not is_oom_error(exc):
            raise exc
        self.consecutive += 1
        if self.consecutive > self.limit:
            exc.add_note(
                f"Filter exceeded oom_reject_limit={self.limit} consecutive singleton "
                "OOMs in this worker; stopping without rejecting the failing sample."
            )
            raise exc
        error_type = type(exc).__name__
        release_exception(exc)
        clear_cuda_cache()
        write_warning(
            "filter",
            "Rejected singleton predicate OOM.",
            event="filter_singleton_oom_reject",
            fields={"consecutive": self.consecutive, "limit": self.limit},
        )
        return FilterDecision("reject", {"reason": "oom", "error_type": error_type})


class _Batch(_Scalar):
    def __init__(self, predicate: BatchFilterPredicate, limit: int) -> None:
        super().__init__(predicate, limit)
        self.batch_predicate = predicate

    def call_batch(self, samples: Sequence[Sample]) -> Sequence[FilterOutput]:
        try:
            outputs = self.batch_predicate.call_batch(samples)
        except Exception as exc:
            if len(samples) != 1:
                raise
            return (self._reject(exc),)
        return self._outputs(outputs, len(samples))

    def _outputs(
        self, outputs: Sequence[FilterOutput], count: int
    ) -> Sequence[FilterOutput]:
        if isinstance(outputs, (str, bytes)) or not isinstance(outputs, Sequence):
            raise TypeError("filter predicate must return an ordered sequence.")
        if len(outputs) != count:
            raise ValueError(
                "filter predicate must return one output per input sample."
            )
        return tuple(self._success(output) for output in outputs)


class _Prepared(_Batch):
    def __init__(self, predicate: PreparedBatchFilterPredicate, limit: int) -> None:
        super().__init__(predicate, limit)
        self.prepared_predicate = predicate

    def prepare_batch(self, samples: Sequence[Sample]) -> object:
        return self.prepared_predicate.prepare_batch(samples)

    def score_prepared(self, prepared: object) -> Sequence[FilterOutput]:
        outputs = self.prepared_predicate.score_prepared(prepared)
        # Validation of prepared batch length belongs to the runtime. OOMs go
        # through its normal reprepare/split path before singleton rejection.
        if isinstance(outputs, (str, bytes)) or not isinstance(outputs, Sequence):
            raise TypeError("prepared predicate must return an ordered sequence.")
        return tuple(self._success(output) for output in outputs)
