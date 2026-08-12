"""Composable quality rule execution.

The chain owns cross-rule label transitions. Individual quality predicates only
report their own label, reasons, and metrics.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum, auto

from .._immutable import Immutable
from ..filter import FilterDecision
from ..filter._rule import label as filter_label
from ..filter.types import (
    BatchFilterPredicate,
    FilterOutput,
    JsonValue,
    validate_metrics,
)
from ..types import Sample
from ..types._enum import _StrEnum


class QualityLabel(_StrEnum):
    ACCEPT = auto()
    REVIEW = auto()
    REJECT = auto()


class RejectDisposition(_StrEnum):
    REVIEWABLE = auto()
    FINAL = auto()


class ReviewAuthority(_StrEnum):
    NONE = auto()
    ACCEPT = auto()
    ACCEPT_OR_REVIEW = auto()

    def allows(self, label: QualityLabel) -> bool:
        if self is ReviewAuthority.ACCEPT_OR_REVIEW:
            return label in (QualityLabel.ACCEPT, QualityLabel.REVIEW)
        if self is ReviewAuthority.ACCEPT:
            return label is QualityLabel.ACCEPT
        return False


@dataclass(frozen=True)
class QualityOutcome:
    output: FilterOutput
    reject: RejectDisposition

    def __post_init__(self) -> None:
        if not isinstance(self.reject, RejectDisposition):
            raise TypeError("quality outcome reject must be a RejectDisposition.")
        if _label(_decision(self.output).label) is not QualityLabel.REJECT:
            raise ValueError(
                "quality outcome reject disposition requires reject output."
            )


QualityOutput = FilterOutput | QualityOutcome
_QualityPredicate = Callable[[Sample], QualityOutput]


@dataclass(frozen=True)
class Rule:
    name: str
    predicate: _QualityPredicate
    reject: RejectDisposition = RejectDisposition.REVIEWABLE
    review: ReviewAuthority = ReviewAuthority.ACCEPT

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("quality rule name must be a string.")
        if self.name == "":
            raise ValueError("quality rule name must not be empty.")
        if not callable(self.predicate):
            raise TypeError("quality rule predicate must be callable.")
        if not isinstance(self.reject, RejectDisposition):
            raise TypeError("quality rule reject must be a RejectDisposition.")
        if not isinstance(self.review, ReviewAuthority):
            raise TypeError("quality rule review must be a ReviewAuthority.")


@dataclass(init=False, unsafe_hash=True)
class QualityChain(Immutable):
    rules: tuple[Rule, ...]

    def __init__(self, rules: Sequence[Rule]) -> None:
        rules = tuple(rules)
        if len(rules) == 0:
            raise ValueError("quality rule chain must not be empty.")
        names = [rule.name for rule in rules]
        if len(set(names)) != len(names):
            raise ValueError("quality rule names must be unique.")
        self.rules = rules
        self.seal()

    def __call__(self, sample: Sample) -> FilterDecision:
        state = _ChainState()
        for rule in self.rules:
            if state.final:
                state.skip(rule)
                continue
            state.apply(rule, rule.predicate(sample))
        return state.decision()

    def call_batch(self, samples: Sequence[Sample]) -> Sequence[FilterDecision]:
        samples = tuple(samples)
        if not samples:
            return ()
        states = [_ChainState() for _sample in samples]
        for rule in self.rules:
            selected = tuple(
                index for index, state in enumerate(states) if not state.final
            )
            if not selected:
                for state in states:
                    state.skip(rule)
                continue
            inputs = tuple(samples[index] for index in selected)
            outputs = _rule_outputs(rule.predicate, inputs)
            by_index = dict(zip(selected, outputs, strict=True))
            for index, state in enumerate(states):
                if index not in by_index:
                    state.skip(rule)
                else:
                    state.apply(rule, by_index[index])
        return tuple(state.decision() for state in states)


@dataclass
class _ChainState:
    label: QualityLabel = QualityLabel.ACCEPT
    rows: list[dict[str, JsonValue]] = field(default_factory=list)
    transitions: list[dict[str, str]] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    final: bool = False
    reviewable: bool = False

    def apply(self, rule: Rule, output: QualityOutput) -> None:
        previous = self.label
        if isinstance(output, QualityOutcome):
            outcome = output
            decision = _decision(output.output)
        else:
            outcome = None
            decision = _decision(output)
        current = _label(decision.label)
        reject = outcome.reject if outcome is not None else rule.reject
        self._transition(current, reject, rule.review)
        metrics = validate_metrics(decision.metrics)
        row: dict[str, JsonValue] = {
            "rule": rule.name,
            "label": current.value,
            "metrics": metrics,
        }
        if current is QualityLabel.REJECT and (
            outcome is not None or rule.reject is RejectDisposition.FINAL
        ):
            row["reject"] = reject.value
        if (
            current in (QualityLabel.ACCEPT, QualityLabel.REVIEW)
            and rule.review is not ReviewAuthority.ACCEPT
        ):
            row["review"] = rule.review.value
        self.rows.append(row)
        self.flags.extend(_flags(rule.name, metrics))
        if self.label != previous:
            self.transitions.append(
                {
                    "rule": rule.name,
                    "from": previous.value,
                    "to": self.label.value,
                }
            )

    def skip(self, rule: Rule) -> None:
        self.rows.append({"rule": rule.name, "skipped": "final"})

    def _transition(
        self,
        current: QualityLabel,
        reject: RejectDisposition,
        review: ReviewAuthority,
    ) -> None:
        if current is QualityLabel.REJECT:
            self.label = QualityLabel.REJECT
            if reject is RejectDisposition.FINAL:
                self.final = True
            else:
                self.reviewable = True
            return
        if self.label is QualityLabel.REJECT:
            if not self.final and self.reviewable and review.allows(current):
                self.label = QualityLabel.REVIEW
            return
        if current is QualityLabel.REVIEW:
            self.label = QualityLabel.REVIEW

    def decision(self) -> FilterDecision:
        return FilterDecision(
            label=self.label,
            metrics={
                "decision": self.label.value,
                "rules": self.rows,
                "transitions": self.transitions,
                "flags": self.flags,
            },
        )


def _rule_outputs(
    predicate: _QualityPredicate,
    samples: Sequence[Sample],
) -> Sequence[QualityOutput]:
    if not isinstance(predicate, BatchFilterPredicate):
        return tuple(predicate(sample) for sample in samples)

    outputs = predicate.call_batch(samples)
    if isinstance(outputs, (str, bytes)) or not isinstance(outputs, Sequence):
        raise TypeError("quality rule call_batch() must return an ordered sequence.")
    if len(outputs) != len(samples):
        raise ValueError(
            "quality rule call_batch() must return one output per input sample; "
            f"received {len(outputs)} outputs for {len(samples)} samples."
        )
    return outputs


def _decision(output: FilterOutput) -> FilterDecision:
    if isinstance(output, FilterDecision):
        return output
    return FilterDecision(label=output, metrics={})


def _label(value: object) -> QualityLabel:
    if not isinstance(value, (bool, str, Enum)):
        raise TypeError("quality label must be bool, str, or Enum.")
    normalized = filter_label(value)
    if normalized == QualityLabel.ACCEPT.value:
        return QualityLabel.ACCEPT
    if normalized == QualityLabel.REVIEW.value:
        return QualityLabel.REVIEW
    if normalized == QualityLabel.REJECT.value:
        return QualityLabel.REJECT
    raise ValueError(f"unsupported quality label: {normalized!r}.")


def _flags(rule: str, metrics: Mapping[str, JsonValue]) -> list[str]:
    if "flags" not in metrics:
        return []
    value = metrics["flags"]
    if not isinstance(value, list) or not all(isinstance(flag, str) for flag in value):
        raise TypeError(
            f"quality rule {rule!r} metrics 'flags' must be a list of strings."
        )
    return [f"{rule}:{flag}" for flag in value]


__all__ = [
    "QualityChain",
    "QualityLabel",
    "QualityOutcome",
    "RejectDisposition",
    "ReviewAuthority",
    "Rule",
]
