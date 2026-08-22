"""Atomic quality predicates for canonical machine-translation samples.

This module only owns source/target pair checks and optional pair-level model
rules. Single-text checks are provided by anydataset.quality.text, and cross-rule
label transitions are provided by anydataset.quality.rules.
"""

from __future__ import annotations

import importlib
import os
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from enum import auto
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol, Self, runtime_checkable

from .._immutable import Immutable
from .._validation import positive_float, positive_int
from ..filter import FilterDecision
from ..filter.types import JsonValue
from ..types import Lang, Preset, Role, Sample
from ..types._enum import _StrEnum
from ._text import (
    counts,
    length_ratio,
    normalized_number,
    overlap,
    unit_ratio,
)
from .rules import QualityLabel
from .text import TextInspection, ValueCounts

Scorer = Callable[[str, str], float]


@runtime_checkable
class BatchScorer(Protocol):
    def call_batch(
        self,
        source: Sequence[str],
        target: Sequence[str],
    ) -> Sequence[float]: ...


@runtime_checkable
class PreparedBatchScorer(Protocol):
    """Optional thread-safe CPU tokenizer/model boundary for a batch scorer.

    Filter look-ahead may call prepare_batch on a background thread while the
    same scorer runs score_prepared on its worker thread. Preparation must not
    run device inference or mutate scoring state.
    """

    def prepare_batch(
        self,
        source: Sequence[str],
        target: Sequence[str],
    ) -> object: ...

    def score_prepared(self, prepared: object) -> Sequence[float]: ...


_SPACE_RE = re.compile(r"\s+")
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9])[+-]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
)
_SCALED_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?P<number>[+-]?(?:\d{1,3}(?:[,\s]\d{3})+|\d+)(?:\.\d+)?)"
    r"[\s-]*(?P<scale>万多亿|万亿|亿|万|thousand|million|billion|trillion)"
    r"(?![A-Za-z])",
    re.IGNORECASE,
)
_ZH_CENTURY_DECADE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?P<century>\d{1,2})\s*世纪\s*"
    r"(?P<decade>\d{1,2})\s*年代"
)
_ZH_MONTH_RE = re.compile(r"(?<!\d)(?P<month>1[0-2]|0?[1-9])\s*月份?")
_ZH_YEAR_RE = re.compile(r"(?<!\d)\d{1,4}\s*年(?!代)")
_EN_MONTH_RE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\b"
)
_EN_DECADE_RE = re.compile(r"(?<!\d)(?P<year>\d{3,4})s\b", re.IGNORECASE)
_ZH_UNSUPPORTED_COMPLEX_RE = re.compile(
    r"\d+(?:[.,]\d+)?\s*(?:世纪|年代|年份?|月份?|日|万多亿|万亿|亿|万|兆|千|百)"
)
_EN_UNSUPPORTED_COMPLEX_RE = re.compile(
    r"(?:\b(?:early|mid|late)\b|\b(?:century|centuries|decade|decades)\b|"
    r"\d{3,4}s\b)",
    re.IGNORECASE,
)
_UNICODE_FRACTION_RE = re.compile(r"\d+\N{FRACTION SLASH}\d+")
_ASCII_RANGE_RE = re.compile(
    r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    r"(?:-(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)+$"
)
_SCALE_MULTIPLIERS = {
    "万": Decimal(10_000),
    "亿": Decimal(100_000_000),
    "万亿": Decimal(1_000_000_000_000),
    "万多亿": Decimal(1_000_000_000_000),
    "thousand": Decimal(1_000),
    "million": Decimal(1_000_000),
    "billion": Decimal(1_000_000_000),
    "trillion": Decimal(1_000_000_000_000),
}
_EN_MONTHS = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}


@dataclass(init=False, unsafe_hash=True)
class TranslationQualityProfile(Immutable):
    source_lang: Lang
    target_lang: Lang
    review_min_ratio: float
    review_max_ratio: float
    reject_min_ratio: float
    reject_max_ratio: float
    min_identical_script_chars: int

    def __init__(
        self,
        source_lang: Lang,
        target_lang: Lang,
        review_min_ratio: float = 0.2,
        review_max_ratio: float = 6.0,
        reject_min_ratio: float = 0.05,
        reject_max_ratio: float = 20.0,
        min_identical_script_chars: int = 4,
    ) -> None:
        normalized_source_lang = _lang("source_lang", source_lang)
        normalized_target_lang = _lang("target_lang", target_lang)
        normalized_min_identical_script_chars = positive_int(
            "min_identical_script_chars",
            min_identical_script_chars,
        )
        normalized_reject_min_ratio = positive_float(
            "reject_min_ratio",
            reject_min_ratio,
        )
        normalized_review_min_ratio = positive_float(
            "review_min_ratio",
            review_min_ratio,
        )
        normalized_review_max_ratio = positive_float(
            "review_max_ratio",
            review_max_ratio,
        )
        normalized_reject_max_ratio = positive_float(
            "reject_max_ratio",
            reject_max_ratio,
        )
        if not (
            normalized_reject_min_ratio
            <= normalized_review_min_ratio
            <= normalized_review_max_ratio
            <= normalized_reject_max_ratio
        ):
            raise ValueError(
                "length ratios must satisfy reject_min_ratio <= review_min_ratio "
                "<= review_max_ratio <= reject_max_ratio."
            )

        self.source_lang = normalized_source_lang
        self.target_lang = normalized_target_lang
        self.review_min_ratio = normalized_review_min_ratio
        self.review_max_ratio = normalized_review_max_ratio
        self.reject_min_ratio = normalized_reject_min_ratio
        self.reject_max_ratio = normalized_reject_max_ratio
        self.min_identical_script_chars = normalized_min_identical_script_chars
        self.seal()


@dataclass(frozen=True)
class _NumberPair:
    source: Counter[str]
    target: Counter[str]
    unsupported_complex: bool


class TranslationFinding(_StrEnum):
    INVALID_PAIR_TEXT = auto()
    TARGET_EXTREMELY_SHORT = auto()
    TARGET_SHORT = auto()
    TARGET_EXTREMELY_LONG = auto()
    TARGET_LONG = auto()
    IDENTICAL_TEXT = auto()
    PLACEHOLDER_MISMATCH = auto()
    HTML_TAG_MISMATCH = auto()
    COMPLEX_NUMBERS = auto()
    NUMBER_VALUE_MISMATCH = auto()
    NUMBER_SURFACE_MISMATCH = auto()


@dataclass(frozen=True)
class TranslationInspection:
    source: TextInspection
    target: TextInspection
    char_ratio: float
    normalized_exact_match: bool
    casefold_exact_match: bool
    source_number_values: ValueCounts
    target_number_values: ValueCounts
    unsupported_numbers: bool
    number_surface_overlap: float
    has_numbers: bool
    source_placeholders: ValueCounts
    target_placeholders: ValueCounts
    source_html_tags: ValueCounts
    target_html_tags: ValueCounts

    @classmethod
    def from_sample(
        cls,
        sample: Sample,
        source_lang: Lang,
        target_lang: Lang,
    ) -> TranslationInspection:
        source = TextInspection.from_sample(sample, Role.SOURCE, source_lang)
        target = TextInspection.from_sample(sample, Role.TARGET, target_lang)
        if {source.expected_lang, target.expected_lang} == {Lang.ZH, Lang.EN}:
            numbers = _zh_en_numbers(source, target)
        else:
            numbers = _NumberPair(
                source=counts(source.number_values),
                target=counts(target.number_values),
                unsupported_complex=(source.complex_numbers or target.complex_numbers),
            )
        source_slots = source.placeholders
        target_slots = target.placeholders
        if {source.expected_lang, target.expected_lang} == {Lang.ZH, Lang.EN}:
            source_slots = tuple(
                value for value in source_slots if not _dollar_number(value)
            )
            target_slots = tuple(
                value for value in target_slots if not _dollar_number(value)
            )
        return cls(
            source=source,
            target=target,
            char_ratio=length_ratio(source.chars, target.chars),
            normalized_exact_match=source.normalized == target.normalized,
            casefold_exact_match=(
                source.normalized.casefold() == target.normalized.casefold()
            ),
            source_number_values=_value_counts(numbers.source),
            target_number_values=_value_counts(numbers.target),
            unsupported_numbers=numbers.unsupported_complex,
            number_surface_overlap=overlap(source.numbers, target.numbers),
            has_numbers=bool(
                numbers.source or numbers.target or source.numbers or target.numbers
            ),
            source_placeholders=_value_counts(counts(source_slots)),
            target_placeholders=_value_counts(counts(target_slots)),
            source_html_tags=_value_counts(counts(source.html_tags)),
            target_html_tags=_value_counts(counts(target.html_tags)),
        )

    def findings(
        self,
        profile: TranslationQualityProfile,
    ) -> tuple[TranslationFinding, ...]:
        if not isinstance(profile, TranslationQualityProfile):
            raise TypeError(
                "translation inspection profile must be a TranslationQualityProfile."
            )
        if (
            self.source.expected_lang is not profile.source_lang
            or self.target.expected_lang is not profile.target_lang
        ):
            raise ValueError("translation inspection languages do not match profile.")
        return tuple(
            TranslationFinding(flag)
            for flag, rule in _RULES
            if rule(self, profile).matched
        )


@dataclass(frozen=True)
class _Decision:
    label: QualityLabel
    matched: bool


_Rule = Callable[[TranslationInspection, TranslationQualityProfile], _Decision]


@dataclass(init=False, unsafe_hash=True)
class Bicleaner(Immutable):
    scorer: Scorer
    source_lang: Lang
    target_lang: Lang
    min_score: float
    scorer_source: Role
    scorer_target: Role

    def __init__(
        self,
        scorer: Scorer,
        source_lang: Lang,
        target_lang: Lang,
        min_score: float = 0.6,
        *,
        scorer_source: Role = Role.SOURCE,
        scorer_target: Role = Role.TARGET,
    ) -> None:
        if not callable(scorer):
            raise TypeError("bicleaner scorer must be callable.")
        self.scorer = scorer
        self.source_lang = _lang("source_lang", source_lang)
        self.target_lang = _lang("target_lang", target_lang)
        self.min_score = unit_ratio("bicleaner min_score", min_score)
        self.scorer_source, self.scorer_target = _scorer_roles(
            scorer_source,
            scorer_target,
        )
        self.seal()

    @classmethod
    def from_preset(
        cls,
        preset: Preset,
        *,
        source_lang: Lang,
        target_lang: Lang,
        scorer: Scorer,
        min_score: float = 0.6,
        scorer_source: Role = Role.SOURCE,
        scorer_target: Role = Role.TARGET,
    ) -> Self:
        if preset != Preset.WMT19:
            raise ValueError("bicleaner quality profile is only defined for WMT19.")

        source = _lang("source_lang", source_lang)
        target = _lang("target_lang", target_lang)
        if source != Lang.ZH or target != Lang.EN:
            raise ValueError(
                "WMT19 bicleaner quality profile is only defined for zh-en."
            )
        return cls(
            scorer,
            min_score=min_score,
            source_lang=source,
            target_lang=target,
            scorer_source=scorer_source,
            scorer_target=scorer_target,
        )

    def __call__(self, sample: Sample) -> FilterDecision:
        inspection = TranslationInspection.from_sample(
            sample,
            self.source_lang,
            self.target_lang,
        )
        score = unit_ratio(
            "bicleaner scorer output",
            self.scorer(*_scorer_pair(self, inspection)),
        )
        return _bicleaner_decision(self, inspection, score)

    def call_batch(self, samples: Sequence[Sample]) -> tuple[FilterDecision, ...]:
        samples = tuple(samples)
        if not samples:
            return ()
        inspections = tuple(
            TranslationInspection.from_sample(
                sample,
                self.source_lang,
                self.target_lang,
            )
            for sample in samples
        )
        pairs = tuple(_scorer_pair(self, inspection) for inspection in inspections)
        source = tuple(pair[0] for pair in pairs)
        target = tuple(pair[1] for pair in pairs)
        if isinstance(self.scorer, BatchScorer):
            output = self.scorer.call_batch(source, target)
            if isinstance(output, (str, bytes)) or not isinstance(output, Sequence):
                raise TypeError(
                    "bicleaner batch scorer must return an ordered sequence."
                )
            if len(output) != len(inspections):
                raise ValueError(
                    "bicleaner batch scorer must return one score per input pair."
                )
            values = tuple(output)
        else:
            values = tuple(
                self.scorer(source_text, target_text)
                for source_text, target_text in zip(source, target, strict=True)
            )
        scores = tuple(unit_ratio("bicleaner scorer output", value) for value in values)
        return tuple(
            _bicleaner_decision(self, inspection, score)
            for inspection, score in zip(inspections, scores, strict=True)
        )


def _scorer_pair(
    predicate: Bicleaner,
    inspection: TranslationInspection,
) -> tuple[str, str]:
    values = {
        Role.SOURCE: inspection.source.text,
        Role.TARGET: inspection.target.text,
    }
    return values[predicate.scorer_source], values[predicate.scorer_target]


def _scorer_roles(source: Role, target: Role) -> tuple[Role, Role]:
    if not isinstance(source, Role) or not isinstance(target, Role):
        raise TypeError("bicleaner scorer roles must be Role values.")
    if {source, target} != {Role.SOURCE, Role.TARGET}:
        raise ValueError("bicleaner scorer roles must order source and target.")
    return source, target


def _bicleaner_decision(
    predicate: Bicleaner,
    inspection: TranslationInspection,
    score: float,
) -> FilterDecision:
    label = QualityLabel.ACCEPT if score >= predicate.min_score else QualityLabel.REJECT
    flag = "bicleaner_accept" if label == QualityLabel.ACCEPT else "bicleaner_reject"
    return FilterDecision(
        label=label,
        metrics={
            "decision": label.value,
            "source": inspection.source.text,
            "target": inspection.target.text,
            "source_lang": inspection.source.lang.value,
            "target_lang": inspection.target.lang.value,
            "bicleaner_score": round(score, 6),
            "flags": [flag],
        },
    )


@dataclass(init=False, unsafe_hash=True)
class BicleanerAIScorer(Immutable):
    model: str
    revision: str
    model_path: str | None = field(compare=False, hash=False)
    package_version: str
    source_lang: Lang
    target_lang: Lang
    device: str

    def __init__(
        self,
        *,
        model: str,
        revision: str,
        model_path: str | Path | None = None,
        package_version: str,
        source_lang: Lang,
        target_lang: Lang,
        device: str = "cpu",
    ) -> None:
        self.model = _required_string("bicleaner model", model)
        self.revision = _required_string("bicleaner revision", revision)
        if model_path is None:
            self.model_path = None
        elif isinstance(model_path, (str, Path)):
            if not str(model_path):
                raise ValueError("bicleaner model_path must not be empty.")
            self.model_path = str(Path(model_path).expanduser().resolve())
        else:
            raise TypeError("bicleaner model_path must be a path or None.")
        self.package_version = _required_string(
            "bicleaner package_version",
            package_version,
        )
        self.source_lang = _lang("bicleaner source_lang", source_lang)
        self.target_lang = _lang("bicleaner target_lang", target_lang)
        if self.source_lang is self.target_lang:
            raise ValueError("bicleaner source and target languages must differ.")
        self.device = _bicleaner_device(device)
        self.seal()

    def __call__(self, source: str, target: str) -> float:
        return self.call_batch((source,), (target,))[0]

    def prepare_batch(
        self,
        source: Sequence[str],
        target: Sequence[str],
    ) -> object:
        source = _texts("bicleaner source", source)
        target = _texts("bicleaner target", target)
        if len(source) != len(target):
            raise ValueError("bicleaner source and target batch sizes must match.")
        if not source:
            return _BicleanerPreparedBatch((), (), None, None)
        classifier = _bicleaner_classifier(
            self.model,
            self.revision,
            self.model_path,
            self.package_version,
            self.source_lang,
            self.target_lang,
            self.device,
        )
        tokenizer = getattr(classifier, "tokenizer", None)
        if tokenizer is None or not callable(tokenizer):
            raise RuntimeError(
                "Bicleaner classifier does not expose its loaded tokenizer."
            )
        settings = getattr(classifier, "settings", None)
        if not isinstance(settings, Mapping):
            raise RuntimeError("Bicleaner classifier settings are unavailable.")
        maxlen = settings.get("maxlen")
        if isinstance(maxlen, bool) or not isinstance(maxlen, int) or maxlen <= 0:
            raise RuntimeError("Bicleaner classifier maxlen is invalid.")
        inputs = tokenizer(
            list(source),
            list(target),
            padding="longest",
            truncation=True,
            max_length=maxlen,
            return_tensors="np",
            return_attention_mask=True,
            return_token_type_ids=False,
        )
        return _BicleanerPreparedBatch(source, target, classifier, inputs)

    def score_prepared(self, prepared: object) -> Sequence[float]:
        if not isinstance(prepared, _BicleanerPreparedBatch):
            raise TypeError("invalid prepared Bicleaner batch.")
        if not prepared.source:
            return ()
        classifier = prepared.classifier
        model = getattr(classifier, "model", None)
        if model is None or not callable(getattr(model, "predict", None)):
            raise RuntimeError("Bicleaner classifier model is unavailable.")
        try:
            output = model.predict(
                prepared.inputs,
                batch_size=len(prepared.source),
                verbose=0,
            )
        except Exception as exc:
            if _tensorflow_oom(exc):
                raise RuntimeError(
                    "CUDA out of memory in Bicleaner inference."
                ) from exc
            raise
        output = _bicleaner_probability_output(classifier, output)
        return _bicleaner_scores(output, len(prepared.source))

    def call_batch(
        self,
        source: Sequence[str],
        target: Sequence[str],
    ) -> tuple[float, ...]:
        source = _texts("bicleaner source", source)
        target = _texts("bicleaner target", target)
        if len(source) != len(target):
            raise ValueError("bicleaner source and target batch sizes must match.")
        if not source:
            return ()
        classifier = _bicleaner_classifier(
            self.model,
            self.revision,
            self.model_path,
            self.package_version,
            self.source_lang,
            self.target_lang,
            self.device,
        )
        try:
            output = classifier.predict(
                list(source),
                list(target),
                batch_size=len(source),
                calibrated=True,
                raw=False,
                verbose=0,
            )
        except Exception as exc:
            if _tensorflow_oom(exc):
                raise RuntimeError(
                    "CUDA out of memory in Bicleaner inference."
                ) from exc
            raise
        return _bicleaner_scores(output, len(source))


@dataclass(frozen=True)
class _BicleanerPreparedBatch:
    source: tuple[str, ...]
    target: tuple[str, ...]
    classifier: Any
    inputs: Any


@lru_cache(maxsize=4)
def _bicleaner_classifier(
    model: str,
    revision: str,
    model_path: str | None,
    package_version: str,
    source_lang: Lang,
    target_lang: Lang,
    device: str,
) -> Any:
    tf, yaml, bicleaner, models = _load_bicleaner_modules()
    installed = bicleaner.__version__
    if installed != package_version:
        raise RuntimeError(
            f"BicleanerAIScorer requires bicleaner-ai=={package_version}, "
            f"got {installed}."
        )
    _configure_tensorflow(tf, device)
    if model_path is None:
        try:
            hub = importlib.import_module("huggingface_hub")
        except ImportError as exc:
            raise ImportError(
                "Downloading a Bicleaner model requires huggingface_hub."
            ) from exc
        model_dir = Path(hub.snapshot_download(repo_id=model, revision=revision))
    else:
        model_dir = Path(model_path)
        if not model_dir.is_dir():
            raise FileNotFoundError(
                f"Bicleaner model directory does not exist: {model_dir}"
            )
    metadata_path = model_dir / "metadata.yaml"
    try:
        metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RuntimeError(
            f"failed to read Bicleaner metadata: {metadata_path}."
        ) from exc
    if not isinstance(metadata, Mapping):
        raise TypeError("Bicleaner metadata must be a mapping.")
    if (
        metadata.get("source_lang") != source_lang.value
        or metadata.get("target_lang") != target_lang.value
    ):
        raise RuntimeError(
            "pinned Bicleaner model languages do not match the scorer binding."
        )
    settings = metadata.get("classifier_settings")
    if not isinstance(settings, Mapping):
        raise TypeError("Bicleaner metadata classifier_settings must be a mapping.")
    classifier = models.BCXLMRoberta(str(model_dir), dict(settings))
    classifier.load()
    return classifier


def _load_bicleaner_modules() -> tuple[Any, Any, Any, Any]:
    """Load the optional Bicleaner backend under its import-time policy."""

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    # bicleaner-ai 3.x still imports the TensorFlow 2.x Keras API. Keep this
    # compatibility setting at the optional backend boundary so callers can
    # override it before the first Bicleaner load.
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    try:
        tf = importlib.import_module("tensorflow")
        yaml = importlib.import_module("yaml")
        bicleaner = importlib.import_module("bicleaner_ai")
        models = importlib.import_module("bicleaner_ai.models")
    except ImportError as exc:
        raise ImportError(
            "BicleanerAIScorer requires bicleaner-ai, TensorFlow, and PyYAML."
        ) from exc
    return tf, yaml, bicleaner, models


def _configure_tensorflow(tf: Any, device: str) -> None:
    physical = tuple(tf.config.list_physical_devices("GPU"))
    if device == "cpu":
        tf.config.set_visible_devices([], "GPU")
        return
    index = int(device.removeprefix("cuda:"))
    if index >= len(physical):
        raise RuntimeError(
            f"BicleanerAIScorer requested {device}, but TensorFlow found "
            f"{len(physical)} GPUs."
        )
    selected = physical[index]
    tf.config.set_visible_devices([selected], "GPU")
    tf.config.experimental.set_memory_growth(selected, True)


def _bicleaner_probability_output(classifier: Any, output: Any) -> Any:
    """Match BaseModel.predict's probability and calibration transforms."""

    logits = getattr(output, "logits", output)
    settings = getattr(classifier, "settings", None)
    if not isinstance(settings, Mapping):
        raise RuntimeError("Bicleaner classifier settings are unavailable.")
    if settings.get("n_classes") == 1:
        probabilities = logits
    else:
        softmax = getattr(classifier, "softmax_pos_prob", None)
        if not callable(softmax):
            raise RuntimeError(
                "Bicleaner classifier cannot compute class probabilities."
            )
        probabilities = softmax(logits)
    if "calibration_params" in settings:
        calibrate = getattr(classifier, "calibrate", None)
        if not callable(calibrate):
            raise RuntimeError("Bicleaner classifier cannot calibrate scores.")
        probabilities = calibrate(probabilities)
    return probabilities


def _bicleaner_scores(output: Any, count: int) -> tuple[float, ...]:
    if not isinstance(output, Sequence):
        try:
            output = output.tolist()
        except AttributeError as exc:
            raise TypeError("Bicleaner output must be an ordered sequence.") from exc
    if isinstance(output, (str, bytes)):
        raise TypeError("Bicleaner output must be an ordered sequence.")
    if len(output) != count:
        raise ValueError(f"Bicleaner returned {len(output)} scores for {count} inputs.")
    scores: list[float] = []
    for row in output:
        if not isinstance(row, Sequence):
            try:
                row = row.tolist()
            except AttributeError:
                pass
        if not isinstance(row, (str, bytes)) and isinstance(row, Sequence):
            if len(row) != 1:
                raise ValueError("Bicleaner score rows must contain one value.")
            row = row[0]
        scores.append(unit_ratio("Bicleaner score", row))
    return tuple(scores)


def _tensorflow_oom(error: BaseException) -> bool:
    name = type(error).__name__.lower()
    message = str(error).lower()
    return "resourceexhausted" in name or "out of memory" in message or "oom" in message


def _bicleaner_device(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("bicleaner device must be a string.")
    if value == "cpu":
        return value
    if value.startswith("cuda:") and value.removeprefix("cuda:").isdecimal():
        return value
    raise ValueError("bicleaner device must be cpu or cuda:<index>.")


def _texts(name: str, values: Sequence[str]) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a string sequence.")
    output = tuple(values)
    if not all(isinstance(value, str) for value in output):
        raise TypeError(f"{name} must contain strings.")
    return output


@dataclass(frozen=True)
class TranslationQuality:
    profile: TranslationQualityProfile

    @classmethod
    def from_preset(
        cls,
        preset: Preset,
        *,
        source_lang: Lang,
        target_lang: Lang,
    ) -> Self:
        if preset != Preset.WMT19:
            raise ValueError("translation quality profile is only defined for WMT19.")

        source = _lang("source_lang", source_lang)
        target = _lang("target_lang", target_lang)
        if {source, target} != {Lang.ZH, Lang.EN}:
            raise ValueError(
                "WMT19 translation quality profile is only defined for the zh-en pair."
            )
        return cls(TranslationQualityProfile(source_lang=source, target_lang=target))

    def __call__(self, sample: Sample) -> FilterDecision:
        inspection = self.inspect(sample)
        findings = inspection.findings(self.profile)
        flags = [finding.value for finding in findings]
        label = QualityLabel.ACCEPT
        for finding in findings:
            if finding is not TranslationFinding.NUMBER_SURFACE_MISMATCH:
                label = QualityLabel.REJECT

        return FilterDecision(
            label=label,
            metrics=_log(inspection, label, flags),
        )

    def inspect(self, sample: Sample) -> TranslationInspection:
        return TranslationInspection.from_sample(
            sample,
            self.profile.source_lang,
            self.profile.target_lang,
        )


def _invalid_pair_text(
    metrics: TranslationInspection,
    profile: TranslationQualityProfile,
) -> _Decision:
    return _reject(not metrics.source.valid or not metrics.target.valid)


def _target_extremely_short(
    metrics: TranslationInspection,
    profile: TranslationQualityProfile,
) -> _Decision:
    return _reject(metrics.char_ratio < profile.reject_min_ratio)


def _target_short(
    metrics: TranslationInspection,
    profile: TranslationQualityProfile,
) -> _Decision:
    return _reject(
        profile.reject_min_ratio <= metrics.char_ratio < profile.review_min_ratio,
    )


def _target_extremely_long(
    metrics: TranslationInspection,
    profile: TranslationQualityProfile,
) -> _Decision:
    return _reject(metrics.char_ratio > profile.reject_max_ratio)


def _target_long(
    metrics: TranslationInspection,
    profile: TranslationQualityProfile,
) -> _Decision:
    return _reject(
        profile.review_max_ratio < metrics.char_ratio <= profile.reject_max_ratio,
    )


def _identical_text(
    metrics: TranslationInspection,
    profile: TranslationQualityProfile,
) -> _Decision:
    return _reject(
        metrics.source.lang != metrics.target.lang
        and metrics.casefold_exact_match
        and (
            metrics.source.script_chars >= profile.min_identical_script_chars
            or metrics.target.script_chars >= profile.min_identical_script_chars
        ),
    )


def _placeholder_mismatch(
    metrics: TranslationInspection,
    profile: TranslationQualityProfile,
) -> _Decision:
    return _reject(metrics.source_placeholders != metrics.target_placeholders)


def _html_tag_mismatch(
    metrics: TranslationInspection,
    profile: TranslationQualityProfile,
) -> _Decision:
    return _reject(metrics.source_html_tags != metrics.target_html_tags)


def _complex_numbers(
    metrics: TranslationInspection,
    profile: TranslationQualityProfile,
) -> _Decision:
    return _reject(metrics.unsupported_numbers)


def _number_value_mismatch(
    metrics: TranslationInspection,
    profile: TranslationQualityProfile,
) -> _Decision:
    return _reject(
        metrics.has_numbers
        and not metrics.unsupported_numbers
        and metrics.source_number_values != metrics.target_number_values,
    )


def _number_surface_mismatch(
    metrics: TranslationInspection,
    profile: TranslationQualityProfile,
) -> _Decision:
    return _accept(
        metrics.has_numbers
        and not metrics.unsupported_numbers
        and metrics.source_number_values == metrics.target_number_values
        and metrics.number_surface_overlap < 1.0,
    )


def _zh_en_numbers(
    source: TextInspection,
    target: TextInspection,
) -> _NumberPair:
    if source.expected_lang == Lang.ZH:
        chinese_metrics, english_metrics = source, target
        source_is_chinese = True
    else:
        chinese_metrics, english_metrics = target, source
        source_is_chinese = False

    chinese = _numeric_text(chinese_metrics.normalized)
    english = _numeric_text(english_metrics.normalized)
    months = _zh_months(chinese) & _en_months(english)
    chinese_values, decades, chinese_unsupported = _zh_number_values(
        chinese,
        months,
    )
    english_values, english_unsupported = _en_number_values(
        english,
        months,
        decades,
    )
    unsupported = (
        chinese_unsupported
        or english_unsupported
        or _unsupported_number_tokens(chinese_metrics)
        or _unsupported_number_tokens(english_metrics)
    )
    if source_is_chinese:
        return _NumberPair(chinese_values, english_values, unsupported)
    return _NumberPair(english_values, chinese_values, unsupported)


def _zh_number_values(
    value: str,
    months: set[int],
) -> tuple[Counter[str], set[int], bool]:
    values: list[str] = []
    value_spans: list[tuple[int, int]] = []
    supported_spans: list[tuple[int, int]] = []
    decades: set[int] = set()

    if "世纪" in value and "年代" in value:
        for match in _ZH_CENTURY_DECADE_RE.finditer(value):
            century = int(match.group("century"))
            decade = int(match.group("decade"))
            if century <= 0 or decade >= 100:
                continue
            year = (century - 1) * 100 + decade
            values.append(str(year))
            decades.add(year)
            span = (match.start(), match.end())
            value_spans.append(span)
            supported_spans.append(span)

    for match in _SCALED_NUMBER_RE.finditer(value):
        number = _SPACE_RE.sub("", match.group("number")).replace(",", "")
        try:
            scaled = Decimal(number) * _SCALE_MULTIPLIERS[match.group("scale").lower()]
        except InvalidOperation:
            continue
        values.append(_decimal(scaled))
        span = (match.start(), match.end())
        value_spans.append(span)
        supported_spans.append(span)

    if months:
        for match in _ZH_MONTH_RE.finditer(value):
            month = int(match.group("month"))
            if month not in months:
                continue
            values.append(str(month))
            span = (match.start(), match.end())
            value_spans.append(span)
            supported_spans.append(span)

    supported_spans.extend(
        (match.start(), match.end()) for match in _ZH_YEAR_RE.finditer(value)
    )
    remaining = _masked(value, value_spans)
    values.extend(_number(match.group(0)) for match in _NUMBER_RE.finditer(remaining))
    unsupported = (
        _ZH_UNSUPPORTED_COMPLEX_RE.search(_masked(value, supported_spans)) is not None
    )
    return Counter(values), decades, unsupported


def _en_number_values(
    value: str,
    months: set[int],
    decades: set[int],
) -> tuple[Counter[str], bool]:
    values: list[str] = []
    value_spans: list[tuple[int, int]] = []
    supported_spans: list[tuple[int, int]] = []

    for match in _SCALED_NUMBER_RE.finditer(value):
        number = _SPACE_RE.sub("", match.group("number")).replace(",", "")
        try:
            scaled = Decimal(number) * _SCALE_MULTIPLIERS[match.group("scale").lower()]
        except InvalidOperation:
            continue
        values.append(_decimal(scaled))
        span = (match.start(), match.end())
        value_spans.append(span)
        supported_spans.append(span)

    if months:
        for match in _EN_MONTH_RE.finditer(value):
            month = _en_month(value, match)
            if month is not None and month in months:
                values.append(str(month))

    if decades:
        for match in _EN_DECADE_RE.finditer(value):
            year = int(match.group("year"))
            if year not in decades:
                continue
            values.append(str(year))
            span = (match.start(), match.end())
            value_spans.append(span)
            supported_spans.append(span)

    remaining = _masked(value, value_spans)
    values.extend(_number(match.group(0)) for match in _NUMBER_RE.finditer(remaining))
    unsupported = (
        _EN_UNSUPPORTED_COMPLEX_RE.search(_masked(value, supported_spans)) is not None
    )
    return Counter(values), unsupported


def _numeric_text(value: str) -> str:
    if "\N{FULLWIDTH HYPHEN-MINUS}" in value:
        value = value.replace("\N{FULLWIDTH HYPHEN-MINUS}", "\N{EN DASH}")
    normalized = value if value.isascii() else unicodedata.normalize("NFKC", value)
    if "\N{FRACTION SLASH}" in normalized:
        return _UNICODE_FRACTION_RE.sub(" ", normalized)
    return normalized


def _zh_months(value: str) -> set[int]:
    return {int(match.group("month")) for match in _ZH_MONTH_RE.finditer(value)}


def _en_months(value: str) -> set[int]:
    return {
        month
        for match in _EN_MONTH_RE.finditer(value)
        if (month := _en_month(value, match)) is not None
    }


def _en_month(value: str, match: re.Match[str]) -> int | None:
    name = match.group(0)
    if name != "May":
        return _EN_MONTHS[name]
    prefix = value[: match.start()].rstrip()
    suffix = value[match.end() :].lstrip(" ,")
    sentence_initial = not prefix or prefix[-1] in ".!?"
    if sentence_initial and (not suffix or not suffix[0].isdecimal()):
        return None
    return _EN_MONTHS[name]


def _number(value: str) -> str:
    value = value.replace(",", "")
    try:
        return _decimal(Decimal(value))
    except InvalidOperation:
        return value


def _decimal(value: Decimal) -> str:
    return format(value.normalize(), "f")


def _masked(value: str, spans: list[tuple[int, int]]) -> str:
    masked = list(value)
    for start, end in spans:
        masked[start:end] = " " * (end - start)
    return "".join(masked)


def _unsupported_number_tokens(metrics: TextInspection) -> bool:
    return any(
        normalized_number(token) is None and _ASCII_RANGE_RE.fullmatch(token) is None
        for token in metrics.numbers
    )


def _dollar_number(value: str) -> bool:
    return value.startswith("$") and value[1:].isdecimal()


def _accept(matched: bool) -> _Decision:
    return _Decision(QualityLabel.ACCEPT, matched)


def _reject(matched: bool) -> _Decision:
    return _Decision(QualityLabel.REJECT, matched)


_RULES: tuple[tuple[str, _Rule], ...] = (
    ("invalid_pair_text", _invalid_pair_text),
    ("target_extremely_short", _target_extremely_short),
    ("target_short", _target_short),
    ("target_extremely_long", _target_extremely_long),
    ("target_long", _target_long),
    ("identical_text", _identical_text),
    ("placeholder_mismatch", _placeholder_mismatch),
    ("html_tag_mismatch", _html_tag_mismatch),
    ("complex_numbers", _complex_numbers),
    ("number_value_mismatch", _number_value_mismatch),
    ("number_surface_mismatch", _number_surface_mismatch),
)


def _log(
    metrics: TranslationInspection,
    label: QualityLabel,
    flags: list[str],
) -> Mapping[str, JsonValue]:
    return {
        "source": metrics.source.text,
        "target": metrics.target.text,
        "decision": label.value,
        "source_lang": metrics.source.lang.value,
        "target_lang": metrics.target.lang.value,
        "flags": flags,
    }


def _lang(name: str, value: Lang) -> Lang:
    if not isinstance(value, Lang):
        raise TypeError(f"{name} must be a Lang value.")
    if value == Lang.UND:
        raise ValueError(f"{name} must be explicit.")
    return value


def _value_counts(values: Mapping[str, int]) -> ValueCounts:
    return tuple(sorted(values.items()))


def _required_string(name: str, value: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    if value == "":
        raise ValueError(f"{name} must not be empty.")
    return value


__all__ = [
    "BatchScorer",
    "Bicleaner",
    "BicleanerAIScorer",
    "PreparedBatchScorer",
    "QualityLabel",
    "Scorer",
    "TranslationFinding",
    "TranslationInspection",
    "TranslationQuality",
    "TranslationQualityProfile",
]
