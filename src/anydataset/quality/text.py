"""Atomic text quality predicates for canonical text items."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from enum import auto
from functools import lru_cache
from typing import Any, cast

from .._immutable import Immutable
from .._validation import positive_int
from ..filter import FilterDecision
from ..types import Lang, Role, Sample
from ..types._enum import _StrEnum
from ._text import (
    Metrics,
    TextQualityProfile,
    findings as text_findings,
    metrics as text_metrics,
    nonspace_len,
    normalize_space,
    unit_ratio,
)
from .rules import QualityLabel

_DEFAULT_ACCEPTABILITY_MODELS = {
    Lang.EN: "textattack/roberta-base-CoLA",
}
_DEFAULT_GEC_MODELS = {
    Lang.ZH: "shibing624/mengzi-t5-base-chinese-correction",
}
_ACCEPT_LABELS = frozenset({"1", "LABEL_1", "ACCEPT", "ACCEPTABLE"})
_REJECT_LABELS = frozenset({"0", "LABEL_0", "REJECT", "UNACCEPTABLE"})
_DEFAULT_QUALITY_PROFILE = TextQualityProfile()

ValueCounts = tuple[tuple[str, int], ...]


class TextFinding(_StrEnum):
    LANG_MISMATCH = auto()
    INVALID_TEXT = auto()
    EMPTY_TEXT = auto()
    CONTROL_CHARS = auto()
    LONG_REPEATED_RUN = auto()
    SCRIPT_MISMATCH = auto()
    SCRIPT_LOW = auto()


@dataclass(frozen=True)
class TextInspection:
    role: Role
    text: str
    normalized: str
    lang: Lang
    expected_lang: Lang
    valid: bool
    chars: int
    control_chars: int
    control_ratio: float
    replacement_chars: int
    repeated_run: int
    script_ratio: float | None
    script_chars: int
    numbers: tuple[str, ...]
    number_values: tuple[str, ...]
    number_counts: ValueCounts
    placeholders: tuple[str, ...]
    placeholder_counts: ValueCounts
    html_tags: tuple[str, ...]
    html_tag_counts: ValueCounts
    complex_numbers: bool

    @classmethod
    def from_sample(
        cls,
        sample: Sample,
        role: Role,
        expected_lang: Lang,
    ) -> TextInspection:
        normalized_role = Role(role)
        normalized_lang = _lang("text inspection expected_lang", expected_lang)
        return cls._from_metrics(
            normalized_role,
            text_metrics(sample, normalized_role, normalized_lang),
        )

    @classmethod
    def _from_metrics(cls, role: Role, metrics: Metrics) -> TextInspection:
        return cls(
            role=role,
            text=metrics.text,
            normalized=metrics.normalized,
            lang=metrics.lang,
            expected_lang=metrics.expected_lang,
            valid=metrics.valid,
            chars=metrics.chars,
            control_chars=metrics.control_chars,
            control_ratio=metrics.control_ratio,
            replacement_chars=metrics.text.count("\N{REPLACEMENT CHARACTER}"),
            repeated_run=metrics.repeated_run,
            script_ratio=metrics.script_ratio,
            script_chars=metrics.script_chars,
            numbers=metrics.numbers,
            number_values=metrics.number_values,
            number_counts=_counts(metrics.number_values),
            placeholders=metrics.placeholders,
            placeholder_counts=_counts(metrics.placeholders),
            html_tags=metrics.html_tags,
            html_tag_counts=_counts(metrics.html_tags),
            complex_numbers=metrics.complex_numbers,
        )

    def findings(
        self,
        profile: TextQualityProfile = _DEFAULT_QUALITY_PROFILE,
    ) -> tuple[TextFinding, ...]:
        if not isinstance(profile, TextQualityProfile):
            raise TypeError("text inspection profile must be a TextQualityProfile.")
        return tuple(
            TextFinding(finding.flag) for finding in text_findings(self, profile)
        )


@dataclass(init=False, unsafe_hash=True)
class TextQuality(Immutable):
    role: Role
    lang: Lang
    profile: TextQualityProfile

    def __init__(
        self,
        role: Role,
        lang: Lang,
        profile: TextQualityProfile = _DEFAULT_QUALITY_PROFILE,
    ) -> None:
        if not isinstance(profile, TextQualityProfile):
            raise TypeError("text quality profile must be a TextQualityProfile.")
        self.role = Role(role)
        self.lang = _lang("text quality lang", lang)
        self.profile = profile
        self.seal()

    def inspect(self, sample: Sample) -> TextInspection:
        return TextInspection.from_sample(sample, self.role, self.lang)

    def __call__(self, sample: Sample) -> FilterDecision:
        inspection = self.inspect(sample)
        item_flags = [
            _flag(self.role, finding.value)
            for finding in inspection.findings(self.profile)
        ]
        label = QualityLabel.REJECT if item_flags else QualityLabel.ACCEPT
        return FilterDecision(
            label=label,
            metrics={
                "decision": label.value,
                "flags": item_flags,
                "items": [
                    {
                        "role": self.role.value,
                        "text": inspection.text,
                        "lang": inspection.lang.value,
                        "expected_lang": inspection.expected_lang.value,
                        "flags": item_flags,
                    }
                ],
            },
        )


@dataclass(init=False, unsafe_hash=True)
class TextAcceptability(Immutable):
    role: Role
    lang: Lang
    min_score: float
    model: str
    revision: str | None
    device: int | str | None
    max_length: int | None
    dtype: str | None

    def __init__(
        self,
        role: Role,
        lang: Lang,
        min_score: float = 0.6,
        model: str | None = None,
        device: int | str | None = None,
        *,
        revision: str | None = None,
        max_length: int | None = None,
        dtype: str | None = None,
    ) -> None:
        normalized_lang = _lang("text acceptability lang", lang)
        self.role = Role(role)
        self.lang = normalized_lang
        self.min_score = unit_ratio(
            "text acceptability min_score",
            min_score,
        )
        self.model = _model("text acceptability model", normalized_lang, model)
        self.revision = _optional_string(
            "text acceptability revision",
            revision,
        )
        self.device = device
        self.max_length = _optional_positive_int(
            "text acceptability max_length",
            max_length,
        )
        self.dtype = _optional_dtype("text acceptability dtype", dtype)
        self.seal()

    def inspect(self, sample: Sample) -> TextInspection:
        return TextInspection.from_sample(sample, self.role, self.lang)

    def __call__(self, sample: Sample) -> FilterDecision:
        inspection = self.inspect(sample)
        score: float | None = None
        flags = _model_flags(inspection)
        if not flags:
            score = unit_ratio(
                "text acceptability model output",
                _score(
                    inspection.text,
                    model=self.model,
                    revision=self.revision,
                    device=self.device,
                    max_length=self.max_length,
                    dtype=self.dtype,
                ),
            )
        return _acceptability_decision(self, inspection, score)

    def call_batch(self, samples: Sequence[Sample]) -> tuple[FilterDecision, ...]:
        samples = tuple(samples)
        if not samples:
            return ()
        inspections = tuple(self.inspect(sample) for sample in samples)
        selected = tuple(
            index
            for index, inspection in enumerate(inspections)
            if not _model_flags(inspection)
        )
        scores: dict[int, float] = {}
        if selected:
            texts = tuple(inspections[index].text for index in selected)
            values = _score_batch(
                texts,
                model=self.model,
                revision=self.revision,
                device=self.device,
                max_length=self.max_length,
                dtype=self.dtype,
            )
            scores.update(zip(selected, values, strict=True))
        return tuple(
            _acceptability_decision(self, inspection, scores.get(index))
            for index, inspection in enumerate(inspections)
        )


@dataclass(init=False, unsafe_hash=True)
class ChineseGEC(Immutable):
    role: Role
    max_edit_ratio: float
    max_edits: int | None
    model: str
    revision: str | None
    device: int | str | None
    max_length: int | None
    max_new_tokens: int | None
    do_sample: bool | None
    num_beams: int | None
    dtype: str | None

    def __init__(
        self,
        role: Role,
        max_edit_ratio: float = 0.05,
        max_edits: int | None = None,
        model: str | None = None,
        device: int | str | None = None,
        *,
        revision: str | None = None,
        max_length: int | None = None,
        max_new_tokens: int | None = None,
        do_sample: bool | None = None,
        num_beams: int | None = None,
        dtype: str | None = None,
    ) -> None:
        self.role = Role(role)
        self.max_edit_ratio = unit_ratio(
            "ChineseGEC max_edit_ratio",
            max_edit_ratio,
        )
        self.max_edits = _optional_non_negative_int("ChineseGEC max_edits", max_edits)
        self.model = _default_model(
            "ChineseGEC model",
            Lang.ZH,
            model,
            _DEFAULT_GEC_MODELS,
        )
        self.revision = _optional_string("ChineseGEC revision", revision)
        self.device = device
        self.max_length = _optional_positive_int(
            "ChineseGEC max_length",
            max_length,
        )
        self.max_new_tokens = _optional_positive_int(
            "ChineseGEC max_new_tokens",
            max_new_tokens,
        )
        self.do_sample = _optional_bool("ChineseGEC do_sample", do_sample)
        self.num_beams = _optional_positive_int("ChineseGEC num_beams", num_beams)
        self.dtype = _optional_dtype("ChineseGEC dtype", dtype)
        self.seal()

    def inspect(self, sample: Sample) -> TextInspection:
        return TextInspection.from_sample(sample, self.role, Lang.ZH)

    def __call__(self, sample: Sample) -> FilterDecision:
        inspection = self.inspect(sample)
        corrected: str | None = None
        flags = _model_flags(inspection)
        if not flags:
            corrected = normalize_space(
                _correct(
                    inspection.text,
                    model=self.model,
                    revision=self.revision,
                    device=self.device,
                    max_length=self.max_length,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=self.do_sample,
                    num_beams=self.num_beams,
                    dtype=self.dtype,
                )
            )
        return _gec_decision(self, inspection, corrected)

    def call_batch(self, samples: Sequence[Sample]) -> tuple[FilterDecision, ...]:
        samples = tuple(samples)
        if not samples:
            return ()
        inspections = tuple(self.inspect(sample) for sample in samples)
        selected = tuple(
            index
            for index, inspection in enumerate(inspections)
            if not _model_flags(inspection)
        )
        corrected: dict[int, str] = {}
        if selected:
            texts = tuple(inspections[index].text for index in selected)
            values = _correct_batch(
                texts,
                model=self.model,
                revision=self.revision,
                device=self.device,
                max_length=self.max_length,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.do_sample,
                num_beams=self.num_beams,
                dtype=self.dtype,
            )
            corrected.update(zip(selected, values, strict=True))
        return tuple(
            _gec_decision(self, inspection, corrected.get(index))
            for index, inspection in enumerate(inspections)
        )


def _flag(role: Role, flag: str) -> str:
    return f"{role.value}_{flag}"


def _lang(name: str, value: Lang) -> Lang:
    if not isinstance(value, Lang):
        raise TypeError(f"{name} must be a Lang value.")
    if value == Lang.UND:
        raise ValueError(f"{name} must be explicit.")
    return value


def _model(name: str, lang: Lang, value: str | None) -> str:
    return _default_model(name, lang, value, _DEFAULT_ACCEPTABILITY_MODELS)


def _default_model(
    name: str,
    lang: Lang,
    value: str | None,
    defaults: dict[Lang, str],
) -> str:
    if value is not None:
        if not isinstance(value, str):
            raise TypeError(f"{name} must be a string or None.")
        if value == "":
            raise ValueError(f"{name} must not be empty.")
        return value
    try:
        return defaults[lang]
    except KeyError as exc:
        raise ValueError(f"{name} has no default model for {lang.value!r}.") from exc


def _model_flags(inspection: TextInspection) -> list[str]:
    flags: list[str] = []
    if inspection.lang != inspection.expected_lang:
        flags.append(_flag(inspection.role, TextFinding.LANG_MISMATCH.value))
    if not inspection.valid:
        flags.append(_flag(inspection.role, TextFinding.INVALID_TEXT.value))
    return flags


def _acceptability_decision(
    predicate: TextAcceptability,
    inspection: TextInspection,
    score: float | None,
) -> FilterDecision:
    flags = _model_flags(inspection)
    if not flags:
        if score is None:
            raise RuntimeError(
                "text acceptability batch output is missing one selected sample."
            )
        if score < predicate.min_score:
            flags.append(_flag(predicate.role, "acceptability_low"))
    label = QualityLabel.REJECT if flags else QualityLabel.ACCEPT
    item: dict[str, Any] = {
        "role": predicate.role.value,
        "text": inspection.text,
        "lang": inspection.lang.value,
        "expected_lang": inspection.expected_lang.value,
        "acceptability_model": predicate.model,
        "acceptability_score": None if score is None else round(score, 6),
        "flags": flags,
    }
    if predicate.revision is not None:
        item["acceptability_model_revision"] = predicate.revision
    return FilterDecision(
        label=label,
        metrics={"decision": label.value, "flags": flags, "items": [item]},
    )


def _gec_decision(
    predicate: ChineseGEC,
    inspection: TextInspection,
    corrected: str | None,
) -> FilterDecision:
    flags = _model_flags(inspection)
    edit_count: int | None = None
    edit_ratio: float | None = None
    if not flags:
        if corrected is None:
            raise RuntimeError(
                "ChineseGEC batch output is missing one selected sample."
            )
        corrected = normalize_space(corrected)
        source = inspection.normalized
        edit_count = _edit_distance(source, corrected)
        edit_ratio = edit_count / max(nonspace_len(source), 1)
        if predicate.max_edits is not None and edit_count > predicate.max_edits:
            flags.append(_flag(predicate.role, "gec_edit_count_high"))
        if edit_ratio > predicate.max_edit_ratio:
            flags.append(_flag(predicate.role, "gec_edit_ratio_high"))
    label = QualityLabel.REJECT if flags else QualityLabel.ACCEPT
    item: dict[str, Any] = {
        "role": predicate.role.value,
        "text": inspection.text,
        "corrected_text": corrected,
        "lang": inspection.lang.value,
        "expected_lang": inspection.expected_lang.value,
        "gec_model": predicate.model,
        "gec_edit_count": edit_count,
        "gec_edit_ratio": None if edit_ratio is None else round(edit_ratio, 6),
        "flags": flags,
    }
    if predicate.revision is not None:
        item["gec_model_revision"] = predicate.revision
    return FilterDecision(
        label=label,
        metrics={"decision": label.value, "flags": flags, "items": [item]},
    )


def _score(
    text: str,
    *,
    model: str,
    revision: str | None,
    device: int | str | None,
    max_length: int | None,
    dtype: str | None,
) -> float:
    classifier = _classifier(model, revision, device, max_length, dtype)
    kwargs: dict[str, Any] = {"truncation": True, "top_k": None}
    if max_length is not None:
        kwargs["max_length"] = max_length
    try:
        output = classifier(text, **kwargs)
    except TypeError as exc:
        if not _unexpected_keyword(exc, "top_k"):
            raise
        kwargs.pop("top_k")
        kwargs["return_all_scores"] = True
        output = classifier(text, **kwargs)
    return _acceptability_score(model, output)


def _score_batch(
    texts: Sequence[str],
    *,
    model: str,
    revision: str | None,
    device: int | str | None,
    max_length: int | None,
    dtype: str | None,
) -> tuple[float, ...]:
    classifier = _classifier(model, revision, device, max_length, dtype)
    kwargs: dict[str, Any] = {
        "batch_size": len(texts),
        "truncation": True,
        "top_k": None,
    }
    if max_length is not None:
        kwargs["max_length"] = max_length
    try:
        output = classifier(list(texts), **kwargs)
    except TypeError as exc:
        if not _unexpected_keyword(exc, "top_k"):
            raise
        kwargs.pop("top_k")
        kwargs["return_all_scores"] = True
        output = classifier(list(texts), **kwargs)
    groups = _batch_groups(output, len(texts))
    return tuple(_acceptability_score(model, group) for group in groups)


def _unexpected_keyword(error: TypeError, name: str) -> bool:
    message = str(error)
    return "unexpected keyword argument" in message and repr(name) in message


@lru_cache(maxsize=8)
def _classifier(
    model: str,
    revision: str | None,
    device: int | str | None,
    max_length: int | None,
    dtype: str | None,
) -> Any:
    return _pipeline(
        "text-classification",
        model=model,
        revision=revision,
        device=device,
        max_length=max_length,
        dtype=dtype,
        owner="TextAcceptability",
    )


def _correct(
    text: str,
    *,
    model: str,
    revision: str | None,
    device: int | str | None,
    max_length: int | None,
    max_new_tokens: int | None,
    do_sample: bool | None,
    num_beams: int | None,
    dtype: str | None,
) -> str:
    corrector = _corrector(model, revision, device, max_length, dtype)
    kwargs = _generation_kwargs(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        num_beams=num_beams,
    )
    return _generated_text(corrector(text, **kwargs))


def _correct_batch(
    texts: Sequence[str],
    *,
    model: str,
    revision: str | None,
    device: int | str | None,
    max_length: int | None,
    max_new_tokens: int | None,
    do_sample: bool | None,
    num_beams: int | None,
    dtype: str | None,
) -> tuple[str, ...]:
    corrector = _corrector(model, revision, device, max_length, dtype)
    kwargs = _generation_kwargs(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        num_beams=num_beams,
    )
    kwargs["batch_size"] = len(texts)
    output = corrector(list(texts), **kwargs)
    groups = _batch_groups(output, len(texts))
    return tuple(_generated_row(group) for group in groups)


def _generation_kwargs(
    *,
    max_new_tokens: int | None,
    do_sample: bool | None,
    num_beams: int | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"truncation": True}
    if max_new_tokens is not None:
        kwargs["max_new_tokens"] = max_new_tokens
    if do_sample is not None:
        kwargs["do_sample"] = do_sample
    if num_beams is not None:
        kwargs["num_beams"] = num_beams
    return kwargs


@lru_cache(maxsize=8)
def _corrector(
    model: str,
    revision: str | None,
    device: int | str | None,
    max_length: int | None,
    dtype: str | None,
) -> Any:
    return _pipeline(
        "text2text-generation",
        model=model,
        revision=revision,
        device=device,
        max_length=max_length,
        dtype=dtype,
        owner="ChineseGEC",
    )


def _pipeline(
    task: str,
    *,
    model: str,
    revision: str | None,
    device: int | str | None,
    max_length: int | None,
    dtype: str | None,
    owner: str,
) -> Any:
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ImportError(
            f"{owner} requires transformers; install anydataset[text] or transformers."
        ) from exc
    kwargs: dict[str, Any] = {"model": model}
    if revision is not None:
        kwargs["revision"] = revision
    if device is not None:
        kwargs["device"] = device
    if dtype is not None:
        import torch

        kwargs["dtype"] = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[dtype]
    value = cast(Any, pipeline)(task, **kwargs)
    if max_length is not None:
        value.tokenizer.model_max_length = max_length
    return value


def _acceptability_score(model: str, output: Any) -> float:
    rows = _rows(output)
    accept_scores = [
        _score_value(row) for row in rows if _label_value(row) in _ACCEPT_LABELS
    ]
    if accept_scores:
        return max(accept_scores)

    reject_scores = [
        _score_value(row) for row in rows if _label_value(row) in _REJECT_LABELS
    ]
    if reject_scores:
        return 1.0 - max(reject_scores)
    labels = ", ".join(sorted(_label_value(row) for row in rows))
    raise ValueError(
        f"text acceptability model {model!r} returned unsupported labels: {labels}."
    )


def _rows(output: Any) -> list[dict[str, Any]]:
    if isinstance(output, dict):
        return [output]
    if not isinstance(output, list) or len(output) == 0:
        raise TypeError("text acceptability model output must be a non-empty list.")
    first = output[0]
    if isinstance(first, list):
        return _rows(first)
    if not all(isinstance(row, dict) for row in output):
        raise TypeError("text acceptability model output rows must be mappings.")
    return output


def _batch_groups(output: Any, count: int) -> tuple[list[dict[str, Any]], ...]:
    if isinstance(output, dict):
        output = [output]
    if not isinstance(output, list) or not output:
        raise TypeError("batched text model output must be a non-empty list.")
    if count == 1 and all(isinstance(row, dict) for row in output):
        return (output,)
    if len(output) != count:
        raise ValueError(
            f"batched text model returned {len(output)} outputs for {count} inputs."
        )
    groups: list[list[dict[str, Any]]] = []
    for value in output:
        if isinstance(value, dict):
            groups.append([value])
            continue
        if (
            not isinstance(value, list)
            or not value
            or not all(isinstance(row, dict) for row in value)
        ):
            raise TypeError("each batched text model output must contain mapping rows.")
        groups.append(value)
    return tuple(groups)


def _label_value(row: dict[str, Any]) -> str:
    value = row.get("label")
    if not isinstance(value, str) or value == "":
        raise ValueError("text acceptability model output requires string labels.")
    return value.upper()


def _score_value(row: dict[str, Any]) -> float:
    return unit_ratio("text acceptability label score", row.get("score"))


def _generated_text(output: Any) -> str:
    return _generated_row(_rows(output))


def _generated_row(rows: Sequence[dict[str, Any]]) -> str:
    if not rows:
        raise ValueError("ChineseGEC model output group must not be empty.")
    row = rows[0]
    for key in ("generated_text", "summary_text", "translation_text", "text"):
        value = row.get(key)
        if isinstance(value, str):
            return value
    raise ValueError("ChineseGEC model output requires generated text.")


def _edit_distance(source: str, target: str) -> int:
    if source == target:
        return 0
    previous = list(range(len(target) + 1))
    for source_index, source_char in enumerate(source, start=1):
        current = [source_index]
        for target_index, target_char in enumerate(target, start=1):
            current.append(
                min(
                    previous[target_index] + 1,
                    current[target_index - 1] + 1,
                    previous[target_index - 1] + int(source_char != target_char),
                )
            )
        previous = current
    return previous[-1]


def _optional_non_negative_int(name: str, value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer or None.")
    if value < 0:
        raise ValueError(f"{name} must be non-negative.")
    return value


def _optional_positive_int(name: str, value: int | None) -> int | None:
    if value is None:
        return None
    return positive_int(name, value)


def _optional_string(name: str, value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string or None.")
    if value == "":
        raise ValueError(f"{name} must not be empty.")
    return value


def _optional_bool(name: str, value: bool | None) -> bool | None:
    if value is None or isinstance(value, bool):
        return value
    raise TypeError(f"{name} must be a bool or None.")


def _optional_dtype(name: str, value: str | None) -> str | None:
    value = _optional_string(name, value)
    if value is None:
        return None
    if value not in {"float16", "bfloat16", "float32"}:
        raise ValueError(f"{name} must be float16, bfloat16, float32, or None.")
    return value


def _counts(values: Sequence[str]) -> ValueCounts:
    return tuple(sorted(Counter(values).items()))


__all__ = [
    "ChineseGEC",
    "TextAcceptability",
    "TextFinding",
    "TextInspection",
    "TextQuality",
    "TextQualityProfile",
    "ValueCounts",
]
