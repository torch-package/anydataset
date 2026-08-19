"""Quality rules built on canonical samples.

This package provides reusable rule logic above `anydataset.filter`.
It does not own physical data loading, cache construction, or dataset presets.
"""

from __future__ import annotations

from .rules import (
    QualityChain,
    QualityLabel,
    QualityOutcome,
    RejectDisposition,
    ReviewAuthority,
    Rule,
)
from .speech import SpeechQuality, SpeechQualityProfile
from .text import (
    ChineseGEC,
    TextAcceptability,
    TextFinding,
    TextInspection,
    TextQuality,
    TextQualityProfile,
)
from .translation import (
    BatchScorer,
    Bicleaner,
    BicleanerAIScorer,
    PreparedBatchScorer,
    Scorer,
    TranslationFinding,
    TranslationInspection,
    TranslationQuality,
    TranslationQualityProfile,
)

__all__ = [
    "BatchScorer",
    "Bicleaner",
    "BicleanerAIScorer",
    "PreparedBatchScorer",
    "ChineseGEC",
    "QualityChain",
    "QualityLabel",
    "QualityOutcome",
    "RejectDisposition",
    "ReviewAuthority",
    "Rule",
    "Scorer",
    "SpeechQuality",
    "SpeechQualityProfile",
    "TextAcceptability",
    "TextFinding",
    "TextInspection",
    "TextQuality",
    "TextQualityProfile",
    "TranslationFinding",
    "TranslationInspection",
    "TranslationQuality",
    "TranslationQualityProfile",
]
