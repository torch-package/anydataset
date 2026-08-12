"""Debug translation-pair quality decisions for a local bitext table.

The example provides a lightweight local TSV/CSV source and a picklable
predicate for canonical machine-translation samples. It outputs cached
`accept`, `review`, and `reject` partitions plus JSON audit rows. Heavy semantic
models are intentionally outside this file; plug them into a later predicate
once the cheap rule layer is calibrated.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anydataset import (
    AnyDataset,
    FilterRule,
    remap_lang,
    register_source,
)
from anydataset.filter import DecisionRecord
from anydataset.quality.rules import QualityChain
from anydataset.quality.rules import Rule
from anydataset.quality.text import TextQuality
from anydataset.quality.text import TextQualityProfile
from anydataset.quality.translation import TranslationQuality
from anydataset.quality.translation import TranslationQualityProfile
from anydataset.types import (
    Lang,
    Modality,
    Role,
    Sample,
    Spec,
    TextItem,
    TextMeta,
    TextView,
)

TABLE_SOURCE = "translation_quality_table"


@dataclass(frozen=True)
class BitextParser:
    source_column: str
    target_column: str
    source_lang: Lang | None
    target_lang: Lang | None

    def __call__(self, row: Mapping[str, str]) -> Sample:
        return parse_bitext_row(
            row,
            source_column=self.source_column,
            target_column=self.target_column,
            source_lang=self.source_lang,
            target_lang=self.target_lang,
        )


@dataclass(frozen=True)
class BitextDatasetFactory:
    spec: Spec
    parser: BitextParser

    def __call__(self) -> AnyDataset:
        return AnyDataset(self.spec, parse_fn=self.parser)


@dataclass(frozen=True)
class QualityFactory:
    text_profile: TextQualityProfile
    translation_profile: TranslationQualityProfile

    def __call__(self) -> QualityChain:
        return QualityChain(
            (
                Rule(
                    "source_text",
                    TextQuality(
                        role=Role.SOURCE,
                        lang=self.translation_profile.source_lang,
                        profile=self.text_profile,
                    ),
                ),
                Rule(
                    "target_text",
                    TextQuality(
                        role=Role.TARGET,
                        lang=self.translation_profile.target_lang,
                        profile=self.text_profile,
                    ),
                ),
                Rule(
                    "translation",
                    TranslationQuality(self.translation_profile),
                ),
            )
        )


class BitextTableSource:
    def prepare(self, spec: Spec, cache_path: Path) -> BitextTableDataset:
        return BitextTableDataset(
            Path(spec.path),
            delimiter=str(spec.load_options.get("delimiter", "\t")),
            encoding=str(spec.load_options.get("encoding", "utf-8")),
            limit=_optional_int(spec.load_options.get("limit")),
        )


class BitextTableDataset:
    def __init__(
        self,
        path: Path,
        *,
        delimiter: str,
        encoding: str,
        limit: int | None,
    ) -> None:
        self.path = path
        self.delimiter = delimiter
        self.encoding = encoding
        self.limit = limit
        self._rows: tuple[Mapping[str, str], ...] | None = None

    def __len__(self) -> int:
        return len(self._load())

    def __getitem__(self, index: int) -> Mapping[str, str]:
        return self._load()[index]

    def _load(self) -> tuple[Mapping[str, str], ...]:
        if self._rows is not None:
            return self._rows

        rows: list[Mapping[str, str]] = []
        with self.path.open("r", encoding=self.encoding, newline="") as f:
            reader = csv.DictReader(f, delimiter=self.delimiter)
            for index, row in enumerate(reader):
                if self.limit is not None and index >= self.limit:
                    break
                rows.append(dict(row))
        self._rows = tuple(rows)
        return self._rows


register_source(TABLE_SOURCE, BitextTableSource)


def main() -> None:
    args = parse_args()
    if args.source_lang is None or args.target_lang is None:
        raise ValueError("source_lang and target_lang are required.")
    source_lang = remap_lang(args.source_lang)
    target_lang = remap_lang(args.target_lang)

    dataset_factory = BitextDatasetFactory(
        spec=Spec(
            source=TABLE_SOURCE,
            path=str(args.input),
            load_options={
                "delimiter": delimiter(args.delimiter),
                "encoding": args.encoding,
                "limit": args.limit,
            },
        ),
        parser=BitextParser(
            source_column=args.source_column,
            target_column=args.target_column,
            source_lang=source_lang,
            target_lang=target_lang,
        ),
    )

    text_profile = TextQualityProfile(
        min_script_ratio=args.min_script_ratio,
        reject_script_ratio=args.reject_script_ratio,
    )
    translation_profile = TranslationQualityProfile(
        source_lang=source_lang,
        target_lang=target_lang,
        review_min_ratio=args.review_min_ratio,
        review_max_ratio=args.review_max_ratio,
        reject_min_ratio=args.reject_min_ratio,
        reject_max_ratio=args.reject_max_ratio,
    )

    rule = FilterRule(
        args.rule_name,
        QualityFactory(
            text_profile=text_profile,
            translation_profile=translation_profile,
        ),
    )
    decisions = rule.bind(
        dataset_factory=dataset_factory,
        metrics=True,
    )
    status = decisions.status()
    while status.completed_samples < status.total_samples:
        status = decisions.produce(device=args.device)
    summary: dict[str, Any] = {
        "total_samples": status.total_samples,
        "completed_samples": status.completed_samples,
        "counts": dict(status.counts),
        "selected_labels": decisions.labels,
    }
    if args.preview > 0:
        summary["preview"] = preview_metrics(decisions.iter_metrics(), args.preview)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build cached translation-quality partitions for a local bitext table."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--source-column", default="source")
    parser.add_argument("--target-column", default="target")
    parser.add_argument("--source-lang")
    parser.add_argument("--target-lang")
    parser.add_argument("--delimiter", default="tab")
    parser.add_argument("--encoding", default="utf-8")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--rule-name", default="mt_quality_rules_v1")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--preview", type=int, default=5)
    parser.add_argument("--review-min-ratio", type=float, default=0.2)
    parser.add_argument("--review-max-ratio", type=float, default=6.0)
    parser.add_argument("--reject-min-ratio", type=float, default=0.05)
    parser.add_argument("--reject-max-ratio", type=float, default=20.0)
    parser.add_argument("--min-script-ratio", type=float, default=0.45)
    parser.add_argument("--reject-script-ratio", type=float, default=0.2)
    return parser.parse_args()


def parse_bitext_row(
    row: Mapping[str, str],
    *,
    source_column: str,
    target_column: str,
    source_lang: Lang | None,
    target_lang: Lang | None,
) -> Sample:
    return {
        (Role.SOURCE, Modality.TEXT): TextItem(
            views={TextView.TEXT: row[source_column]},
            meta={} if source_lang is None else {TextMeta.LANG: source_lang},
        ),
        (Role.TARGET, Modality.TEXT): TextItem(
            views={TextView.TEXT: row[target_column]},
            meta={} if target_lang is None else {TextMeta.LANG: target_lang},
        ),
    }


def delimiter(value: str) -> str:
    if value in {"tab", "\\t"}:
        return "\t"
    if value in {"comma", ","}:
        return ","
    if len(value) != 1:
        raise ValueError("delimiter must be one character, `tab`, or `comma`.")
    return value


def preview_metrics(
    rows: Iterable[DecisionRecord],
    limit: int,
) -> list[Mapping[str, Any]]:
    output: list[Mapping[str, Any]] = []
    for index, row in enumerate(rows):
        if index >= limit:
            break
        output.append(
            {
                "sample_id": row.sample_id,
                "label": row.label,
                "metrics": dict(row.metrics),
            }
        )
    return output


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


if __name__ == "__main__":
    main()
