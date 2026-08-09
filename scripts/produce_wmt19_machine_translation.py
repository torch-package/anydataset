"""Produce one resumable WMT19 machine-translation language branch."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from anydataset import AnyDataset, Lang, Preset, machine_translation
from anydataset.provider import TranslationProviderFactory
from anydataset.types import Modality, Role, TextItem, TextMeta, TextView


DEFAULT_DATASET_REVISION = "c8a87a86736e7bf10c74c22e9033eba9146774e9"
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


@dataclass(frozen=True)
class WMT19Factory:
    split: str
    revision: str

    def __call__(self):
        return AnyDataset.preset(
            Preset.WMT19,
            split=self.split,
            source_lang=Lang.ZH,
            target_lang=Lang.EN,
            revision=self.revision,
        )


@dataclass(frozen=True)
class QwenBackendFactory:
    model: str
    revision: str
    cache_dir: Path | None
    local_files_only: bool
    max_new_tokens: int

    def __call__(self, device: str) -> QwenBackend:
        torch = importlib.import_module("torch")
        translation = importlib.import_module("anytrain.translation.qwen")

        options: dict[str, object] = {
            "device": device,
            "dtype": torch.bfloat16,
            "local_files_only": self.local_files_only,
            "max_new_tokens": self.max_new_tokens,
        }
        if self.cache_dir is not None:
            options["cache_dir"] = str(self.cache_dir)
        return QwenBackend(
            translation.QwenTranslator.from_pretrained(
                self.model,
                revision=self.revision,
                **options,
            )
        )


@dataclass(frozen=True)
class QwenBackend:
    translator: Any

    def translate(
        self,
        texts: Sequence[str],
        source_languages: Sequence[Lang],
        target_languages: Sequence[Lang],
    ) -> Sequence[str]:
        return self.translator.translate(
            texts,
            tuple(language.value for language in source_languages),
            tuple(language.value for language in target_languages),
        )


@dataclass
class QwenPromptCost:
    source_role: Role
    source_language: Lang
    target_language: Lang
    model: str
    revision: str
    cache_dir: Path | None
    local_files_only: bool
    max_new_tokens: int
    _tokenizer: Any = field(default=None, init=False, repr=False)

    def __call__(self, row: Any) -> int:
        translation = importlib.import_module("anytrain.translation.qwen")

        text = self._text(row)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"WMT19 {self.source_role.value} text must be non-empty."
            )
        tokenizer = self._load_tokenizer()
        prompt = translation.translation_prompt(
            text,
            source_language=self.source_language.value,
            target_language=self.target_language.value,
            tokenizer=tokenizer,
        )
        encoded = tokenizer(prompt, add_special_tokens=True)
        if not isinstance(encoded, Mapping):
            raise TypeError("Qwen tokenizer output must be a mapping.")
        input_ids = encoded.get("input_ids")
        if not isinstance(input_ids, Sequence) or isinstance(input_ids, (str, bytes)):
            raise TypeError("Qwen tokenizer input_ids must be a sequence.")
        return len(input_ids) + self.max_new_tokens

    def _text(self, row: Any) -> object:
        if not isinstance(row, Mapping):
            raise TypeError("WMT19 cost row must be a mapping.")
        item = row.get((self.source_role, Modality.TEXT))
        if isinstance(item, TextItem):
            language = item.meta.get(TextMeta.LANG)
            if language is not self.source_language:
                raise ValueError(
                    f"WMT19 {self.source_role.value} text must declare "
                    f"{self.source_language.value}."
                )
            return item.views.get(TextView.TEXT)
        values = row.get("translation")
        if not isinstance(values, Mapping):
            raise TypeError("WMT19 raw cost row requires a translation mapping.")
        return values.get(self.source_language.value)

    def _load_tokenizer(self) -> Any:
        if self._tokenizer is None:
            transformers = importlib.import_module("transformers")

            options: dict[str, object] = {
                "local_files_only": self.local_files_only,
                "revision": self.revision,
            }
            if self.cache_dir is not None:
                options["cache_dir"] = str(self.cache_dir)
            self._tokenizer = transformers.AutoTokenizer.from_pretrained(
                self.model,
                **options,
            )
        return self._tokenizer


def main() -> None:
    args = parse_args()
    translations, source = _translation(args)
    branch = source.branch(args.branch)
    before = branch.status()
    if args.status:
        print(json.dumps(_status_report(source), indent=2, sort_keys=True))
        return

    started = time.monotonic()
    status = branch.produce(
        device=args.device,
        max_new_samples=args.max_new_samples,
    )
    elapsed = time.monotonic() - started
    statuses = source.status()
    if statuses and all(value.sealed for value in statuses.values()):
        source.seal()
    report = {
        "branch": args.branch,
        "device": args.device,
        "elapsed_seconds": elapsed,
        "before": _status_value(before),
        "after": _status_value(status),
        "source": _status_report(source),
        "config": {
            "batch_size": args.batch_size,
            "fragment_samples": args.fragment_samples,
            "max_batch_memory": args.max_batch_memory,
            "max_new_samples": args.max_new_samples,
            "max_new_tokens": args.max_new_tokens,
            "model": args.model,
            "model_revision": args.model_revision,
            "split": args.split,
            "dataset_revision": args.dataset_revision,
        },
    }
    if args.report is not None:
        _write_json(args.report, report)
    print(json.dumps(report, indent=2, sort_keys=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", choices=("zh-en", "en-zh"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--staging-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--split", default="train")
    parser.add_argument("--dataset-revision", default=DEFAULT_DATASET_REVISION)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--max-new-tokens", type=_positive_int, default=256)
    parser.add_argument("--batch-size", type=_positive_int, default=1024)
    parser.add_argument("--max-batch-memory", type=_positive_int, default=65_536)
    parser.add_argument("--fragment-samples", type=_positive_int, default=1024)
    parser.add_argument("--write-workers", type=_non_negative_int, default=1)
    parser.add_argument("--num-workers", type=_non_negative_int, default=0)
    parser.add_argument("--max-new-samples", type=_positive_int)
    parser.add_argument("--dataset-id", default="wmt19-qwen-machine-translation-v1")
    parser.add_argument("--source-id")
    parser.add_argument("--provider-id")
    args = parser.parse_args()
    if not args.device.startswith("cuda:") and not args.status:
        parser.error("production requires a cuda device")
    if args.output_dir == args.staging_dir:
        parser.error("output-dir and staging-dir must be distinct")
    return args


def _translation(args: argparse.Namespace):
    backend_factory = QwenBackendFactory(
        model=args.model,
        revision=args.model_revision,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        max_new_tokens=args.max_new_tokens,
    )
    provider_id = args.provider_id or (
        f"qwen-translation-v1:{args.model}:{args.model_revision}:"
        f"max-new-tokens={args.max_new_tokens}"
    )
    translations = machine_translation(
        output_dir=args.output_dir,
        staging_dir=args.staging_dir,
        provider_factory=TranslationProviderFactory(backend_factory),
        provider_id=provider_id,
        dataset_id=args.dataset_id,
        batch_size=args.batch_size,
        fragment_samples=args.fragment_samples,
        num_workers=args.num_workers,
        write_workers=args.write_workers,
    )
    factory = WMT19Factory(args.split, args.dataset_revision)
    source_id = args.source_id or (
        f"wmt19-zh-en-{_path_component(args.split)}-{args.dataset_revision[:12]}"
    )
    source = translations.add_source(source_id, factory)
    source.lang(
        Lang.EN,
        from_role=Role.SOURCE,
        into=Role.TARGET,
        branch_id="zh-en",
        costs=QwenPromptCost(
            Role.SOURCE,
            Lang.ZH,
            Lang.EN,
            args.model,
            args.model_revision,
            args.cache_dir,
            args.local_files_only,
            args.max_new_tokens,
        ),
        max_batch_memory=args.max_batch_memory,
    )
    source.lang(
        Lang.ZH,
        from_role=Role.TARGET,
        into=Role.SOURCE,
        branch_id="en-zh",
        costs=QwenPromptCost(
            Role.TARGET,
            Lang.EN,
            Lang.ZH,
            args.model,
            args.model_revision,
            args.cache_dir,
            args.local_files_only,
            args.max_new_tokens,
        ),
        max_batch_memory=args.max_batch_memory,
    )
    return translations, source


def _status_report(source: Any) -> dict[str, object]:
    return {
        "source_id": source.source_id,
        "sealed": source.sealed,
        "branches": {
            name: _status_value(status) for name, status in source.status().items()
        },
    }


def _status_value(status: Any) -> dict[str, object]:
    return {
        "expected_samples": status.expected_samples,
        "completed_samples": status.completed_samples,
        "sealed": status.sealed,
    }


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _path_component(value: str) -> str:
    result = "".join(character if character.isalnum() else "-" for character in value)
    normalized = result.strip("-")
    if not normalized:
        raise ValueError("split must contain at least one path-safe character.")
    return normalized


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


if __name__ == "__main__":
    main()
