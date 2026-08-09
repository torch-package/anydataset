"""Benchmark concurrent language production and live fragment reads."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import multiprocessing
import os
import statistics
import subprocess
import threading
import time
import traceback
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anydataset import Lang, machine_translation
from anydataset.dataset import MapStyleABC
from anydataset.provider import TranslationProviderFactory
from anydataset.types import Modality, Role, Sample, TextItem, TextMeta, TextView


DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


@dataclass(frozen=True)
class BenchmarkConfig:
    output_dir: Path
    runtime_home: Path
    backend: str
    model: str
    revision: str | None
    cache_dir: Path | None
    local_files_only: bool
    max_new_tokens: int
    samples: int
    batch_size: int
    fragment_samples: int
    write_workers: int
    read_timeout: float
    poll_interval: float


class ParallelTextDataset(MapStyleABC):
    def __init__(self, count: int) -> None:
        self.count = count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> Sample:
        position = _position(index, self.count)
        variant = position % len(_TEXTS)
        chinese, english = _TEXTS[variant]
        return {
            (Role.SOURCE, Modality.TEXT): _text_item(
                f"{chinese} 编号 {position}。",
                Lang.ZH,
            ),
            (Role.TARGET, Modality.TEXT): _text_item(
                f"{english} Item {position}.",
                Lang.EN,
            ),
        }

    def sample_id(self, index: int) -> str:
        return f"parallel-{_position(index, self.count):08d}"

    def universe_id(self) -> str:
        return f"machine-translation-benchmark-v1:{self.count}"

    def cost_row(self, index: int) -> int:
        return len(_text(self[index], Role.SOURCE))


@dataclass(frozen=True)
class ParallelTextFactory:
    count: int

    def __call__(self) -> ParallelTextDataset:
        return ParallelTextDataset(self.count)


@dataclass(frozen=True)
class EchoBackendFactory:
    def __call__(self, device: str) -> EchoBackend:
        return EchoBackend(device)


@dataclass(frozen=True)
class EchoBackend:
    device: str

    def translate(
        self,
        texts: Sequence[str],
        source_languages: Sequence[Lang],
        target_languages: Sequence[Lang],
    ) -> Sequence[str]:
        return tuple(
            f"{source.value}>{target.value}:{text}:{self.device}"
            for text, source, target in zip(
                texts,
                source_languages,
                target_languages,
                strict=True,
            )
        )


@dataclass(frozen=True)
class QwenBackendFactory:
    model: str
    revision: str | None
    cache_dir: Path | None
    local_files_only: bool
    max_new_tokens: int

    def __call__(self, device: str) -> QwenBackend:
        torch = importlib.import_module("torch")
        translation = importlib.import_module("anytrain.translation.qwen")
        translator_type = translation.QwenTranslator

        options: dict[str, object] = {
            "device": device,
            "dtype": torch.bfloat16,
            "local_files_only": self.local_files_only,
            "max_new_tokens": self.max_new_tokens,
        }
        if self.cache_dir is not None:
            options["cache_dir"] = str(self.cache_dir)
        translator = translator_type.from_pretrained(
            self.model,
            revision=self.revision,
            **options,
        )
        return QwenBackend(translator)


@dataclass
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


class GpuSampler:
    def __init__(self, devices: Sequence[str], interval: float = 0.25) -> None:
        self.indexes = tuple(
            _cuda_index(device) for device in devices if device.startswith("cuda:")
        )
        self.interval = interval
        self.samples: dict[int, list[tuple[float, float]]] = {
            index: [] for index in self.indexes
        }
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._started = False

    def start(self) -> None:
        if not self.indexes:
            return
        self._thread.start()
        self._started = True

    def stop(self) -> dict[str, object]:
        self._stop.set()
        if self._started:
            self._thread.join()
        report: dict[str, object] = {}
        for index, values in self.samples.items():
            utilization = [sample[0] for sample in values]
            memory = [sample[1] for sample in values]
            report[str(index)] = {
                "samples": len(values),
                "utilization_mean_percent": _mean(utilization),
                "utilization_max_percent": max(utilization, default=0.0),
                "memory_used_min_mib": min(memory, default=0.0),
                "memory_used_max_mib": max(memory, default=0.0),
                "memory_used_peak_delta_mib": (
                    max(memory) - min(memory) if memory else 0.0
                ),
            }
        if self.error is not None:
            report["error"] = self.error
        return report

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                result = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=index,utilization.gpu,memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                for line in result.stdout.splitlines():
                    fields = tuple(value.strip() for value in line.split(","))
                    if len(fields) != 3:
                        continue
                    index = int(fields[0])
                    if index in self.samples:
                        self.samples[index].append((float(fields[1]), float(fields[2])))
            except Exception as error:
                self.error = f"{type(error).__name__}: {error}"
                return
            self._stop.wait(self.interval)


def main() -> None:
    args = parse_args()
    if args.analyze_existing:
        _analyze_existing(args)
        return
    config = BenchmarkConfig(
        output_dir=args.output_dir,
        runtime_home=args.runtime_home,
        backend=args.backend,
        model=args.model,
        revision=args.revision,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        max_new_tokens=args.max_new_tokens,
        samples=args.samples,
        batch_size=args.batch_size,
        fragment_samples=args.fragment_samples,
        write_workers=args.write_workers,
        read_timeout=args.read_timeout,
        poll_interval=args.poll_interval,
    )
    os.environ["ANYDATASET_HOME"] = str(config.runtime_home)
    translations, source = _translation(config)

    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    reader = context.Process(
        target=_reader_worker,
        args=(config, child),
        name="machine-translation-live-reader",
        daemon=False,
    )
    reader.start()
    child.close()
    sampler = GpuSampler(args.devices)
    sampler_stopped = False
    try:
        ready = _receive(parent, reader, timeout=60.0)
        if ready.get("kind") != "ready":
            raise RuntimeError(f"live reader did not become ready: {ready}")
        sampler.start()
        parent.send({"kind": "start"})
        producer_started = time.perf_counter()
        statuses = source.produce(
            assignments={"zh-en": args.devices[0], "en-zh": args.devices[1]},
            max_new_samples=config.samples,
        )
        producer_elapsed = time.perf_counter() - producer_started
        reader_report = _receive(parent, reader, timeout=config.read_timeout + 60.0)
        if reader_report.get("kind") != "complete":
            raise RuntimeError(f"live reader failed: {reader_report}")
        source.seal()
        fixed = _fixed_read_report(translations, config.samples)
        gpu_report = sampler.stop()
        sampler_stopped = True
        materializer_summaries = _materializer_summaries(config.runtime_home)
        tokens = _translation_token_report(
            translations,
            config=config,
            materializer_summaries=materializer_summaries,
            producer_elapsed=producer_elapsed,
        )
        report = {
            "backend": config.backend,
            "model": config.model if config.backend == "qwen" else None,
            "revision": config.revision if config.backend == "qwen" else None,
            "output_dir": str(config.output_dir),
            "runtime_home": str(config.runtime_home),
            "devices": list(args.devices),
            "samples_per_branch": config.samples,
            "batch_size": config.batch_size,
            "fragment_samples": config.fragment_samples,
            "write_workers": config.write_workers,
            "max_new_tokens": config.max_new_tokens,
            "producer_elapsed_seconds": producer_elapsed,
            "aggregate_producer_samples_per_second": (
                2 * config.samples / producer_elapsed
            ),
            "statuses": {
                name: {
                    "expected_samples": status.expected_samples,
                    "completed_samples": status.completed_samples,
                    "sealed": status.sealed,
                }
                for name, status in statuses.items()
            },
            "reader": reader_report["report"],
            "fixed_collection": fixed,
            "gpu": gpu_report,
            "tokens": tokens,
            "materializer_run_summaries": materializer_summaries,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(report, indent=2, sort_keys=True))
    finally:
        parent.close()
        if reader.is_alive():
            reader.terminate()
        reader.join(timeout=10)
        if not sampler_stopped:
            sampler.stop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run two language producers and one concurrent live-reader process."
        )
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--runtime-home", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--analyze-existing", action="store_true")
    parser.add_argument("--devices", nargs=2, default=("cuda:0", "cuda:1"))
    parser.add_argument("--backend", choices=("qwen", "echo"), default="qwen")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--max-new-tokens", type=_positive_int, default=32)
    parser.add_argument("--samples", type=_positive_int, default=128)
    parser.add_argument("--batch-size", type=_positive_int, default=32)
    parser.add_argument("--fragment-samples", type=_positive_int, default=16)
    parser.add_argument("--write-workers", type=_non_negative_int, default=1)
    parser.add_argument("--read-timeout", type=_positive_float, default=900.0)
    parser.add_argument("--poll-interval", type=_positive_float, default=0.05)
    args = parser.parse_args()
    if args.analyze_existing and not args.output_dir.is_dir():
        parser.error(f"existing output directory does not exist: {args.output_dir}")
    if args.analyze_existing and not args.report.is_file():
        parser.error(f"existing report does not exist: {args.report}")
    if not args.analyze_existing and args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    if args.output_dir == args.runtime_home or args.output_dir == args.report:
        parser.error("output, runtime, and report paths must be distinct")
    if args.backend == "qwen" and any(
        not device.startswith("cuda:") for device in args.devices
    ):
        parser.error("the qwen benchmark requires two cuda devices")
    if len(set(args.devices)) != 2:
        parser.error("the benchmark requires two distinct devices")
    return args


def _analyze_existing(args: argparse.Namespace) -> None:
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if not isinstance(report, Mapping):
        raise TypeError("benchmark report must contain a JSON object")
    config = BenchmarkConfig(
        output_dir=args.output_dir,
        runtime_home=args.runtime_home,
        backend=_report_string(report, "backend"),
        model=_report_string(report, "model"),
        revision=_report_optional_string(report, "revision"),
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        max_new_tokens=_report_int(report, "max_new_tokens"),
        samples=_report_int(report, "samples_per_branch"),
        batch_size=_report_int(report, "batch_size"),
        fragment_samples=_report_int(report, "fragment_samples"),
        write_workers=_report_int(report, "write_workers"),
        read_timeout=args.read_timeout,
        poll_interval=args.poll_interval,
    )
    os.environ["ANYDATASET_HOME"] = str(config.runtime_home)
    translations, _source = _translation(config)
    raw_summaries = report.get("materializer_run_summaries")
    if not isinstance(raw_summaries, list):
        raise TypeError("benchmark report is missing materializer run summaries")
    producer_elapsed = report.get("producer_elapsed_seconds")
    if not isinstance(producer_elapsed, int | float) or producer_elapsed <= 0:
        raise ValueError("benchmark report has invalid producer elapsed time")
    tokens = _translation_token_report(
        translations,
        config=config,
        materializer_summaries=raw_summaries,
        producer_elapsed=float(producer_elapsed),
    )
    updated = dict(report)
    updated["tokens"] = tokens
    args.report.write_text(
        json.dumps(updated, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(tokens, indent=2, sort_keys=True))


def _translation(config: BenchmarkConfig):
    if config.backend == "qwen":
        backend_factory: Any = QwenBackendFactory(
            model=config.model,
            revision=config.revision,
            cache_dir=config.cache_dir,
            local_files_only=config.local_files_only,
            max_new_tokens=config.max_new_tokens,
        )
        provider_id = (
            f"qwen:{config.model}:{config.revision}:"
            f"max-new-tokens={config.max_new_tokens}"
        )
    else:
        backend_factory = EchoBackendFactory()
        provider_id = "machine-translation-benchmark-echo-v1"
    translations = machine_translation(
        output_dir=config.output_dir,
        staging_dir=config.runtime_home / "staging",
        provider_factory=TranslationProviderFactory(backend_factory),
        provider_id=provider_id,
        dataset_id="machine-translation-parallel-benchmark-v1",
        batch_size=config.batch_size,
        fragment_samples=config.fragment_samples,
        write_workers=config.write_workers,
    )
    factory = ParallelTextFactory(config.samples)
    source = translations.add_source("parallel-zh-en-v1", factory)
    source.lang(
        Lang.EN,
        from_role=Role.SOURCE,
        into=Role.TARGET,
        branch_id="zh-en",
    )
    source.lang(
        Lang.ZH,
        from_role=Role.TARGET,
        into=Role.SOURCE,
        branch_id="en-zh",
    )
    return translations, source


def _reader_worker(config: BenchmarkConfig, connection: Any) -> None:
    datasets: list[Any] = []
    try:
        warnings.filterwarnings(
            "ignore",
            message="Live segment position is not committed yet",
            category=RuntimeWarning,
        )
        _translations, source = _translation(config)
        branches = (
            ("zh-en", source.branch("zh-en"), Role.TARGET, Lang.EN),
            ("en-zh", source.branch("en-zh"), Role.SOURCE, Lang.ZH),
        )
        for _name, branch, _role, _language in branches:
            datasets.append(
                branch.open_live(
                    timeout=config.read_timeout,
                    poll_interval=config.poll_interval,
                )
            )
        connection.send({"kind": "ready"})
        message = connection.recv()
        if not isinstance(message, Mapping) or message.get("kind") != "start":
            raise RuntimeError("live reader received an invalid start command")
        started = time.perf_counter()
        reports: dict[str, object] = {}
        errors: list[BaseException] = []
        lock = threading.Lock()

        def read_branch(
            name: str,
            dataset: Any,
            generated_role: Role,
            language: Lang,
        ) -> None:
            try:
                result = _read_live_branch(
                    dataset,
                    count=config.samples,
                    generated_role=generated_role,
                    language=language,
                    started=started,
                )
                with lock:
                    reports[name] = result
            except BaseException as error:
                with lock:
                    errors.append(error)

        threads = [
            threading.Thread(
                target=read_branch,
                args=(name, dataset, role, language),
            )
            for (name, _branch, role, language), dataset in zip(
                branches,
                datasets,
                strict=True,
            )
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]
        connection.send(
            {
                "kind": "complete",
                "report": {
                    "process_id": os.getpid(),
                    "elapsed_seconds": time.perf_counter() - started,
                    "branches": reports,
                },
            }
        )
    except BaseException as error:
        connection.send(
            {
                "kind": "error",
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
        )
    finally:
        for dataset in reversed(datasets):
            dataset.close()
        connection.close()


def _read_live_branch(
    dataset: Any,
    *,
    count: int,
    generated_role: Role,
    language: Lang,
    started: float,
) -> dict[str, object]:
    latencies: list[float] = []
    first_sample_seconds: float | None = None
    first_sample_id: str | None = None
    for index in range(count):
        read_started = time.perf_counter()
        sample = dataset[index]
        latency = time.perf_counter() - read_started
        latencies.append(latency)
        item = sample[generated_role, Modality.TEXT]
        if not isinstance(item, TextItem):
            raise TypeError("generated translation is not a TextItem")
        if item.meta.get(TextMeta.LANG) is not language:
            raise ValueError("generated translation has the wrong language")
        value = item.views.get(TextView.TEXT)
        if not isinstance(value, str) or not value.strip():
            raise ValueError("generated translation text is empty")
        if first_sample_seconds is None:
            first_sample_seconds = time.perf_counter() - started
            first_sample_id = dataset.sample_id(index)
    elapsed = time.perf_counter() - started
    return {
        "samples": count,
        "time_to_first_sample_seconds": first_sample_seconds,
        "elapsed_seconds": elapsed,
        "samples_per_second": count / elapsed,
        "read_latency_median_ms": statistics.median(latencies) * 1000,
        "read_latency_p95_ms": _percentile(latencies, 0.95) * 1000,
        "read_latency_max_ms": max(latencies) * 1000,
        "first_sample_id": first_sample_id,
        "final_committed_length": len(dataset),
        "sealed": dataset.sealed,
    }


def _fixed_read_report(translations: Any, samples: int) -> dict[str, object]:
    open_started = time.perf_counter()
    dataset = translations.open()
    open_seconds = time.perf_counter() - open_started
    try:
        started = time.perf_counter()
        for index in range(len(dataset)):
            dataset[index]
        elapsed = time.perf_counter() - started
        return {
            "samples": len(dataset),
            "expected_samples": samples * 2,
            "segments": list(dataset.segment_ids),
            "sealed": dataset.sealed,
            "open_seconds": open_seconds,
            "sequential_read_seconds": elapsed,
            "samples_per_second": len(dataset) / elapsed,
            "first_sample_id": dataset.sample_id(0),
            "last_sample_id": dataset.sample_id(len(dataset) - 1),
        }
    finally:
        dataset.close()


def _translation_token_report(
    translations: Any,
    *,
    config: BenchmarkConfig,
    materializer_summaries: Sequence[Mapping[str, Any]],
    producer_elapsed: float,
) -> dict[str, object] | None:
    if config.backend != "qwen":
        return None
    tokenizer, prompt = _qwen_tokenizer(config)
    provider_seconds = _provider_seconds(materializer_summaries)
    dataset = translations.open()
    try:
        branches: dict[str, dict[str, int | float]] = {}
        for segment in dataset.segments:
            branch_id = segment.segment_id.rsplit(":", 1)[-1]
            try:
                source_role, generated_role, target_language = _TOKEN_BRANCHES[
                    branch_id
                ]
            except KeyError as error:
                raise ValueError(
                    f"unsupported benchmark token branch: {branch_id}"
                ) from error
            counts = _branch_token_counts(
                segment.dataset,
                count=segment.sample_count,
                batch_size=config.batch_size,
                source_role=source_role,
                generated_role=generated_role,
                target_language=target_language,
                tokenizer=tokenizer,
                prompt=prompt,
            )
            seconds = provider_seconds[branch_id]
            generated = counts["generated_text_tokens"]
            padded = counts["padded_prompt_tokens"] + generated
            branches[branch_id] = {
                **counts,
                "provider_seconds": seconds,
                "generated_text_tokens_per_provider_second": generated / seconds,
                "padded_prompt_plus_generated_tokens_per_provider_second": (
                    padded / seconds
                ),
            }
    finally:
        dataset.close()
    generated_total = sum(
        int(branch["generated_text_tokens"]) for branch in branches.values()
    )
    prompt_total = sum(int(branch["prompt_tokens"]) for branch in branches.values())
    padded_prompt_total = sum(
        int(branch["padded_prompt_tokens"]) for branch in branches.values()
    )
    return {
        "counting_method": (
            "actual materialized text re-encoded with the pinned Qwen tokenizer; "
            "prompt counts reconstruct the exact chat template and provider batches"
        ),
        "branches": branches,
        "aggregate": {
            "prompt_tokens": prompt_total,
            "padded_prompt_tokens": padded_prompt_total,
            "generated_text_tokens": generated_total,
            "aggregate_generated_text_tokens_per_provider_second": sum(
                float(branch["generated_text_tokens_per_provider_second"])
                for branch in branches.values()
            ),
            "generated_text_tokens_per_controller_second": (
                generated_total / producer_elapsed
            ),
            "padded_prompt_plus_generated_tokens_per_controller_second": (
                (padded_prompt_total + generated_total) / producer_elapsed
            ),
        },
    }


def _qwen_tokenizer(config: BenchmarkConfig) -> tuple[Any, Any]:
    source = config.model
    if config.local_files_only:
        hub = importlib.import_module("huggingface_hub")
        source = hub.snapshot_download(
            repo_id=config.model,
            cache_dir=(None if config.cache_dir is None else str(config.cache_dir)),
            local_files_only=True,
            revision=config.revision,
        )
    transformers = importlib.import_module("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        source,
        local_files_only=config.local_files_only,
    )
    translation = importlib.import_module("anytrain.translation.qwen")
    return tokenizer, translation.translation_prompt


def _branch_token_counts(
    dataset: Any,
    *,
    count: int,
    batch_size: int,
    source_role: Role,
    generated_role: Role,
    target_language: Lang,
    tokenizer: Any,
    prompt: Any,
) -> dict[str, int | float]:
    source_tokens = 0
    prompt_tokens = 0
    padded_prompt_tokens = 0
    generated_tokens = 0
    for start in range(0, count, batch_size):
        samples = [
            dataset[index] for index in range(start, min(count, start + batch_size))
        ]
        source_texts: list[str] = []
        prompts: list[str] = []
        outputs: list[str] = []
        for sample in samples:
            source = _text(sample, source_role)
            item = sample[source_role, Modality.TEXT]
            if not isinstance(item, TextItem):
                raise TypeError("translation token source is not a TextItem")
            source_language = item.meta.get(TextMeta.LANG)
            if not isinstance(source_language, Lang):
                raise TypeError("translation token source has no language")
            source_texts.append(source)
            prompts.append(
                prompt(
                    source,
                    source_language=source_language.value,
                    target_language=target_language.value,
                    tokenizer=tokenizer,
                )
            )
            outputs.append(_text(sample, generated_role))
        source_tokens += sum(
            _token_lengths(
                tokenizer,
                source_texts,
                add_special_tokens=False,
                padding=False,
            )
        )
        prompt_encoding = tokenizer(
            prompts,
            add_special_tokens=True,
            padding=True,
        )
        prompt_ids = _token_rows(prompt_encoding, "input_ids")
        prompt_masks = _token_rows(prompt_encoding, "attention_mask")
        padded_prompt_tokens += sum(len(row) for row in prompt_ids)
        prompt_tokens += sum(sum(row) for row in prompt_masks)
        generated_tokens += sum(
            _token_lengths(
                tokenizer,
                outputs,
                add_special_tokens=False,
                padding=False,
            )
        )
    return {
        "source_text_tokens": source_tokens,
        "prompt_tokens": prompt_tokens,
        "padded_prompt_tokens": padded_prompt_tokens,
        "prompt_padding_tokens": padded_prompt_tokens - prompt_tokens,
        "generated_text_tokens": generated_tokens,
        "generated_text_tokens_per_row": generated_tokens / count,
    }


def _token_lengths(
    tokenizer: Any,
    texts: Sequence[str],
    *,
    add_special_tokens: bool,
    padding: bool,
) -> list[int]:
    encoding = tokenizer(
        list(texts),
        add_special_tokens=add_special_tokens,
        padding=padding,
    )
    return [len(row) for row in _token_rows(encoding, "input_ids")]


def _token_rows(encoding: Any, key: str) -> list[list[int]]:
    try:
        value = encoding[key]
    except (KeyError, TypeError) as error:
        raise TypeError(f"tokenizer output is missing {key}") from error
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"tokenizer {key} must be a sequence")
    rows: list[list[int]] = []
    for row in value:
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
            raise TypeError(f"tokenizer {key} rows must be sequences")
        if any(not isinstance(token, int) for token in row):
            raise TypeError(f"tokenizer {key} values must be integers")
        rows.append(list(row))
    return rows


def _provider_seconds(
    summaries: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    result: dict[str, float] = {}
    for event in summaries:
        fields = event.get("fields")
        if not isinstance(fields, Mapping):
            continue
        output_dir = fields.get("output_dir")
        seconds = fields.get("provider_seconds")
        if not isinstance(output_dir, str):
            continue
        if not isinstance(seconds, int | float) or seconds <= 0:
            continue
        result[Path(output_dir).name] = float(seconds)
    missing = set(_TOKEN_BRANCHES) - set(result)
    if missing:
        raise ValueError(
            "materializer summaries are missing provider time for: "
            + ", ".join(sorted(missing))
        )
    return result


def _materializer_summaries(runtime_home: Path) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    for path in sorted((runtime_home / "logs").glob("*/events.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event.get("event") == "materializer_run_summary":
                summaries.append(event)
    return summaries


def _receive(connection: Any, process: Any, *, timeout: float) -> Mapping[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if connection.poll(0.1):
            value = connection.recv()
            if not isinstance(value, Mapping):
                raise TypeError("child process returned a non-mapping message")
            return value
        if not process.is_alive():
            raise RuntimeError(
                f"child process exited early with code {process.exitcode}"
            )
    raise TimeoutError(f"child process did not respond within {timeout:.1f}s")


def _text_item(text: str, language: Lang) -> TextItem:
    return TextItem(
        views={TextView.TEXT: text},
        meta={TextMeta.LANG: language},
    )


def _text(sample: Sample, role: Role) -> str:
    item = sample[role, Modality.TEXT]
    if not isinstance(item, TextItem):
        raise TypeError("benchmark text item has the wrong type")
    value = item.views[TextView.TEXT]
    if not isinstance(value, str):
        raise TypeError("benchmark text view has the wrong type")
    return value


def _position(index: int, length: int) -> int:
    position = int(index)
    if position < 0:
        position += length
    if position < 0 or position >= length:
        raise IndexError("benchmark dataset index out of range")
    return position


def _cuda_index(device: str) -> int:
    prefix, separator, value = device.partition(":")
    if prefix != "cuda" or separator != ":" or not value.isdigit():
        raise ValueError(f"GPU telemetry requires an indexed CUDA device: {device}")
    return int(value)


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(len(ordered) * fraction) - 1)
    return ordered[index]


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _report_string(report: Mapping[str, Any], key: str) -> str:
    value = report.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"benchmark report has invalid {key}")
    return value


def _report_optional_string(report: Mapping[str, Any], key: str) -> str | None:
    value = report.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"benchmark report has invalid {key}")
    return value


def _report_int(report: Mapping[str, Any], key: str) -> int:
    value = report.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"benchmark report has invalid {key}")
    return value


def _positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return result


def _non_negative_int(value: str) -> int:
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return result


def _positive_float(value: str) -> float:
    result = float(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return result


_TEXTS = (
    (
        "今天的天气很好，适合出去散步",
        "The weather is nice today, so it is a good day for a walk",
    ),
    (
        "这个系统需要同时处理多个数据来源",
        "This system needs to process several data sources concurrently",
    ),
    (
        "请检查生成结果是否完整且顺序稳定",
        "Please verify that the generated results are complete and ordered",
    ),
    (
        "新的片段提交后读取进程应该立即可见",
        "The reader should see each newly committed fragment",
    ),
    (
        "我们正在测量模型推理和数据写入的吞吐",
        "We are measuring model inference and data writing throughput",
    ),
    (
        "每个语言分支拥有独立的生产锁",
        "Each language branch owns an independent producer lock",
    ),
    (
        "固定视图只捕获打开时已经发布的前缀",
        "A fixed view captures only the prefix published when it opens",
    ),
    (
        "数据集索引在追加新来源后仍然保持稳定",
        "Dataset indexes remain stable after appending a new source",
    ),
)

_TOKEN_BRANCHES = {
    "zh-en": (Role.SOURCE, Role.TARGET, Lang.EN),
    "en-zh": (Role.TARGET, Role.SOURCE, Lang.ZH),
}


if __name__ == "__main__":
    main()
