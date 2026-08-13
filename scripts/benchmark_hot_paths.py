from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import os
import resource
import statistics
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from anydataset import FilterRule, Spec
from anydataset.types import (
    AudioItem,
    AudioView,
    Modality,
    Role,
    Sample,
    TextItem,
    TextView,
)
from anydataset._runtime.parallel import (
    map_style_sample_index_loader,
    runtime_sample_index_loader,
)
from anydataset._runtime.write_pipeline import BackgroundWriteSink
from anydataset.dataset.source.sharded_csv import ShardedCsvSource
from anydataset.store.part.commit import (
    commit_store_fragments,
    commit_store_parts,
    compact_completed_fragment_indexes,
)
from anydataset.store.part.writer import DatasetFragmentWriter, DatasetPartWriter
from anydataset.store.reader import read_store_dataset
from anydataset.store.writer import DatasetWriter
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class Measurement:
    seconds: float
    detail: dict[str, Any]


def main() -> None:
    args = parse_args()
    output = {
        "store_commit": run_repeated(
            lambda root: bench_store_commit(
                root,
                samples=args.store_samples,
                parts=args.store_parts,
                text_views=args.store_text_views,
                audio_views=args.store_audio_views,
                max_shard_samples=args.store_max_shard_samples,
            ),
            repeats=args.repeats,
        ),
        "reused_staging_commit": bench_reused_staging_commit(
            samples=args.staging_samples,
            fragment_samples=args.staging_fragment_samples,
            payload_bytes=args.staging_payload_bytes,
            reopens=args.staging_reopens,
        ),
        "sharded_csv": run_repeated(
            lambda root: bench_sharded_csv(
                root,
                csv_shards=args.csv_shards,
                files_per_shard=args.csv_files_per_shard,
                rows_per_file=args.csv_rows_per_file,
                num_shards=args.csv_num_shards,
                shard_id=args.csv_shard_id,
            ),
            repeats=args.repeats,
        ),
        "sharded_csv_lookup": run_repeated(
            lambda root: bench_sharded_csv_lookup(
                root,
                rows_per_file=max(args.csv_rows_per_file, 4097),
            ),
            repeats=args.repeats,
        ),
        "store_reader": bench_store_reader_variants(args),
        "store_shuffle": bench_store_shuffle_variants(args),
        "store_payload_read": bench_store_payload_read_variants(args),
        "sample_index_loader": bench_sample_index_loader_variants(args),
        "filter_parallel": run_repeated(
            lambda root: bench_filter_parallel(
                root,
                samples=args.filter_samples,
                devices=args.filter_devices,
                batch_size=args.filter_batch_size,
                num_workers=args.filter_num_workers,
                prefetch_factor=args.filter_prefetch_factor,
                commit_samples=args.filter_commit_samples,
                payload_bytes=args.filter_payload_bytes,
            ),
            repeats=args.repeats,
        ),
        "writer_pipeline": bench_writer_pipeline_variants(args),
    }
    print(json.dumps(output, ensure_ascii=True, indent=2, sort_keys=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark anydataset hot paths.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--store-samples", type=int, default=2_000)
    parser.add_argument("--store-parts", type=int, default=4)
    parser.add_argument("--store-text-views", type=int, default=2)
    parser.add_argument("--store-audio-views", type=int, default=1)
    parser.add_argument("--store-max-shard-samples", type=int, default=512)
    parser.add_argument("--store-payload-bytes", type=int, default=4096)
    parser.add_argument("--staging-samples", type=int, default=2_000)
    parser.add_argument("--staging-fragment-samples", type=int, default=16)
    parser.add_argument("--staging-payload-bytes", type=int, default=4096)
    parser.add_argument("--staging-reopens", type=int, default=2)
    parser.add_argument("--csv-shards", type=int, default=4)
    parser.add_argument("--csv-files-per-shard", type=int, default=4)
    parser.add_argument("--csv-rows-per-file", type=int, default=2_000)
    parser.add_argument("--csv-num-shards", type=int, default=8)
    parser.add_argument("--csv-shard-id", type=int, default=3)
    parser.add_argument("--sample-index-samples", type=int, default=10_000)
    parser.add_argument("--sample-index-batch-size", type=int, default=32)
    parser.add_argument("--sample-index-num-workers", type=int, default=0)
    parser.add_argument("--sample-index-prefetch-factor", type=int, default=None)
    parser.add_argument("--sample-index-payload-bytes", type=int, default=32)
    parser.add_argument("--loader-num-shards", type=int, default=1)
    parser.add_argument("--loader-shard-id", type=int, default=0)
    parser.add_argument(
        "--sample-index-variants",
        default="runtime,map_default,map_spawn,map_fork",
        help="Comma-separated variants: runtime,map_default,map_spawn,map_fork.",
    )
    parser.add_argument("--filter-samples", type=int, default=2_000)
    parser.add_argument("--filter-devices", type=int, default=2)
    parser.add_argument("--filter-batch-size", type=int, default=32)
    parser.add_argument("--filter-num-workers", type=int, default=0)
    parser.add_argument("--filter-prefetch-factor", type=int, default=None)
    parser.add_argument("--filter-commit-samples", type=int, default=100_000)
    parser.add_argument("--filter-payload-bytes", type=int, default=32)
    parser.add_argument("--writer-jobs", type=int, default=256)
    parser.add_argument("--writer-payload-bytes", type=int, default=64 * 1024)
    parser.add_argument("--writer-workers", type=int, default=1)
    parser.add_argument("--writer-prefetch", type=int, default=None)
    parser.add_argument("--writer-producer-delay-ms", type=float, default=0.0)
    parser.add_argument(
        "--writer-variants",
        default="inline,thread,process_spawn,process_fork",
        help=("Comma-separated variants: inline,thread,process_spawn,process_fork."),
    )
    return parser.parse_args()


def run_repeated(
    benchmark: Callable[[Path], Measurement],
    *,
    repeats: int,
) -> dict[str, Any]:
    if repeats <= 0:
        raise ValueError("repeats must be positive.")
    measurements = []
    for repeat in range(repeats):
        with tempfile.TemporaryDirectory(prefix="anydataset-bench-") as tmpdir:
            root = Path(tmpdir)
            measurement = benchmark(root)
            measurement.detail.setdefault("max_rss_bytes", _max_rss_bytes())
            measurement.detail.setdefault("open_fds", _open_fd_count())
            measurements.append(measurement)
    seconds = [measurement.seconds for measurement in measurements]
    return {
        "seconds": {
            "min": min(seconds),
            "median": statistics.median(seconds),
            "max": max(seconds),
            "runs": seconds,
        },
        "detail": measurements[-1].detail,
    }


def _max_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return value
    return value * 1024


def _open_fd_count() -> int | None:
    fd_dir = Path("/proc/self/fd")
    if not fd_dir.is_dir():
        return None
    try:
        return sum(1 for _ in fd_dir.iterdir())
    except OSError:
        return None


def bench_store_commit(
    root: Path,
    *,
    samples: int,
    parts: int,
    text_views: int,
    audio_views: int,
    max_shard_samples: int,
) -> Measurement:
    parts_dir = root / "parts"
    output_dir = root / "dataset"
    for part_id in range(parts):
        DatasetPartWriter(
            parts_dir / f"part-{part_id:05d}",
            dataset_id="bench-store",
            split="train",
            shard_id=part_id,
            num_shards=parts,
            max_shard_samples=max_shard_samples,
        ).write(
            sample_index_samples(
                samples=samples,
                parts=parts,
                part_id=part_id,
                text_views=text_views,
                audio_views=audio_views,
            )
        )

    start = time.perf_counter()
    commit_store_parts(output_dir, parts_dir, dataset_id="bench-store", split="train")
    seconds = time.perf_counter() - start
    return Measurement(
        seconds=seconds,
        detail={
            "samples": samples,
            "parts": parts,
            "views": text_views + audio_views,
            "max_shard_samples": max_shard_samples,
        },
    )


def bench_reused_staging_commit(
    *,
    samples: int,
    fragment_samples: int,
    payload_bytes: int,
    reopens: int,
) -> dict[str, Any]:
    if samples <= 0:
        raise ValueError("staging_samples must be positive.")
    if fragment_samples <= 0:
        raise ValueError("staging_fragment_samples must be positive.")
    if payload_bytes <= 0:
        raise ValueError("staging_payload_bytes must be positive.")
    if reopens <= 0:
        raise ValueError("staging_reopens must be positive.")

    with tempfile.TemporaryDirectory(prefix="anydataset-staging-bench-") as tmpdir:
        root = Path(tmpdir)
        fragments = root / "staging" / "fragments"
        for start in range(0, samples, fragment_samples):
            stop = min(samples, start + fragment_samples)
            indexes = tuple(range(start, stop))
            fragment_id = (
                f"batch-{start:012d}-{stop - 1:012d}-{start // fragment_samples:08d}"
            )
            DatasetFragmentWriter(
                fragments / fragment_id,
                dataset_id="bench-staging",
                split="train",
                fragment_id=fragment_id,
                max_shard_samples=fragment_samples,
            ).write(
                tuple(
                    (
                        index,
                        staging_sample(index, payload_bytes=payload_bytes),
                    )
                    for index in indexes
                )
            )

        runs = [
            _bench_staging_finalize(
                root,
                fragments,
                samples=samples,
                fragment_samples=fragment_samples,
                run=run,
            )
            for run in range(reopens + 1)
        ]
        return {
            "samples": samples,
            "fragments": (samples + fragment_samples - 1) // fragment_samples,
            "fragment_samples": fragment_samples,
            "views": 2,
            "payload_bytes_per_view": payload_bytes,
            "staging_bytes": _tree_bytes(fragments),
            "cold": runs[0],
            "reused": runs[1:],
        }


def _bench_staging_finalize(
    root: Path,
    fragments: Path,
    *,
    samples: int,
    fragment_samples: int,
    run: int,
) -> dict[str, Any]:
    output = root / f"dataset-{run:03d}"
    discovery_started = time.perf_counter()
    completed = compact_completed_fragment_indexes(
        fragments,
        dataset_id="bench-staging",
        split="train",
        expected=samples,
    )
    discovery_seconds = time.perf_counter() - discovery_started
    progress = _CommitProgress(started=time.perf_counter())
    commit_store_fragments(
        output,
        fragments,
        dataset_id="bench-staging",
        split="train",
        expected_sample_count=samples,
        max_shard_samples=fragment_samples * 4,
        progress=progress,
    )
    commit_seconds = time.perf_counter() - progress.started
    return {
        "completed_samples": len(completed),
        "discovery_seconds": discovery_seconds,
        "commit_seconds": commit_seconds,
        "samples_per_second": samples / commit_seconds,
        "output_bytes": _tree_bytes(output),
        "max_rss_bytes": _max_rss_bytes(),
        "open_fds": _open_fd_count(),
        "progress": progress.detail(),
    }


@dataclass
class _CommitProgress:
    started: float

    def __post_init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.updates: dict[str, int] = {}
        self.first_seconds: dict[str, float] = {}
        self.last_seconds: dict[str, float] = {}
        self.max_update_gap_seconds = 0.0
        self._last_update: float | None = None

    def __call__(self, stage: str, count: int) -> None:
        now = time.perf_counter()
        elapsed = now - self.started
        self.counts[stage] = self.counts.get(stage, 0) + count
        self.updates[stage] = self.updates.get(stage, 0) + 1
        self.first_seconds.setdefault(stage, elapsed)
        self.last_seconds[stage] = elapsed
        if self._last_update is not None:
            self.max_update_gap_seconds = max(
                self.max_update_gap_seconds,
                now - self._last_update,
            )
        self._last_update = now

    def detail(self) -> dict[str, Any]:
        first = min(self.first_seconds.values(), default=None)
        return {
            "counts": self.counts,
            "updates": self.updates,
            "first_update_seconds": first,
            "first_stage_seconds": self.first_seconds,
            "last_stage_seconds": self.last_seconds,
            "max_update_gap_seconds": self.max_update_gap_seconds,
        }


def staging_sample(index: int, *, payload_bytes: int) -> Sample:
    waveform_samples = max(1, payload_bytes // 4)
    token_samples = max(1, payload_bytes // 8)
    return {
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={
                AudioView.WAVEFORM: (
                    [[float(index % 17)] * waveform_samples],
                    16_000,
                ),
                AudioView.STABLE: [[index % 1024] for _ in range(token_samples)],
            }
        )
    }


def _tree_bytes(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def sample_index_samples(
    *,
    samples: int,
    parts: int,
    part_id: int,
    text_views: int,
    audio_views: int,
) -> Iterator[tuple[int, Sample]]:
    for index in range(part_id, samples, parts):
        yield index, sample(index, text_views=text_views, audio_views=audio_views)


def sample(index: int, *, text_views: int, audio_views: int) -> Sample:
    output: dict[tuple[Role, Modality], Any] = {}
    for offset, role in enumerate(text_roles(text_views)):
        output[role, Modality.TEXT] = TextItem(
            views={TextView.TEXT: f"text-{offset}-{index}"}
        )
    for offset, role in enumerate(audio_roles(audio_views)):
        output[role, Modality.AUDIO] = AudioItem(
            views={AudioView.WAVEFORM: ([[float(index + offset)]], 16_000)}
        )
    return output


def text_roles(count: int) -> tuple[Role, ...]:
    return roles(count)


def audio_roles(count: int) -> tuple[Role, ...]:
    return roles(count)


def roles(count: int) -> tuple[Role, ...]:
    available = (Role.DEFAULT, Role.SOURCE, Role.TARGET)
    if count > len(available):
        raise ValueError(f"view role count must be <= {len(available)}.")
    return available[:count]


def bench_sharded_csv(
    root: Path,
    *,
    csv_shards: int,
    files_per_shard: int,
    rows_per_file: int,
    num_shards: int,
    shard_id: int,
) -> Measurement:
    csv_root = root / "csv"
    write_csv_dataset(
        csv_root,
        csv_shards=csv_shards,
        files_per_shard=files_per_shard,
        rows_per_file=rows_per_file,
    )
    dataset = ShardedCsvSource().prepare(
        Spec(source="sharded_csv", path=str(csv_root)),
        root / "cache",
    )
    expected_rows = csv_shards * files_per_shard * rows_per_file

    start = time.perf_counter()
    rows = sum(1 for _index, _row in dataset.iter_shard(num_shards, shard_id))
    seconds = time.perf_counter() - start
    return Measurement(
        seconds=seconds,
        detail={
            "rows": expected_rows,
            "selected_rows": rows,
            "csv_shards": csv_shards,
            "files_per_shard": files_per_shard,
            "rows_per_file": rows_per_file,
            "num_shards": num_shards,
            "shard_id": shard_id,
        },
    )


def bench_sharded_csv_lookup(
    root: Path,
    *,
    rows_per_file: int,
) -> Measurement:
    csv_root = root / "csv-lookup"
    write_csv_dataset(
        csv_root,
        csv_shards=1,
        files_per_shard=1,
        rows_per_file=rows_per_file,
    )
    dataset = ShardedCsvSource().prepare(
        Spec(source="sharded_csv", path=str(csv_root)),
        root / "csv-lookup-cache",
    )
    file = dataset._files()[0]
    if len(file.row_groups) < 2:
        raise RuntimeError("CSV lookup benchmark requires multiple row groups.")
    second_group = file.row_groups[0]
    indexes = (0, second_group, 1, second_group, 0, second_group)

    start = time.perf_counter()
    rows = tuple(dataset[index] for index in indexes)
    seconds = time.perf_counter() - start
    reader = dataset._parts_reader()
    return Measurement(
        seconds=seconds,
        detail={
            "rows_per_file": rows_per_file,
            "row_groups": len(file.row_groups),
            "lookups": len(indexes),
            "open_parquet_files": len(reader._parquet_cache),
            "cached_row_groups": len(reader._row_group_cache),
            "checksum": sum(int(row["id"]) for row in rows),
        },
    )


def bench_store_reader_variants(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "lazy_all": run_repeated(
            lambda root: bench_store_reader(root, args, "lazy_all"),
            repeats=args.repeats,
        ),
        "preload_all": run_repeated(
            lambda root: bench_store_reader(root, args, "preload_all"),
            repeats=args.repeats,
        ),
        "preload_one": run_repeated(
            lambda root: bench_store_reader(root, args, "preload_one"),
            repeats=args.repeats,
        ),
    }


def bench_store_reader(
    root: Path,
    args: argparse.Namespace,
    mode: str,
) -> Measurement:
    output_dir = root / "reader"
    DatasetWriter(
        output_dir,
        dataset_id="bench-reader",
        split="train",
        max_shard_samples=args.store_max_shard_samples,
    ).write(
        sample(
            index,
            text_views=args.store_text_views,
            audio_views=args.store_audio_views,
        )
        for index in range(args.store_samples)
    )
    selected = ((Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM),)

    start = time.perf_counter()
    if mode == "lazy_all":
        dataset = read_store_dataset(output_dir)
    elif mode == "preload_all":
        dataset = read_store_dataset(output_dir, preload=True)
    elif mode == "preload_one":
        dataset = read_store_dataset(output_dir, views=selected, preload=True)
    else:
        raise KeyError(mode)
    seconds = time.perf_counter() - start
    return Measurement(
        seconds=seconds,
        detail={
            "samples": args.store_samples,
            "views": args.store_text_views + args.store_audio_views,
            "loaded_views": len(dataset.views._cache),
            "mode": mode,
        },
    )


def bench_store_shuffle_variants(args: argparse.Namespace) -> dict[str, Any]:
    return {
        mode: run_repeated(
            lambda root, mode=mode: bench_store_shuffle(root, args, mode),
            repeats=args.repeats,
        )
        for mode in ("first", "cached")
    }


def bench_store_shuffle(
    root: Path,
    args: argparse.Namespace,
    mode: str,
) -> Measurement:
    output_dir = root / "shuffle"
    DatasetWriter(
        output_dir,
        dataset_id="bench-shuffle",
        split="train",
        max_shard_samples=args.store_max_shard_samples,
    ).write(
        synthetic_sample(index, args.store_payload_bytes)
        for index in range(args.store_samples)
    )
    dataset = read_store_dataset(output_dir)
    if mode == "cached":
        tuple(
            dataset._shuffle(
                shuffle=True,
                seed=13,
                epoch=0,
                num_replicas=4,
                rank=0,
            )
        )
    elif mode != "first":
        raise KeyError(mode)

    start = time.perf_counter()
    groups = tuple(
        tuple(group)
        for group in dataset._shuffle(
            shuffle=True,
            seed=13,
            epoch=0,
            num_replicas=4,
            rank=0,
        )
    )
    seconds = time.perf_counter() - start
    return Measurement(
        seconds=seconds,
        detail={
            "mode": mode,
            "samples": len(dataset),
            "rank_groups": len(groups),
            "rank_samples": sum(len(group) for group in groups),
            "checksum": sum(index for group in groups for index in group),
            "payload_group_cache": dataset._payload_group_cache.groups is not None,
        },
    )


def bench_store_payload_read_variants(args: argparse.Namespace) -> dict[str, Any]:
    return {
        mode: run_repeated(
            lambda root, mode=mode: bench_store_payload_read(root, args, mode),
            repeats=args.repeats,
        )
        for mode in ("all_views", "selected_view")
    }


def bench_store_payload_read(
    root: Path,
    args: argparse.Namespace,
    mode: str,
) -> Measurement:
    output_dir = root / "payload-reader"
    DatasetWriter(
        output_dir,
        dataset_id="bench-payload-reader",
        split="train",
        max_shard_samples=args.store_max_shard_samples,
    ).write(
        synthetic_multiview_sample(index, args.store_payload_bytes)
        for index in range(args.store_samples)
    )
    written_views = 2
    if mode == "all_views":
        selected = None
    elif mode == "selected_view":
        selected = ((Role.DEFAULT, Modality.TEXT, TextView.TEXT),)
    else:
        raise KeyError(mode)
    dataset = read_store_dataset(output_dir, views=selected)

    start = time.perf_counter()
    checksum = 0
    for index in range(len(dataset)):
        item = dataset[index][Role.DEFAULT, Modality.TEXT]
        if not isinstance(item, TextItem):
            raise TypeError("payload benchmark expected a TextItem.")
        text = item.views[TextView.TEXT]
        checksum += index + len(text)
    seconds = time.perf_counter() - start
    payload_reads = len(dataset) * len(dataset.views)
    return Measurement(
        seconds=seconds,
        detail={
            "mode": mode,
            "samples": len(dataset),
            "payload_reads": payload_reads,
            "selected_views": len(dataset.views),
            "skipped_payload_reads": len(dataset)
            * (written_views - len(dataset.views)),
            "payload_bytes": args.store_payload_bytes,
            "checksum": checksum,
            "max_shard_samples": args.store_max_shard_samples,
        },
    )


def bench_sample_index_loader_variants(args: argparse.Namespace) -> dict[str, Any]:
    variants = sample_index_variants(args.sample_index_variants)
    return {
        variant: run_repeated(
            lambda _root, variant=variant: bench_sample_index_loader(
                variant,
                samples=args.sample_index_samples,
                batch_size=args.sample_index_batch_size,
                num_workers=args.sample_index_num_workers,
                prefetch_factor=args.sample_index_prefetch_factor,
                payload_bytes=args.sample_index_payload_bytes,
                num_shards=args.loader_num_shards,
                shard_id=args.loader_shard_id,
            ),
            repeats=args.repeats,
        )
        for variant in variants
    }


def sample_index_variants(value: str) -> tuple[str, ...]:
    allowed = {"runtime", "map_default", "map_spawn", "map_fork"}
    output = tuple(item.strip() for item in value.split(",") if item.strip())
    unknown = sorted(set(output) - allowed)
    if unknown:
        raise ValueError(f"Unknown sample-index loader variants: {unknown}.")
    if len(output) == 0:
        raise ValueError("sample_index_variants must contain at least one variant.")
    if "map_fork" in output and "fork" not in multiprocessing.get_all_start_methods():
        return tuple(variant for variant in output if variant != "map_fork")
    return output


def bench_sample_index_loader(
    variant: str,
    *,
    samples: int,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int | None,
    payload_bytes: int,
    num_shards: int,
    shard_id: int,
) -> Measurement:
    factory = SyntheticDatasetFactory(samples=samples, payload_bytes=payload_bytes)
    loader = make_sample_index_loader(
        variant,
        factory=factory,
        samples=samples,
        batch_size=batch_size,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        num_shards=num_shards,
        shard_id=shard_id,
    )

    start = time.perf_counter()
    selected = 0
    checksum = 0
    for batch in loader:
        for index, row in batch:
            selected += 1
            checksum += int(index)
            checksum += len(row[Role.DEFAULT, Modality.TEXT].views[TextView.TEXT])
    seconds = time.perf_counter() - start
    return Measurement(
        seconds=seconds,
        detail={
            "variant": variant,
            "samples": samples,
            "selected_samples": selected,
            "checksum": checksum,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "prefetch_factor": prefetch_factor,
            "payload_bytes": payload_bytes,
            "num_shards": num_shards,
            "shard_id": shard_id,
        },
    )


def bench_filter_parallel(
    root: Path,
    *,
    samples: int,
    devices: int,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int | None,
    commit_samples: int,
    payload_bytes: int,
) -> Measurement:
    store_dir = root / "filter-store"
    DatasetWriter(store_dir, dataset_id="bench-filter", split="train").write(
        synthetic_sample(index, payload_bytes) for index in range(samples)
    )
    factory = StoreDatasetFactory(store_dir)
    rule = FilterRule(name="bench_modulo", factory=ModuloFilterFactory(modulo=3))
    previous_home = os.environ.get("ANYDATASET_HOME")
    os.environ["ANYDATASET_HOME"] = str(root / "home")
    try:
        start = time.perf_counter()
        result = rule.apply(
            dataset_factory=factory,
            device=tuple(f"cpu:{index}" for index in range(devices)),
            batch_size=batch_size,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            commit_samples=commit_samples,
        )
        seconds = time.perf_counter() - start
        try:
            counts = dict(rule.bind(dataset_factory=factory).status().counts)
        finally:
            result.close()
    finally:
        if previous_home is None:
            os.environ.pop("ANYDATASET_HOME", None)
        else:
            os.environ["ANYDATASET_HOME"] = previous_home
    return Measurement(
        seconds=seconds,
        detail={
            "samples": samples,
            "devices": devices,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "prefetch_factor": prefetch_factor,
            "commit_samples": commit_samples,
            "payload_bytes": payload_bytes,
            "counts": counts,
        },
    )


def bench_writer_pipeline_variants(args: argparse.Namespace) -> dict[str, Any]:
    variants = writer_variants(args.writer_variants)
    return {
        variant: run_repeated(
            lambda root, variant=variant: bench_writer_pipeline(
                root,
                variant,
                jobs=args.writer_jobs,
                payload_bytes=args.writer_payload_bytes,
                workers=args.writer_workers,
                prefetch=args.writer_prefetch,
                producer_delay_ms=args.writer_producer_delay_ms,
            ),
            repeats=args.repeats,
        )
        for variant in variants
    }


def writer_variants(value: str) -> tuple[str, ...]:
    allowed = {"inline", "thread", "process_spawn", "process_fork"}
    output = tuple(item.strip() for item in value.split(",") if item.strip())
    unknown = sorted(set(output) - allowed)
    if unknown:
        raise ValueError(f"Unknown writer pipeline variants: {unknown}.")
    if len(output) == 0:
        raise ValueError("writer_variants must contain at least one variant.")
    if (
        "process_fork" in output
        and "fork" not in multiprocessing.get_all_start_methods()
    ):
        return tuple(variant for variant in output if variant != "process_fork")
    return output


def bench_writer_pipeline(
    root: Path,
    variant: str,
    *,
    jobs: int,
    payload_bytes: int,
    workers: int,
    prefetch: int | None,
    producer_delay_ms: float,
) -> Measurement:
    output_dir = root / "writer" / variant
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = synthetic_payload(0, payload_bytes).encode("utf-8")
    write_jobs = tuple(
        WriteJob(path=output_dir / f"part-{index:06d}.bin", payload=payload)
        for index in range(jobs)
    )

    start = time.perf_counter()
    if variant == "inline":
        for job in write_jobs:
            write_payload_job(job)
            maybe_sleep(producer_delay_ms)
    elif variant == "thread":
        run_thread_writer(
            write_jobs,
            workers=workers,
            prefetch=prefetch,
            producer_delay_ms=producer_delay_ms,
        )
    elif variant == "process_spawn":
        run_process_writer(
            write_jobs,
            workers=workers,
            prefetch=prefetch,
            producer_delay_ms=producer_delay_ms,
            start_method="spawn",
        )
    elif variant == "process_fork":
        run_process_writer(
            write_jobs,
            workers=workers,
            prefetch=prefetch,
            producer_delay_ms=producer_delay_ms,
            start_method="fork",
        )
    else:
        raise KeyError(variant)
    seconds = time.perf_counter() - start

    total_bytes = sum(path.stat().st_size for path in output_dir.iterdir())
    return Measurement(
        seconds=seconds,
        detail={
            "variant": variant,
            "jobs": jobs,
            "payload_bytes": payload_bytes,
            "total_bytes": total_bytes,
            "workers": workers,
            "prefetch": prefetch,
            "producer_delay_ms": producer_delay_ms,
        },
    )


def run_process_writer(
    jobs: tuple["WriteJob", ...],
    *,
    workers: int,
    prefetch: int | None,
    producer_delay_ms: float,
    start_method: Literal["fork", "spawn", "forkserver"],
) -> None:
    with BackgroundWriteSink(
        write_payload_job,
        workers=workers,
        max_pending=prefetch,
        start_method=start_method,
        backend="process",
    ) as sink:
        for job in jobs:
            sink.submit(job)
            maybe_sleep(producer_delay_ms)


def run_thread_writer(
    jobs: tuple["WriteJob", ...],
    *,
    workers: int,
    prefetch: int | None,
    producer_delay_ms: float,
) -> None:
    if workers <= 0:
        for job in jobs:
            write_payload_job(job)
            maybe_sleep(producer_delay_ms)
        return
    with BackgroundWriteSink(
        write_payload_job,
        workers=workers,
        max_pending=prefetch,
        start_method="spawn",
        backend="thread",
    ) as sink:
        for job in jobs:
            sink.submit(job)
            maybe_sleep(producer_delay_ms)


def maybe_sleep(milliseconds: float) -> None:
    if milliseconds > 0:
        time.sleep(milliseconds / 1000)


@dataclass(frozen=True)
class WriteJob:
    path: Path
    payload: bytes


def write_payload_job(job: WriteJob) -> None:
    job.path.write_bytes(job.payload)


def make_sample_index_loader(
    variant: str,
    *,
    factory: "SyntheticDatasetFactory",
    samples: int,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int | None,
    num_shards: int,
    shard_id: int,
) -> DataLoader:
    if variant == "runtime":
        if num_shards != 1 or shard_id != 0:
            raise ValueError("runtime variant only supports loader_num_shards=1.")
        return runtime_sample_index_loader(
            factory,
            batch_size=batch_size,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
        )

    with rank_environment(num_shards=num_shards, shard_id=shard_id):
        return map_style_sample_index_loader(
            factory,
            sample_count=samples,
            batch_size=batch_size,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            start_method=sample_index_variant_start_method(variant),
        )


def sample_index_variant_start_method(
    variant: str,
) -> Literal["fork", "spawn"]:
    if variant == "map_default":
        return "spawn"
    if variant == "map_spawn":
        return "spawn"
    if variant == "map_fork":
        return "fork"
    raise ValueError(f"Unsupported sample-index loader variant: {variant}.")


@dataclass(frozen=True)
class SyntheticDatasetFactory:
    samples: int
    payload_bytes: int

    def __call__(self) -> "SyntheticDataset":
        return SyntheticDataset(samples=self.samples, payload_bytes=self.payload_bytes)


@dataclass(frozen=True)
class SyntheticDataset(Dataset):
    samples: int
    payload_bytes: int

    def __len__(self) -> int:
        return self.samples

    def __getitem__(self, index: int) -> Sample:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError("synthetic dataset index out of range.")
        return {
            (Role.DEFAULT, Modality.TEXT): TextItem(
                views={TextView.TEXT: synthetic_payload(index, self.payload_bytes)}
            )
        }


@dataclass(frozen=True)
class StoreDatasetFactory:
    root: Path

    def __call__(self):
        return read_store_dataset(self.root)


@dataclass(frozen=True)
class ModuloFilterFactory:
    modulo: int

    def __call__(self) -> "ModuloFilter":
        return ModuloFilter(modulo=self.modulo)


@dataclass(frozen=True)
class ModuloFilter:
    modulo: int

    def __call__(self, sample: Sample) -> str:
        item = sample.get((Role.DEFAULT, Modality.TEXT))
        if not isinstance(item, TextItem):
            raise TypeError("Modulo filter sample must contain default text.")
        text = item.views[TextView.TEXT]
        if not isinstance(text, str):
            raise TypeError("Modulo filter text view must be a string.")
        index = int(text.split("-", maxsplit=2)[1])
        return f"bucket_{index % self.modulo}"


class rank_environment:
    def __init__(self, *, num_shards: int, shard_id: int) -> None:
        self.values = {
            "WORLD_SIZE": str(num_shards),
            "RANK": str(shard_id),
        }
        self.previous: dict[str, str | None] = {}

    def __enter__(self):
        for key, value in self.values.items():
            self.previous[key] = os.environ.get(key)
            os.environ[key] = value
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for key, value in self.previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def synthetic_payload(index: int, payload_bytes: int) -> str:
    prefix = f"text-{index}-"
    if len(prefix) >= payload_bytes:
        return prefix
    return prefix + ("x" * (payload_bytes - len(prefix)))


def synthetic_sample(index: int, payload_bytes: int) -> Sample:
    return {
        (Role.DEFAULT, Modality.TEXT): TextItem(
            views={TextView.TEXT: synthetic_payload(index, payload_bytes)}
        )
    }


def synthetic_multiview_sample(index: int, payload_bytes: int) -> Sample:
    return {
        (Role.DEFAULT, Modality.TEXT): TextItem(
            views={
                TextView.TEXT: synthetic_payload(index, payload_bytes),
                TextView.SPEAKERS: f"speaker-{index % 8}",
            }
        )
    }


def write_csv_dataset(
    root: Path,
    *,
    csv_shards: int,
    files_per_shard: int,
    rows_per_file: int,
) -> None:
    row_id = 0
    for shard_id in range(csv_shards):
        shard_dir = root / f"shard_{shard_id}"
        shard_dir.mkdir(parents=True)
        for file_id in range(files_per_shard):
            path = shard_dir / f"{file_id}.csv"
            with path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=("id", "text"))
                writer.writeheader()
                for _ in range(rows_per_file):
                    writer.writerow({"id": row_id, "text": f"text-{row_id}"})
                    row_id += 1


if __name__ == "__main__":
    main()
