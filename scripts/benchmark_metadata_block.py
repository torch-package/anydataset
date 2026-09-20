"""Compare local block metadata reads with the existing Parquet manifest path.

Synthetic metadata only; no payloads or cost functions. Files are newly
written, so fresh-reader results are not cold-disk measurements. Each mode
uses the same randomized indexes and validates its results against the input.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from typing import cast
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from anydataset._io.files import stat_fingerprint
from anydataset.dataset.metadata import Column, Field
from anydataset import AnyDataset
from anydataset.store import DatasetWriter
from anydataset.store._metadata import MetadataBlock, MetadataBlockWriter
from anydataset.store.manifest.index import SampleManifestSequence
from anydataset.store.manifest.io import (
    ManifestParquetCache,
    ManifestRowGroupCache,
    sample_manifest_layout,
    write_samples_manifest,
)
from anydataset.store.manifest.schema import SampleManifestEntry
from anydataset.types.item import AudioView, Modality, Role, TextItem, TextView


def benchmark(samples: int, reads: int, batch_sizes: list[int]) -> dict[str, object]:
    fields = tuple(
        Field((Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM, f"length_{i}"))
        for i in range(8)
    )
    values = np.arange(samples, dtype=np.int64)
    indexes = np.random.default_rng(20260920).integers(0, samples, size=reads)
    expected = values[indexes]
    measurements = []
    with TemporaryDirectory(prefix="anydataset-metadata-") as temporary:
        root = Path(temporary)
        block_root = root / "block"
        started = time.perf_counter()
        with MetadataBlockWriter.claim(block_root, fields, capacity=samples) as writer:
            for start in range(0, samples, 512):
                writer.write(
                    {
                        field.key: Column(values[start : start + 512] + column)
                        for column, field in enumerate(fields)
                    }
                )
                writer.commit()
            writer.seal()
        write_seconds = time.perf_counter() - started
        parquet_root = root / "parquet"
        write_samples_manifest(
            parquet_root,
            (
                SampleManifestEntry(
                    str(index),
                    index,
                    (
                        (
                            (Role.DEFAULT, Modality.AUDIO),
                            {f"length_{column}": index + column for column in range(8)},
                        ),
                    ),
                )
                for index in range(samples)
            ),
        )
        for mode in ("mmap", "buffered", "parquet"):
            for batch_size in batch_sizes:
                started = time.perf_counter()
                cache = ManifestParquetCache()
                with MetadataBlock(block_root) as block:
                    sequence = None
                    buffered = None
                    if mode == "parquet":
                        count, groups = sample_manifest_layout(
                            parquet_root, cache=cache
                        )
                        sequence = SampleManifestSequence(
                            parquet_root,
                            count=count,
                            row_groups=groups,
                            fingerprint=stat_fingerprint(
                                (parquet_root / "samples.parquet").stat()
                            ),
                            manifest_cache=cache,
                            row_group_cache=ManifestRowGroupCache(2),
                        )
                    elif mode == "buffered":
                        # Same persisted column, explicitly loaded into owned RAM.
                        buffered = np.fromfile(
                            block_root / "metadata.bin",
                            dtype="<i8",
                            count=samples,
                            offset=block._allocation.layout[0].offset,
                        )
                    open_seconds = time.perf_counter() - started
                    timings = []
                    for _repeat in range(2):
                        output = []
                        started = time.perf_counter()
                        for start in range(0, reads, batch_size):
                            requested = indexes[start : start + batch_size]
                            if sequence is not None:
                                rows = {
                                    int(index): sequence[int(index)].items[0][1][
                                        "length_0"
                                    ]
                                    for index in np.unique(requested)
                                }
                                output.extend(rows[int(index)] for index in requested)
                            elif buffered is not None:
                                output.extend(buffered[requested].tolist())
                            else:
                                output.extend(
                                    block.read_many(requested, fields=[fields[0].key])[
                                        fields[0].key
                                    ].values.tolist()
                                )
                        timings.append(time.perf_counter() - started)
                        np.testing.assert_array_equal(output, expected)
                    cache.close()
                measurements.append(
                    {
                        "mode": mode,
                        "batch_size": batch_size,
                        "open_ms": open_seconds * 1000,
                        "first_pass_ms": timings[0] * 1000,
                        "warm_pass_ms": timings[1] * 1000,
                        "warm_rows_per_second": reads / timings[1],
                    }
                )
        size = (block_root / "metadata.bin").stat().st_size
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "samples": samples,
        "reads": reads,
        "fields": len(fields),
        "metadata_bytes": size,
        "commit_samples": 512,
        "write_seconds": write_seconds,
        "measurements": measurements,
        "scope": "synthetic local metadata; OS page cache not evicted; no payloads",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=8192)
    parser.add_argument("--reads", type=int, default=2048)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 64, 512])
    parser.add_argument(
        "--store",
        action="store_true",
        help="Measure the real DatasetWriter/store path.",
    )
    parser.add_argument(
        "--variable",
        action="store_true",
        help="Measure mixed numeric/hotword-pair metadata.",
    )
    args = parser.parse_args()
    if min(args.samples, args.reads, *args.batch_sizes) <= 0:
        parser.error("samples, reads and batch sizes must be positive")
    run = (
        benchmark_variable
        if args.variable
        else benchmark_store
        if args.store
        else benchmark
    )
    print(json.dumps(run(args.samples, args.reads, args.batch_sizes), indent=2))


def benchmark_store(
    samples: int, reads: int, batch_sizes: list[int]
) -> dict[str, object]:
    """Measure static store capture and multi-block reads including normal open."""
    key = (Role.DEFAULT, Modality.TEXT, TextView.TEXT, "num_chars")
    fields = (Field(key, unit="characters"),)
    indexes = np.random.default_rng(20260920).integers(0, samples, size=reads)
    expected = indexes % 97
    measurements = []
    with TemporaryDirectory(prefix="anydataset-metadata-store-") as temporary:
        root = Path(temporary) / "store"
        started = time.perf_counter()
        DatasetWriter(root).write(
            (
                {
                    (Role.DEFAULT, Modality.TEXT): TextItem(
                        views={TextView.TEXT: "x" * (index % 97)}
                    )
                }
                for index in range(samples)
            ),
            metadata_fields=fields,
            metadata_fn=lambda sample: {
                key: len(cast(TextItem, sample[Role.DEFAULT, Modality.TEXT]).text())
            },
            metadata_block_samples=1024,
        )
        write_seconds = time.perf_counter() - started
        for batch_size in batch_sizes:
            started = time.perf_counter()
            with AnyDataset.from_store(root) as dataset:
                metadata = dataset.metadata
                open_ms = (time.perf_counter() - started) * 1000
                timings = []
                for _repeat in range(2):
                    output = []
                    started = time.perf_counter()
                    for start in range(0, reads, batch_size):
                        output.extend(
                            metadata.read_many(indexes[start : start + batch_size])[
                                key
                            ].values.tolist()
                        )
                    timings.append((time.perf_counter() - started) * 1000)
                    np.testing.assert_array_equal(output, expected)
            measurements.append(
                {
                    "batch_size": batch_size,
                    "open_ms": open_ms,
                    "initial_ms": timings[0],
                    "warm_ms": timings[1],
                }
            )
        block_count = len(list((root / "metadata").glob("*/metadata.bin")))
    return {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "samples": samples,
        "reads": reads,
        "block_capacity": 1024,
        "blocks": block_count,
        "open_block_limit": 4,
        "write_seconds": write_seconds,
        "measurements": measurements,
        "scope": "local synthetic text payloads; static store publication; OS cache not evicted",
    }


def benchmark_variable(
    samples: int, reads: int, batch_sizes: list[int]
) -> dict[str, object]:
    """Mixed-schema column gathers; payload and generation costs are excluded."""
    from anydataset.store._metadata import MetadataCatalog, MetadataCatalogWriter
    from anydataset.store._metadata_capture import columns

    number = (Role.DEFAULT, Modality.TEXT, TextView.TEXT, "length")
    pairs = (Role.DEFAULT, Modality.TEXT, TextView.TEXT, "hotwords")
    fields = (Field(number), Field(pairs, dtype="utf8", shape=(None, 2)))
    indexes = np.random.default_rng(20260921).integers(0, samples, size=reads)
    results = []
    with TemporaryDirectory(prefix="anydataset-variable-") as temporary:
        root = Path(temporary)
        writer = MetadataCatalogWriter(root / "metadata", fields, capacity=1024)
        started = time.perf_counter()
        try:
            for offset in range(0, samples, 512):
                writer.write(
                    columns(
                        fields,
                        [
                            {
                                number: i,
                                pairs: tuple(
                                    (f"术语-{j}", f"term-{j}") for j in range(i % 5)
                                ),
                            }
                            for i in range(offset, min(samples, offset + 512))
                        ],
                    )
                )
                writer.commit()
            writer.seal()
        finally:
            writer.close()
        write_seconds = time.perf_counter() - started
        for key in (number, pairs):
            for batch_size in batch_sizes:
                reader = MetadataCatalog(root / "metadata")
                try:
                    timings = []
                    for _ in range(2):
                        result = []
                        started = time.perf_counter()
                        for offset in range(0, reads, batch_size):
                            result.extend(
                                reader.read_many(
                                    indexes[offset : offset + batch_size], fields=(key,)
                                )[key].values.tolist()
                            )
                        timings.append((time.perf_counter() - started) * 1000)
                        expected = (
                            indexes.tolist()
                            if key == number
                            else [
                                tuple(
                                    (f"术语-{j}", f"term-{j}")
                                    for j in range(int(i) % 5)
                                )
                                for i in indexes
                            ]
                        )
                        assert result == expected
                    results.append(
                        {
                            "field": key[-1],
                            "batch_size": batch_size,
                            "initial_ms": timings[0],
                            "warm_ms": timings[1],
                        }
                    )
                finally:
                    reader.close()
        storage_bytes = sum(
            path.stat().st_size for path in root.rglob("*") if path.is_file()
        )
    return {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "samples": samples,
        "reads": reads,
        "block_capacity": 1024,
        "commit_samples": 512,
        "write_seconds": write_seconds,
        "storage_bytes": storage_bytes,
        "measurements": results,
        "scope": "local synthetic numeric and UTF-8 pair lists, warm OS cache; no payload I/O",
    }


if __name__ == "__main__":
    main()
