"""Compare ordered/shuffled planning for contiguous and legacy strided stores."""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections import Counter
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from anydataset.store import DatasetWriter, pack_store
from anydataset.dataset.batching import _BatchSampler
from anydataset.store.part.commit import commit_store_parts
from anydataset.store.part.writer import DatasetPartWriter
from anydataset.store.reader import read_store_dataset
from anydataset.types.item import Modality, Role, Sample, TextItem, TextView


def samples(count: int) -> list[Sample]:
    return [
        {(Role.DEFAULT, Modality.TEXT): TextItem(views={TextView.TEXT: str(i)})}
        for i in range(count)
    ]


def benchmark(count: int, block: int, writers: int, readers: int) -> dict[str, Any]:
    results = []
    with TemporaryDirectory(prefix="anydataset-layout-") as temporary:
        root = Path(temporary)
        source = samples(count)
        for variant in ("serial", "parallel", "strided_reference", "packed"):
            print(f"Measuring {variant}", flush=True)
            output = root / variant
            started = time.perf_counter()
            if variant == "strided_reference":
                for rank in range(writers):
                    DatasetPartWriter(
                        root / "parts" / str(rank),
                        dataset_id="benchmark",
                        shard_id=rank,
                        num_shards=writers,
                        max_shard_samples=block,
                    ).write((i, source[i]) for i in range(rank, count, writers))
                commit_store_parts(output, root / "parts", dataset_id="benchmark")
            elif variant == "packed":
                pack_store(root / "strided_reference", output, max_shard_samples=block)
            else:
                writer = DatasetWriter(
                    output,
                    dataset_id="benchmark",
                    max_shard_samples=block,
                    num_shards=writers if variant == "parallel" else 1,
                    num_workers=readers if variant == "parallel" else 0,
                )
                writer.write(dataset_factory=partial(samples, count))
            write_seconds = time.perf_counter() - started
            with read_store_dataset(output) as dataset:
                for shuffle in (False, True):
                    loader = (
                        dataset.loading()
                        .batching(
                            batch_size=32,
                            max_batch_samples=32,
                            planning_window=128,
                            shuffle=shuffle,
                            ordered=True,
                            seed=7,
                        )
                        .build()
                    )
                    started = time.perf_counter()
                    sampler = loader.batch_sampler
                    assert isinstance(sampler, _BatchSampler)
                    try:
                        batches = list(sampler)
                    finally:
                        sampler.close()
                    seconds = time.perf_counter() - started
                    indexes = [i for batch in batches for i in batch]
                    assert sorted(indexes) == list(range(count))
                    if not shuffle:
                        assert indexes == list(range(count))
                    results.append(
                        {
                            "variant": variant,
                            "shuffle": shuffle,
                            "write_seconds": write_seconds,
                            "planning_seconds": seconds,
                            "batches": len(batches),
                            "batch_sizes": dict(Counter(map(len, batches))),
                        }
                    )
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "samples": count,
        "block_samples": block,
        "writers": writers,
        "reader_workers_per_writer": readers,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--block-samples", type=int, default=1024)
    parser.add_argument("--writers", type=int, default=2)
    parser.add_argument("--readers", type=int, default=0)
    args = parser.parse_args()
    if min(args.samples, args.block_samples, args.writers) <= 0 or args.readers < 0:
        parser.error("samples, block-samples, writers must be positive; readers >= 0")
    print(
        json.dumps(
            benchmark(args.samples, args.block_samples, args.writers, args.readers),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
