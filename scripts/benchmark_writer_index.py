"""Matched synchronous writer probe; reference override is diagnostic-only."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import resource
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

from anydataset import AnyDataset
from anydataset._io.waits import WaitSampler
from anydataset.store import DatasetWriter
from anydataset.store.part import viewwriter
from anydataset.store.payload.archive import write_payload_index


def artifact_hashes(root: Path) -> dict[str, str]:
    result = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        digest = hashlib.sha256()
        if path.suffix == ".json":
            value = json.loads(path.read_text())
            # Filesystem stat identity differs between fresh output stores.
            for field in (
                "fingerprint",
                "portable_fingerprint",
                "fingerprints",
                "portable_fingerprints",
            ):
                value.pop(field, None)
            digest.update(json.dumps(value, sort_keys=True).encode())
        else:
            with path.open("rb") as source:
                for block in iter(lambda: source.read(2**20), b""):
                    digest.update(block)
        result[str(path.relative_to(root))] = digest.hexdigest()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--reference-scan", action="store_true")
    parser.add_argument("--observe-waits", action="store_true")
    args = parser.parse_args()
    if args.output_root.exists():
        raise FileExistsError(args.output_root)
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO)

    def scan(root, view, shard, *, written_members=None):
        return write_payload_index(root, view, shard)

    override = (
        patch.object(viewwriter, "write_payload_index", side_effect=scan)
        if args.reference_scan
        else nullcontext()
    )
    with AnyDataset.from_store(args.input_root) as source, override:
        sampler = WaitSampler() if args.observe_waits else None
        with sampler if sampler is not None else nullcontext():
            cpu_started = resource.getrusage(resource.RUSAGE_SELF)
            started = time.perf_counter()
            DatasetWriter(
                args.output_root,
                dataset_id="writer-index-benchmark",
                max_shard_samples=100_000,
                max_shard_bytes=2**30,
            ).write(source, profile=True)
            elapsed = time.perf_counter() - started
            cpu_ended = resource.getrusage(resource.RUSAGE_SELF)
        rows = len(source)
    # Equality audit is deliberately outside the measured writer wall time.
    print(
        json.dumps(
            {
                "mode": "scan" if args.reference_scan else "recorded",
                "rows": rows,
                "seconds": elapsed,
                "cpu_user_seconds": cpu_ended.ru_utime - cpu_started.ru_utime,
                "cpu_system_seconds": cpu_ended.ru_stime - cpu_started.ru_stime,
                "wait_observation": sampler.report() if sampler is not None else None,
                "artifacts": artifact_hashes(args.output_root),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
