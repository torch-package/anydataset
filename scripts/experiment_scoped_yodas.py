"""Probe one pinned YODAS archive through leased scratch, not a training import.

The output retains only a small decoded-length/identity audit. Raw input and
Arrow caches are reclaimed before publication. Repeat rounds deliberately
redownload the same archive to measure the no-cross-slot-cache tradeoff.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any

import torch

from anydataset.presets import YODAS
from anydataset.types import AudioItem, AudioMeta, Modality, Role
from anydataset.virtual_disk import VirtualDisk


def run(
    root: Path, *, archive: str, revision: str, rounds: int, slot_bytes: int
) -> dict[str, Any]:
    if rounds <= 0:
        raise ValueError("rounds must be positive")
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("probe requires a fresh empty output directory")
    results: list[dict[str, Any]] = []
    expected: dict[str, Any] | None = None
    with VirtualDisk(root, slot_bytes=slot_bytes) as disk:
        for index in range(rounds):
            started = time.perf_counter()
            with disk.staging(f"round-{index}") as stage:
                dataset = stage.prepare(YODAS(archive=archive, revision=revision))
                prepared = time.perf_counter()
                durations: list[float] = []
                keys: list[str] = []
                digest = hashlib.sha256()
                for row in dataset:
                    item = row[Role.DEFAULT, Modality.AUDIO]
                    if not isinstance(item, AudioItem):
                        raise TypeError("expected canonical audio")
                    waveform, rate = item.waveform()
                    labels = item.meta[AudioMeta.LABELS]
                    key = str(labels["yodas_key"])
                    if (
                        labels["yodas_archive"]
                        != f"data/{archive.split('/')[0]}/audio/{archive.split('/')[1]}.tar.gz"
                    ):
                        raise ValueError("source archive label drift")
                    keys.append(key)
                    durations.append(waveform.shape[-1] / rate)
                    digest.update(
                        torch.as_tensor(waveform).contiguous().numpy().tobytes()
                    )
                if len(keys) != len(set(keys)):
                    raise ValueError("duplicate member keys")
                audit = {
                    "spec_id": dataset.spec.id,
                    "member_keys": keys,
                    "measured_durations": durations,
                    "waveform_sha256": digest.hexdigest(),
                }
                if expected is not None and audit != expected:
                    raise ValueError(
                        "repeated archive changed decoded identity or content"
                    )
                expected = audit
                decoded = time.perf_counter()
                with (stage.path / "audit.json").open("x") as output:
                    output.write(json.dumps(audit, sort_keys=True) + "\n")
                    output.flush()
                    os.fsync(output.fileno())
            finished = time.perf_counter()
            status = disk.rotate()
            if (status.active_path / ".sources").exists():
                raise RuntimeError("source scratch survived publication")
            result = {
                "round": index,
                "rows": len(keys),
                "measured_seconds": math.fsum(durations),
                "measured_hours": math.fsum(durations) / 3600,
                "prepare_seconds": prepared - started,
                "decode_seconds": decoded - prepared,
                "publish_cleanup_seconds": finished - decoded,
                "total_seconds": finished - started,
                "peak_observed_bytes": stage.peak_observed_bytes,
                "spec_id": dataset.spec.id,
                "waveform_sha256": digest.hexdigest(),
            }
            results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)
    return {"archive": archive, "revision": revision, "rounds": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--slot-bytes", type=int, default=64 * 1024**2)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    report = run(**vars(args))
    print(json.dumps({"completed": True, **report}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
