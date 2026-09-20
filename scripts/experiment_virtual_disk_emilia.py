"""Exercise a three-by-one-GiB ring with a bounded Emilia-shaped stream.

There are exactly three reserved logical slots: two one-GiB rotating payload
slots and one fixed one-GiB metadata slot. Five one-GiB chunks are streamed
through the two payload slots, so the run exercises more data than the ring can
hold at once without allocating five GiB physically. Rows use the official
Emilia ``mp3``/``json`` shape and are parsed through ``Emilia().streaming()``'s
canonical parser. Replace ``_write_chunk`` with an HF downloader for a network
trial.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any

from anydataset.presets import Emilia
import numpy as np
from anydataset.dataset.metadata import Field, Column
from anydataset.store._metadata import MetadataCatalog, MetadataCatalogWriter
from anydataset.types.item import Role, Modality, AudioView
from anydataset.virtual_disk import VirtualDisk


CHUNKS = 5
SLOT_BYTES = 1024**3
ROWS_PER_CHUNK = 8
PAD_BYTES = SLOT_BYTES - 4096


def _row(chunk: int, index: int) -> dict[str, Any]:
    sample_id = f"EN_B00020_S{chunk:02d}_W{index:06d}"
    return {
        "__key__": sample_id,
        "__url__": f"Emilia/EN/EN-B000{20 + chunk:03d}.tar",
        "mp3": {
            "path": f"{sample_id}.mp3",
            "array": [0.0, 0.25],
            "sampling_rate": 24_000,
        },
        "json": {
            "id": sample_id,
            "wav": f"{sample_id}.mp3",
            "text": "The railroad is not finished yet.",
            "duration": 6.264,
            "speaker": f"EN_B000{20 + chunk}_S{chunk:02d}",
            "language": "EN",
        },
    }


def _write_chunk(path: Path, chunk: int) -> None:
    rows = path / "rows.jsonl"
    with rows.open("w", encoding="utf-8") as handle:
        for index in range(ROWS_PER_CHUNK):
            handle.write(json.dumps(_row(chunk, index), ensure_ascii=False) + "\n")
    # Apparent size is quota-accounted while sparse allocation keeps this
    # reproducible on a development volume with less than 3 GiB available.
    with (path / "payload.pad").open("wb") as handle:
        handle.truncate(PAD_BYTES)


def _read_rows(path: Path, parse: Any) -> list[str]:
    ids: list[str] = []
    with (path / "rows.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            sample = parse(row)
            del sample
            ids.append(row["json"]["id"])
    return ids


def _bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def run(root: Path) -> dict[str, Any]:
    dataset = Emilia(language="en", subset="emilia").streaming()
    disk = VirtualDisk(root, slot_bytes=SLOT_BYTES, metadata_bytes=SLOT_BYTES)
    if disk.slot_bytes != SLOT_BYTES or disk.metadata_bytes != SLOT_BYTES:
        raise AssertionError("the experiment must reserve three one-GiB slots")
    duration = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM, "duration_seconds")
    metadata_root = disk.metadata_path / "sample-facts"
    metadata_writer = MetadataCatalogWriter(
        metadata_root,
        (Field(duration, dtype="float64", unit="seconds"),),
        capacity=ROWS_PER_CHUNK * 2,
    )
    seen: list[str] = []
    peak_payload_bytes = 0
    peak_payload_dirs = 0
    started = time.perf_counter()

    disk.stage_chunk("emilia-000", lambda path: _write_chunk(path, 0))
    disk.rotate()
    next_prefetch = None
    for chunk in range(CHUNKS):
        with disk.acquire_active() as active:
            ids = _read_rows(active.path, dataset.parse_fn)
            seen.extend(ids)
            metadata_writer.write(
                {duration: Column(np.full(len(ids), 6.264, dtype=np.float64))}
            )
            metadata_writer.commit()
            if chunk + 1 < CHUNKS:
                next_prefetch = disk.prefetch_async(
                    f"emilia-{chunk + 1:03d}",
                    lambda path, next_chunk=chunk + 1: _write_chunk(path, next_chunk),
                )
        if chunk + 1 < CHUNKS:
            assert next_prefetch is not None
            next_prefetch.result(timeout=30)
            disk.rotate()

        status = disk.status()
        payload_bytes = sum(
            _bytes(directory)
            for directory in (status.active_path, status.prefetch_path)
            if directory.exists()
        )
        peak_payload_bytes = max(peak_payload_bytes, payload_bytes)
        data_dirs = sum(
            directory.exists()
            for directory in (
                root / "slot-0" / "data",
                root / "slot-1" / "data",
            )
        )
        peak_payload_dirs = max(peak_payload_dirs, data_dirs)

    probes = seen[:: max(1, len(seen) // 7)]
    lookup_started = time.perf_counter_ns()
    metadata_writer.seal()
    metadata_writer.close()
    metadata = MetadataCatalog(metadata_root)
    random_facts = dict(
        zip(
            probes,
            metadata.read_many([seen.index(sample_id) for sample_id in probes])[
                duration
            ].values.tolist(),
            strict=True,
        )
    )
    metadata.close()
    lookup_us = (time.perf_counter_ns() - lookup_started) / max(1, len(probes)) / 1e3
    slot_directories = tuple(sorted(root.glob("slot-*")))
    result = {
        "chunks": CHUNKS,
        "rows": len(seen),
        "streamed_logical_bytes": CHUNKS * SLOT_BYTES,
        "reserved_logical_bytes": 3 * SLOT_BYTES,
        "slot_bytes": SLOT_BYTES,
        "metadata_bytes": disk.metadata_bytes,
        "slot_count": len(slot_directories),
        "peak_two_data_slot_bytes": peak_payload_bytes,
        "peak_data_payload_directories": peak_payload_dirs,
        "total_slot_directories": len(slot_directories),
        "metadata_slot_fixed": disk.status().metadata_path.parent.name == "slot-2",
        "all_metadata_probes_hit": all(
            value is not None for value in random_facts.values()
        ),
        "metadata_lookup_us_per_id": round(lookup_us, 2),
        "metadata_probes": random_facts,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    disk.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args()
    if args.root is None:
        with tempfile.TemporaryDirectory(prefix="anydataset-vdisk-") as value:
            print(json.dumps(run(Path(value)), sort_keys=True))
    else:
        args.root.mkdir(parents=True, exist_ok=True)
        print(json.dumps(run(args.root), sort_keys=True))


if __name__ == "__main__":
    main()
