"""Probe one pinned YODAS archive through leased scratch, not a training import.

The output retains only a small decoded-length/identity audit. Raw input and
Arrow caches are reclaimed before publication. Repeat rounds deliberately
redownload the same archive to measure the no-cross-slot-cache tradeoff.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import math
import os
import struct
import subprocess
import tarfile
import time
import wave
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

from anydataset.presets import YODAS
from anydataset.types import AudioItem, AudioMeta, Modality, Role
from anydataset.virtual_disk import VirtualDisk
from anydataset._io.waits import WaitSampler


def inspect_wav(payload: bytes) -> dict[str, Any]:
    """Diagnostic only: compare container and decoders; never repair payload."""
    report: dict[str, Any] = {
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    if payload[:4] == b"RIFF" and payload[8:12] == b"WAVE":
        report["riff_declared_bytes"] = struct.unpack_from("<I", payload, 4)[0] + 8
        chunks = []
        offset = 12
        while offset + 8 <= len(payload):
            size = struct.unpack_from("<I", payload, offset + 4)[0]
            chunks.append(
                {
                    "id": payload[offset : offset + 4].decode(
                        "ascii", errors="replace"
                    ),
                    "declared_bytes": size,
                    "available_bytes": min(size, len(payload) - offset - 8),
                }
            )
            offset += 8 + size + size % 2
        report["riff_chunks"] = chunks
    try:
        with wave.open(io.BytesIO(payload)) as source:
            block = source.getnchannels() * source.getsampwidth()
            decoded = source.readframes(source.getnframes())
            report["wave"] = {
                "rate": source.getframerate(),
                "channels": source.getnchannels(),
                "sample_width": source.getsampwidth(),
                "declared_frames": source.getnframes(),
                "actual_frames": len(decoded) // block,
                "partial_frame_bytes": len(decoded) % block,
            }
    except (wave.Error, EOFError) as error:
        report["wave"] = {"error": f"{type(error).__name__}: {error}"}
    try:
        # TorchCodec documents this public import; its current export typing
        # does not declare the re-export explicitly.
        from torchcodec.decoders import AudioDecoder  # pyright: ignore[reportPrivateImportUsage]

        samples = AudioDecoder(payload).get_all_samples()
        report["torchcodec"] = {
            "frames": samples.data.shape[-1],
            "channels": samples.data.shape[0],
            "rate": samples.sample_rate,
        }
    except (ImportError, RuntimeError, ValueError) as error:
        report["torchcodec"] = {"error": f"{type(error).__name__}: {error}"}
    try:
        # Single-channel fixed-rate output bounds diagnostic output and supplies
        # an independent nonempty-frame check, not a normalization policy.
        result = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-v",
                "error",
                "-threads",
                "1",
                "-i",
                "pipe:0",
                "-t",
                "10",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "f32le",
                "pipe:1",
            ],
            input=payload,
            capture_output=True,
            timeout=15,
            check=False,
        )
        report["ffmpeg"] = {
            "returncode": result.returncode,
            "frames_16khz_mono": len(result.stdout) // 4,
            "maximum_seconds": 10,
            "stderr": result.stderr.decode(errors="replace")[-2000:],
        }
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        report["ffmpeg"] = {"error": f"{type(error).__name__}: {error}"}
    return report


def inspect_archive(path: Path) -> None:
    """Inspect this small experiment's leased raw input, never extract it."""
    count = total = 0
    with tarfile.open(path) as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".wav"):
                continue
            count += 1
            total += member.size
            if count > 64 or member.size > 4 * 1024**2 or total > 16 * 1024**2:
                raise ValueError("WAV diagnostic limit exceeded")
            stream = archive.extractfile(member)
            assert stream is not None
            with stream:
                payload = stream.read(member.size + 1)
            if len(payload) != member.size:
                raise ValueError("tar member size mismatch")
            print(
                json.dumps(
                    {"wav_diagnostic": member.name, **inspect_wav(payload)},
                    sort_keys=True,
                ),
                flush=True,
            )
    if count == 0:
        raise ValueError("WAV diagnostic found no WAV members")


def run(
    root: Path,
    *,
    archive: str,
    revision: str,
    rounds: int,
    slot_bytes: int,
    inspect_wavs: bool = False,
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
                if inspect_wavs:
                    # Deliberately inspect this experiment's source scratch, not
                    # a public archive-discovery API or a production data path.
                    archives = list((stage.path / ".sources").rglob("*.tar.gz"))
                    if len(archives) != 1:
                        raise ValueError("diagnostic expects exactly one raw archive")
                    inspect_archive(archives[0])
                inspected = time.perf_counter()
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
                "diagnostic_seconds": inspected - prepared,
                "decode_seconds": decoded - inspected,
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
    parser.add_argument("--observe-waits", action="store_true")
    parser.add_argument("--slot-bytes", type=int, default=64 * 1024**2)
    parser.add_argument(
        "--inspect-wavs",
        action="store_true",
        help="bounded container/decoder diagnostic; not a performance run",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    options = vars(args)
    sampler = WaitSampler() if options.pop("observe_waits") else None
    with sampler if sampler is not None else nullcontext():
        report = run(**options)
    if sampler is not None:
        report["wait_observation"] = sampler.report()
    print(json.dumps({"completed": True, **report}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
