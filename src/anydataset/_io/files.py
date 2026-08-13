"""Atomic file replacement and stable file identity helpers."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from .permissions import create_file_descriptor, make_directory

StatFingerprint = tuple[int, int, int, int, int]
PortableStatFingerprint = tuple[int, int]


def atomic_write_bytes(
    path: str | Path,
    data: bytes,
    *,
    durable: bool = True,
    file_mode: int = 0o666,
) -> None:
    _validate_file_mode(file_mode)
    target = Path(path)
    make_directory(target.parent, parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{uuid.uuid4().hex}.tmp"
    created = False
    try:
        fd = create_file_descriptor(tmp, default_mode=file_mode)
        created = True
        with os.fdopen(fd, "wb") as file:
            file.write(data)
            if durable:
                file.flush()
                os.fsync(file.fileno())
        os.replace(tmp, target)
        if durable:
            fsync_directory(target.parent)
    except Exception:
        if created and tmp.exists():
            tmp.unlink()
        raise


def atomic_write_text(
    path: str | Path,
    text: str,
    *,
    file_mode: int = 0o666,
) -> None:
    atomic_write_bytes(path, text.encode("utf-8"), file_mode=file_mode)


def _validate_file_mode(value: int) -> None:
    if type(value) is not int:
        raise TypeError("file_mode must be an integer.")
    if value < 0 or value > 0o7777:
        raise ValueError("file_mode must be between 0 and 0o7777.")


def stat_fingerprint(stat: os.stat_result) -> StatFingerprint:
    return (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )


def portable_stat_fingerprint(stat: os.stat_result) -> PortableStatFingerprint:
    """Identity for disposable sidecars that survives metadata-preserving copies."""

    return stat.st_size, stat.st_mtime_ns


def fsync_directory(path: str | Path) -> None:
    flags = getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(path, os.O_RDONLY | flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        return
    finally:
        os.close(fd)
