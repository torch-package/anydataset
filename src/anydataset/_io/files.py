"""Atomic file replacement and stable file identity helpers."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from .permissions import create_file_descriptor, make_directory
from .timing import measure

StatFingerprint = tuple[int, int, int, int, int]
PortableStatFingerprint = tuple[int, int]


def atomic_write_bytes(
    path: str | Path,
    data: bytes,
    *,
    durable: bool = True,
    default_mode: int = 0o600,
) -> None:
    target = Path(path)
    make_directory(target.parent, parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{uuid.uuid4().hex}.tmp"
    created = False
    try:
        with measure("atomic_open"):
            fd = create_file_descriptor(tmp, default_mode=default_mode)
        created = True
        with os.fdopen(fd, "wb") as file:
            with measure("atomic_write"):
                file.write(data)
            if durable:
                with measure("file_fsync"):
                    file.flush()
                    os.fsync(file.fileno())
        with measure("atomic_rename"):
            os.replace(tmp, target)
        if durable:
            with measure("directory_fsync"):
                fsync_directory(target.parent)
    except Exception:
        if created and tmp.exists():
            tmp.unlink()
        raise


def atomic_write_text(
    path: str | Path,
    text: str,
    *,
    default_mode: int = 0o600,
) -> None:
    atomic_write_bytes(path, text.encode("utf-8"), default_mode=default_mode)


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
