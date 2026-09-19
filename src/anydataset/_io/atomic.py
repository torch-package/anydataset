from __future__ import annotations

import errno
import os
import shutil
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from .files import fsync_directory
from .permissions import make_directory
from .timing import measure

ValueT = TypeVar("ValueT")
_CLEANUP_ATTEMPTS = 5
_CLEANUP_RETRY_DELAY_SECONDS = 0.2
_CLEANUP_RETRY_ERRNOS = {errno.ENOTEMPTY, errno.EBUSY}
if hasattr(errno, "ESTALE"):
    _CLEANUP_RETRY_ERRNOS.add(errno.ESTALE)


def replace_dir(target: str | Path, write: Callable[[Path], ValueT]) -> Path:
    with measure("staging_open"):
        target = Path(target)
        validate_empty_target(target)
        tmp = tmp_dir(target)
        make_directory(tmp, parents=True)
    try:
        write(tmp)
        with measure("publish"):
            with measure("rename"):
                os.replace(tmp, target)
            with measure("directory_fsync"):
                fsync_directory(target.parent)
        return target
    except BaseException:
        with measure("abort_cleanup"):
            cleanup_dir(tmp)
        raise


def validate_empty_target(path: Path) -> None:
    if path.exists():
        if not path.is_dir():
            raise ValueError(f"Target path exists and is not a directory: {path}")
        if any(path.iterdir()):
            raise ValueError(f"Target directory must be empty: {path}")
    make_directory(path.parent, parents=True, exist_ok=True)


def tmp_dir(path: Path) -> Path:
    return path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"


def cleanup_dir(path: Path) -> None:
    last_error: OSError | None = None
    for attempt in range(_CLEANUP_ATTEMPTS):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except OSError as exc:
            if exc.errno not in _CLEANUP_RETRY_ERRNOS:
                raise
            last_error = exc
            if attempt + 1 < _CLEANUP_ATTEMPTS:
                time.sleep(_CLEANUP_RETRY_DELAY_SECONDS)
    if last_error is not None:
        raise last_error
