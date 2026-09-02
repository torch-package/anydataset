"""Process-local selection of POSIX modes for anydataset-created paths."""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Iterator

from ..permissions import WritePermissions


_ACTIVE: ContextVar[WritePermissions | None] = ContextVar(
    "anydataset_write_permissions",
    default=None,
)


def validate_permissions(
    permissions: WritePermissions | None,
) -> WritePermissions | None:
    if permissions is not None and not isinstance(permissions, WritePermissions):
        raise TypeError("permissions must be WritePermissions or None.")
    return permissions


@contextmanager
def use_permissions(
    permissions: WritePermissions | None,
) -> Iterator[None]:
    token = _ACTIVE.set(validate_permissions(permissions))
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def active_permissions() -> WritePermissions | None:
    return _ACTIVE.get()


def file_mode(default: int = 0o666) -> int:
    permissions = active_permissions()
    return default if permissions is None else permissions.file


def make_directory(
    path: str | Path,
    *,
    parents: bool = False,
    exist_ok: bool = False,
) -> Path:
    target = Path(path)
    permissions = active_permissions()
    mode = 0o777 if permissions is None else permissions.directory
    try:
        target.mkdir(mode=mode)
    except FileNotFoundError:
        if not parents or target.parent == target:
            raise
        make_directory(target.parent, parents=True, exist_ok=True)
        return make_directory(target, exist_ok=exist_ok)
    except FileExistsError:
        if not exist_ok or not target.is_dir():
            raise
    return target


def create_file(path: str | Path, data: str = "") -> Path:
    target = Path(path)
    make_directory(target.parent, parents=True, exist_ok=True)
    fd = create_file_descriptor(target)
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        file.write(data)
    return target


def touch(path: str | Path) -> Path:
    target = Path(path)
    make_directory(target.parent, parents=True, exist_ok=True)
    target.touch(mode=file_mode())
    return target


def create_file_descriptor(
    path: str | Path,
    *,
    default_mode: int = 0o666,
) -> int:
    target = Path(path)
    return os.open(
        target,
        os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_CLOEXEC", 0),
        file_mode(default_mode),
    )


def open_file_descriptor(
    path: str | Path,
    *,
    default_mode: int = 0o666,
) -> int:
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
    return os.open(Path(path), flags, file_mode(default_mode))


def permissions_value(
    permissions: WritePermissions | None,
) -> dict[str, int] | None:
    validated = validate_permissions(permissions)
    return None if validated is None else validated.to_dict()
