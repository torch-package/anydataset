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
_EXACT: ContextVar[bool] = ContextVar(
    "anydataset_exact_write_permissions",
    default=False,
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
    *,
    exact: bool = False,
) -> Iterator[None]:
    if type(exact) is not bool:
        raise TypeError("exact must be a boolean.")
    token = _ACTIVE.set(validate_permissions(permissions))
    # Keep an exact policy active through helpers that establish their own
    # ordinary permission context (for example, a catalog writer calling a
    # lock helper). The outer policy is restored on exit.
    exact_token = _EXACT.set(_EXACT.get() or exact)
    try:
        yield
    finally:
        _EXACT.reset(exact_token)
        _ACTIVE.reset(token)


def active_permissions() -> WritePermissions | None:
    return _ACTIVE.get()


def exact_permissions_active() -> bool:
    """Return whether newly created paths must bypass the process umask."""

    return _EXACT.get()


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
    else:
        if permissions is not None and exact_permissions_active():
            os.chmod(target, permissions.directory)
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
    permissions = active_permissions()
    if permissions is None or not exact_permissions_active():
        target.touch(mode=file_mode())
        return target
    try:
        fd = os.open(
            target,
            os.O_CREAT
            | os.O_EXCL
            | os.O_WRONLY
            | os.O_APPEND
            | getattr(os, "O_CLOEXEC", 0),
            file_mode(),
        )
    except FileExistsError:
        os.utime(target, None)
        return target
    try:
        os.fchmod(fd, permissions.file)
    except BaseException:
        os.close(fd)
        raise
    os.close(fd)
    os.utime(target, None)
    return target


def create_file_descriptor(
    path: str | Path,
    *,
    default_mode: int = 0o666,
) -> int:
    target = Path(path)
    fd = os.open(
        target,
        os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_CLOEXEC", 0),
        file_mode(default_mode),
    )
    permissions = active_permissions()
    if permissions is not None and exact_permissions_active():
        try:
            os.fchmod(fd, permissions.file)
        except BaseException:
            os.close(fd)
            raise
    return fd


def open_file_descriptor(
    path: str | Path,
    *,
    default_mode: int = 0o666,
) -> int:
    fd, _created = _open_or_create_descriptor(Path(path), default_mode=default_mode)
    return fd


def _open_or_create_descriptor(
    path: Path,
    *,
    default_mode: int,
) -> tuple[int, bool]:
    """Open a file and report whether this call created its inode."""

    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
    permissions = active_permissions()
    mode = file_mode(default_mode)
    if permissions is None or not exact_permissions_active():
        return os.open(path, flags, mode), False
    try:
        fd = os.open(path, flags | os.O_EXCL, mode)
    except FileExistsError:
        return os.open(path, flags, mode), False
    try:
        os.fchmod(fd, permissions.file)
    except BaseException:
        os.close(fd)
        raise
    return fd, True


def permissions_value(
    permissions: WritePermissions | None,
) -> dict[str, int] | None:
    validated = validate_permissions(permissions)
    return None if validated is None else validated.to_dict()
