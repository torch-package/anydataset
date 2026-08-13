from __future__ import annotations

import fcntl
import hashlib
import os
import shutil
import threading
from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import Any

from ..._io.permissions import (
    make_directory,
    open_file_descriptor,
    use_permissions,
    validate_permissions,
)
from ..._io.files import stat_fingerprint
from ...cache import anydataset_home
from ...permissions import WritePermissions
from ...types.item import Modality, Role, View
from .._pickle_state import decode_pickle_state, validate_pickle_fields
from ..manifest.schema import ViewManifestEntry
from ..paths import view_shard_path

_STORE_FILES_LEASE_PICKLE_VERSION = 2
_STORE_FILES_LEASE_PICKLE_FIELDS = frozenset(
    {"root", "active", "cache_permissions"}
)
_STORE_FILES_LEASE_PICKLE_V1_FIELDS = _STORE_FILES_LEASE_PICKLE_FIELDS - {
    "cache_permissions"
}
_STORE_FILES_LEASE_LEGACY_PICKLE_FIELDS = frozenset(
    {"root", "cache_path", "lock_path", "active"}
)
_LEASES: dict[tuple[int, str], int] = {}
_LEASES_LOCK = threading.Lock()


class StoreFilesInUseError(RuntimeError):
    pass


class StoreFilesLease:
    def __init__(
        self,
        root: str | Path,
        *,
        cache_permissions: WritePermissions | None = None,
    ) -> None:
        self.root: Path = Path(root).expanduser().resolve()
        self.cache_permissions = validate_permissions(cache_permissions)
        self.cache_path: Path = files_dir(self.root)
        self.lock_path: Path = lease_path(self.root)
        self._fd: int | None = None
        self._pid: int = os.getpid()
        self._acquire()

    @property
    def active(self) -> bool:
        return self._fd is not None

    def close(self) -> None:
        if self._fd is None:
            return
        self._reset_after_fork()
        fd = self._fd
        self._fd = None
        _unregister(self.lock_path)
        os.close(fd)

    def __enter__(self) -> StoreFilesLease:
        if self._fd is None:
            raise RuntimeError("Store files lease is closed.")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __getstate__(self) -> dict[str, Any]:
        return {
            "pickle_schema_version": _STORE_FILES_LEASE_PICKLE_VERSION,
            "root": self.root,
            "active": self.active,
            "cache_permissions": self.cache_permissions,
        }

    def __setstate__(self, state: object) -> None:
        version, values = _store_files_lease_pickle_state(state)
        if version == 0:
            values = _migrate_store_files_lease_pickle_v0(values)
        elif version == 1:
            validate_pickle_fields(
                values,
                kind="StoreFilesLease",
                required=_STORE_FILES_LEASE_PICKLE_V1_FIELDS,
            )
            values["cache_permissions"] = None
        else:
            validate_pickle_fields(
                values,
                kind="StoreFilesLease",
                required=_STORE_FILES_LEASE_PICKLE_FIELDS,
            )
        root, active, permissions = _validated_store_files_lease_pickle_state(values)
        self.root = root
        self.cache_permissions = permissions
        self.cache_path = files_dir(root)
        self.lock_path = lease_path(root)
        self._fd = None
        self._pid = os.getpid()
        if active:
            self._acquire()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _acquire(self) -> None:
        path = self.lock_path
        fd = _open_lock(path, self.cache_permissions)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH)
        except Exception:
            os.close(fd)
            raise
        self._fd = fd
        self._pid = os.getpid()
        _register(path)

    def _reset_after_fork(self) -> None:
        if self._fd is None or self._pid == os.getpid():
            return
        inherited = self._fd
        self._fd = None
        self._acquire()
        os.close(inherited)


def _migrate_store_files_lease_pickle_v0(
    state: dict[str, Any],
) -> dict[str, Any]:
    validate_pickle_fields(
        state,
        kind="StoreFilesLease",
        required=_STORE_FILES_LEASE_LEGACY_PICKLE_FIELDS,
    )
    root, active, _permissions = _validated_store_files_lease_pickle_state(
        {**state, "cache_permissions": None}
    )
    for name, expected in (
        ("cache_path", files_dir(root)),
        ("lock_path", lease_path(root)),
    ):
        value = state[name]
        if not isinstance(value, Path):
            raise TypeError(
                f"StoreFilesLease legacy pickle field {name!r} must be a Path."
            )
        if value != expected:
            raise ValueError(
                f"StoreFilesLease legacy pickle {name} must match root."
            )
    return {"root": root, "active": active, "cache_permissions": None}


def _validated_store_files_lease_pickle_state(
    state: Mapping[str, Any],
) -> tuple[Path, bool, WritePermissions | None]:
    root = state["root"]
    if not isinstance(root, Path):
        raise TypeError("StoreFilesLease pickle field 'root' must be a Path.")
    active = state["active"]
    if type(active) is not bool:
        raise TypeError("StoreFilesLease pickle field 'active' must be a boolean.")
    permissions = validate_permissions(state["cache_permissions"])
    return root.expanduser().resolve(), active, permissions


def _store_files_lease_pickle_state(
    state: object,
) -> tuple[int, dict[str, Any]]:
    if (
        isinstance(state, dict)
        and type(state.get("pickle_schema_version")) is int
        and state.get("pickle_schema_version") == 1
    ):
        values = dict(state)
        values.pop("pickle_schema_version")
        return 1, values
    legacy, values = decode_pickle_state(
        state,
        kind="StoreFilesLease",
        current_version=_STORE_FILES_LEASE_PICKLE_VERSION,
    )
    return (0 if legacy else _STORE_FILES_LEASE_PICKLE_VERSION), values


def lease_store_files(
    root: str | Path,
    *,
    cache_permissions: WritePermissions | None = None,
) -> StoreFilesLease:
    return StoreFilesLease(root, cache_permissions=cache_permissions)


def cleanup_store_files(
    root: str | Path,
    *,
    cache_permissions: WritePermissions | None = None,
) -> bool:
    permissions = validate_permissions(cache_permissions)
    resolved = Path(root).expanduser().resolve()
    lock = lease_path(resolved)
    fd = _open_lock(lock, permissions)
    try:
        if _registered(lock):
            raise StoreFilesInUseError(
                f"Store file cache is leased by an active reader: {resolved}"
            )
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise StoreFilesInUseError(
                f"Store file cache is leased by an active reader: {resolved}"
            ) from exc
        path = files_dir(resolved)
        if path.is_symlink():
            raise ValueError(f"Store file cache path must be a directory: {path}")
        if not path.exists():
            return False
        if not path.is_dir():
            raise ValueError(f"Store file cache path must be a directory: {path}")
        shutil.rmtree(path)
        return True
    finally:
        os.close(fd)


def _open_lock(
    path: Path,
    cache_permissions: WritePermissions | None,
) -> int:
    with use_permissions(cache_permissions):
        make_directory(path.parent, parents=True, exist_ok=True)
        return open_file_descriptor(path, default_mode=0o600)


def payload_path(
    root: str | Path,
    view: tuple[Role, Modality, View],
    entry: ViewManifestEntry,
    *,
    cache_path: Path | None = None,
) -> Path:
    role, modality, key = view
    shard = view_shard_path(root, view, entry.shard)
    device, inode, size, modified, changed = stat_fingerprint(shard.stat())
    payload_id = hashlib.sha256(
        (
            f"{entry.shard}\0{entry.key}\0{device}\0{inode}\0{size}\0"
            f"{modified}\0{changed}"
        ).encode("utf-8")
    ).hexdigest()
    suffix = Path(entry.key).suffix or ".bin"
    return (
        (files_dir(root) if cache_path is None else cache_path)
        / role.value
        / modality.value
        / key.value
        / f"{payload_id}{suffix}"
    )


def files_dir(root: str | Path) -> Path:
    return anydataset_home() / "cache" / "store-files" / store_id(root)


def lease_path(root: str | Path) -> Path:
    return anydataset_home() / "cache" / "store-file-leases" / f"{store_id(root)}.lock"


def store_id(root: str | Path) -> str:
    resolved = Path(root).expanduser().resolve()
    return hashlib.sha256(os.fsencode(resolved)).hexdigest()


def _register(path: Path) -> None:
    key = os.getpid(), str(path)
    with _LEASES_LOCK:
        _LEASES[key] = _LEASES.get(key, 0) + 1


def _unregister(path: Path) -> None:
    key = os.getpid(), str(path)
    with _LEASES_LOCK:
        count = _LEASES[key] - 1
        if count:
            _LEASES[key] = count
        else:
            del _LEASES[key]


def _registered(path: Path) -> bool:
    with _LEASES_LOCK:
        return _LEASES.get((os.getpid(), str(path)), 0) > 0
