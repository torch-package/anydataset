from __future__ import annotations

import os
import stat
from collections.abc import Callable
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client, Listener
from pathlib import Path
from typing import Any, cast

from ._protocol import (
    ProviderAddress,
    _accept_connection,
    _ProviderServerConfig,
    _serve_connection,
)
from ._transport import connection_address, validate_address

ProviderFactory = Callable[[str], Any]


def _default_authkey() -> bytes:
    from multiprocessing import current_process

    return bytes(current_process().authkey)


class _DefaultAuthkey:
    pass


_DEFAULT_AUTHKEY = _DefaultAuthkey()


def serve_provider(
    config: _ProviderServerConfig,
    provider_factory: ProviderFactory,
) -> None:
    validate_address(
        config.address,
        allow_unsafe_tcp=config.allow_unsafe_tcp,
    )
    address = connection_address(config.address)
    unlink_address(config.address, config.authkey)
    provider = provider_factory(config.device)
    listener: Listener | None = None
    try:
        listener = Listener(address, authkey=_authkey_value(config.authkey))
        while True:
            conn = _accept_connection(listener)
            if conn is None:
                continue
            try:
                should_close = _serve_connection(provider, conn, config.descriptor)
            finally:
                conn.close()
            if should_close:
                return
    finally:
        try:
            if listener is not None:
                listener.close()
        finally:
            try:
                _close_provider(provider)
            finally:
                unlink_address(config.address, config.authkey)


def _close_provider(provider: object) -> None:
    close = getattr(provider, "close", None)
    if callable(close):
        close()


def unlink_address(
    address: ProviderAddress,
    authkey: bytes | None | _DefaultAuthkey = _DEFAULT_AUTHKEY,
) -> None:
    connection = connection_address(address)
    if not isinstance(connection, str):
        return
    path = Path(connection)
    try:
        original = path.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(original.st_mode):
        raise RuntimeError(f"Refusing to unlink non-socket provider address: {path}")
    if socket_in_use(path, authkey):
        raise RuntimeError(f"Provider socket is already in use: {path}")
    try:
        current = path.lstat()
        if (
            not stat.S_ISSOCK(current.st_mode)
            or current.st_dev != original.st_dev
            or current.st_ino != original.st_ino
        ):
            raise RuntimeError(
                f"Provider socket changed while preparing to unlink it: {path}"
            )
        os.unlink(connection)
    except FileNotFoundError:
        pass


def socket_in_use(
    path: Path,
    authkey: bytes | None | _DefaultAuthkey = _DEFAULT_AUTHKEY,
) -> bool:
    try:
        conn = Client(str(path), authkey=_authkey_value(authkey))
    except AuthenticationError:
        return True
    except (ConnectionRefusedError, FileNotFoundError, PermissionError, OSError):
        return False
    try:
        conn.close()
    except Exception:
        pass
    return True


def _authkey_value(authkey: bytes | None | _DefaultAuthkey) -> bytes | None:
    if authkey is _DEFAULT_AUTHKEY:
        return _default_authkey()
    return cast("bytes | None", authkey)
