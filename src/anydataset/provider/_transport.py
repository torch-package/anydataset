from __future__ import annotations

import ipaddress
import io
import socket
import time
from multiprocessing.connection import (
    Client,
    Connection,
    answer_challenge,
    deliver_challenge,
)
from pathlib import Path
from typing import Any

from .._validation import optional_positive_float
from ._protocol import (
    ProviderAddress,
    _ProviderCommand,
    _ProviderError,
    _ProviderRequest,
    _ProviderResponse,
    _validate_wire_version,
)
from ._service_identity import ProviderServiceDescriptor, validate_descriptor


def connection_address(address: ProviderAddress) -> str | tuple[str, int]:
    if isinstance(address, Path):
        return str(address)
    return address


def request(
    address: ProviderAddress,
    authkey: bytes | None,
    command: _ProviderCommand,
    payload: Any,
    *,
    timeout: float | None = None,
    allow_unsafe_tcp: bool = False,
    expected_descriptor: ProviderServiceDescriptor | None = None,
) -> _ProviderResponse:
    validate_address(address, allow_unsafe_tcp=allow_unsafe_tcp)
    timeout = optional_positive_float("request_timeout", timeout)
    validate_descriptor(expected_descriptor)
    deadline = None if timeout is None else time.monotonic() + timeout
    conn = None
    try:
        conn = (
            Client(connection_address(address), authkey=authkey)
            if deadline is None
            else _connect(connection_address(address), authkey, deadline)
        )
        conn.send(
            _ProviderRequest(
                command=command,
                payload=payload,
                expected_descriptor=expected_descriptor,
            )
        )
        response = conn.recv()
        if deadline is not None:
            _remaining(deadline)
    except TimeoutError as error:
        if timeout is None:
            raise
        raise TimeoutError(
            f"Provider request timed out after {timeout:g} seconds."
        ) from error
    finally:
        if conn is not None:
            conn.close()
    if not isinstance(response, _ProviderResponse):
        raise TypeError("Provider server returned an invalid response.")
    _validate_wire_version(response, peer="response")
    if response.error is not None and not isinstance(response.error, _ProviderError):
        raise TypeError("Provider server returned an invalid error response.")
    try:
        response_descriptor = vars(response)["descriptor"]
    except KeyError:
        response_descriptor = None
    validate_descriptor(response_descriptor)
    if expected_descriptor is not None and response_descriptor != expected_descriptor:
        raise RuntimeError(
            "Provider service identity mismatch: "
            f"expected {expected_descriptor!r}, got {response_descriptor!r}."
        )
    return response


def validate_address(
    address: ProviderAddress,
    *,
    allow_unsafe_tcp: bool,
) -> None:
    if not isinstance(allow_unsafe_tcp, bool):
        raise TypeError("allow_unsafe_tcp must be a boolean.")
    if isinstance(address, (str, Path)):
        return
    if not isinstance(address, tuple) or len(address) != 2:
        raise TypeError(
            "provider address must be a string, Path, or (host, port) tuple."
        )
    host, port = address
    if not isinstance(host, str):
        raise TypeError("provider TCP host must be a string.")
    if not isinstance(port, int) or isinstance(port, bool):
        raise TypeError("provider TCP port must be an integer.")
    if not allow_unsafe_tcp and not _is_loopback(host):
        raise ValueError(
            "Provider TCP endpoints must use a loopback host by default; set "
            "allow_unsafe_tcp=True only behind a trusted, encrypted boundary."
        )


def _is_loopback(host: str) -> bool:
    if host.casefold().rstrip(".") == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Provider request deadline expired.")
    return remaining


class _DeadlineConnection(Connection):
    """Reuse multiprocessing framing/authentication with deadline-aware socket I/O.

    Own the socket instead of detaching it: closing the connection releases it
    even if authentication or a partial frame fails. No background request can
    outlive a timeout. Serialization itself remains synchronous Python work.
    """

    def __init__(self, sock: socket.socket, deadline: float) -> None:
        self._socket = sock
        self._deadline = deadline
        super().__init__(sock.fileno())

    def _close(self) -> None:
        self._socket.close()

    def _send(self, buf: bytes | memoryview) -> None:
        self._socket.settimeout(_remaining(self._deadline))
        self._socket.sendall(buf)

    def _recv(self, size: int) -> io.BytesIO:
        result = io.BytesIO()
        remaining = size
        while remaining:
            self._socket.settimeout(_remaining(self._deadline))
            chunk = self._socket.recv(min(remaining, 64 * 1024))
            if not chunk:
                if remaining == size:
                    raise EOFError
                raise OSError("got end of file during message")
            result.write(chunk)
            remaining -= len(chunk)
        return result


def _connect(
    address: str | tuple[str, int], authkey: bytes | None, deadline: float
) -> Connection:
    if isinstance(address, str) and address.startswith("\\\\"):
        raise ValueError("Provider request_timeout requires a TCP or Unix socket.")
    sock = socket.socket(
        socket.AF_INET if isinstance(address, tuple) else socket.AF_UNIX
    )
    conn = _DeadlineConnection(sock, deadline)
    try:
        sock.settimeout(_remaining(deadline))
        sock.connect(address)
        if authkey is not None:
            if not isinstance(authkey, bytes):
                raise TypeError("authkey should be a byte string")
            answer_challenge(conn, authkey)
            deliver_challenge(conn, authkey)
        _remaining(deadline)
        return conn
    except BaseException:
        conn.close()
        raise
