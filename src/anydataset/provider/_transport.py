from __future__ import annotations

import ipaddress
from multiprocessing.connection import Client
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
    conn = Client(connection_address(address), authkey=_authkey_value(authkey))
    try:
        conn.send(
            _ProviderRequest(
                command=command,
                payload=payload,
                expected_descriptor=expected_descriptor,
            )
        )
        if timeout is not None and not conn.poll(timeout):
            raise TimeoutError(f"Provider request timed out after {timeout:g} seconds.")
        response = conn.recv()
    finally:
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


def _authkey_value(authkey: bytes | None) -> bytes | None:
    return authkey
