from __future__ import annotations

import traceback
from dataclasses import dataclass
from enum import StrEnum, auto
from multiprocessing import AuthenticationError
from multiprocessing.connection import Listener
from pathlib import Path
from typing import Any, Union

from .._runtime.devices import clear_cuda_cache, release_exception
from ._service_identity import ProviderServiceDescriptor, validate_descriptor

ProviderAddress = Union[str, Path, tuple[str, int]]

_PROVIDER_WIRE_VERSION = 1


class _ProviderCommand(StrEnum):
    PING = auto()
    CALL = auto()
    CALL_BATCH = auto()
    CLOSE = auto()


@dataclass(frozen=True)
class _ProviderServerConfig:
    address: ProviderAddress
    device: str
    authkey: bytes | None
    allow_unsafe_tcp: bool
    descriptor: ProviderServiceDescriptor | None


@dataclass(frozen=True)
class _ProviderRequest:
    command: _ProviderCommand
    payload: Any
    wire_version: int = _PROVIDER_WIRE_VERSION
    expected_descriptor: ProviderServiceDescriptor | None = None


@dataclass(frozen=True)
class _ProviderError:
    type_name: str
    message: str
    traceback: str


@dataclass(frozen=True)
class _ProviderResponse:
    value: Any = None
    error: _ProviderError | None = None
    wire_version: int = _PROVIDER_WIRE_VERSION
    descriptor: ProviderServiceDescriptor | None = None


def _accept_connection(listener: Listener):
    try:
        return listener.accept()
    except (AuthenticationError, ConnectionError, EOFError):
        return None


def _serve_connection(
    provider: Any,
    conn: Any,
    descriptor: ProviderServiceDescriptor | None = None,
) -> bool:
    try:
        request = conn.recv()
    except Exception:
        return False
    response = _handle_request(provider, request, descriptor)
    try:
        conn.send(response)
    except Exception as exc:
        try:
            conn.send(
                _ProviderResponse(
                    error=_provider_error(exc),
                    descriptor=descriptor,
                )
            )
        except Exception:
            pass
        return False
    return (
        isinstance(request, _ProviderRequest)
        and _has_current_wire_version(request)
        and request.command is _ProviderCommand.CLOSE
    )


def _handle_request(
    provider: Any,
    request: object,
    descriptor: ProviderServiceDescriptor | None = None,
) -> _ProviderResponse:
    try:
        validate_descriptor(descriptor)
        if not isinstance(request, _ProviderRequest):
            raise TypeError("Provider server received an invalid request.")
        _validate_wire_version(request, peer="request")
        expected_descriptor = _expected_descriptor(request)
        validate_descriptor(expected_descriptor)
        if expected_descriptor is not None and expected_descriptor != descriptor:
            raise RuntimeError(
                "Provider service identity mismatch: "
                f"expected {expected_descriptor!r}, got {descriptor!r}."
            )
        if request.command is _ProviderCommand.PING:
            return _ProviderResponse(descriptor=descriptor)
        if request.command is _ProviderCommand.CALL:
            return _ProviderResponse(
                value=provider(request.payload),
                descriptor=descriptor,
            )
        if request.command is _ProviderCommand.CALL_BATCH:
            return _ProviderResponse(
                value=provider.call_batch(request.payload),
                descriptor=descriptor,
            )
        if request.command is _ProviderCommand.CLOSE:
            return _ProviderResponse(descriptor=descriptor)
        raise TypeError(f"Unsupported provider command: {request.command!r}.")
    except Exception as exc:
        error = _provider_error(exc)
        release_exception(exc)
        try:
            clear_cuda_cache()
        except Exception as cleanup_exc:
            cleanup = _provider_error(cleanup_exc)
            error = _ProviderError(
                type_name=error.type_name,
                message=error.message,
                traceback=(
                    f"{error.traceback}\n"
                    f"Provider cleanup raised {cleanup.type_name}: {cleanup.message}\n"
                    f"{cleanup.traceback}"
                ),
            )
        return _ProviderResponse(error=error, descriptor=descriptor)


def _provider_error(exc: Exception) -> _ProviderError:
    return _ProviderError(
        type_name=type(exc).__name__,
        message=str(exc),
        traceback=traceback.format_exc(),
    )


def _validate_wire_version(message: object, *, peer: str) -> None:
    try:
        version = vars(message)["wire_version"]
    except (KeyError, TypeError):
        version = None
    if type(version) is not int or version != _PROVIDER_WIRE_VERSION:
        raise RuntimeError(
            f"Unsupported provider {peer} wire protocol version: "
            f"expected {_PROVIDER_WIRE_VERSION}, got {version!r}."
        )


def _has_current_wire_version(message: object) -> bool:
    try:
        version = vars(message)["wire_version"]
    except (KeyError, TypeError):
        return False
    return type(version) is int and version == _PROVIDER_WIRE_VERSION


def _expected_descriptor(
    request: _ProviderRequest,
) -> ProviderServiceDescriptor | None:
    try:
        value = vars(request)["expected_descriptor"]
    except KeyError:
        return None
    return value
