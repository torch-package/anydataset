from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from multiprocessing import current_process
from threading import Thread
from types import TracebackType
from typing import TYPE_CHECKING, Any

from .._runtime.logging import write_info, write_warning
from .._runtime.parallel import (
    StartMethod,
    cuda_worker_visibility,
    isolated_worker_device,
    multiprocessing_context,
    validate_process_value,
    validate_start_method,
)
from .._validation import optional_positive_float, positive_float
from ..types.item import View
from ..view import BatchOutput, ViewMap
from ._protocol import (
    ProviderAddress,
    _ProviderCommand,
    _ProviderError,
    _ProviderResponse,
    _ProviderServerConfig,
)
from ._server import serve_provider, unlink_address
from ._service_identity import ProviderServiceDescriptor, validate_descriptor
from ._transport import request, validate_address

if TYPE_CHECKING:
    from multiprocessing.process import BaseProcess

    from ..dataset.collate import SchemaBatch

ProviderFactory = Callable[[str], Any]


def _default_authkey() -> bytes:
    return bytes(current_process().authkey)


@dataclass(frozen=True)
class RemoteProvider:
    output: View
    address: ProviderAddress
    authkey: bytes | None = field(default_factory=_default_authkey, repr=False)
    request_timeout: float | None = None
    allow_unsafe_tcp: bool = False
    descriptor: ProviderServiceDescriptor | None = None

    def __post_init__(self) -> None:
        _validate_remote_options(
            self.address,
            request_timeout=self.request_timeout,
            allow_unsafe_tcp=self.allow_unsafe_tcp,
            descriptor=self.descriptor,
        )

    def __call__(self, views: ViewMap) -> Any:
        return _value(
            request(
                self.address,
                self.authkey,
                _ProviderCommand.CALL,
                {key: value for key, value in views.items()},
                timeout=self.request_timeout,
                allow_unsafe_tcp=self.allow_unsafe_tcp,
                expected_descriptor=self.descriptor,
            )
        )

    def call_batch(self, batch: SchemaBatch) -> BatchOutput:
        return _value(
            request(
                self.address,
                self.authkey,
                _ProviderCommand.CALL_BATCH,
                batch,
                timeout=self.request_timeout,
                allow_unsafe_tcp=self.allow_unsafe_tcp,
                expected_descriptor=self.descriptor,
            )
        )


@dataclass(frozen=True)
class RemoteProviderFactory:
    output: View
    addresses: Mapping[str, ProviderAddress]
    authkey: bytes | None = field(default_factory=_default_authkey, repr=False)
    request_timeout: float | None = None
    allow_unsafe_tcp: bool = False
    descriptor: ProviderServiceDescriptor | None = None

    def __post_init__(self) -> None:
        for address in self.addresses.values():
            _validate_remote_options(
                address,
                request_timeout=self.request_timeout,
                allow_unsafe_tcp=self.allow_unsafe_tcp,
                descriptor=self.descriptor,
            )

    def __call__(self, device: str) -> RemoteProvider:
        try:
            address = self.addresses[device]
        except KeyError as exc:
            raise KeyError(
                f"No remote provider address for device {device!r}."
            ) from exc
        return RemoteProvider(
            output=self.output,
            address=address,
            authkey=self.authkey,
            request_timeout=self.request_timeout,
            allow_unsafe_tcp=self.allow_unsafe_tcp,
            descriptor=self.descriptor,
        )


@dataclass(frozen=True)
class RemoteFilterPredicate:
    address: ProviderAddress
    authkey: bytes | None = field(default_factory=_default_authkey, repr=False)
    request_timeout: float | None = None
    allow_unsafe_tcp: bool = False
    descriptor: ProviderServiceDescriptor | None = None

    def __post_init__(self) -> None:
        _validate_remote_options(
            self.address,
            request_timeout=self.request_timeout,
            allow_unsafe_tcp=self.allow_unsafe_tcp,
            descriptor=self.descriptor,
        )

    def __call__(self, sample: Any) -> Any:
        return _value(
            request(
                self.address,
                self.authkey,
                _ProviderCommand.CALL,
                sample,
                timeout=self.request_timeout,
                allow_unsafe_tcp=self.allow_unsafe_tcp,
                expected_descriptor=self.descriptor,
            )
        )


@dataclass(frozen=True)
class RemoteFilterFactory:
    addresses: Mapping[str, ProviderAddress]
    authkey: bytes | None = field(default_factory=_default_authkey, repr=False)
    device_env: str = "ANYDATASET_FILTER_DEVICE"
    request_timeout: float | None = None
    allow_unsafe_tcp: bool = False
    descriptor: ProviderServiceDescriptor | None = None

    def __post_init__(self) -> None:
        for address in self.addresses.values():
            _validate_remote_options(
                address,
                request_timeout=self.request_timeout,
                allow_unsafe_tcp=self.allow_unsafe_tcp,
                descriptor=self.descriptor,
            )

    def __call__(self) -> RemoteFilterPredicate:
        device = os.environ.get(self.device_env)
        if device is None:
            if len(self.addresses) != 1:
                raise RuntimeError(f"{self.device_env} is required for remote filter.")
            address = next(iter(self.addresses.values()))
        else:
            try:
                address = self.addresses[device]
            except KeyError as exc:
                raise KeyError(
                    f"No remote filter address for device {device!r}."
                ) from exc
        return RemoteFilterPredicate(
            address=address,
            authkey=self.authkey,
            request_timeout=self.request_timeout,
            allow_unsafe_tcp=self.allow_unsafe_tcp,
            descriptor=self.descriptor,
        )


@dataclass
class ProviderServer:
    address: ProviderAddress
    provider_factory: ProviderFactory
    device: str
    authkey: bytes | None = field(default_factory=_default_authkey, repr=False)
    start_method: StartMethod = "spawn"
    startup_timeout: float | None = 1200.0
    shutdown_timeout: float = 10.0
    allow_unsafe_tcp: bool = False
    descriptor: ProviderServiceDescriptor | None = None
    _process: BaseProcess | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        validate_start_method("start_method", self.start_method)
        self.startup_timeout = optional_positive_float(
            "startup_timeout",
            self.startup_timeout,
        )
        self.shutdown_timeout = positive_float(
            "shutdown_timeout",
            self.shutdown_timeout,
        )
        validate_address(
            self.address,
            allow_unsafe_tcp=self.allow_unsafe_tcp,
        )
        validate_descriptor(self.descriptor)

    def start(self) -> ProviderServer:
        if self._process is not None:
            raise RuntimeError("Provider server is already started.")
        validate_process_value(
            "provider_factory",
            self.provider_factory,
            context="provider server",
            start_method=self.start_method,
        )
        unlink_address(self.address, self.authkey)
        context = multiprocessing_context(self.start_method)
        worker_device = isolated_worker_device(self.device, self.start_method)
        config = _ProviderServerConfig(
            address=self.address,
            device=worker_device,
            authkey=self.authkey,
            allow_unsafe_tcp=self.allow_unsafe_tcp,
            descriptor=self.descriptor,
        )
        write_info(
            "provider",
            "starting provider server: "
            f"device={self.device!r} address={self.address!r} "
            f"start_method={self.start_method!r}",
            event="provider_server_starting",
            fields=self._log_fields(),
        )
        process = context.Process(
            target=serve_provider,
            args=(config, self.provider_factory),
            name=f"anydataset-provider-{self.device}",
        )
        self._process = process
        with cuda_worker_visibility(self.device):
            process.start()
        try:
            self._wait_ready()
        except Exception as exc:
            write_warning(
                "provider",
                "provider server failed during startup: "
                f"device={self.device!r} address={self.address!r} "
                f"exitcode={process.exitcode!r}",
                event="provider_server_failed",
                fields={
                    **self._log_fields(process=process),
                    "exitcode": process.exitcode,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
            self._cleanup_failed_start()
            raise
        write_info(
            "provider",
            "provider server ready: "
            f"device={self.device!r} address={self.address!r} "
            f"pid={process.pid!r}",
            event="provider_server_ready",
            fields=self._log_fields(process=process),
        )
        return self

    def stop(self) -> None:
        process = self._process
        if process is None:
            return
        write_info(
            "provider",
            "stopping provider server: "
            f"device={self.device!r} address={self.address!r} "
            f"pid={process.pid!r}",
            event="provider_server_stopping",
            fields=self._log_fields(process=process),
        )
        close_request = Thread(
            target=_request_close,
            args=(
                self.address,
                self.authkey,
                self.shutdown_timeout,
                self.allow_unsafe_tcp,
                self.descriptor,
            ),
            name=f"anydataset-provider-close-{self.device}",
            daemon=True,
        )
        close_request.start()
        process.join(self.shutdown_timeout)
        if process.is_alive():
            write_warning(
                "provider",
                "terminating provider server after shutdown timeout: "
                f"device={self.device!r} address={self.address!r} "
                f"pid={process.pid!r}",
                event="provider_server_terminated",
                fields=self._log_fields(process=process),
            )
            process.terminate()
            process.join(self.shutdown_timeout)
        if process.is_alive():
            write_warning(
                "provider",
                "killing provider server after terminate timeout: "
                f"device={self.device!r} address={self.address!r} "
                f"pid={process.pid!r}",
                event="provider_server_killed",
                fields=self._log_fields(process=process),
            )
            process.kill()
            process.join(self.shutdown_timeout)
        close_request.join(0)
        unlink_address(self.address, self.authkey)
        write_info(
            "provider",
            "provider server stopped: "
            f"device={self.device!r} address={self.address!r} "
            f"exitcode={process.exitcode!r}",
            event="provider_server_stopped",
            fields={
                **self._log_fields(process=process),
                "exitcode": process.exitcode,
            },
        )
        self._process = None

    def __enter__(self) -> ProviderServer:
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.stop()

    def _wait_ready(self) -> None:
        if self._process is None:
            raise RuntimeError("Provider server process has not been created.")
        deadline = (
            None
            if self.startup_timeout is None
            else time.monotonic() + self.startup_timeout
        )
        while True:
            if self._process.exitcode is not None:
                raise RuntimeError(
                    f"Provider server exited during startup: {self._process.exitcode}."
                )
            try:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise TimeoutError("Provider server did not become ready.")
                _value(
                    request(
                        self.address,
                        self.authkey,
                        _ProviderCommand.PING,
                        None,
                        timeout=remaining,
                        allow_unsafe_tcp=self.allow_unsafe_tcp,
                        expected_descriptor=self.descriptor,
                    )
                )
                return
            except (ConnectionError, EOFError, FileNotFoundError, OSError):
                if deadline is not None and time.monotonic() > deadline:
                    raise TimeoutError(
                        "Provider server did not become ready."
                    ) from None
                time.sleep(0.05)

    def _cleanup_failed_start(self) -> None:
        process = self._process
        if process is None:
            return
        if process.is_alive():
            process.terminate()
            process.join(self.shutdown_timeout)
        if process.is_alive():
            process.kill()
            process.join(self.shutdown_timeout)
        unlink_address(self.address, self.authkey)
        self._process = None

    def _log_fields(self, *, process: BaseProcess | None = None) -> dict[str, object]:
        return {
            "address": self.address,
            "device": self.device,
            "pid": None if process is None else process.pid,
            "start_method": self.start_method,
            "startup_timeout": self.startup_timeout,
            "shutdown_timeout": self.shutdown_timeout,
            "allow_unsafe_tcp": self.allow_unsafe_tcp,
            "provider_id": (
                None if self.descriptor is None else self.descriptor.provider_id
            ),
        }


class RemoteProviderError(RuntimeError):
    def __init__(self, error: _ProviderError) -> None:
        super().__init__(
            f"Remote provider raised {error.type_name}: {error.message}\n"
            f"{error.traceback}"
        )


def _request_close(
    address: ProviderAddress,
    authkey: bytes | None,
    timeout: float,
    allow_unsafe_tcp: bool,
    descriptor: ProviderServiceDescriptor | None,
) -> None:
    try:
        _value(
            request(
                address,
                authkey,
                _ProviderCommand.CLOSE,
                None,
                timeout=timeout,
                allow_unsafe_tcp=allow_unsafe_tcp,
                expected_descriptor=descriptor,
            )
        )
    except (ConnectionError, EOFError, FileNotFoundError, OSError, TimeoutError):
        pass


def _value(response: _ProviderResponse) -> Any:
    if response.error is not None:
        raise RemoteProviderError(response.error)
    return response.value


def _validate_remote_options(
    address: ProviderAddress,
    *,
    request_timeout: float | None,
    allow_unsafe_tcp: bool,
    descriptor: ProviderServiceDescriptor | None,
) -> None:
    validate_address(address, allow_unsafe_tcp=allow_unsafe_tcp)
    optional_positive_float("request_timeout", request_timeout)
    validate_descriptor(descriptor)
