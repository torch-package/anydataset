from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from dataclasses import dataclass
from multiprocessing import AuthenticationError, current_process
from multiprocessing.connection import Client
from pathlib import Path
from unittest import mock

import anydataset.provider_service as provider_service
from anydataset.provider._protocol import (
    _handle_request,
    _ProviderCommand,
    _ProviderRequest,
    _serve_connection,
)
from anydataset.provider._server import socket_in_use, unlink_address
from anydataset.provider_service import (
    ProviderServer,
    RemoteFilterPredicate,
    RemoteProviderError,
)


def _raise_on_start(_device: str):
    raise RuntimeError("provider failed during startup")


class _EchoProvider:
    def __call__(self, value):
        return value


def _echo_provider(_device: str):
    return _EchoProvider()


class _UnpicklableValue:
    def __reduce__(self):
        raise TypeError("result cannot be pickled")


class _UnpicklableResultProvider:
    def __call__(self, value):
        if value == "unpicklable":
            return _UnpicklableValue()
        return value


def _unpicklable_result_provider(_device: str):
    return _UnpicklableResultProvider()


@dataclass(frozen=True)
class _BlockingProviderFactory:
    started: Path
    release: Path

    def __call__(self, _device: str) -> _BlockingProvider:
        return _BlockingProvider(self.started, self.release)


@dataclass(frozen=True)
class _BlockingProvider:
    started: Path
    release: Path

    def __call__(self, value: object) -> object:
        self.started.touch()
        while not self.release.exists():
            time.sleep(0.01)
        return value


class _BrokenPipeConnection:
    def recv(self):
        return _ProviderRequest(_ProviderCommand.CALL, "value")

    def send(self, _response):
        raise BrokenPipeError


class ProviderServerTest(unittest.TestCase):
    def setUp(self) -> None:
        self._home_tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._home_tmp.name) / "home"
        self._home_patch = mock.patch.dict(
            os.environ,
            {"ANYDATASET_HOME": str(self.home)},
        )
        self._home_patch.start()
        self.addCleanup(self._home_patch.stop)
        self.addCleanup(self._home_tmp.cleanup)

    def test_private_protocol_helpers_are_not_public_api(self):
        self.assertNotIn("_ProviderCommand", provider_service.__all__)
        self.assertNotIn("_ProviderRequest", provider_service.__all__)
        self.assertNotIn("_serve_connection", provider_service.__all__)
        self.assertFalse(hasattr(provider_service, "_ProviderCommand"))
        self.assertFalse(hasattr(provider_service, "_ProviderRequest"))
        self.assertFalse(hasattr(provider_service, "_serve_connection"))

    def test_rejects_invalid_runtime_options(self):
        cases = (
            ({"start_method": "invalid"}, ValueError, "start_method"),
            ({"startup_timeout": float("nan")}, ValueError, "finite"),
            ({"startup_timeout": 0}, ValueError, "positive"),
            ({"shutdown_timeout": float("inf")}, ValueError, "finite"),
            ({"shutdown_timeout": None}, TypeError, "number"),
        )

        for kwargs, error, message in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(error, message):
                    ProviderServer(
                        address="unused.sock",
                        provider_factory=_echo_provider,
                        device="cpu",
                        **kwargs,
                    )

    def test_default_startup_timeout_allows_slow_provider_loading(self):
        server = ProviderServer(
            address="unused.sock",
            provider_factory=_echo_provider,
            device="cpu",
        )

        self.assertEqual(server.startup_timeout, 20 * 60)

    def test_start_failure_clears_process_handle(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            address = Path(tmpdir) / "provider.sock"
            server = ProviderServer(
                address=address,
                provider_factory=_raise_on_start,
                device="cpu",
                startup_timeout=5.0,
            )

            with self.assertRaises(RuntimeError):
                server.start()

            self.assertIsNone(server._process)
            self.assertFalse(address.exists())

    def test_cuda_server_starts_with_one_local_visible_device(self):
        context = mock.Mock()
        process = mock.Mock()
        visibility: list[str | None] = []

        def start() -> None:
            visibility.append(os.environ.get("CUDA_VISIBLE_DEVICES"))

        process.start.side_effect = start
        context.Process.return_value = process
        server = ProviderServer(
            address="unused.sock",
            provider_factory=_echo_provider,
            device="cuda:1",
        )

        with (
            mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "6,7"}),
            mock.patch(
                "anydataset.provider.service.multiprocessing_context",
                return_value=context,
            ),
            mock.patch.object(server, "_wait_ready"),
        ):
            server.start()
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "6,7")

        self.assertEqual(visibility, ["7"])
        config = context.Process.call_args.kwargs["args"][0]
        self.assertEqual(config.device, "cuda:0")

    def test_socket_probe_matches_default_authkey(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            address = Path(tmpdir) / "provider.sock"
            server = ProviderServer(
                address=address,
                provider_factory=_echo_provider,
                device="cpu",
            )

            with server:
                self.assertEqual(server.authkey, bytes(current_process().authkey))
                self.assertTrue(socket_in_use(address))
                with self.assertRaisesRegex(RuntimeError, "already in use"):
                    unlink_address(address)
                other = ProviderServer(
                    address=address,
                    provider_factory=_echo_provider,
                    device="cpu",
                    startup_timeout=2.0,
                )
                with self.assertRaisesRegex(RuntimeError, "already in use"):
                    other.start()
                predicate = RemoteFilterPredicate(address)
                self.assertEqual(predicate("still-running"), "still-running")

    def test_default_authkey_rejects_wrong_client_key(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            address = Path(tmpdir) / "provider.sock"
            server = ProviderServer(
                address=address,
                provider_factory=_echo_provider,
                device="cpu",
            )

            with server:
                with self.assertRaises(AuthenticationError):
                    Client(str(address), authkey=b"wrong-key")

                predicate = RemoteFilterPredicate(address)
                self.assertEqual(predicate("still-running"), "still-running")

    def test_explicit_none_authkey_disables_authentication(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            address = Path(tmpdir) / "provider.sock"
            server = ProviderServer(
                address=address,
                provider_factory=_echo_provider,
                device="cpu",
                authkey=None,
            )

            with server:
                self.assertIsNone(server.authkey)

                conn = Client(str(address), authkey=None)
                try:
                    conn.send(_ProviderRequest(_ProviderCommand.CALL, "value"))
                    response = conn.recv()
                finally:
                    conn.close()

                self.assertEqual(response.value, "value")
                explicit_none = RemoteFilterPredicate(address, authkey=None)
                self.assertEqual(explicit_none("explicit-none"), "explicit-none")

    def test_request_releases_exception_before_cuda_cleanup(self):
        class _FailingProvider:
            def __call__(self, _value):
                raise RuntimeError("provider boom")

        order: list[str] = []

        with (
            mock.patch(
                "anydataset.provider._protocol.release_exception",
                side_effect=lambda _error: order.append("release"),
            ),
            mock.patch(
                "anydataset.provider._protocol.clear_cuda_cache",
                side_effect=lambda: order.append("clear"),
            ),
        ):
            response = _handle_request(
                _FailingProvider(),
                _ProviderRequest(_ProviderCommand.CALL, "value"),
            )

        self.assertEqual(order, ["release", "clear"])
        error = response.error
        self.assertIsNotNone(error)
        self.assertEqual(getattr(error, "type_name", None), "RuntimeError")

    def test_client_receive_failures_do_not_stop_server(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            address = Path(tmpdir) / "provider.sock"
            server = ProviderServer(
                address=address,
                provider_factory=_echo_provider,
                device="cpu",
            )

            with server:
                disconnected = Client(str(address), authkey=server.authkey)
                disconnected.close()
                malformed = Client(str(address), authkey=server.authkey)
                malformed.send_bytes(b"not-a-pickle")
                malformed.close()

                predicate = RemoteFilterPredicate(address)
                self.assertEqual(predicate("still-running"), "still-running")

    def test_authentication_failure_does_not_stop_server(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            address = Path(tmpdir) / "provider.sock"
            server = ProviderServer(
                address=address,
                provider_factory=_echo_provider,
                device="cpu",
                authkey=b"correct-key",
            )

            with server:
                with self.assertRaises(AuthenticationError):
                    Client(str(address), authkey=b"wrong-key")

                predicate = RemoteFilterPredicate(address, authkey=b"correct-key")
                self.assertEqual(predicate("still-running"), "still-running")

    def test_broken_response_connection_is_isolated(self):
        self.assertFalse(_serve_connection(_EchoProvider(), _BrokenPipeConnection()))

    def test_unsupported_command_does_not_stop_server(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            address = Path(tmpdir) / "provider.sock"
            server = ProviderServer(
                address=address,
                provider_factory=_echo_provider,
                device="cpu",
            )

            with server:
                malformed = Client(str(address), authkey=server.authkey)
                malformed.send(_ProviderRequest("unsupported", None))
                response = malformed.recv()
                malformed.close()

                self.assertIsNotNone(response.error)
                predicate = RemoteFilterPredicate(address)
                self.assertEqual(predicate("still-running"), "still-running")

    def test_unpicklable_response_does_not_stop_server(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            address = Path(tmpdir) / "provider.sock"
            server = ProviderServer(
                address=address,
                provider_factory=_unpicklable_result_provider,
                device="cpu",
            )

            with server:
                predicate = RemoteFilterPredicate(address)
                with self.assertRaisesRegex(RemoteProviderError, "cannot be pickled"):
                    predicate("unpicklable")
                self.assertEqual(predicate("still-running"), "still-running")

    def test_stop_timeout_applies_while_provider_call_is_blocked(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            address = root / "provider.sock"
            started = root / "started"
            release = root / "release"
            server = ProviderServer(
                address=address,
                provider_factory=_BlockingProviderFactory(started, release),
                device="cpu",
                shutdown_timeout=0.1,
            )
            errors: list[BaseException] = []

            server.start()
            predicate = RemoteFilterPredicate(address)

            def call() -> None:
                try:
                    predicate("blocked")
                except (ConnectionError, EOFError, FileNotFoundError, OSError):
                    pass
                except BaseException as exc:
                    errors.append(exc)

            client = threading.Thread(target=call)
            client.start()
            deadline = time.monotonic() + 5.0
            while not started.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(started.exists())

            before = time.monotonic()
            try:
                server.stop()
            finally:
                release.touch()
                server.stop()
            elapsed = time.monotonic() - before
            client.join(timeout=2.0)

            self.assertLess(elapsed, 2.0)
            self.assertFalse(client.is_alive())
            self.assertEqual(errors, [])
            self.assertIsNone(server._process)

    def test_provider_server_writes_lifecycle_events(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            address = Path(tmpdir) / "provider.sock"
            server = ProviderServer(
                address=address,
                provider_factory=_echo_provider,
                device="cpu",
            )

            with server:
                pass

        events = _events(self.home)
        names = [entry["event"] for entry in events]
        self.assertIn("provider_server_starting", names)
        self.assertIn("provider_server_ready", names)
        self.assertIn("provider_server_stopped", names)
        ready = [
            entry for entry in events if entry["event"] == "provider_server_ready"
        ][0]
        self.assertEqual(ready["fields"]["device"], "cpu")
        self.assertEqual(ready["fields"]["address"], str(address))
        self.assertIsNotNone(ready["fields"]["pid"])


def _events(home: Path) -> list[dict[str, object]]:
    logs = sorted((home / "logs").glob("*/events.jsonl"))
    rows: list[dict[str, object]] = []
    for path in logs:
        rows.extend(
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        )
    return rows


if __name__ == "__main__":
    unittest.main()
