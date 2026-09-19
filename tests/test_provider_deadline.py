from __future__ import annotations

import socket
import struct
import tempfile
import threading
import time
from multiprocessing.connection import Connection, Listener
from pathlib import Path

import pytest

from anydataset.provider._protocol import _ProviderCommand, _ProviderResponse
from anydataset.provider._transport import request


@pytest.mark.parametrize(
    "phase", ["authentication", "send", "response", "partial_frame"]
)
def test_deadline_bounds_stalled_transport_and_closes_connection(phase: str) -> None:
    release = threading.Event()
    accepted = threading.Event()
    failures: list[BaseException] = []
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(3)

        def serve() -> None:
            try:
                sock, _ = listener.accept()
                with sock:
                    accepted.set()
                    if phase in {"response", "partial_frame"}:
                        # Duplicate the handle: the socket remains owned here.
                        with Connection(sock.dup().detach()) as connection:
                            connection.recv()
                            if phase == "partial_frame":
                                sock.sendall(struct.pack("!i", 1000) + b"x")
                            release.wait(2)
                    else:
                        release.wait(2)
                    sock.settimeout(1)
                    # The caller must close its side on timeout, including when
                    # unsent payload bytes remain in the socket buffers.
                    while sock.recv(65536):
                        pass
            except BaseException as error:
                failures.append(error)

        worker = threading.Thread(target=serve)
        worker.start()
        started = time.monotonic()
        try:
            with pytest.raises(TimeoutError, match="Provider request timed out"):
                request(
                    listener.getsockname(),
                    b"test-key" if phase == "authentication" else None,
                    _ProviderCommand.CALL,
                    b"x" * (16 * 1024 * 1024) if phase == "send" else "value",
                    timeout=0.15,
                )
            assert accepted.is_set()
            assert time.monotonic() - started < 1.5
        finally:
            release.set()
            worker.join(4)
        assert not worker.is_alive()
        assert not failures


@pytest.mark.parametrize("unix", [False, True])
def test_authenticated_deadline_call_uses_existing_wire_protocol(unix: bool) -> None:
    failures: list[BaseException] = []
    with (
        tempfile.TemporaryDirectory() as directory,
        Listener(
            str(Path(directory) / "p.sock") if unix else ("127.0.0.1", 0),
            authkey=b"test-key",
        ) as listener,
    ):

        def serve() -> None:
            try:
                with listener.accept() as conn:
                    incoming = conn.recv()
                    conn.send(_ProviderResponse(value=incoming.payload))
            except BaseException as error:
                failures.append(error)

        worker = threading.Thread(target=serve, daemon=True)
        worker.start()
        response = request(
            listener.address,
            b"test-key",
            _ProviderCommand.CALL,
            {"message": "echo"},
            timeout=2,
        )
        worker.join(3)
        assert not worker.is_alive()
        assert not failures
        assert response.value == {"message": "echo"}


def test_timeout_does_not_poison_next_request() -> None:
    failures: list[BaseException] = []
    with Listener(("127.0.0.1", 0), authkey=None) as listener:

        def serve() -> None:
            try:
                with listener.accept() as conn:
                    conn.recv()
                    # Observe client EOF before accepting the next request.
                    with pytest.raises(EOFError):
                        conn.recv()
                with listener.accept() as conn:
                    incoming = conn.recv()
                    conn.send(_ProviderResponse(value=incoming.payload))
            except BaseException as error:
                failures.append(error)

        worker = threading.Thread(target=serve, daemon=True)
        worker.start()
        with pytest.raises(TimeoutError):
            request(listener.address, None, _ProviderCommand.CALL, "first", timeout=0.1)
        assert (
            request(
                listener.address, None, _ProviderCommand.CALL, "second", timeout=2
            ).value
            == "second"
        )
        worker.join(3)
        assert not worker.is_alive()
        assert not failures
