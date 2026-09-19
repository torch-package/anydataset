"""Bounded, generation-scoped readers on reusable spawn workers.

Factories describe resources; never pass an open dataset or lease. The caller
holds its storage lease until the iterator's close() succeeds. Planning stays
with LoadingPlan; this module only reads already planned index batches.
"""

from __future__ import annotations

import multiprocessing as mp
import random
import time
import traceback
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from multiprocessing.connection import Connection
from typing import Any, Protocol, cast, runtime_checkable

import numpy as np
import torch
from torch.utils.data._utils.pin_memory import pin_memory

from .audit import audit_event, audit_worker_init


class Reader(Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> Any: ...

    def close(self) -> None: ...


@runtime_checkable
class _BatchReader(Reader, Protocol):
    def __getitems__(self, indices: Sequence[int]) -> list[Any]: ...


@runtime_checkable
class _Closable(Protocol):
    def close(self) -> None: ...


def _worker(connection: Connection, worker_id: int) -> None:
    torch.set_num_threads(1)
    audit_worker_init(worker_id)
    reader: Reader | None = None
    collate: Callable | None = None
    generation = 0
    try:
        while True:
            command, requested, payload = connection.recv()
            try:
                result = None
                if command == "attach":
                    if reader is not None or requested <= generation:
                        raise RuntimeError("reader is attached or generation is stale")
                    factory, collate, seed, rows = payload
                    random.seed(seed)
                    np.random.seed(seed % (2**32))
                    torch.manual_seed(seed)
                    reader = cast(Reader, factory())
                    if len(reader) != rows:
                        raise ValueError("worker reader row count differs from planner")
                    generation = requested
                elif command == "fetch":
                    if reader is None or requested != generation or collate is None:
                        raise RuntimeError(
                            "fetch requested an inactive reader generation"
                        )
                    samples = (
                        reader.__getitems__(payload)
                        if isinstance(reader, _BatchReader)
                        else [reader[index] for index in payload]
                    )
                    result = collate(samples)
                    del samples
                elif command == "detach":
                    if reader is None or requested != generation:
                        raise RuntimeError(
                            "detach requested an inactive reader generation"
                        )
                    reader.close()
                    reader = None
                    collate = None
                else:
                    raise ValueError(f"unknown reader command: {command}")
                connection.send((requested, "ok", result))
                # Do not retain batch tensors after the parent acknowledges
                # detach; tensor IPC handles are not dataset file handles.
                del result, payload
            except BaseException:
                connection.send((requested, "error", traceback.format_exc()))
                return
    except EOFError:
        return
    finally:
        try:
            if reader is not None:
                reader.close()
        finally:
            connection.close()


@dataclass
class _Worker:
    process: Any
    connection: Connection
    transport: ThreadPoolExecutor
    timeout: float

    def request(self, command: str, generation: int, payload: Any = None) -> Future:
        return self.transport.submit(self._exchange, command, generation, payload)

    def _exchange(self, command: str, generation: int, payload: Any) -> Any:
        started = time.monotonic()
        audit_event(
            "reader_request_start",
            command=command,
            generation=generation,
            worker_pid=self.process.pid,
        )
        self.connection.send((command, generation, payload))
        deadline = time.monotonic() + self.timeout
        while not self.connection.poll(min(0.1, max(0, deadline - time.monotonic()))):
            if not self.process.is_alive():
                raise RuntimeError(f"reader worker exited: {self.process.exitcode}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"reader worker timed out during {command}")
        actual, status, value = self.connection.recv()
        if actual != generation:
            raise RuntimeError("reader returned a stale generation")
        if status != "ok":
            raise RuntimeError(f"reader worker failed during {command}:\n{value}")
        audit_event(
            "reader_request_done",
            command=command,
            generation=generation,
            worker_pid=self.process.pid,
            latency_ms=(time.monotonic() - started) * 1000,
        )
        return value


class ReaderSession:
    """One caller-owned, lazily started pool; at most one active iterator.

    close() is mandatory. Iterator close drains bounded prefetch and confirms
    every reader closed, but keeps worker processes. A failed request terminates
    the pool and poisons this session; it is never silently retried. This is a
    CPU-reader facility, not a PyTorch DataLoader worker context or DDP service.
    """

    def __init__(
        self, *, workers: int, prefetch: int = 2, timeout: float = 60.0
    ) -> None:
        if type(workers) is not int or workers < 1:
            raise ValueError("workers must be a positive integer")
        if type(prefetch) is not int or prefetch < 1:
            raise ValueError("prefetch must be a positive integer")
        if not 0 < timeout < float("inf"):
            raise ValueError("timeout must be positive and finite")
        self.workers, self.prefetch, self.timeout = workers, prefetch, timeout
        self._pool: list[_Worker] = []
        self._generation = 0
        self._iterator: _ReaderIterator | None = None
        self._closed = False

    @property
    def pids(self) -> tuple[int, ...]:
        return tuple(worker.process.pid for worker in self._pool)

    def _start(self) -> None:
        if self._closed:
            raise RuntimeError("reader session is closed")
        if self._pool:
            return
        context = mp.get_context("spawn")
        try:
            for worker_id in range(self.workers):
                parent, child = context.Pipe()
                process = context.Process(target=_worker, args=(child, worker_id))
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self._pool.append(
                    _Worker(
                        process,
                        cast(Connection, parent),
                        ThreadPoolExecutor(max_workers=1),
                        self.timeout,
                    )
                )
        except BaseException:
            self._abort()
            raise

    def batches(
        self,
        factory: Callable[[], Reader],
        indices: Iterable[Sequence[int]],
        *,
        collate: Callable[[list[Any]], Any],
        rows: int,
        seed: int,
    ) -> _ReaderIterator:
        if self._iterator is not None:
            raise RuntimeError(
                "close the active reader iterator before attaching another"
            )
        self._start()
        self._generation += 1
        try:
            pending = [
                worker.request(
                    "attach", self._generation, (factory, collate, seed + i, rows)
                )
                for i, worker in enumerate(self._pool)
            ]
            for future in pending:
                future.result(timeout=self.timeout)
            self._iterator = _ReaderIterator(self, iter(indices))
        except BaseException:
            self._abort()
            raise
        return self._iterator

    def _abort(self) -> None:
        self._closed = True
        for worker in self._pool:
            if worker.process.is_alive():
                worker.process.terminate()
        for worker in self._pool:
            self._join(worker)
            if worker.process.is_alive():
                worker.process.kill()
                self._join(worker)
            if worker.process.is_alive():
                raise RuntimeError(
                    "reader worker did not terminate; retain storage lease"
                )
        for worker in self._pool:
            worker.transport.shutdown(wait=True, cancel_futures=True)
            worker.connection.close()
            worker.process.close()
        self._pool.clear()
        self._iterator = None

    def _join(self, worker: _Worker) -> None:
        deadline = time.monotonic() + self.timeout
        # A tensor sharing helper can inherit a process sentinel descriptor.
        # Poll process liveness as well as the sentinel, rather than spending
        # the whole timeout in join() after the actual worker has exited.
        while worker.process.is_alive() and time.monotonic() < deadline:
            worker.process.join(timeout=min(0.1, max(0, deadline - time.monotonic())))

    def close(self) -> None:
        try:
            if self._iterator is not None:
                self._iterator.close()
        finally:
            # No reader survives successful detach. Terminating idle processes
            # avoids waiting for Python module finalizers at every job shutdown.
            self._abort()

    def __enter__(self) -> ReaderSession:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class _ReaderIterator(Iterator[Any]):
    def __init__(
        self, session: ReaderSession, indices: Iterator[Sequence[int]]
    ) -> None:
        self.session, self.indices = session, indices
        self.pending: deque[Future] = deque()
        self.submitted = 0
        self.exhausted = False
        self.closed = False

    def __next__(self) -> Any:
        if self.closed:
            raise StopIteration
        session = self.session
        try:
            while (
                not self.exhausted
                and len(self.pending) < session.workers * session.prefetch
            ):
                try:
                    batch = next(self.indices)
                except StopIteration:
                    self.exhausted = True
                    break
                worker = session._pool[self.submitted % session.workers]
                self.pending.append(
                    worker.request("fetch", session._generation, list(batch))
                )
                self.submitted += 1
            if self.pending:
                return self.pending.popleft().result(timeout=session.timeout)
        except BaseException:
            try:
                self._stop_planning()
            finally:
                try:
                    session._abort()
                finally:
                    self.pending.clear()
                    self.closed = True
            raise
        # Keep readers attached until explicit close, even at natural exhaustion:
        # Lightning can prefetch the final batch before it is acknowledged.
        raise StopIteration

    def close(self) -> None:
        if self.closed:
            try:
                self._stop_planning()
            finally:
                if self.session._closed and self.session._pool:
                    # A previous termination attempt may itself have failed. Never
                    # turn a repeated close into permission to release its lease.
                    self.session._abort()
            return
        session = self.session
        try:
            self._stop_planning()
            for future in self.pending:
                future.result(timeout=session.timeout)
            pending = [
                worker.request("detach", session._generation)
                for worker in session._pool
            ]
            for future in pending:
                future.result(timeout=session.timeout)
            session._iterator = None
        except BaseException:
            session._abort()
            raise
        finally:
            self.pending.clear()
            self.closed = True

    def _stop_planning(self) -> None:
        if isinstance(self.indices, _Closable):
            self.indices.close()
        self.indices = iter(())


class ReaderLoader:
    """LoadingPlan adapter: one generation per iteration, caller-owned session.

    close() detaches readers and closes the metadata planner, not the session.
    Like the ordinary loader, this object owns neither its parent dataset nor
    cost reader. This is deliberately not a torch DataLoader subclass.
    """

    def __init__(
        self, loader: Any, session: ReaderSession, factory: Callable[[], Reader]
    ) -> None:
        self.loader, self.session, self.factory = loader, session, factory
        self.iterator: _ReaderIterator | None = None
        self.generator = loader.generator
        self.audit_name = loader.audit_name

    def __iter__(self) -> Iterator[Any]:
        if self.iterator is not None:
            self.iterator.close()
        seed = int(
            torch.empty((), dtype=torch.int64).random_(generator=self.generator).item()
        )
        iterator = self.session.batches(
            self.factory,
            self.loader.batch_sampler,
            collate=self.loader.collate_fn,
            rows=len(self.loader.dataset),
            seed=seed,
        )
        self.iterator = iterator
        # Natural exhaustion can precede the last training acknowledgement.
        # Only explicit close() releases readers; closing this generator alone
        # does not authorize storage rotation.
        for batch in iterator:
            if self.loader.pin_memory and torch.cuda.is_available():
                batch = pin_memory(batch)
            yield batch

    def set_epoch(self, epoch: int) -> None:
        self.loader.set_epoch(epoch)

    def close(self) -> None:
        try:
            if self.iterator is not None:
                self.iterator.close()
                self.iterator = None
        finally:
            self.loader.close()
