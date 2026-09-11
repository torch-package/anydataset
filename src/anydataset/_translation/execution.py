"""Device assignment and process execution for translation branches."""

from __future__ import annotations

import traceback
from collections.abc import Mapping, Sequence
from multiprocessing.connection import Connection, wait
from time import monotonic
from typing import Any, Protocol, cast

from .._validation import optional_positive_float
from .._runtime.devices import Devices, resolve_devices
from .._runtime.parallel import (
    ProcessHandle,
    multiprocessing_context,
    validate_process_parent,
    validate_process_value,
)
from ..runtime import Runtime
from ..store import MaterializationStatus
from ..types import Lang


_WORKER_STOP_TIMEOUT_SECONDS = 5.0


class BranchOperation(Protocol):
    @property
    def branch_id(self) -> str: ...

    @property
    def qualified_id(self) -> str: ...

    @property
    def target_language(self) -> Lang: ...

    def produce(
        self,
        *,
        device: Devices = "cpu",
        max_new_samples: int | None = None,
    ) -> MaterializationStatus: ...


def produce_branches(
    branches: Sequence[BranchOperation],
    *,
    assignments: Mapping[str | Lang, Devices],
    max_new_samples: int | None,
    runtime: Runtime,
    timeout: float | None = None,
) -> dict[str, MaterializationStatus]:
    if not branches:
        raise ValueError("translation source must declare at least one language.")
    timeout = optional_positive_float("timeout", timeout)
    devices = _assignments(assignments, branches)
    if len(branches) == 1 and timeout is None:
        branch = branches[0]
        return {
            branch.branch_id: branch.produce(
                device=devices[branch.branch_id],
                max_new_samples=max_new_samples,
            )
        }

    validate_process_parent(context="concurrent translation language branches")
    for branch in branches:
        validate_process_value(
            "translation branch",
            branch,
            context="concurrent translation language branches",
            start_method=runtime.process_start_method,
        )
    results: dict[str, MaterializationStatus] = {}
    context = multiprocessing_context(runtime.process_start_method)
    workers: list[tuple[BranchOperation, ProcessHandle, Connection]] = []
    deadline = None if timeout is None else monotonic() + timeout
    try:
        for branch in branches:
            receiver, sender = context.Pipe(duplex=False)
            receiver = cast(Connection, receiver)
            worker = context.Process(
                target=_produce_branch_worker,
                args=(
                    branch,
                    devices[branch.branch_id],
                    max_new_samples,
                    sender,
                ),
                name=f"anydataset-translation-{branch.qualified_id}",
                daemon=False,
            )
            worker.start()
            sender.close()
            workers.append((branch, worker, receiver))

        pending_receivers = {
            receiver: (branch, worker) for branch, worker, receiver in workers
        }
        pending_workers = {
            worker.sentinel: (branch, worker, receiver)
            for branch, worker, receiver in workers
        }
        while pending_receivers or pending_workers:
            remaining = None if deadline is None else max(0.0, deadline - monotonic())
            ready = cast(
                list[Connection | int],
                wait(
                    [*pending_receivers, *pending_workers],
                    timeout=remaining,
                ),
            )
            if not ready:
                raise TimeoutError(
                    "translation branches did not finish within the requested timeout."
                )

            # A failed worker sends its traceback before exiting. Consume ready
            # pipes first when both the pipe and process sentinel are signaled.
            for receiver in ready:
                if isinstance(receiver, int):
                    continue
                if receiver not in pending_receivers:
                    continue
                branch, _worker = pending_receivers.pop(receiver)
                _receive_result(branch, receiver, results)

            for sentinel in ready:
                if not isinstance(sentinel, int):
                    continue
                if sentinel not in pending_workers:
                    continue
                branch, worker, receiver = pending_workers.pop(sentinel)
                worker.join()
                if receiver in pending_receivers:
                    pending_receivers.pop(receiver)
                    _receive_result(branch, receiver, results)
                if worker.exitcode != 0:
                    raise RuntimeError(
                        f"translation branch {branch.qualified_id!r} exited "
                        f"with code {worker.exitcode}."
                    )
    finally:
        for _branch, worker, receiver in workers:
            receiver.close()
            _stop_worker(worker)
    return {branch.branch_id: results[branch.branch_id] for branch in branches}


def _receive_result(
    branch: BranchOperation,
    receiver: Connection,
    results: dict[str, MaterializationStatus],
) -> None:
    try:
        kind, value = receiver.recv()
    except EOFError as error:
        raise RuntimeError(
            f"translation branch {branch.qualified_id!r} exited early."
        ) from error
    finally:
        receiver.close()
    if kind == "error":
        raise RuntimeError(
            f"translation branch {branch.qualified_id!r} failed:\n{value}"
        )
    if kind != "complete" or not isinstance(value, MaterializationStatus):
        raise RuntimeError(
            f"translation branch {branch.qualified_id!r} returned an invalid result."
        )
    results[branch.branch_id] = value


def _assignments(
    values: Mapping[str | Lang, Devices],
    branches: Sequence[BranchOperation],
) -> dict[str, tuple[str, ...]]:
    if not isinstance(values, Mapping):
        raise TypeError("assignments must be a branch-to-devices mapping.")
    result: dict[str, tuple[str, ...]] = {}
    for key, devices in values.items():
        branch_id = _assignment_branch_id(key, branches)
        if branch_id in result:
            raise ValueError(f"duplicate assignment for {branch_id!r}.")
        result[branch_id] = resolve_devices(devices)
    expected = {branch.branch_id for branch in branches}
    missing = [
        branch.branch_id for branch in branches if branch.branch_id not in result
    ]
    extra = sorted(set(result) - expected)
    if missing:
        raise ValueError(f"missing device assignments for: {', '.join(missing)}.")
    if extra:
        raise ValueError(f"unexpected device assignments for: {', '.join(extra)}.")
    return result


def _assignment_branch_id(
    key: str | Lang,
    branches: Sequence[BranchOperation],
) -> str:
    if isinstance(key, Lang):
        matches = tuple(
            branch.branch_id for branch in branches if branch.target_language is key
        )
        if len(matches) != 1:
            raise ValueError(
                f"target language {key.value!r} resolves to {len(matches)} branches; "
                "assign devices by branch_id."
            )
        return matches[0]
    if not isinstance(key, str):
        raise TypeError("assignment keys must be branch strings or Lang values.")
    return key


def _produce_branch_worker(
    branch: BranchOperation,
    devices: tuple[str, ...],
    max_new_samples: int | None,
    sender: Any,
) -> None:
    try:
        status = branch.produce(device=devices, max_new_samples=max_new_samples)
    except BaseException:
        sender.send(("error", traceback.format_exc()))
        raise
    else:
        sender.send(("complete", status))
    finally:
        sender.close()


def _stop_worker(worker: ProcessHandle) -> None:
    """Reap one branch process without letting teardown block forever."""

    if worker.is_alive():
        worker.terminate()
        worker.join(timeout=_WORKER_STOP_TIMEOUT_SECONDS)
    else:
        worker.join()
    if worker.is_alive():
        worker.kill()
        worker.join(timeout=_WORKER_STOP_TIMEOUT_SECONDS)
    if not worker.is_alive():
        worker.close()


__all__ = ["BranchOperation", "produce_branches"]
