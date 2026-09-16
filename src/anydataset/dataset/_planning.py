"""Pure CPU batch selection and its private stdlib-only worker entry.

Executed by filename in a fresh interpreter: no package, Torch, model or dataset
imports. Only bounded index/cost metadata crosses the inherited socket.
"""

from __future__ import annotations

import operator
import pickle
import random
import socket
import struct
import sys
import time
import warnings
from bisect import bisect_left
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

CostAggregation = Literal["sum", "padded_max"]


@dataclass(frozen=True)
class _Record:
    index: int
    cost: int


@dataclass(frozen=True)
class _PendingRecord:
    arrival: int
    record: _Record


@dataclass(frozen=True)
class _Plan:
    records: tuple[_Record, ...]
    cost: int


@dataclass(frozen=True)
class _Candidate:
    records: tuple[_PendingRecord, ...]
    cost: int
    padding_ratio: float
    arrival: int


@dataclass(frozen=True)
class _CandidateRange:
    start: int
    stop: int
    cost: int
    padding_ratio: float
    arrival: int


def _bounded_cost_integer(value: int, *, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    value = operator.index(value)
    if value.bit_length() > 32768:
        raise ValueError(f"{name} exceeds the bounded integer representation limit.")
    return value


def _positive_int(name: str, value: int) -> int:
    value = _bounded_cost_integer(value, name=name)
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _bounded_positive_int(name: str, value: int) -> int:
    value = _positive_int(name, value)
    if value > 4096:
        raise ValueError(f"{name} must not exceed 4096.")
    return value


def _padding_ratio(cost: int, max_cost: int, count: int) -> float:
    # All records have already been normalized at the input boundary.
    padded = max_cost * count
    return 0.0 if padded == 0 else (padded - cost) / padded


def _single_candidate(record: _PendingRecord) -> _Candidate:
    return _Candidate((record,), record.record.cost, 0.0, record.arrival)


def _plans(
    records: Iterable[_Record],
    *,
    max_batch_memory: int,
    cost_aggregation: CostAggregation = "sum",
    planning_window: int,
    max_batch_samples: int | None,
    max_padding_ratio: float = 0.2,
    ordered: bool = False,
    drop_oversized: bool = False,
) -> Iterator[_Plan]:
    # This helper is private but directly callable by integrations.  Validate
    # the budget here as well as in ``_BatchSampler`` so subtraction/division
    # below cannot carry an unbounded caller-supplied integer.
    max_batch_memory = _positive_int("max_batch_memory", max_batch_memory)
    planning_window = _bounded_positive_int("planning_window", planning_window)
    if max_batch_samples is not None:
        max_batch_samples = _bounded_positive_int(
            "max_batch_samples",
            max_batch_samples,
        )
    if not isinstance(ordered, bool):
        raise TypeError("ordered must be a bool.")
    if not isinstance(drop_oversized, bool):
        raise TypeError("drop_oversized must be a bool.")
    source = iter(records)
    pending: list[_PendingRecord] = []
    next_arrival = 0
    source_exhausted = False
    window = 1 if max_batch_samples == 1 else planning_window
    try:
        while True:
            while len(pending) < window and not source_exhausted:
                try:
                    record = next(source)
                except StopIteration:
                    source_exhausted = True
                    break
                # ``_plans`` is also exercised as a private standalone helper in
                # downstream code/tests, so do not assume every caller came
                # through ``_sample_cost``.  Normalize before the first budget
                # comparison or prefix-sum operation; this also prevents an
                # oversized integer from being interpolated into an error string.
                record = _Record(
                    index=_bounded_cost_integer(record.index, name="cost index"),
                    cost=_bounded_cost_integer(record.cost, name="sample cost"),
                )
                pending.append(_PendingRecord(arrival=next_arrival, record=record))
                next_arrival += 1
            if not pending:
                return
            oldest = min(pending, key=lambda item: item.arrival)
            if oldest.record.cost > max_batch_memory:
                if drop_oversized:
                    warnings.warn(
                        "Dropped oversized sample: "
                        f"index={oldest.record.index} memory={oldest.record.cost} "
                        f"budget={max_batch_memory}.",
                        RuntimeWarning,
                        stacklevel=3,
                    )
                    pending = [
                        item for item in pending if item.arrival != oldest.arrival
                    ]
                    continue
                raise ValueError(
                    "A sample exceeds max_batch_memory: "
                    f"index={oldest.record.index} memory={oldest.record.cost} "
                    f"budget={max_batch_memory}."
                )
            if ordered:
                # Contiguous arrival-order prefix: maximize effective cost under
                # budget. Materializers use this for dense prefix progress.
                candidate = _select_ordered_prefix(
                    pending,
                    max_batch_memory=max_batch_memory,
                    cost_aggregation=cost_aggregation,
                    max_batch_samples=max_batch_samples,
                    max_padding_ratio=max_padding_ratio,
                )
            else:
                # Free packing over the whole window; early samples may wait.
                candidate = _select_candidate(
                    pending,
                    max_batch_memory=max_batch_memory,
                    cost_aggregation=cost_aggregation,
                    max_batch_samples=max_batch_samples,
                    max_padding_ratio=max_padding_ratio,
                )
            selected_arrivals = {item.arrival for item in candidate.records}
            pending = [
                item for item in pending if item.arrival not in selected_arrivals
            ]
            selected = tuple(
                item.record
                for item in sorted(candidate.records, key=lambda item: item.arrival)
            )
            yield _Plan(records=selected, cost=candidate.cost)
    finally:
        close = getattr(source, "close", None)
        if close is not None:
            close()
        pending.clear()


def _select_ordered_prefix(
    pending: Sequence[_PendingRecord],
    *,
    max_batch_memory: int,
    cost_aggregation: CostAggregation,
    max_batch_samples: int | None,
    max_padding_ratio: float,
) -> _Candidate:
    """Pick a contiguous arrival-order prefix that maximizes effective cost."""

    ordered_pending = sorted(pending, key=lambda item: item.arrival)
    best_threshold: _Candidate | None = None
    best_fallback: _Candidate | None = None
    singleton: _Candidate | None = None
    total_cost = 0
    max_cost = 0
    for stop, item in enumerate(ordered_pending):
        count = stop + 1
        if max_batch_samples is not None and count > max_batch_samples:
            break
        total_cost += item.record.cost
        max_cost = max(max_cost, item.record.cost)
        memory = total_cost if cost_aggregation == "sum" else max_cost * count
        if memory > max_batch_memory:
            break
        padding_ratio = _padding_ratio(total_cost, max_cost, count)
        candidate = _Candidate(
            records=tuple(ordered_pending[:count]),
            cost=total_cost,
            padding_ratio=padding_ratio,
            arrival=ordered_pending[0].arrival,
        )
        if count == 1:
            singleton = candidate
            continue
        if padding_ratio <= max_padding_ratio:
            if best_threshold is None or (
                candidate.cost,
                -candidate.padding_ratio,
            ) > (
                best_threshold.cost,
                -best_threshold.padding_ratio,
            ):
                best_threshold = candidate
        elif best_fallback is None or (
            -candidate.padding_ratio,
            candidate.cost,
        ) > (
            -best_fallback.padding_ratio,
            best_fallback.cost,
        ):
            best_fallback = candidate
    if best_threshold is not None:
        return best_threshold
    if best_fallback is not None:
        return best_fallback
    if singleton is not None:
        return singleton
    oldest = ordered_pending[0]
    raise ValueError(
        "A sample exceeds max_batch_memory: "
        f"index={oldest.record.index} memory={oldest.record.cost} "
        f"budget={max_batch_memory}."
    )


def _select_candidate(
    pending: Sequence[_PendingRecord],
    *,
    max_batch_memory: int,
    cost_aggregation: CostAggregation,
    max_batch_samples: int | None,
    max_padding_ratio: float,
) -> _Candidate:
    sorted_pending = sorted(
        pending,
        key=lambda item: (item.record.cost, item.arrival),
    )
    prefix_costs = [0]
    for item in sorted_pending:
        prefix_costs.append(prefix_costs[-1] + item.record.cost)

    tree_size = 1 << (len(sorted_pending) - 1).bit_length()
    arrival_sentinel = max(item.arrival for item in sorted_pending) + 1
    arrival_tree = [arrival_sentinel] * (tree_size * 2)
    for offset, item in enumerate(sorted_pending):
        arrival_tree[tree_size + offset] = item.arrival
    for offset in range(tree_size - 1, 0, -1):
        arrival_tree[offset] = min(
            arrival_tree[offset * 2], arrival_tree[offset * 2 + 1]
        )

    def minimum_arrival(start: int, stop: int) -> int:
        left = tree_size + start
        right = tree_size + stop + 1
        result = arrival_sentinel
        while left < right:
            if left & 1:
                result = min(result, arrival_tree[left])
                left += 1
            if right & 1:
                right -= 1
                result = min(result, arrival_tree[right])
            left //= 2
            right //= 2
        return result

    def first_start_with_padding_at_most(
        start: int,
        stop: int,
        maximum: float,
    ) -> int:
        left = start
        right = stop - 1
        while left < right:
            middle = (left + right) // 2
            count = stop - middle + 1
            cost = prefix_costs[stop + 1] - prefix_costs[middle]
            if (
                _padding_ratio(
                    cost,
                    sorted_pending[stop].record.cost,
                    count,
                )
                <= maximum
            ):
                right = middle
            else:
                left = middle + 1
        return left

    def candidate_range(start: int, stop: int) -> _CandidateRange:
        total_cost = prefix_costs[stop + 1] - prefix_costs[start]
        count = stop - start + 1
        max_cost = sorted_pending[stop].record.cost
        return _CandidateRange(
            start=start,
            stop=stop,
            cost=total_cost,
            padding_ratio=_padding_ratio(
                total_cost,
                max_cost,
                count,
            ),
            arrival=minimum_arrival(start, stop),
        )

    best_threshold: _CandidateRange | None = None
    feasible_ranges: list[tuple[int, int, float]] = []
    if max_batch_samples is None or max_batch_samples >= 2:
        for stop in range(len(sorted_pending) - 1, 0, -1):
            # Visit high-cost ranges first. Even before budget/padding checks,
            # the last cap records bound every candidate ending here or earlier.
            # Strict inequality preserves equal-cost padding/arrival tie breaks.
            upper_start = (
                0
                if max_batch_samples is None
                else max(0, stop - max_batch_samples + 1)
            )
            if (
                best_threshold is not None
                and prefix_costs[stop + 1] - prefix_costs[upper_start]
                < best_threshold.cost
            ):
                break
            # For a fixed maximum cost, both budget feasibility and padding
            # improve monotonically as the range start moves right.
            if cost_aggregation == "sum":
                start = bisect_left(
                    prefix_costs,
                    prefix_costs[stop + 1] - max_batch_memory,
                    0,
                    stop,
                )
            else:
                max_count = max_batch_memory // sorted_pending[stop].record.cost
                start = max(0, stop - max_count + 1)
            if max_batch_samples is not None:
                start = max(start, stop - max_batch_samples + 1)
            if start >= stop:
                continue

            pair_start = stop - 1
            pair_cost = prefix_costs[stop + 1] - prefix_costs[pair_start]
            pair_padding = _padding_ratio(
                pair_cost,
                sorted_pending[stop].record.cost,
                2,
            )
            feasible_ranges.append((start, stop, pair_padding))
            if pair_padding > max_padding_ratio:
                continue
            threshold_start = first_start_with_padding_at_most(
                start,
                stop,
                max_padding_ratio,
            )
            threshold = candidate_range(threshold_start, stop)
            if best_threshold is None or (
                threshold.cost,
                -threshold.padding_ratio,
                -threshold.arrival,
                -threshold.start,
                -threshold.stop,
            ) > (
                best_threshold.cost,
                -best_threshold.padding_ratio,
                -best_threshold.arrival,
                -best_threshold.start,
                -best_threshold.stop,
            ):
                best_threshold = threshold

    best_fallback: _CandidateRange | None = None
    if best_threshold is None:
        for start, stop, pair_padding in feasible_ranges:
            # Preserve the largest cost on a rounded minimum-padding plateau.
            fallback = candidate_range(
                first_start_with_padding_at_most(
                    start,
                    stop,
                    pair_padding,
                ),
                stop,
            )
            if best_fallback is None or (
                -fallback.padding_ratio,
                fallback.cost,
                -fallback.arrival,
                -fallback.start,
                -fallback.stop,
            ) > (
                -best_fallback.padding_ratio,
                best_fallback.cost,
                -best_fallback.arrival,
                -best_fallback.start,
                -best_fallback.stop,
            ):
                best_fallback = fallback

    selected = best_threshold if best_threshold is not None else best_fallback
    if selected is not None:
        return _Candidate(
            records=tuple(sorted_pending[selected.start : selected.stop + 1]),
            cost=selected.cost,
            padding_ratio=selected.padding_ratio,
            arrival=selected.arrival,
        )

    single = max(
        (item for item in sorted_pending if item.record.cost <= max_batch_memory),
        key=lambda item: (item.record.cost, -item.arrival),
        default=None,
    )
    if single is not None:
        return _single_candidate(single)
    oldest = min(pending, key=lambda item: item.arrival)
    raise ValueError(
        "A sample exceeds max_batch_memory: "
        f"index={oldest.record.index} memory={oldest.record.cost} "
        f"budget={max_batch_memory}."
    )


def send(connection: socket.socket, message) -> None:
    payload = pickle.dumps(message, protocol=5)
    poll_timeout = connection.gettimeout()
    try:
        if poll_timeout is not None:
            connection.settimeout(60.0)
        connection.sendall(struct.pack("!I", len(payload)) + payload)
    finally:
        if connection.fileno() >= 0:
            connection.settimeout(poll_timeout)


def receive(connection: socket.socket, *, timeout: float = 60.0):
    deadline = time.monotonic() + timeout

    def read(size: int) -> bytes:
        result = bytearray()
        while len(result) < size:
            try:
                part = connection.recv(size - len(result))
            except TimeoutError:
                if time.monotonic() >= deadline:
                    raise
                continue
            if not part:
                raise EOFError("batch planner connection closed")
            result.extend(part)
        return bytes(result)

    size = struct.unpack("!I", read(4))[0]
    if size > 64 * 1024 * 1024:
        raise RuntimeError("batch planner message exceeds the metadata bound")
    # Private inherited socket, never an untrusted network endpoint.
    return pickle.loads(read(size))


def worker(connection: socket.socket) -> None:
    while True:
        try:
            operation, config = receive(connection)
        except EOFError:
            return
        try:
            if operation == "sort":
                rows, shuffle_ties, seed, epoch, pool_number = config
                if shuffle_ties and rows:
                    random.Random(f"{seed}:{epoch}:{pool_number}:{rows[0][0]}").shuffle(
                        rows
                    )
                rows.sort(key=lambda row: row[1], reverse=True)
                send(connection, ("sorted", rows))
                continue
            if operation != "plan":
                raise RuntimeError(f"unknown planner operation: {operation}")
            window = (
                1 if config["max_batch_samples"] == 1 else config["planning_window"]
            )

            def records() -> Iterator[_Record]:
                while True:
                    send(connection, ("read", window))
                    rows = receive(connection)
                    if not rows:
                        return
                    yield from (_Record(*row) for row in rows)

            def forward_warning(message, category, filename, lineno, file=None, line=None):
                send(connection, ("warning", str(message)))

            with warnings.catch_warnings():
                warnings.simplefilter("always")
                warnings.showwarning = forward_warning
                for plan in _plans(records(), **config):
                    send(
                        connection,
                        (
                            "plan",
                            ([(r.index, r.cost) for r in plan.records], plan.cost),
                        ),
                    )
            send(connection, ("end", None))
        except (BrokenPipeError, EOFError, ConnectionResetError):
            return
        except BaseException as error:
            send(connection, ("error", (type(error).__name__, str(error)[:4096])))


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as connection:
        worker(connection)
