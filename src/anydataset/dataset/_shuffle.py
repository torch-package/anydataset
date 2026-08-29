from __future__ import annotations

import random
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass(frozen=True)
class _ShufflePrefix:
    sample_count: int


_SHUFFLE_PREFIX: ContextVar[_ShufflePrefix | None] = ContextVar(
    "anydataset_shuffle_prefix",
    default=None,
)

# Keep shuffle planning responsive for very large grouped datasets.  Small
# datasets still use the historical whole-epoch shuffle (and therefore retain
# byte-for-byte deterministic ordering), while larger streams are shuffled in
# bounded windows so the first group does not wait for every source group.
_SHUFFLE_BUFFER_GROUPS = 4096


@contextmanager
def shuffle_prefix(sample_count: int | None) -> Iterator[None]:
    """Cap source-owned shuffle planning to one committed sample prefix."""

    if sample_count is not None:
        if isinstance(sample_count, bool) or not isinstance(sample_count, int):
            raise TypeError("shuffle sample_count must be an integer or None.")
        if sample_count < 0:
            raise ValueError("shuffle sample_count must be non-negative.")
    token = _SHUFFLE_PREFIX.set(
        None if sample_count is None else _ShufflePrefix(sample_count)
    )
    try:
        yield
    finally:
        _SHUFFLE_PREFIX.reset(token)


def planned_shuffle_length(length: int) -> int:
    """Resolve the active prefix cap against one source's current length."""

    if isinstance(length, bool) or not isinstance(length, int):
        raise TypeError("shuffle dataset length must be an integer.")
    if length < 0:
        raise ValueError("shuffle dataset length must be non-negative.")
    state = _SHUFFLE_PREFIX.get()
    if state is None:
        return length
    if state.sample_count > length:
        raise ValueError(
            "shuffle sample_count exceeds the source length: "
            f"sample_count={state.sample_count}, length={length}."
        )
    return state.sample_count


def active_shuffle_prefix() -> int | None:
    """Return the explicit cap for the current source-shuffle context."""

    state = _SHUFFLE_PREFIX.get()
    return None if state is None else state.sample_count


def index_groups(length: int, size: int) -> Iterator[range]:
    for start in range(0, length, size):
        yield range(start, min(start + size, length))


def shuffle_index_groups(
    groups: Iterable[Sequence[int]],
    *,
    shuffle: bool = True,
    seed: int,
    epoch: int,
    num_replicas: int,
    rank: int,
) -> Iterator[Sequence[int]]:
    if shuffle:
        rng = random.Random(seed + epoch)
        source = (group for group in groups if len(group) > 0)
        buffered = list(_take_groups(source, _SHUFFLE_BUFFER_GROUPS))
        try:
            first_extra = next(source)
        except StopIteration:
            first_extra = None
        if first_extra is None:
            # Preserve the exact historical ordering for bounded datasets.
            rng.shuffle(buffered)
            ordered: Iterable[Sequence[int]] = buffered
        else:
            # The source exceeded the planning cap.  Shuffle bounded windows
            # and continue consuming lazily; no full group list is built.
            buffered.append(first_extra)
            ordered = _windowed_shuffled_groups(
                source,
                buffered,
                rng,
                _SHUFFLE_BUFFER_GROUPS,
            )
    else:
        ordered = groups
        rng = None

    position = 0
    for group in ordered:
        size = len(group)
        if size == 0:
            continue
        group_seed = None if rng is None else rng.getrandbits(64)
        offset = (rank - position) % num_replicas
        position += size
        if offset >= size:
            continue
        if group_seed is None:
            yield group[offset::num_replicas]
            continue
        indexes = list(group)
        random.Random(group_seed).shuffle(indexes)
        yield indexes[offset::num_replicas]


def _take_groups(
    source: Iterator[Sequence[int]], count: int
) -> Iterator[Sequence[int]]:
    for _ in range(count):
        try:
            yield next(source)
        except StopIteration:
            return


def _windowed_shuffled_groups(
    source: Iterator[Sequence[int]],
    initial: list[Sequence[int]],
    rng: random.Random,
    window_size: int,
) -> Iterator[Sequence[int]]:
    """Yield shuffled bounded windows from an otherwise unbounded group stream."""

    window = initial
    while window:
        rng.shuffle(window)
        yield from window
        window = list(_take_groups(source, window_size))
