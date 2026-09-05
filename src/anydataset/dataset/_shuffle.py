from __future__ import annotations

import random
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import islice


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
# bounded windows so the first group does not wait for every source group.  The
# sample cap is separate from the group cap: a source is allowed to expose one
# payload group per shard, and a single shard group can otherwise contain the
# whole dataset.
_SHUFFLE_BUFFER_GROUPS = 4096
_SHUFFLE_BUFFER_SAMPLES = 65_536
_SHUFFLE_GROUP_SAMPLE_CHUNK = 4096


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


def contiguous_rank_range(
    sample_count: int,
    num_replicas: int,
    rank: int,
) -> range:
    """Return one rank's fixed-width contiguous prefix interval.

    Every rank owns at most ``ceil(sample_count / num_replicas)`` samples and
    rank order remains contiguous.  When the count is not divisible, the
    trailing ranks may be empty because the interval width is fixed by ceil.
    """

    if isinstance(sample_count, bool) or not isinstance(sample_count, int):
        raise TypeError("sample_count must be an integer.")
    if sample_count < 0:
        raise ValueError("sample_count must be non-negative.")
    if isinstance(num_replicas, bool) or not isinstance(num_replicas, int):
        raise TypeError("num_replicas must be an integer.")
    if num_replicas <= 0:
        raise ValueError("num_replicas must be positive.")
    if isinstance(rank, bool) or not isinstance(rank, int):
        raise TypeError("rank must be an integer.")
    if rank < 0 or rank >= num_replicas:
        raise ValueError("rank must satisfy 0 <= rank < num_replicas.")
    width = (sample_count + num_replicas - 1) // num_replicas
    start = rank * width
    return range(start, min(start + width, sample_count))


def contiguous_rank_groups(
    groups: Iterable[Sequence[int]],
    *,
    sample_count: int,
    num_replicas: int,
    rank: int,
) -> Iterator[Sequence[int]]:
    """Apply one contiguous rank interval while preserving source groups."""

    owned = contiguous_rank_range(sample_count, num_replicas, rank)
    owned_start, owned_stop = owned.start, owned.stop
    if owned_stop <= owned_start:
        return
    position = 0
    for group in groups:
        if position >= sample_count or position >= owned_stop:
            return
        size = min(len(group), sample_count - position)
        if size <= 0:
            continue
        start = max(owned_start - position, 0)
        stop = min(owned_stop - position, size)
        if start < stop:
            if start == 0 and stop == size and len(group) == size:
                yield group
            else:
                yield group[start:stop]
        position += size


def contiguous_rank_index_groups(
    groups: Iterable[Sequence[int]],
    *,
    sample_count: int,
    num_replicas: int,
    rank: int,
) -> Iterator[Sequence[int]]:
    """Clip interleaved groups by their canonical sample indexes.

    Most sources expose groups in canonical order and can use
    :func:`contiguous_rank_groups`.  Store payload sidecars are bucketed by
    payload key, however, so their outer order may interleave sample indexes.
    This helper keeps each payload group intact while assigning ownership from
    the dense canonical sample-index interval.
    """

    owned = contiguous_rank_range(sample_count, num_replicas, rank)
    lower, upper = owned.start, owned.stop
    if upper <= lower:
        return
    for group in groups:
        if isinstance(group, range) and group.step > 0:
            if group.stop <= lower or group.start >= upper:
                continue
            start = max(
                0,
                (lower - group.start + group.step - 1) // group.step,
            )
            stop = min(
                len(group),
                max(0, (upper - group.start + group.step - 1) // group.step),
            )
            if start < stop:
                yield group[start:stop]
            continue
        selected = tuple(index for index in group if lower <= index < upper)
        if selected:
            yield selected


def rank_local_index_shuffle_groups(
    groups: Iterable[Sequence[int]],
    *,
    sample_count: int,
    shuffle: bool,
    seed: int,
    epoch: int,
    num_replicas: int,
    rank: int,
) -> Iterator[Sequence[int]]:
    """Assign ownership by index before applying epoch-local group shuffle."""

    if not isinstance(shuffle, bool):
        raise TypeError("shuffle must be a boolean.")
    local_groups = contiguous_rank_index_groups(
        groups,
        sample_count=sample_count,
        num_replicas=num_replicas,
        rank=rank,
    )
    if not shuffle:
        yield from local_groups
        return
    yield from shuffle_index_groups(
        local_groups,
        shuffle=True,
        seed=seed,
        epoch=epoch,
        num_replicas=1,
        rank=0,
    )


def rank_local_shuffle_groups(
    groups: Iterable[Sequence[int]],
    *,
    sample_count: int,
    shuffle: bool,
    seed: int,
    epoch: int,
    num_replicas: int,
    rank: int,
) -> Iterator[Sequence[int]]:
    """Assign a stable rank-local shard before applying epoch shuffle.

    Cost production owns one immutable local shard.  Shuffling the global
    stream and striding it across ranks would move an index between producers
    on every epoch, making a rank-scoped reader reject otherwise valid costs.
    Partition the source order first, then shuffle only the selected rank's
    groups.  The resulting order is deterministic for each epoch while rank
    ownership remains invariant.
    """

    if not isinstance(shuffle, bool):
        raise TypeError("shuffle must be a boolean.")
    local_groups = contiguous_rank_groups(
        groups,
        sample_count=sample_count,
        num_replicas=num_replicas,
        rank=rank,
    )
    if not shuffle:
        yield from local_groups
        return
    yield from shuffle_index_groups(
        local_groups,
        shuffle=True,
        seed=seed,
        epoch=epoch,
        num_replicas=1,
        rank=0,
    )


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
    sample_count: int | None = None,
) -> Iterator[Sequence[int]]:
    if type(shuffle) is not bool:
        raise TypeError("shuffle must be a boolean.")
    if sample_count is not None and (
        isinstance(sample_count, bool) or not isinstance(sample_count, int)
    ):
        raise TypeError("sample_count must be an integer or None.")
    if sample_count is not None and sample_count < 0:
        raise ValueError("sample_count must be non-negative.")
    if sample_count is None:
        if num_replicas != 1 or rank != 0:
            raise ValueError(
                "sample_count is required when shuffling or reading with "
                "multiple replicas."
            )
        local_groups: Iterable[Sequence[int]] = groups
    else:
        # Ownership is defined over the canonical source order.  Partition
        # before introducing any epoch-dependent ordering so an index cannot
        # move to another rank when ``seed`` or ``epoch`` changes.
        local_groups = contiguous_rank_groups(
            groups,
            sample_count=sample_count,
            num_replicas=num_replicas,
            rank=rank,
        )

    if not shuffle:
        # Keep the non-shuffled path bounded for generic source sequences while
        # retaining allocation-free slices for ranges and internal lazy groups.
        yield from (
            chunk
            for group in local_groups
            for chunk in _bounded_group_chunks(
                group,
                _SHUFFLE_GROUP_SAMPLE_CHUNK,
                preserve_lazy=True,
            )
            if len(chunk) > 0
        )
        return

    rng = random.Random(seed + epoch)
    # Split oversized source groups before planning.  ``list(group)`` used
    # to make one giant payload/range group a synchronous O(N) operation;
    # bounded chunks keep both the first-yield work and retained memory
    # independent of the source's total sample count.
    source = (
        chunk
        for group in local_groups
        for chunk in _bounded_group_chunks(
            group,
            _SHUFFLE_GROUP_SAMPLE_CHUNK,
        )
        if len(chunk) > 0
    )
    buffered, exhausted = _take_group_window(
        source,
        _SHUFFLE_BUFFER_GROUPS,
        _SHUFFLE_BUFFER_SAMPLES,
    )
    if exhausted:
        # Preserve the exact historical ordering for bounded datasets.
        rng.shuffle(buffered)
        ordered: Iterable[Sequence[int]] = buffered
    else:
        # Probe one bounded chunk to distinguish an exactly bounded source
        # from a longer stream.  The probe itself is at most
        # ``_SHUFFLE_GROUP_SAMPLE_CHUNK`` samples.
        try:
            first_extra = next(source)
        except StopIteration:
            first_extra = None
        if first_extra is None:
            rng.shuffle(buffered)
            ordered = buffered
        else:
            # The source exceeded the planning cap.  Shuffle bounded
            # windows and continue consuming lazily; no full group list is
            # built and no individual group exceeds the sample chunk cap.
            buffered.append(first_extra)
            ordered = _windowed_shuffled_groups(
                source,
                buffered,
                rng,
                _SHUFFLE_BUFFER_GROUPS,
                _SHUFFLE_BUFFER_SAMPLES,
            )
    position = 0
    for group in ordered:
        size = len(group)
        if size == 0:
            continue
        group_seed = rng.getrandbits(64)
        position += size
        indexes = list(group)
        random.Random(group_seed).shuffle(indexes)
        yield indexes


def _bounded_group_chunks(
    group: Sequence[int],
    chunk_size: int,
    *,
    preserve_lazy: bool = False,
) -> Iterator[Sequence[int]]:
    """Yield bounded views/chunks of one source group.

    ``range`` slicing is allocation-free, which covers the common map-style
    and store paths.  Other sequences are consumed through a bounded iterator
    window so a custom sequence cannot force a complete materialization merely
    because its group is large.
    """

    size = len(group)
    if size <= chunk_size:
        yield group
        return
    lazy_slices = (
        isinstance(group, range)
        or getattr(
            group,
            "_preserves_lazy_slices",
            False,
        )
        is True
    )
    if preserve_lazy and lazy_slices:
        # Internal segment groups expose an allocation-free slice operation
        # just like ``range``. Preserve the whole group; the caller's rank
        # slice remains lazy and retains source locality.
        yield group
        return
    source = iter(group)
    while True:
        chunk = tuple(islice(source, chunk_size))
        if not chunk:
            return
        yield chunk


def _take_group_window(
    source: Iterator[Sequence[int]],
    max_groups: int,
    max_samples: int,
) -> tuple[list[Sequence[int]], bool]:
    """Take a group window bounded by both group count and sample count.

    The boolean is true only when the source was exhausted while filling the
    window.  When either cap is reached, the caller may probe one additional
    group; that probe is itself bounded by :func:`_bounded_group_chunks`.
    """

    buffered: list[Sequence[int]] = []
    samples = 0
    while len(buffered) < max_groups and samples < max_samples:
        try:
            group = next(source)
        except StopIteration:
            return buffered, True
        buffered.append(group)
        samples += len(group)
    return buffered, False


def _windowed_shuffled_groups(
    source: Iterator[Sequence[int]],
    initial: list[Sequence[int]],
    rng: random.Random,
    window_size: int,
    sample_limit: int,
) -> Iterator[Sequence[int]]:
    """Yield shuffled bounded windows from an otherwise unbounded group stream."""

    window = initial
    while window:
        rng.shuffle(window)
        yield from window
        window, exhausted = _take_group_window(source, window_size, sample_limit)
        if exhausted:
            # The final window has already been fully consumed from ``source``.
            # Avoid one more probe and let the next loop yield it.
            if window:
                rng.shuffle(window)
                yield from window
            return
