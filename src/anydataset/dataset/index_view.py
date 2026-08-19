from __future__ import annotations

import time
from collections.abc import Iterator, Sequence, Sized
from contextlib import nullcontext
from typing import Any, Callable, cast

from torch.utils.data import Dataset

from ..types.item import Sample
from ._identity import SampleIdentity, resolve_sample_ids
from ._selection import selected_index_groups
from ._shuffle import active_shuffle_prefix, planned_shuffle_length, shuffle_prefix
from .abc import MapStyleABC


class OrderedIndexView(MapStyleABC):
    """Read unique dataset positions in an explicit caller-defined order."""

    __slots__ = ("_closed", "_dataset", "_indices")

    def __init__(self, dataset: Dataset[Sample], indices: Sequence[int]) -> None:
        if not isinstance(dataset, Dataset) or not isinstance(dataset, Sized):
            raise TypeError("dataset must be a map-style torch Dataset.")
        self._dataset = dataset
        self._indices = _indices(indices, len(dataset))
        self._closed = False

    @property
    def dataset(self) -> Dataset[Sample]:
        self._ensure_open()
        return self._dataset

    @property
    def indices(self) -> tuple[int, ...]:
        return self._indices

    def __len__(self) -> int:
        self._ensure_open()
        return len(self._indices)

    def __getitem__(self, index: int) -> Sample:
        return self.dataset[self._indices[index]]

    def cost_row(self, index: int) -> Any:
        position = self._indices[index]
        method = getattr(self.dataset, "cost_row", None)
        if not callable(method):
            return self.dataset[position]
        return cast(Callable[[int], Any], method)(position)

    def global_index(self, index: int) -> int:
        position = self._indices[index]
        method = getattr(self.dataset, "global_index", None)
        if not callable(method):
            return position
        return cast(Callable[[int], int], method)(position)

    def sample_id(self, index: int) -> str:
        position = self._indices[index]
        method = getattr(self.dataset, "sample_id", None)
        if not callable(method):
            raise TypeError("OrderedIndexView dataset does not provide sample_id().")
        value = cast(Callable[[int], str], method)(position)
        if not isinstance(value, str) or not value:
            raise ValueError("sample_id() must return a non-empty string.")
        return value

    def sample_ids(self, indexes: Sequence[int]) -> tuple[str, ...]:
        positions = tuple(self._indices[index] for index in indexes)
        if not isinstance(self.dataset, SampleIdentity):
            raise TypeError("OrderedIndexView dataset does not provide sample_id().")
        return resolve_sample_ids(self.dataset, positions)

    def universe_id(self) -> str | None:
        method = getattr(self.dataset, "universe_id", None)
        if not callable(method):
            return None
        value = cast(Callable[[], str | None], method)()
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError("universe_id() must return a non-empty string or None.")
        return value

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self._dataset, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> OrderedIndexView:
        self._ensure_open()
        enter = getattr(self._dataset, "__enter__", None)
        if callable(enter):
            enter()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("OrderedIndexView is closed.")

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        prefix = active_shuffle_prefix()
        indices = self._indices
        source_prefix: int | None = None
        if prefix is not None:
            logical_count = planned_shuffle_length(len(self))
            indices = self._indices[:logical_count]
            source_prefix = 0 if not indices else max(indices) + 1
        if not isinstance(self.dataset, MapStyleABC):
            yield from super()._shuffle(
                shuffle=shuffle,
                seed=seed,
                epoch=epoch,
                num_replicas=num_replicas,
                rank=rank,
            )
            return
        context = nullcontext() if prefix is None else shuffle_prefix(source_prefix)
        with context:
            yield from selected_index_groups(
                self.dataset,
                indices,
                shuffle=shuffle,
                seed=seed,
                epoch=epoch,
                num_replicas=num_replicas,
                rank=rank,
            )


class MissingSampleIdsError(LookupError):
    """Raised when one or more requested lineage IDs are absent from a dataset.

    ``sample_ids`` keeps the missing IDs in the caller's original order.  A
    single exception therefore describes the complete lookup result instead of
    forcing callers to discover missing IDs one at a time.
    """

    def __init__(self, sample_ids: Sequence[str]) -> None:
        self.sample_ids = tuple(sample_ids)
        rendered = ", ".join(repr(sample_id) for sample_id in self.sample_ids)
        super().__init__(f"dataset is missing requested sample_id(s): {rendered}.")

    @property
    def missing_sample_ids(self) -> tuple[str, ...]:
        """Compatibility spelling for callers that prefer an explicit name."""

        return self.sample_ids


def select_sample_ids(
    dataset: Dataset[Sample],
    sample_ids: Sequence[str],
    *,
    follow: bool = False,
    timeout: float | None = None,
    poll_interval: float = 0.1,
) -> OrderedIndexView:
    """Return a view for unique lineage IDs in the requested order.

    The dataset is scanned through its forward ``sample_id`` contract and the
    resolved dense positions are passed to :class:`OrderedIndexView`.  The
    caller's order is preserved, duplicate requests are rejected, and all
    missing IDs are reported together through :class:`MissingSampleIdsError`.

    With ``follow=True``, the dataset must expose the public append-only live
    reader contract: ``sealed`` and ``wait_until(count, timeout=...)``.  The
    lookup scans only each newly published suffix.  Missing IDs remain pending
    while the dataset can grow, become :class:`MissingSampleIdsError` once it is
    sealed, and are included in the message of a timeout.
    """

    _validate_sample_id_dataset(dataset)
    requested = _requested_sample_ids(sample_ids)
    _validate_follow_options(follow, timeout, poll_interval)
    if not requested:
        return OrderedIndexView(dataset, ())
    positions: dict[str, int] = {}
    scanned = _extend_sample_id_positions(dataset, positions, start=0)
    if follow:
        scanned = _follow_sample_ids(
            dataset,
            requested,
            positions,
            scanned=scanned,
            timeout=timeout,
            poll_interval=poll_interval,
        )
    missing = _missing_sample_ids(requested, positions)
    if missing:
        raise MissingSampleIdsError(missing)
    return OrderedIndexView(
        dataset,
        tuple(positions[sample_id] for sample_id in requested),
    )


def _validate_sample_id_dataset(dataset: object) -> None:
    if not isinstance(dataset, Dataset) or not isinstance(dataset, Sized):
        raise TypeError("dataset must be a sized map-style torch Dataset.")
    if not isinstance(dataset, SampleIdentity):
        raise TypeError("dataset must provide sample_id().")


def _requested_sample_ids(sample_ids: Sequence[str]) -> tuple[str, ...]:
    if isinstance(sample_ids, (str, bytes, bytearray)) or not isinstance(
        sample_ids, Sequence
    ):
        raise TypeError("sample_ids must be a sequence of non-empty strings.")
    requested: list[str] = []
    seen: set[str] = set()
    duplicates: list[str] = []
    for position, sample_id in enumerate(sample_ids):
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"sample_ids[{position}] must be a non-empty string.")
        if sample_id in seen:
            if sample_id not in duplicates:
                duplicates.append(sample_id)
        else:
            seen.add(sample_id)
            requested.append(sample_id)
    if duplicates:
        rendered = ", ".join(repr(sample_id) for sample_id in duplicates)
        raise ValueError(f"sample_ids must be unique; repeated ID(s): {rendered}.")
    return tuple(requested)


def _extend_sample_id_positions(
    dataset: Dataset[Sample],
    positions: dict[str, int],
    *,
    start: int,
) -> int:
    identity = cast(SampleIdentity, dataset)
    length = len(cast(Sized, dataset))
    if length < start:
        raise RuntimeError(
            "live dataset length decreased while resolving sample_id values."
        )
    duplicates: dict[str, list[int]] = {}
    resolved = resolve_sample_ids(identity, range(start, length))
    for position, sample_id in enumerate(resolved, start=start):
        previous = positions.get(sample_id)
        if previous is not None:
            duplicates.setdefault(sample_id, [previous]).append(position)
            continue
        positions[sample_id] = position
    if duplicates:
        rendered = ", ".join(
            f"{sample_id!r} at positions {tuple(positions_list)!r}"
            for sample_id, positions_list in duplicates.items()
        )
        raise ValueError(f"dataset contains duplicate sample_id(s): {rendered}.")
    return length


def _follow_sample_ids(
    dataset: Dataset[Sample],
    requested: tuple[str, ...],
    positions: dict[str, int],
    *,
    scanned: int,
    timeout: float | None,
    poll_interval: float,
) -> int:
    wait_until = getattr(dataset, "wait_until", None)
    if not callable(wait_until) or not hasattr(dataset, "sealed"):
        raise TypeError(
            "follow=True requires a live dataset with sealed and "
            "wait_until(count, timeout=...)."
        )
    wait = cast(Callable[..., None], wait_until)
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        missing = _missing_sample_ids(requested, positions)
        if not missing:
            return scanned
        if _dataset_sealed(dataset):
            raise MissingSampleIdsError(missing)
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _sample_id_timeout(missing, timeout)
            wait_timeout = min(poll_interval, remaining)
        else:
            wait_timeout = poll_interval
        try:
            wait(scanned + 1, timeout=wait_timeout)
        except TimeoutError:
            if deadline is not None and time.monotonic() >= deadline:
                scanned = _extend_sample_id_positions(
                    dataset,
                    positions,
                    start=scanned,
                )
                missing = _missing_sample_ids(requested, positions)
                if not missing:
                    return scanned
                if _dataset_sealed(dataset):
                    raise MissingSampleIdsError(missing) from None
                raise _sample_id_timeout(missing, timeout) from None
        except IndexError:
            if not _dataset_sealed(dataset):
                raise
        scanned = _extend_sample_id_positions(dataset, positions, start=scanned)


def _dataset_sealed(dataset: object) -> bool:
    sealed = getattr(dataset, "sealed", None)
    if type(sealed) is not bool:
        raise TypeError("live dataset sealed must be a boolean.")
    return sealed


def _missing_sample_ids(
    requested: Sequence[str],
    positions: dict[str, int],
) -> tuple[str, ...]:
    return tuple(sample_id for sample_id in requested if sample_id not in positions)


def _sample_id_timeout(
    missing: Sequence[str],
    timeout: float | None,
) -> TimeoutError:
    rendered = ", ".join(repr(sample_id) for sample_id in missing)
    return TimeoutError(
        f"sample_id lookup timed out after {timeout} seconds; still missing: "
        f"{rendered}."
    )


def _validate_follow_options(
    follow: bool,
    timeout: float | None,
    poll_interval: float,
) -> None:
    if type(follow) is not bool:
        raise TypeError("follow must be a boolean.")
    if timeout is not None and timeout < 0:
        raise ValueError("timeout must be non-negative or None.")
    if poll_interval <= 0:
        raise ValueError("poll_interval must be positive.")


def _indices(values: Sequence[int], length: int) -> tuple[int, ...]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise TypeError("indices must be a sequence of integers.")
    output: list[int] = []
    seen: set[int] = set()
    for position, value in enumerate(values):
        if type(value) is not int:
            raise TypeError(f"indices[{position}] must be an integer.")
        if value < 0:
            raise ValueError(f"indices[{position}] must be non-negative.")
        if value >= length:
            raise IndexError(
                f"indices[{position}] exceeds dataset length {length}: {value}."
            )
        if value in seen:
            raise ValueError(
                f"indices must be unique; dataset index {value} is repeated."
            )
        output.append(value)
        seen.add(value)
    return tuple(output)


__all__ = ["MissingSampleIdsError", "OrderedIndexView", "select_sample_ids"]
