from __future__ import annotations

from collections.abc import Iterator, Sequence, Sized
from typing import Any, Callable, cast

from torch.utils.data import Dataset

from ..types.item import Sample
from ._identity import SampleIdentity, resolve_sample_ids
from ._selection import selected_index_groups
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
        if not isinstance(self.dataset, MapStyleABC):
            yield from super()._shuffle(
                shuffle=shuffle,
                seed=seed,
                epoch=epoch,
                num_replicas=num_replicas,
                rank=rank,
            )
            return
        yield from selected_index_groups(
            self.dataset,
            self._indices,
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            num_replicas=num_replicas,
            rank=rank,
        )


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


__all__ = ["OrderedIndexView"]
