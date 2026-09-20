"""Planner-side evaluation of downstream formulas over existing dataset facts."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import CancelledError
from dataclasses import dataclass
from threading import Event
from typing import Protocol, TypeAlias, runtime_checkable

import numpy as np

from .metadata import Array, Column, Key, Metadata

CostFn: TypeAlias = Callable[[Mapping[Key, Column]], Sequence[int] | Array]


@runtime_checkable
class MetadataInput(Protocol):
    @property
    def metadata(self) -> Metadata: ...


@dataclass(frozen=True)
class MetadataCosts:
    """Transient batch adapter; owns no producer, manifest, or dataset resources."""

    dataset: MetadataInput
    cost_fn: CostFn

    def plan_identity(self) -> object:
        from ..store.materialize.identity import callable_id

        return callable_id(self.cost_fn)

    def get(self, index: int, *, timeout: float | None = None) -> int:
        return self.wait_for((index,), timeout=timeout)[index]

    def ready(self, sample_count: int) -> bool:
        return len(self.dataset.metadata) >= sample_count

    def wait_for(
        self, indexes: Iterable[int], *, timeout: float | None = None
    ) -> dict[int, int]:
        return self._wait_for_cancelable(indexes, timeout=timeout, cancel_event=None)

    def _wait_for_cancelable(
        self,
        indexes: Iterable[int],
        *,
        timeout: float | None = None,
        cancel_event: Event | None,
    ) -> dict[int, int]:
        del timeout  # There is no producer watermark to wait for.
        positions = tuple(indexes)
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("Metadata cost evaluation cancelled.")
        if not positions:
            return {}
        metadata = self.dataset.metadata
        columns = _CostColumns(metadata, positions)
        values = np.asarray(self.cost_fn(columns))
        if values.shape != (len(positions),) or values.dtype.kind not in {"i", "u"}:
            raise ValueError(
                "cost_fn must return one integer per metadata row, shaped [N]."
            )
        if np.any(values <= 0) or np.any(values > np.iinfo(np.int64).max):
            raise ValueError(
                "cost_fn must return positive integers within int64 range."
            )
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("Metadata cost evaluation cancelled.")
        return dict(zip(positions, map(int, values), strict=True))


class _CostColumns(Mapping[Key, Column]):
    """Keep optional variable facts off the numeric planning path."""

    def __init__(self, metadata: Metadata, positions: tuple[int, ...]) -> None:
        self._metadata = metadata
        self._positions = positions
        self._keys = tuple(field.key for field in metadata.fields)
        numeric = tuple(field.key for field in metadata.fields if not field.variable)
        self._columns = dict(metadata.read_many(positions, fields=numeric))

    def __getitem__(self, key: Key) -> Column:
        if key not in self._columns:
            if key not in self._keys:
                raise KeyError(key)
            self._columns[key] = self._metadata.read_many(
                self._positions, fields=(key,)
            )[key]
        return self._columns[key]

    def __iter__(self) -> Iterator[Key]:
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)
