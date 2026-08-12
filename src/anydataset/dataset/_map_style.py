"""Internal structural contracts for map-style loading and batching."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any, Protocol, runtime_checkable


class _Growth(Protocol):
    @property
    def previous_length(self) -> int: ...

    @property
    def current_length(self) -> int: ...


@runtime_checkable
class _BatchDataset(Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> Any: ...

    def cost_row(self, index: int) -> Any: ...

    def refresh(self) -> _Growth | None: ...

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]: ...


__all__ = ["_BatchDataset", "_Growth"]
