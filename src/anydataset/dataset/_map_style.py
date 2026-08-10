"""Internal structural contracts for map-style loading and batching."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, Literal, Protocol, runtime_checkable

from torch.utils.data import DataLoader, Sampler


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


class _LoadableDataset(Protocol):
    def dataloader(
        self,
        *,
        costs: None | Iterable[int] | Callable[[Any], int],
        max_batch_memory: int,
        materialize_callable_costs: bool = False,
        cost_aggregation: Literal["sum", "padded_max"] = "sum",
        shuffle: bool = False,
        sampler: Sampler[int] | None = None,
        seed: int = 0,
        epoch: int = 0,
        planning_window: int = 256,
        distributed_plan_window: int = 32,
        distributed_plan_sync: Literal["epoch", "window"] = "epoch",
        locality_window: int | None = None,
        max_batch_samples: int | None = None,
        max_padding_ratio: float = 0.2,
        oldest_pending_policy: Literal["singleton", "include", "defer"] = "singleton",
        drop_distributed_tail: bool = True,
        plan_observer: Callable[[Sequence[int], Sequence[int], int, int], None]
        | None = None,
        **loader_kwargs: Any,
    ) -> DataLoader[Any]: ...


__all__ = ["_BatchDataset", "_Growth", "_LoadableDataset"]
