from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class IndexIdentity(Protocol):
    """Expose a stable external index for a universe position."""

    def global_index(self, index: int) -> int: ...


@runtime_checkable
class SampleIdentity(Protocol):
    """Expose the stable sample lineage identifier at a universe position."""

    def sample_id(self, index: int) -> str: ...


@runtime_checkable
class UniverseIdentity(Protocol):
    """Expose a stable identity for one complete logical sample universe."""

    def universe_id(self) -> str | None: ...


__all__: list[str] = []
