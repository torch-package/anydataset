from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable


@runtime_checkable
class IndexIdentity(Protocol):
    """Expose a stable external index for a universe position."""

    def global_index(self, index: int) -> int: ...


@runtime_checkable
class SampleIdentity(Protocol):
    """Expose the stable sample lineage identifier at a universe position."""

    def sample_id(self, index: int) -> str: ...


class BatchSampleIdentity(SampleIdentity, Protocol):
    """Resolve stable sample lineage identifiers for one ordered index batch."""

    def sample_ids(self, indexes: Sequence[int]) -> Sequence[str]: ...


@runtime_checkable
class UniverseIdentity(Protocol):
    """Expose a stable identity for one complete logical sample universe."""

    def universe_id(self) -> str | None: ...


def resolve_sample_ids(
    identity: SampleIdentity,
    indexes: Sequence[int],
) -> tuple[str, ...]:
    """Normalize one ordered identity batch at the call boundary.

    Batch-aware identities are preferred; canonical scalar ``sample_id``
    implementations are expanded here when the optional batch operation is not
    available.
    """

    positions = tuple(indexes)
    batch = getattr(identity, "sample_ids", None)
    if callable(batch):
        values = batch(positions)
        if isinstance(values, (str, bytes, bytearray)) or not isinstance(
            values, Sequence
        ):
            raise TypeError("sample_ids() must return a sequence of strings.")
        resolved = tuple(values)
    else:
        resolved = tuple(identity.sample_id(index) for index in positions)
    if len(resolved) != len(positions):
        raise ValueError("sample_ids() must return one ID per requested index.")
    if any(not isinstance(value, str) or not value for value in resolved):
        raise ValueError("sample_ids() must return non-empty strings.")
    return resolved


__all__: list[str] = []
