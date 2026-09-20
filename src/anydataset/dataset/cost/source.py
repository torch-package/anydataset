"""Planner-facing cost lookup contract. Formulas are supplied by the caller."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable


@runtime_checkable
class CostSource(Protocol):
    """Cheap indexed costs; batch-capable sources may additionally expose wait_for."""

    def get(self, index: int, *, timeout: float | None = None) -> int: ...


def validate_cost_source(source: object) -> None:
    if source is not None and (
        isinstance(source, Mapping)
        or not (callable(source) or callable(getattr(source, "get", None)))
    ):
        raise TypeError(
            "costs must be a metadata cost_fn, an indexed CostSource, or None."
        )


__all__ = ["CostSource"]
