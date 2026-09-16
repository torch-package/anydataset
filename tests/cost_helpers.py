"""Read-only cost fixtures for planner tests; no production callbacks."""

from collections.abc import Sequence


class CostValues:
    def __init__(self, values: Sequence[int]) -> None:
        self.values = values

    def get(self, index: int, *, timeout: float | None = None) -> int:
        return self.values[index]

    def wait_for(self, indexes, *, timeout=None):
        return {index: self.get(index, timeout=timeout) for index in indexes}

    def _wait_for_cancelable(self, indexes, *, timeout=None, cancel_event=None):
        return self.wait_for(indexes, timeout=timeout)
