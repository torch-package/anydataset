from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from enum import Enum

    class _StrEnum(str, Enum):
        """Static model of the runtime StrEnum alias."""

        @staticmethod
        def _generate_next_value_(
            name: str,
            start: int,
            count: int,
            last_values: list[object],
        ) -> str:
            del start, count, last_values
            return name.lower()

else:
    from enum import StrEnum

    _StrEnum = StrEnum
