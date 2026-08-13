"""POSIX permissions for paths created by anydataset write operations."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WritePermissions:
    """POSIX modes requested for newly created files and directories.

    The process ``umask`` remains in effect and may remove requested bits.
    """

    file: int
    directory: int

    def __post_init__(self) -> None:
        _mode("file", self.file, maximum=0o777, required=0o600)
        _mode("directory", self.directory, maximum=0o7777, required=0o700)

    def to_dict(self) -> dict[str, int]:
        """Return the stable JSON-compatible runtime representation."""

        return {"file": self.file, "directory": self.directory}


def _mode(name: str, value: int, *, maximum: int, required: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"WritePermissions.{name} must be an integer.")
    if value < 0 or value > maximum:
        raise ValueError(
            f"WritePermissions.{name} must be between 0o0 and {maximum:#o}."
        )
    if value & required != required:
        raise ValueError(
            f"WritePermissions.{name} must include owner permissions {required:#o}."
        )


__all__ = ["WritePermissions"]
