"""Private fragment metadata helpers shared by staging publication paths."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from ..jsonio import read_json
from .writer import fragment_json_path


def fragment_paths(root: Path) -> tuple[Path, ...]:
    """Return durable fragment directories in their stable publication order."""

    if not root.is_dir():
        return ()
    return tuple(
        sorted(
            (
                path
                for path in root.iterdir()
                if path.is_dir()
                if not path.name.startswith(".")
                if fragment_json_path(path).is_file()
            ),
            key=lambda path: path.name,
        )
    )


def read_fragment_indexes(
    path: Path,
    *,
    dataset_id: str,
    split: str | None,
) -> tuple[int, ...]:
    """Read the compact authoritative index row for one staging fragment."""

    data = fragment_metadata(path)
    if data.get("dataset_id") != dataset_id:
        raise ValueError(f"Fragment {path} dataset_id does not match {dataset_id!r}.")
    if data.get("split") != split:
        raise ValueError(f"Fragment {path} split does not match {split!r}.")
    if data.get("fragment_id") != path.name:
        raise ValueError(f"Fragment {path} id does not match its directory name.")
    return fragment_sample_indexes(data, path=path)


def fragment_metadata(path: Path) -> Mapping[str, object]:
    data = read_json(fragment_json_path(path))
    if not isinstance(data, Mapping):
        raise ValueError("Fragment metadata must be a JSON object.")
    return data


def fragment_sample_indexes(
    data: Mapping[str, object],
    *,
    path: Path,
) -> tuple[int, ...]:
    raw = data.get("sample_indexes")
    if not isinstance(raw, list):
        raise ValueError("Fragment sample_indexes must be a list.")
    if not raw:
        raise ValueError(f"Fragment {path} sample_indexes must not be empty.")
    indexes: list[int] = []
    for value in raw:
        if type(value) is not int:
            raise ValueError("Fragment sample_indexes entries must be integers.")
        indexes.append(value)
    if metadata_integer(data, "sample_count") != len(indexes):
        raise ValueError("Fragment sample_count does not match sample_indexes.")
    return tuple(indexes)


def metadata_integer(data: Mapping[str, object], name: str) -> int:
    value = data.get(name)
    if type(value) is not int:
        raise ValueError(f"Fragment {name} must be an integer.")
    return value
