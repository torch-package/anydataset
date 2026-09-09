"""Private fragment metadata helpers shared by staging publication paths."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Sequence, cast

from ..._runtime.logging import process_max_rss_bytes, write_warning
from ..jsonio import read_json
from .writer import fragment_json_path

FRAGMENT_LAYOUT_FILENAME = "layout.json"
FRAGMENT_LAYOUT_SCHEMA_VERSION = 1
_MAX_FRAGMENT_LAYOUT_ENTRIES = 1_000_000
_MAX_FRAGMENT_PATHS = 1_000_000
_MAX_FRAGMENT_INDEXES = 1_000_000


def fragment_paths(
    root: Path,
    *,
    include_fixed: bool = True,
) -> tuple[Path, ...]:
    """Return durable fragment directories in their stable publication order."""

    if not root.is_dir():
        return ()
    layout = read_fragment_layout(root)
    fixed_fragments: frozenset[str]
    if layout is not None and layout.get("mode") == "fixed":
        raw_fixed = layout.get("fixed_fragments", ())
        if not isinstance(raw_fixed, list):
            raise ValueError("Fragment layout fixed_fragments must be a list.")
        _guard_fragment_count(len(raw_fixed), _MAX_FRAGMENT_LAYOUT_ENTRIES, "fixed layout fragments")
        fixed_fragments = frozenset(cast(list[str], raw_fixed))
    else:
        fixed_fragments = frozenset()
    if any(not isinstance(name, str) or not name for name in fixed_fragments):
        raise ValueError("Fragment layout fixed_fragments must contain names.")
    # Keep resume discovery O(1) in fragment *contents*: layout.json is the
    # authoritative fixed-prefix inventory.  Scan the directory once, with a
    # hard entry bound, so a corrupt/stale root cannot create an unbounded list
    # before the caller gets a useful error.
    paths: list[Path] = []
    observed_entries = 0
    for fragment in root.iterdir():
        observed_entries += 1
        if observed_entries > _MAX_FRAGMENT_PATHS:
            _guard_fragment_count(
                observed_entries,
                _MAX_FRAGMENT_PATHS,
                "fragment directory entries",
            )
        if not fragment.is_dir() or fragment.name.startswith("."):
            continue
        metadata_path = fragment_json_path(fragment)
        if layout is not None and layout.get("mode") == "fixed":
            if fragment.name in fixed_fragments:
                # A listed directory that exists but has no fragment metadata
                # is a partial write, not a reclaimed range.  Reject it here
                # so direct publisher users cannot silently advance past its
                # samples; a completely absent directory is handled by the
                # explicit fixed-layout validators.
                if not metadata_path.is_file():
                    raise ValueError(
                        "Fixed fragment listed by layout is missing metadata: "
                        f"{fragment}."
                    )
            elif fragment.name.startswith("fixed-"):
                raise ValueError(
                    "Fixed fragment is not listed by layout metadata: "
                    f"{fragment}."
                )
            elif metadata_path.is_file():
                metadata = fragment_metadata(fragment)
                if "sample_start" in metadata:
                    raise ValueError(
                        "Fixed fragment is not listed by layout metadata: "
                        f"{fragment}."
                    )
        if metadata_path.is_file() and (
            include_fixed or fragment.name not in fixed_fragments
        ):
            paths.append(fragment)
            if len(paths) > _MAX_FRAGMENT_PATHS:
                _guard_fragment_count(
                    len(paths),
                    _MAX_FRAGMENT_PATHS,
                    "fragment paths",
                )
    return tuple(sorted(paths, key=lambda path: path.name))


def fragment_layout_path(root: str | Path) -> Path:
    return Path(root) / FRAGMENT_LAYOUT_FILENAME


def read_fragment_layout(root: str | Path) -> Mapping[str, object] | None:
    path = fragment_layout_path(root)
    if not path.is_file():
        return None
    data = read_json(path)
    if not isinstance(data, Mapping):
        raise ValueError("Fragment layout metadata must be a JSON object.")
    if data.get("schema_version") != FRAGMENT_LAYOUT_SCHEMA_VERSION:
        raise ValueError("Fragment layout schema_version mismatch.")
    mode = data.get("mode")
    if mode not in {"fixed"}:
        raise ValueError(f"Unsupported fragment layout mode: {mode!r}.")
    for name in ("fragment_samples", "sample_count", "tail_count"):
        value = data.get(name)
        if type(value) is not int or value < 0:
            raise ValueError(f"Fragment layout {name} must be non-negative.")
    fragment_samples = data["fragment_samples"]
    if fragment_samples == 0:
        raise ValueError("Fragment layout fragment_samples must be positive.")
    sample_count = data["sample_count"]
    tail_count = data["tail_count"]
    expected_tail = sample_count % fragment_samples
    if tail_count != expected_tail:
        raise ValueError("Fragment layout tail_count does not match sample_count.")
    fixed_fragments = data.get("fixed_fragments")
    if not isinstance(fixed_fragments, list) or any(
        not isinstance(name, str) or not name for name in fixed_fragments
    ):
        raise ValueError("Fragment layout fixed_fragments must be a list of names.")
    _guard_fragment_count(
        len(fixed_fragments),
        _MAX_FRAGMENT_LAYOUT_ENTRIES,
        "fixed layout fragments",
    )
    if len(set(fixed_fragments)) != len(fixed_fragments):
        raise ValueError("Fragment layout fixed_fragments must be unique.")
    if any(
        name in {".", ".."} or "/" in name or "\\" in name
        for name in fixed_fragments
    ):
        raise ValueError("Fragment layout fixed_fragments must be direct child names.")
    if len(fixed_fragments) != (
        sample_count + fragment_samples - 1
    ) // fragment_samples:
        raise ValueError(
            "Fragment layout fixed_fragments count does not match sample_count."
        )
    expected_fragment_count = (sample_count + fragment_samples - 1) // fragment_samples
    if len(fixed_fragments) != expected_fragment_count:
        raise ValueError(
            "Fragment layout fixed_fragments count does not match sample_count."
        )
    for ordinal, name in enumerate(fixed_fragments):
        start = ordinal * fragment_samples
        expected_name = (
            f"fixed-{start:012d}-{min(sample_count, start + fragment_samples):012d}"
        )
        if name != expected_name:
            raise ValueError(
                "Fragment layout fixed_fragments must describe contiguous fixed ranges."
            )
    tail = data.get("tail_fragment")
    expected_tail_fragment = fixed_fragments[-1] if tail_count else None
    if tail != expected_tail_fragment:
        raise ValueError("Fragment layout tail_fragment does not match tail_count.")
    return data


def read_fragment_indexes(
    path: Path,
    *,
    dataset_id: str,
    split: str | None,
) -> Sequence[int]:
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
) -> Sequence[int]:
    raw = data.get("sample_indexes")
    if raw is None:
        # Fixed packed fragments store their dense range instead of expanding
        # every sample index in metadata.  ``range`` preserves the Sequence
        # contract while keeping the physical prefix out of the Python heap.
        start = data.get("sample_start")
        if type(start) is not int or start < 0:
            raise ValueError(
                f"Fragment {path} sample_start must be a non-negative integer."
            )
        count = metadata_integer(data, "sample_count")
        if count <= 0:
            raise ValueError(f"Fragment {path} sample_count must be positive.")
        try:
            return range(start, start + count)
        except (OverflowError, ValueError) as error:
            raise ValueError(
                f"Fragment {path} dense range exceeds the supported index domain."
            ) from error
    if not isinstance(raw, list):
        raise ValueError("Fragment sample_indexes must be a list.")
    if not raw:
        raise ValueError(f"Fragment {path} sample_indexes must not be empty.")
    _guard_fragment_count(len(raw), _MAX_FRAGMENT_INDEXES, "fragment sample indexes")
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


def _guard_fragment_count(count: int, limit: int, context: str) -> None:
    if count <= limit:
        return
    try:
        write_warning(
            "materializer",
            f"{context} exceeds bounded retention: count={count} limit={limit}",
            event="fragment_retention_limit",
            fields={
                "context": context,
                "observed_count": count,
                "retention_limit": limit,
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": True,
                "process_max_rss_bytes": process_max_rss_bytes(),
            },
        )
    except BaseException:
        pass
    raise ValueError(f"{context} exceeds the supported limit of {limit}.")
