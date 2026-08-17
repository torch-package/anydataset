from __future__ import annotations

from pathlib import Path

from .._io.permissions import use_permissions, validate_permissions
from ..permissions import WritePermissions
from .manifest.io import read_view_manifest
from .payload.archive import write_payload_index
from .reader import read_store_dataset


def rebuild_store_payload_indexes(
    root: str | Path,
    *,
    permissions: WritePermissions | None = None,
    cache_permissions: WritePermissions | None = None,
) -> tuple[Path, ...]:
    """Rebuild seekable tar sidecars for every manifest-referenced store shard."""

    selected = validate_permissions(permissions)
    selected_cache = validate_permissions(cache_permissions)
    with use_permissions(selected):
        return _rebuild_store_payload_indexes(
            root,
            cache_permissions=selected_cache,
        )


def _rebuild_store_payload_indexes(
    root: str | Path,
    *,
    cache_permissions: WritePermissions | None,
) -> tuple[Path, ...]:
    resolved = Path(root).expanduser()
    with read_store_dataset(
        resolved,
        cache_permissions=cache_permissions,
    ) as dataset:
        views = tuple(dataset.views)

    outputs: list[Path] = []
    for view in views:
        shards = dict.fromkeys(
            entry.shard for entry in read_view_manifest(resolved, view)
        )
        outputs.extend(write_payload_index(resolved, view, shard) for shard in shards)
    return tuple(outputs)


__all__ = ["rebuild_store_payload_indexes"]
