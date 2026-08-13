from __future__ import annotations

from pathlib import Path

from .._io.permissions import use_permissions, validate_permissions
from ..permissions import WritePermissions


def migrate_store(
    source: str | Path,
    output: str | Path,
    *,
    permissions: WritePermissions | None = None,
    cache_permissions: WritePermissions | None = None,
) -> Path:
    """Migrate a schema-v1 store to an independent schema-v3 store.

    This is the public store-level migration entry point. It intentionally
    writes a standalone output store with copied payload shards, suitable for
    publishing or moving independently from the source store.
    """

    selected = validate_permissions(permissions)
    selected_cache = validate_permissions(cache_permissions)
    with use_permissions(selected):
        from .manifest.migration import migrate_store as _migrate_store

        return _migrate_store(
            source,
            output,
            cache_permissions=selected_cache,
        )


__all__ = ["migrate_store"]
