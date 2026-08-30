from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._io import locking
from ._io.files import atomic_write_text
from ._io.permissions import make_directory, use_permissions, validate_permissions
from .permissions import WritePermissions

if TYPE_CHECKING:
    from .types import Spec


def anydataset_home() -> Path:
    if os.environ.get("ANYDATASET_HOME"):
        return Path(os.environ["ANYDATASET_HOME"]).expanduser()
    return Path("~/.cache/anydataset").expanduser()


def anydataset_cost_home() -> Path:
    """Return the root used for persistent cost manifests.

    Cost metadata can be placed on a faster local volume without moving the
    source/store/filter caches that share ``ANYDATASET_HOME``.  The override is
    intentionally a separate root so deployments can keep immutable source
    caches on shared storage while putting the lock-heavy cost index on local
    storage.  Callers should set it before starting every DDP rank.
    """

    configured = os.environ.get("ANYDATASET_COST_HOME")
    if configured:
        return Path(configured).expanduser()
    return anydataset_home() / "cache" / "costs"


def _cache_dir() -> Path:
    return anydataset_home() / "cache"


@dataclass(frozen=True)
class CacheManifest:
    cache_path: Path
    metadata_path: Path
    lock_path: Path
    ready_path: Path


class CacheManager:
    def __init__(
        self,
        cache_permissions: WritePermissions | None = None,
    ) -> None:
        self.root: Path = _cache_dir()
        self.cache_permissions = validate_permissions(cache_permissions)

    def prepare(self, spec: Spec) -> CacheManifest:
        with use_permissions(self.cache_permissions):
            return self._prepare(spec)

    def _prepare(self, spec: Spec) -> CacheManifest:
        cache_path = self._cache_path(spec)
        make_directory(cache_path, parents=True, exist_ok=True)
        metadata_path = cache_path / "metadata.json"
        lock_path = cache_path / ".prepare.lock"
        ready_path = cache_path / ".ready"
        if not metadata_path.exists():
            _write_json(metadata_path, spec.to_dict())
        return CacheManifest(
            cache_path=cache_path,
            metadata_path=metadata_path,
            lock_path=lock_path,
            ready_path=ready_path,
        )

    def is_ready(self, cache: CacheManifest) -> bool:
        return cache.ready_path.exists()

    def mark_ready(self, cache: CacheManifest) -> None:
        with use_permissions(self.cache_permissions):
            atomic_write_text(cache.ready_path, "ready\n")

    @contextmanager
    def prepare_lock(self, cache: CacheManifest) -> Iterator[None]:
        with (
            use_permissions(self.cache_permissions),
            locking.FileLock(cache.lock_path),
        ):
            yield

    def _cache_path(self, spec: Spec) -> Path:
        return self.root / "sources" / spec.cache_relpath


def _write_json(path: Path, value: Any) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n"
    atomic_write_text(path, payload)
