from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._io import locking

if TYPE_CHECKING:
    from .types import Spec


def anydataset_home() -> Path:
    if os.environ.get("ANYDATASET_HOME"):
        return Path(os.environ["ANYDATASET_HOME"]).expanduser()
    return Path("~/.cache/anydataset").expanduser()


def _cache_dir() -> Path:
    return anydataset_home() / "cache"


@dataclass(frozen=True)
class CacheManifest:
    cache_path: Path
    metadata_path: Path
    lock_path: Path
    ready_path: Path


class CacheManager:
    def __init__(self) -> None:
        self.root: Path = _cache_dir()

    def prepare(self, spec: Spec) -> CacheManifest:
        cache_path = self._cache_path(spec)
        cache_path.mkdir(parents=True, exist_ok=True)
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
        cache.ready_path.write_text("ready\n", encoding="utf-8")

    @contextmanager
    def prepare_lock(self, cache: CacheManifest) -> Iterator[None]:
        with locking.FileLock(cache.lock_path):
            yield

    def _cache_path(self, spec: Spec) -> Path:
        return self.root / "sources" / spec.cache_relpath

def _write_json(path: Path, value: Any) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n"
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp_path.write_text(payload, encoding="utf-8")
    tmp_path.replace(path)
