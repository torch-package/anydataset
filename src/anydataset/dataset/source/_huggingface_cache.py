from __future__ import annotations

import os
from pathlib import Path


def datasets_cache_dir() -> Path | None:
    """Return the configured Hugging Face datasets cache, if any."""

    configured = os.environ.get("HF_DATASETS_CACHE")
    if configured:
        return Path(configured).expanduser()
    home = _home()
    return None if home is None else home / "datasets"


def hub_cache_dir() -> Path | None:
    """Return the configured Hugging Face Hub cache, if any."""

    configured = os.environ.get("HF_HUB_CACHE")
    if configured:
        return Path(configured).expanduser()
    home = _home()
    return None if home is None else home / "hub"


def _home() -> Path | None:
    configured = os.environ.get("HF_HOME")
    if not configured:
        return None
    return Path(configured).expanduser()
