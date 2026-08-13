from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ...store.jsonio import read_json
from .generations import (
    FilterGeneration,
    GenerationUnavailable,
    lease_current_filter_generation,
)
from .storage import load_partition_manifest, metrics_ready


def _metrics_path(cache_path: Path) -> Path:
    return cache_path / "metrics"


def ready_filter_generation(
    path: Path,
    expected: Mapping[str, Any],
    *,
    metrics: bool,
) -> tuple[FilterGeneration | None, str | None]:
    try:
        generation = lease_current_filter_generation(path)
    except FileNotFoundError:
        return None, "current generation pointer is missing"
    except (GenerationUnavailable, TypeError, ValueError) as exc:
        return None, f"current generation pointer is invalid: {exc}"
    reason = not_ready_reason(generation.path, expected, metrics=metrics)
    if reason is not None:
        generation.lease.close()
        return None, reason
    return generation, None


def is_ready(path: Path, expected: Mapping[str, Any], *, metrics: bool) -> bool:
    generation, _ = ready_filter_generation(path, expected, metrics=metrics)
    if generation is None:
        return False
    generation.lease.close()
    return True


def not_ready_reason(
    path: Path,
    expected: Mapping[str, Any],
    *,
    metrics: bool,
) -> str | None:
    if not (path / ".ready").is_file():
        return "ready marker is missing"
    metadata_path = path / "rule.json"
    if not metadata_path.is_file():
        return "rule metadata is missing"
    manifest_path = path / "partitions.json"
    if not manifest_path.is_file():
        return "partition manifest is missing"
    try:
        actual = read_json(metadata_path)
    except FileNotFoundError:
        return "cache files changed during readiness check"
    except (json.JSONDecodeError, UnicodeError) as exc:
        return f"rule metadata is invalid: {exc}"
    if not isinstance(actual, Mapping):
        return "rule metadata is invalid: expected a JSON object"
    if metadata_mismatch(actual, expected):
        return "rule metadata does not match current dataset identity"
    try:
        manifest = load_partition_manifest(manifest_path)
    except FileNotFoundError:
        return "cache files changed during readiness check"
    except (UnicodeError, TypeError, ValueError) as exc:
        return f"partition manifest is invalid: {exc}"
    expected_count = int(expected["base"]["sample_count"])
    if manifest.count != expected_count:
        return "partition sample count does not match current dataset"
    for file in manifest.files:
        if not (path / file.path).is_file():
            return f"partition shard is missing: {file.path}"
    if metrics:
        try:
            if not metrics_ready(_metrics_path(path), expected_count=expected_count):
                return "metrics cache is missing or incomplete"
        except FileNotFoundError:
            return "cache files changed during readiness check"
        except (UnicodeError, TypeError, ValueError) as exc:
            return f"metrics manifest is invalid: {exc}"
    return None


def metadata_mismatch(actual: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    return actual != expected
