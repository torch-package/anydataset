"""Persistent, signature-scoped cost metadata for lazy batch planning.

The manifest is deliberately independent from the planner. A planner can use
ManifestCostSource as a normal cost source, while a training runtime may
submit the same source's cost_for calls to a background producer. A
synchronous miss remains correct when no producer is running.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .._io.files import atomic_write_text
from .._io.permissions import make_directory


@dataclass(frozen=True)
class CostContext:
    """Identity of one cost calculation universe.

    signature must change whenever the cost function or any input that can
    affect its result changes. universe_id separates different dataset
    revisions that happen to use the same cost function version.
    """

    signature: str
    universe_id: str | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _nonempty_string(self.signature, "cost context signature")
        if self.universe_id is not None:
            _nonempty_string(self.universe_id, "cost context universe_id")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("cost context metadata must be a mapping.")
        normalized = dict(self.metadata)
        if any(
            not isinstance(key, str)
            or not key
            or not isinstance(value, str)
            or not value
            for key, value in normalized.items()
        ):
            raise TypeError(
                "cost context metadata must map non-empty strings to strings."
            )
        object.__setattr__(self, "metadata", normalized)

    def to_dict(self) -> dict[str, object]:
        return {
            "signature": self.signature,
            "universe_id": self.universe_id,
            "metadata": dict(sorted(self.metadata.items())),
        }


class CostManifestMismatch(ValueError):
    """Raised when a manifest is opened with a different cost context."""


class CostManifest:
    """Read and append cost rows in a rank-sharded JSONL manifest.

    One writer should own each rank shard. Different ranks can append
    independently without a shared lock; readers merge all completed rows and
    refresh shard files when a background producer publishes new values.
    """

    schema_version = 1

    def __init__(
        self,
        path: str | Path,
        context: CostContext,
        *,
        rank: int | None = None,
    ) -> None:
        if not isinstance(context, CostContext):
            raise TypeError("context must be a CostContext.")
        self.path = Path(path)
        self.context = context
        self.rank = _rank() if rank is None else _non_negative_int(rank, "rank")
        make_directory(self.path, parents=True, exist_ok=True)
        self._metadata_path = self.path / "metadata.json"
        self._shard_path = self.path / f"costs.rank-{self.rank}.jsonl"
        self._lock = threading.RLock()
        self._records: dict[str, int] = {}
        self._shard_state: dict[Path, tuple[int, int]] = {}
        self._ensure_metadata()
        self.refresh()

    @property
    def shard_path(self) -> Path:
        """Return the append-only shard owned by this manifest instance."""

        return self._shard_path

    def lookup(self, sample_id: str) -> int | None:
        """Return a persisted cost, refreshing shards if they changed."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        with self._lock:
            self.refresh()
            return self._records.get(sample_id)

    def put(self, sample_id: str, cost: int) -> None:
        """Append one validated row, preserving an existing value."""

        sample_id = _nonempty_string(sample_id, "sample_id")
        cost = _positive_int(cost, "cost")
        with self._lock:
            self.refresh()
            existing = self._records.get(sample_id)
            if existing is not None:
                if existing != cost:
                    raise ValueError(
                        f"manifest cost conflict for sample_id={sample_id!r}: "
                        f"existing={existing}, new={cost}."
                    )
                return
            payload = json.dumps(
                {"sample_id": sample_id, "cost": cost},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            with self._shard_path.open("a", encoding="utf-8") as handle:
                handle.write(payload + "\n")
                handle.flush()
            self._records[sample_id] = cost
            self._remember_shard(self._shard_path)

    def refresh(self) -> None:
        """Merge rows appended by other ranks or a background producer."""

        with self._lock:
            for shard in sorted(self.path.glob("costs.rank-*.jsonl")):
                state = _file_state(shard)
                if self._shard_state.get(shard) == state:
                    continue
                self._read_shard(shard)
                self._shard_state[shard] = state

    def __len__(self) -> int:
        with self._lock:
            self.refresh()
            return len(self._records)

    def _ensure_metadata(self) -> None:
        expected = {
            "schema_version": self.schema_version,
            "context": self.context.to_dict(),
        }
        if self._metadata_path.exists():
            try:
                actual = json.loads(self._metadata_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid cost manifest metadata: {self._metadata_path}"
                ) from error
            if not isinstance(actual, Mapping):
                raise ValueError(
                    f"invalid cost manifest metadata: {self._metadata_path}"
                )
            if actual != expected:
                raise CostManifestMismatch(
                    "cost manifest context does not match: "
                    f"expected={expected['context']!r}, "
                    f"found={actual.get('context')!r}."
                )
            return
        atomic_write_text(
            self._metadata_path,
            json.dumps(expected, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        )

    def _read_shard(self, shard: Path) -> None:
        try:
            lines = shard.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return
        for line_number, line in enumerate(lines, start=1):
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid cost manifest row: {shard}:{line_number}"
                ) from error
            if not isinstance(row, Mapping):
                raise TypeError(
                    f"cost manifest row must be an object: {shard}:{line_number}"
                )
            sample_id = _nonempty_string(row.get("sample_id"), "sample_id")
            cost = _positive_int(row.get("cost"), "cost")
            existing = self._records.get(sample_id)
            if existing is not None and existing != cost:
                raise ValueError(
                    f"manifest contains conflicting costs for sample_id={sample_id!r}."
                )
            self._records[sample_id] = cost

    def _remember_shard(self, shard: Path) -> None:
        self._shard_state[shard] = _file_state(shard)


@runtime_checkable
class CostSource(Protocol):
    """Planner protocol for cost sources needing the sample index."""

    def cost_for(self, index: int, row: Any) -> int: ...


class ManifestCostSource:
    """Compute costs on manifest misses and persist the result."""

    def __init__(
        self,
        manifest: CostManifest,
        cost_fn: Callable[[Any], int],
        sample_id: Callable[[int], str],
        prefetch: Callable[[int], bool] | None = None,
        prefetch_window: int = 0,
    ) -> None:
        if not isinstance(manifest, CostManifest):
            raise TypeError("manifest must be a CostManifest.")
        if not callable(cost_fn):
            raise TypeError("cost_fn must be callable.")
        if not callable(sample_id):
            raise TypeError("sample_id must be callable.")
        if prefetch is not None and not callable(prefetch):
            raise TypeError("prefetch must be callable or None.")
        if isinstance(prefetch_window, bool) or not isinstance(prefetch_window, int):
            raise TypeError("prefetch_window must be an integer.")
        if prefetch_window < 0:
            raise ValueError("prefetch_window must be non-negative.")
        self.manifest = manifest
        self.cost_fn = cost_fn
        self.sample_id = sample_id
        self._prefetch_submit = prefetch
        self.prefetch_window = prefetch_window

    def cost_for(self, index: int, row: Any) -> int:
        resolved_index = _non_negative_int(index, "index")
        sample_id = _nonempty_string(self.sample_id(resolved_index), "sample_id")
        cached = self.manifest.lookup(sample_id)
        if cached is not None:
            return cached
        cost = _positive_int(self.cost_fn(row), "cost")
        self.manifest.put(sample_id, cost)
        return cost

    def prefetch_indexes(self, indexes: Iterable[int]) -> int:
        """Submit a bounded suffix in the planner's actual index order."""

        if self._prefetch_submit is None or self.prefetch_window == 0:
            return 0
        accepted = 0
        for index in islice(indexes, self.prefetch_window):
            resolved = _non_negative_int(index, "index")
            if self.manifest.lookup(
                self.sample_id(resolved)
            ) is None and self._prefetch_submit(resolved):
                accepted += 1
        return accepted

    def compute_if_missing(self, index: int, row: Any) -> int:
        """Compute a producer miss through the canonical indexed operation.

        Background producers use this explicit boundary so their callback can
        retain the (index, row) shape while all manifest lookup, validation,
        and persistence remain in cost_for.
        """

        return self.cost_for(index, row)

    def __call__(self, row: Any) -> int:
        raise TypeError(
            "ManifestCostSource needs the sample index; pass it to LoadingPlan.costs()."
        )


def _file_state(path: Path) -> tuple[int, int]:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return (-1, -1)
    return (stat.st_mtime_ns, stat.st_size)


def _rank() -> int:
    value = os.environ.get("RANK", "0")
    try:
        return _non_negative_int(int(value), "RANK")
    except ValueError as error:
        raise ValueError("RANK must be an integer.") from error


def _nonempty_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(f"{name} must be a non-empty string.")
    return value


def _non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a non-negative integer.")
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return value


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a positive integer.")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


__all__ = [
    "CostContext",
    "CostManifest",
    "CostManifestMismatch",
    "CostSource",
    "ManifestCostSource",
]
