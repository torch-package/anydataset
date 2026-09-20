from __future__ import annotations

import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..._runtime.devices import Devices, resolve_devices
from ..._io.permissions import create_file, use_permissions, validate_permissions
from ..._runtime.logging import write_info
from ..._runtime.resume import dataset_sample_count
from ..._validation import (
    non_negative_int,
    optional_positive_float,
    optional_positive_int,
    positive_int,
)
from ..._io.locking import FileLock
from ...runtime import Runtime
from ...permissions import WritePermissions
from ...store.jsonio import write_json
from ..cache.generations import (
    FilterGeneration,
    cleanup_filter_generations_locked,
    create_filter_generation,
)
from ..cache.identity import (
    FilterBase,
    filter_base,
    filter_identity,
    filter_identity_key,
    filter_lock_path,
    filter_path as filter_path,
    metadata,
)
from ..cache.ready import ready_filter_generation
from ..cache.resume import cleanup_filter_resume_dir
from ..cache.storage import read_partitions
from ..types import (
    FilterChunkObserver,
    FilterFactory,
    FilterPredicate,
    _DatasetFactory,
    _Index,
    _Rule,
    _RuleValue,
)
from .writer import write_partitions

# Cache generation writes can scan a complete decision window.  Never make a
# foreground reader wait for another process to finish that work; callers can
# retry after observing the published generation instead.
_CACHE_LOCK_TIMEOUT = 0.5
_CACHE_LOCK_POLL = 0.2


class FilterExecutionSession:
    """Reuse one predicate per device across sequential decision segments."""

    def __init__(self, rule: _Rule) -> None:
        if not isinstance(rule, _Rule):
            raise TypeError("rule must be a FilterRule.")
        self._factory: FilterFactory = rule.factory
        self._name = rule.name
        self._rule_id = rule.rule_id
        self._version = rule.version
        self._content_id = rule.content_id
        self._oom_reject_limit = rule.oom_reject_limit
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._predicates: dict[str, FilterPredicate] = {}
        self._rule = _RuleValue(
            name=rule.name,
            factory=self._predicate,
            rule_id=rule.rule_id,
            version=rule.version,
            content_id=rule.content_id,
            oom_reject_limit=rule.oom_reject_limit,
        )

    @property
    def rule(self) -> _Rule:
        return self._rule

    def _predicate(self) -> FilterPredicate:
        self._reset_after_fork()
        device = os.environ.get("ANYDATASET_FILTER_DEVICE", "cpu")
        with self._lock:
            predicate = self._predicates.get(device)
            if predicate is None:
                predicate = self._factory()
                if not callable(predicate):
                    raise TypeError("filter factory must return a callable predicate.")
                self._predicates[device] = predicate
            return predicate

    def _reset_after_fork(self) -> None:
        pid = os.getpid()
        if pid == self._pid:
            return
        self._pid = pid
        self._lock = threading.Lock()
        self._predicates = {}

    def __getstate__(self) -> dict[str, Any]:
        return {
            "factory": self._factory,
            "name": self._name,
            "rule_id": self._rule_id,
            "version": self._version,
            "content_id": self._content_id,
            "oom_reject_limit": self._oom_reject_limit,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(
            _RuleValue(
                name=state["name"],
                factory=state["factory"],
                rule_id=state["rule_id"],
                version=state["version"],
                content_id=state["content_id"],
                oom_reject_limit=state.get("oom_reject_limit"),
            )
        )


@dataclass(frozen=True)
class _AppliedFilter:
    partitions: Mapping[str, _Index]
    generation: FilterGeneration


@dataclass(frozen=True)
class _EnsuredFilter:
    generation: FilterGeneration


def apply_filter(
    rule: _Rule,
    *,
    input_id: str | None,
    metrics: bool,
    device: Devices,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int | None,
    commit_samples: int,
    max_shard_samples: int | None,
    write_workers: int,
    write_prefetch: int | None,
    worker_timeout: float | None,
    runtime: Runtime,
    rebuild: bool,
    dataset_factory: _DatasetFactory,
    chunk_observer: FilterChunkObserver | None = None,
    allow_logical: bool = False,
    permissions: WritePermissions | None = None,
) -> _AppliedFilter:
    validated = validate_permissions(permissions)
    with use_permissions(validated):
        dataset = filter_base(
            dataset_factory(),
            input_id=input_id,
            allow_logical=allow_logical,
        )
        ensured = ensure_filter(
            dataset,
            rule,
            input_id=input_id,
            metrics=metrics,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            commit_samples=commit_samples,
            max_shard_samples=max_shard_samples,
            write_workers=write_workers,
            write_prefetch=write_prefetch,
            worker_timeout=worker_timeout,
            runtime=runtime,
            rebuild=rebuild,
            dataset_factory=dataset_factory,
            chunk_observer=chunk_observer,
            allow_logical=allow_logical,
            permissions=validated,
        )
        try:
            partitions = read_partitions(ensured.generation.path)
            return _AppliedFilter(
                partitions=partitions,
                generation=ensured.generation,
            )
        except Exception:
            ensured.generation.lease.close()
            raise


def ensure_filter(
    dataset: FilterBase,
    rule: _Rule,
    *,
    input_id: str | None,
    metrics: bool,
    device: Devices,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int | None,
    commit_samples: int,
    max_shard_samples: int | None,
    write_workers: int,
    write_prefetch: int | None,
    worker_timeout: float | None,
    runtime: Runtime,
    rebuild: bool,
    dataset_factory: _DatasetFactory,
    chunk_observer: FilterChunkObserver | None = None,
    allow_logical: bool = False,
    permissions: WritePermissions | None = None,
) -> _EnsuredFilter:
    dataset = filter_base(
        dataset,
        input_id=input_id,
        allow_logical=allow_logical,
    )
    if not isinstance(rule, _Rule):
        raise TypeError("rule must be a FilterRule.")
    if not isinstance(metrics, bool):
        raise TypeError("metrics must be a bool.")
    if not isinstance(rebuild, bool):
        raise TypeError("rebuild must be a bool.")
    if not isinstance(runtime, Runtime):
        raise TypeError("runtime must be a Runtime.")
    devices = resolve_devices(device)
    batch_size = positive_int("batch_size", batch_size)
    num_workers = non_negative_int("num_workers", num_workers)
    prefetch_factor = optional_positive_int("prefetch_factor", prefetch_factor)
    commit_samples = positive_int("commit_samples", commit_samples)
    max_shard_samples = optional_positive_int(
        "max_shard_samples",
        max_shard_samples,
    )
    write_workers = non_negative_int("write_workers", write_workers)
    write_prefetch = optional_positive_int("write_prefetch", write_prefetch)
    worker_timeout = optional_positive_float("worker_timeout", worker_timeout)

    identity = filter_identity(dataset, input_id=input_id)
    base_count = dataset_sample_count(dataset, context="filter")
    expected = metadata(identity, base_count, rule)
    cache_path = filter_path(rule, identity)

    if not rebuild:
        generation, reason = ready_filter_generation(
            cache_path,
            expected,
            metrics=metrics,
        )
        if generation is not None:
            return _EnsuredFilter(generation=generation)

    lock_path = filter_lock_path(rule, identity)
    with FileLock(
        lock_path,
        wait_timeout=_CACHE_LOCK_TIMEOUT,
        poll_interval=_CACHE_LOCK_POLL,
    ):
        if rebuild:
            cleanup_filter_resume_dir(cache_path)
            current = cache_path / "current.json"
            if current.is_file():
                current.unlink()
            reason = "rebuild requested"
        else:
            generation, reason = ready_filter_generation(
                cache_path,
                expected,
                metrics=metrics,
            )
            if generation is not None:
                return _EnsuredFilter(generation=generation)
            if reason is None:
                raise RuntimeError("filter cache miss must include a reason.")
        log_filter_cache_miss(
            cache_path,
            rule,
            identity,
            base_count=base_count,
            metrics=metrics,
            reason=reason,
        )
        generation = write_cache(
            cache_path,
            expected,
            dataset,
            rule,
            metrics=metrics,
            devices=devices,
            batch_size=batch_size,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            commit_samples=commit_samples,
            max_shard_samples=max_shard_samples,
            write_workers=write_workers,
            write_prefetch=write_prefetch,
            worker_timeout=worker_timeout,
            runtime=runtime,
            dataset_factory=dataset_factory,
            chunk_observer=chunk_observer,
            permissions=permissions,
        )
        return _EnsuredFilter(generation=generation)


def log_filter_cache_miss(
    path: Path,
    rule: _Rule,
    identity: Mapping[str, Any],
    *,
    base_count: int,
    metrics: bool,
    reason: str,
) -> None:
    fields = {
        "rule": rule.name,
        "cache_path": str(path),
        "identity_id": filter_identity_key(identity),
        "identity_kind": identity.get("kind"),
        "sample_count": base_count,
        "metrics": metrics,
        "reason": reason,
    }
    spec_id = identity.get("spec_id")
    if spec_id is not None:
        fields["spec_id"] = spec_id
    write_info(
        "filter",
        "building filter cache: "
        + " ".join(f"{key}={value!r}" for key, value in fields.items()),
        event="filter_cache_miss",
        fields=fields,
    )


def write_cache(
    path: Path,
    expected: Mapping[str, Any],
    dataset: FilterBase,
    rule: _Rule,
    *,
    metrics: bool,
    devices: tuple[str, ...],
    batch_size: int,
    num_workers: int,
    prefetch_factor: int | None,
    commit_samples: int,
    max_shard_samples: int | None,
    write_workers: int,
    write_prefetch: int | None,
    worker_timeout: float | None,
    runtime: Runtime,
    dataset_factory: _DatasetFactory,
    chunk_observer: FilterChunkObserver | None = None,
    permissions: WritePermissions | None = None,
) -> FilterGeneration:
    sample_count = int(expected["base"]["sample_count"])
    generation = create_filter_generation(
        path,
        lambda tmp: _write_cache_tmp(
            tmp,
            path,
            expected,
            dataset,
            rule,
            metrics=metrics,
            devices=devices,
            batch_size=batch_size,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            commit_samples=commit_samples,
            max_shard_samples=max_shard_samples,
            write_workers=write_workers,
            write_prefetch=write_prefetch,
            worker_timeout=worker_timeout,
            runtime=runtime,
            dataset_factory=dataset_factory,
            chunk_observer=chunk_observer,
            permissions=permissions,
        ),
        permissions=permissions,
    )
    try:
        cleanup_filter_resume_dir(path)
        cleanup_filter_generations_locked(path)
        write_info(
            "filter",
            "published filter cache: "
            f"cache_path={path!s} generation={generation.path.name!r} "
            f"rule={rule.name!r} sample_count={sample_count} metrics={metrics}",
            event="filter_cache_published",
            fields={
                "cache_path": path,
                "generation_path": generation.path,
                "generation": generation.path.name,
                "rule": rule.name,
                "sample_count": sample_count,
                "metrics": metrics,
                "devices": devices,
                "batch_size": batch_size,
                "num_workers": num_workers,
                "commit_samples": commit_samples,
                "write_workers": write_workers,
            },
        )
        return generation
    except Exception:
        generation.lease.close()
        raise


def _write_cache_tmp(
    tmp: Path,
    cache_path: Path,
    expected: Mapping[str, Any],
    dataset: FilterBase,
    rule: _Rule,
    *,
    metrics: bool,
    devices: tuple[str, ...],
    batch_size: int,
    num_workers: int,
    prefetch_factor: int | None,
    commit_samples: int,
    max_shard_samples: int | None,
    write_workers: int,
    write_prefetch: int | None,
    worker_timeout: float | None,
    runtime: Runtime,
    dataset_factory: _DatasetFactory,
    chunk_observer: FilterChunkObserver | None,
    permissions: WritePermissions | None,
) -> None:
    write_json(tmp / "rule.json", dict(expected))
    write_partitions(
        tmp,
        dataset,
        rule,
        cache_path=cache_path,
        metadata=expected,
        metrics=metrics,
        devices=devices,
        batch_size=batch_size,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        commit_samples=commit_samples,
        max_shard_samples=max_shard_samples,
        write_workers=write_workers,
        write_prefetch=write_prefetch,
        worker_timeout=worker_timeout,
        runtime=runtime,
        dataset_factory=dataset_factory,
        chunk_observer=chunk_observer,
        permissions=permissions,
    )
    create_file(tmp / ".ready", "ready\n")
