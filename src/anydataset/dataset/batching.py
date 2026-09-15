"""Cost-aware batching for map-style dataset inputs.

The planner is a consumer of index-level costs. When a cost source exposes the
reader protocol, it waits for batches of durable values; it never starts or
feeds a producer, nor does it infer a raw-index consumption watermark from
shuffled plans.
"""

from __future__ import annotations

import json
import logging
import random
import sqlite3
import sys
import tempfile
import time
import traceback
import warnings
import weakref
from bisect import bisect_left
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import islice
from math import isfinite
from pathlib import Path
from threading import Event, RLock
from typing import (
    Any,
    Literal,
    NoReturn,
    Optional,
    Protocol,
    SupportsIndex,
    cast,
    overload,
    runtime_checkable,
)
from uuid import uuid4
import torch.distributed as dist
from torch.utils.data import Dataset, Sampler

from ._ddp import (
    PlannerSetupError,
    debug_plans_enabled,
    log_debug_plan,
    rank,
    synchronized_flag,
    synchronized_plan_identity,
    synchronized_plans,
)
from ._map_style import _BatchDataset
from ._batching_config import (
    CostAggregation,
    CostBatching,
    LengthBucketOrder,
    LengthBucketStatus,
    LengthBucketTelemetry,
    _MAX_COST_CONFIG_ENTRIES,
    _MAX_LENGTH_BUCKET_TELEMETRY_KEYS,
    _bounded_positive_int as _config_bounded_positive_int,
    _cost_aggregation as _config_cost_aggregation,
    _install_compatibility_hooks,
    _non_negative_float as _config_non_negative_float,
    _validate_bucket_buffer_config as _config_validate_bucket_buffer_config,
)
from .audit import (
    AuditSink,
    AuditedDataLoader,
    BatchReporter,
    _use_audit_sink,
    audit_enabled,
    audit_event,
    audit_flush,
    validate_dataloader_cost_producer_fork,
)
from .cost import (
    CostBucketError,
    CostContext,
    CostIdentity,
    CostManifest,
    LocalShardScope,
    CostProducerCancelled,
    CostReader,
    CostSpec,
    _CONSUMER_REPORT_RECENT_ENTRIES,
    _MAX_CONSUMER_REPORT_NO_PROGRESS_CHUNKS,
    _MAX_CONSUMER_REPORT_SCAN_ENTRIES,
    _MAX_COST_BATCH_ENTRIES,
    _MAX_COST_BUCKET_RESIDENT_ENTRIES,
    _MAX_COST_VALUE_BYTES,
    _bounded_cost_integer,
    _materialize_cost_batch,
    _planner_group_identity,
    _write_cost_diagnostic,
)
from .._runtime.logging import process_max_rss_bytes, write_info, write_warning
from .._runtime.sharding import validate_distributed_shard_override


# Keep the historical qualified name for public configuration/telemetry
# objects even though their implementation now lives in a focused module.
for _batching_public_type in (
    CostBatching,
    LengthBucketOrder,
    LengthBucketStatus,
    LengthBucketTelemetry,
):
    _batching_public_type.__module__ = __name__


_LOGGER = logging.getLogger(__name__)


_CostFn = Callable[[Any], int] | CostSpec
_Costs = Optional[Sequence[int]]
_DistributedPlanSync = Literal["epoch", "window"]
_MAX_CALLABLE_COST_CACHE = 4096
_LENGTH_BUCKET_CONFIG_VERSION = 1
# A plain iterable only exposes values in arrival order.  Looking up a later
# index therefore requires advancing the iterator through the missing prefix.
# Keep that implicit catch-up bounded so an accidentally shuffled/sparse index
# stream cannot turn the first batch into a scan of an arbitrarily large cost
# iterable.  Callers that need unrestricted random access should provide a
# ``Sequence`` (or a callable/indexed ``CostSource``) instead.
_MAX_ITERABLE_COST_CATCH_UP = 4096
# Keep every caller-controlled planner count below the same hard ceiling as
# manifest batch entry points.  The bucket product check below is stricter for
# combinations that would otherwise retain too many pools simultaneously.
# ``_MAX_COST_CONFIG_ENTRIES`` is owned by the config module. Keep the import
# above as the historical batching attribute for callers that inspect it.
# Sequence slicing is an explicit materialization request.  Keep that public
# convenience bounded too; callers needing a full cost stream can iterate it
# in windows instead of creating one giant tuple.
_MAX_COST_SLICE_ENTRIES = _MAX_COST_BATCH_ENTRIES
# Keep pool diagnostics bounded independently from the pool's explicit
# materialization.  ``indexes`` remains a tuple for small pools so existing
# callers/tests retain their historical shape; larger pools expose only this
# preview plus an explicit count.
_MAX_BUCKET_INDEX_PREVIEW = 64
# Telemetry keys are normally a tiny fixed vocabulary, but ``reason`` and
# ``stage`` are supplied by integrations.  Keep a malformed/custom stream of
# unique warning keys from becoming a long-lived dictionary retention leak.
# Forward exact-consumption telemetry in bounded chunks.  The producer-side
# implementation uses the same order of magnitude, while custom reader
# implementations still cannot force this adapter to materialize an unbounded
# caller-owned iterable.
_CONSUMED_INDEX_REPORT_BATCH_SIZE = 1024
# Keep the temporary SQLite transaction small enough that dirty pages are
# flushed to the database file regularly.  SQLite's page cache is separately
# capped when the spool is opened, so this is a durability/performance bound,
# not a Python-side value buffer.
_ITERABLE_COST_SPOOL_COMMIT_INTERVAL = 1024
_ITERABLE_COST_SPOOL_CACHE_KIB = 1024

# A planner batch may spend part of its foreground time waiting for durable
# costs.  Keep this tiny context-local accumulator so the surrounding batch
# span can report wait/compute fractions without coupling the cost reader to a
# particular sampler instance.  Context-local state also avoids cross-loader
# contamination when multiple loaders are advanced in the same thread.
_planner_wait_seconds: ContextVar[dict[str, float] | None] = ContextVar(
    "anydataset_planner_wait_seconds",
    default=None,
)


def _record_planner_wait(started: float) -> None:
    context = _planner_wait_seconds.get()
    if context is not None:
        context["seconds"] = context.get("seconds", 0.0) + max(
            0.0, time.perf_counter() - started
        )


def _next_planner_item(
    iterator: Iterator[_Plan],
    *,
    wait_source: object | None = None,
    sync_timing: Mapping[str, float] | None = None,
    timing_out: dict[str, float] | None = None,
) -> _Plan:
    """Advance a plan iterator and expose wait/sync timing even on failure."""

    timing = {"seconds": 0.0}
    wait_baseline = getattr(wait_source, "wait_seconds_total", None)
    if not isinstance(wait_baseline, (int, float)):
        wait_baseline = None
    sync_baseline = 0.0 if sync_timing is None else sync_timing.get("seconds", 0.0)
    token = _planner_wait_seconds.set(timing)
    try:
        return next(iterator)
    finally:
        source_total = getattr(wait_source, "wait_seconds_total", None)
        source_delta = (
            max(0.0, float(source_total) - float(wait_baseline))
            if wait_baseline is not None and isinstance(source_total, (int, float))
            else 0.0
        )
        sync_total = (
            sync_baseline
            if sync_timing is None
            else sync_timing.get("seconds", sync_baseline)
        )
        if timing_out is not None:
            timing_out["wait_ms"] = max(timing["seconds"], source_delta) * 1000.0
            timing_out["sync_ms"] = max(0.0, sync_total - sync_baseline) * 1000.0
            timing_out["cost_row_ms"] = timing.get("cost_row", 0.0) * 1000.0
            timing_out["cost_fn_ms"] = timing.get("cost_fn", 0.0) * 1000.0
        _planner_wait_seconds.reset(token)


# Keep the historical batching helper names as dynamic wrappers. The config
# value objects register these wrappers below, so monkeypatches against the
# old module continue to affect validation and diagnostics.
def _cost_aggregation(value: object) -> CostAggregation:
    return _config_cost_aggregation(value)


def _bounded_positive_int(
    name: str,
    value: int,
    *,
    maximum: int = _MAX_COST_CONFIG_ENTRIES,
) -> int:
    return _config_bounded_positive_int(name, value, maximum=maximum)


def _non_negative_float(name: str, value: float) -> float:
    return _config_non_negative_float(name, value)


def _validate_bucket_buffer_config(pool_size: int, prefetch_pools: int) -> None:
    _config_validate_bucket_buffer_config(pool_size, prefetch_pools)


def _install_batching_config_hooks() -> None:
    _install_compatibility_hooks(
        diagnostic=lambda message, *, event, fields: _write_iterable_cost_diagnostic(
            write_warning,
            message,
            event=event,
            fields=fields,
        ),
        rss_reader=_iterable_cost_rss,
        limit_reader=lambda: _MAX_LENGTH_BUCKET_TELEMETRY_KEYS,
    )


def _bounded_cost_slice(index: slice, length: int) -> range:
    """Resolve a cost slice while bounding the tuple it would materialize."""

    selected = range(*index.indices(length))
    try:
        count = len(selected)
    except OverflowError as error:
        _write_iterable_cost_diagnostic(
            write_warning,
            "cost slice exceeds the bounded materialization limit",
            event="cost_slice_materialization_limit_rejected",
            fields={
                "slice_entry_limit": _MAX_COST_SLICE_ENTRIES,
                "observed_entry_count": None,
                "retention_bounded": True,
                "disk_retention_bounded": True,
                "memory_retention_bounded": True,
                "error_type": _bounded_type_name(error),
                "process_max_rss_bytes": _iterable_cost_rss(),
            },
        )
        raise ValueError(
            "cost slice exceeds the bounded materialization limit of "
            f"{_MAX_COST_SLICE_ENTRIES} entries."
        ) from error
    if count > _MAX_COST_SLICE_ENTRIES:
        _write_iterable_cost_diagnostic(
            write_warning,
            "cost slice exceeds the bounded materialization limit",
            event="cost_slice_materialization_limit_rejected",
            fields={
                "slice_entry_limit": _MAX_COST_SLICE_ENTRIES,
                "observed_entry_count": count,
                "retention_bounded": True,
                "disk_retention_bounded": True,
                "memory_retention_bounded": True,
                "process_max_rss_bytes": _iterable_cost_rss(),
            },
        )
        raise ValueError(
            "cost slice requests "
            f"{count} entries; the bounded materialization limit is "
            f"{_MAX_COST_SLICE_ENTRIES}."
        )
    return selected


_MAX_DIAGNOSTIC_TYPE_NAME = 128


def _bounded_type_name(value: object) -> str:
    """Return a bounded type name without invoking user formatting code."""

    try:
        name = type(value).__name__
    except BaseException:
        return "object"
    if not isinstance(name, str) or not name:
        return "object"
    return name[:_MAX_DIAGNOSTIC_TYPE_NAME]


def _encode_iterable_cost(value: object) -> bytes:
    """Encode one cost after bounding its arbitrary-precision representation."""

    resolved = _bounded_cost_integer(value, name="iterable cost")
    # ``int.to_bytes`` needs one sign bit for positive values whose high bit is
    # set (for example 128), while zero still needs a non-empty representation.
    width = max(1, (abs(resolved).bit_length() + 8) // 8)
    if width > _MAX_COST_VALUE_BYTES:
        # The shared bit check normally catches this first.  Keep the width
        # guard explicit because signed encodings can require an additional
        # byte when a positive value's high bit is set.
        _write_iterable_cost_diagnostic(
            write_warning,
            "iterable cost exceeds the bounded byte representation limit",
            event="cost_iterable_value_limit_rejected",
            fields={
                "cost_value_byte_limit": _MAX_COST_VALUE_BYTES,
                "observed_byte_count": width,
                "observed_bit_length": int.bit_length(resolved),
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": True,
                "process_max_rss_bytes": _iterable_cost_rss(),
            },
        )
        raise ValueError(
            "iterable cost exceeds the bounded byte representation limit of "
            f"{_MAX_COST_VALUE_BYTES} bytes."
        )
    return resolved.to_bytes(width, byteorder="big", signed=True)


def _decode_iterable_cost(value: object) -> int:
    if not isinstance(value, (bytes, bytearray, memoryview)) or not value:
        raise RuntimeError("iterable cost spool contains an invalid value.")
    try:
        byte_count = value.nbytes if isinstance(value, memoryview) else len(value)
    except (TypeError, ValueError) as error:
        raise RuntimeError("iterable cost spool contains an invalid value.") from error
    if byte_count > _MAX_COST_VALUE_BYTES:
        _write_iterable_cost_diagnostic(
            write_warning,
            "iterable cost spool value exceeds the bounded byte limit",
            event="cost_iterable_value_limit_rejected",
            fields={
                "cost_value_byte_limit": _MAX_COST_VALUE_BYTES,
                "observed_byte_count": byte_count,
                "retention_bounded": True,
                "memory_retention_bounded": True,
                "disk_retention_bounded": True,
                "process_max_rss_bytes": _iterable_cost_rss(),
            },
        )
        raise ValueError(
            "iterable cost spool value exceeds the bounded byte limit of "
            f"{_MAX_COST_VALUE_BYTES} bytes."
        )
    try:
        # Convert a memoryview only after the byte ceiling has been checked;
        # this copy is therefore bounded by the same hard limit.
        decoded = int.from_bytes(value, byteorder="big", signed=True)
    except (TypeError, ValueError, OverflowError) as error:
        raise RuntimeError("iterable cost spool contains an invalid value.") from error
    return _bounded_cost_integer(decoded, name="iterable cost")


def _close_iterable_cost_spool(
    connection: sqlite3.Connection,
    temporary: tempfile.TemporaryDirectory[str],
    source_ref: object | None = None,
    source_input_ref: object | None = None,
) -> None:
    """Best-effort finalizer for a loader-owned temporary cost spool."""

    try:
        _close_iterable_cost_source(
            _resolve_finalizer_reference(source_ref),
            _resolve_finalizer_reference(source_input_ref),
        )
    except BaseException:
        pass
    try:
        connection.close()
    except BaseException:
        # Finalizers run during interpreter teardown too; cleanup must never
        # turn an otherwise successful planner shutdown into an exception.
        pass
    try:
        temporary.cleanup()
    except BaseException:
        pass


def _close_iterable_cost_source(
    source: object,
    source_input: object | None = None,
) -> BaseException | None:
    """Close active and owning iterable objects, at most once each."""

    seen: set[int] = set()
    first_error: BaseException | None = None
    for candidate in (source, source_input):
        if candidate is None or id(candidate) in seen:
            continue
        seen.add(id(candidate))
        close = getattr(candidate, "close", None)
        if not callable(close):
            continue
        try:
            close()
        except BaseException as error:
            if first_error is None:
                first_error = error
    return first_error


def _weak_reference(value: object) -> weakref.ReferenceType[object] | None:
    """Return a non-owning reference when an iterable supports weakrefs."""

    try:
        return weakref.ref(value)
    except TypeError:
        return None


def _finalizer_reference(value: object | None) -> object | None:
    """Keep weakly-referenceable sources non-owning in a finalizer.

    A few caller-owned iterable implementations deliberately omit a
    ``__weakref__`` slot while still exposing ``close``.  Passing ``None`` for
    those objects would leak their close hook until process shutdown.  Keep a
    strong reference only for that narrow case; the finalizer itself is owned
    by ``_IterableCosts`` and therefore does not create a reference back to the
    adapter.
    """

    if value is None:
        return None
    reference = _weak_reference(value)
    if reference is not None:
        return reference
    # A strong finalizer argument is needed only when it can actually invoke
    # the caller's close hook.  Avoid retaining arbitrary non-weakrefable
    # containers (and possible cycles through them) for the lifetime of the
    # adapter's finalizer.
    try:
        close = getattr(value, "close", None)
    except BaseException:
        return None
    return value if callable(close) else None


def _resolve_finalizer_reference(value: object | None) -> object | None:
    """Resolve either a weak or the fallback strong finalizer reference."""

    if isinstance(value, weakref.ReferenceType):
        try:
            return value()
        except BaseException:
            return None
    return value


def _write_iterable_cost_diagnostic(
    writer: Callable[..., None],
    message: str,
    *,
    event: str,
    fields: Mapping[str, object],
) -> None:
    """Keep iterable-cost diagnostics out of the planner failure path."""

    try:
        _write_cost_diagnostic(writer, message, event=event, fields=fields)
    except BaseException:
        # ``_write_cost_diagnostic`` already guards ordinary logging errors;
        # this outer guard also protects against a monkeypatched writer or a
        # handler that raises a control-flow exception.
        return


def _iterable_cost_rss() -> int | None:
    """Read peak RSS without allowing a diagnostic probe to fail planning."""

    try:
        return process_max_rss_bytes()
    except BaseException:
        return None


_install_batching_config_hooks()


def _iterable_cost_error_text(error: BaseException) -> str:
    """Render a diagnostic exception without trusting a custom ``__str__``."""

    limit = 1000

    def error_type_name(value: object) -> str:
        return _bounded_type_name(value)

    def render(value: object) -> str:
        value_type = type(value)
        if value_type is str:
            return cast(str, value)[:limit]
        if value_type is type(None):
            return "None"
        if value_type is bool:
            return "True" if cast(bool, value) else "False"
        if value_type is int:
            integer = cast(int, value)
            # ``repr`` of a giant integer can itself allocate an unbounded
            # string.  Keep normal exception arguments readable while making
            # pathological values constant-size.
            if integer.bit_length() > 4096:
                return f"<int bits={integer.bit_length()}>"
            return repr(integer)
        if value_type is float:
            return repr(cast(float, value))
        return f"<{_bounded_type_name(value)}>"

    try:
        # Bypass an exception subclass' potentially hostile ``args`` property.
        raw_args = cast(Any, BaseException.args).__get__(error, type(error))
        if not isinstance(raw_args, tuple):
            raw_args = tuple(islice(iter(raw_args), 8))
        args = tuple(islice(iter(raw_args), 8))
    except BaseException:
        return f"<{error_type_name(error)}>"
    if not args:
        return ""
    rendered = tuple(render(value) for value in args)
    if len(rendered) == 1:
        return rendered[0][:limit]
    return ("(" + ", ".join(rendered) + ")")[:limit]


def _sanitize_exception_for_raise(error: BaseException) -> None:
    """Detach traceback/context payloads before exposing a terminal error.

    The first failure is still raised as the caller's original exception type,
    but its traceback frames and untrusted argument payloads must not become a
    long-lived root after the one-pass adapter enters its sticky terminal
    state.  All operations are best effort: unusual exception subclasses may
    make their attributes read-only, in which case we still detach the
    traceback links that CPython exposes.
    """

    try:
        if error.__traceback__ is not None:
            traceback.clear_frames(error.__traceback__)
    except BaseException:
        pass
    try:
        error.__traceback__ = None
    except BaseException:
        pass
    try:
        error.__context__ = None
    except BaseException:
        pass
    try:
        error.__cause__ = None
    except BaseException:
        pass

    # Preserve ordinary primitive arguments (and the historical message for a
    # single string) while replacing arbitrary objects with a bounded type
    # marker.  This also handles exceptions that put the same payload in
    # ``args`` and in a normal instance dictionary.
    try:
        raw_args = cast(Any, BaseException.args).__get__(error, type(error))
        if not isinstance(raw_args, tuple):
            raw_args = tuple(islice(iter(raw_args), 8))
        bounded_args: list[object] = []
        for value in islice(iter(raw_args), 8):
            value_type = type(value)
            if value_type is str:
                bounded_args.append(cast(str, value)[:1000])
            elif value_type is type(None) or value_type is bool:
                bounded_args.append(value)
            elif value_type is int:
                integer = cast(int, value)
                bounded_args.append(
                    integer
                    if integer.bit_length() <= 4096
                    else f"<int bits={integer.bit_length()}>"
                )
            elif value_type is float:
                bounded_args.append(value)
            else:
                bounded_args.append(f"<{_bounded_type_name(value)}>")
        cast(Any, BaseException.args).__set__(error, tuple(bounded_args))
    except BaseException:
        pass

    # Most user exception payloads live in ``__dict__``.  Clear it wholesale:
    # exception subclasses are allowed to attach arbitrary callback outputs,
    # tensors, or dataset rows, and retaining even one unvisited key would
    # defeat the terminal-state memory bound.  Built-in errno/filename data is
    # represented by dedicated slots and is unaffected by ``__dict__.clear``.
    try:
        attributes = object.__getattribute__(error, "__dict__")
        if isinstance(attributes, dict):
            attributes.clear()
    except BaseException:
        pass


@dataclass(frozen=True)
class _IterableCostFailure:
    """A traceback-free snapshot of a terminal one-pass source failure."""

    position: int
    operation: str
    error_type: str
    message: str

    def as_exception(self) -> RuntimeError:
        detail = f": {self.message}" if self.message else ""
        return RuntimeError(
            "one-pass iterable costs entered a terminal failure state at "
            f"position={self.position} during {self.operation} "
            f"({self.error_type}{detail})."
        )


def _best_effort_audit_log(
    action: str,
    event: str,
    error: BaseException,
) -> None:
    """Report an audit failure without changing planner control flow.

    Audit sinks are application-provided callbacks.  They run beside planner
    collectives, so allowing one to raise can make a DDP rank skip a rendezvous
    while its peers continue.  The fallback logger is deliberately guarded as
    well: logging handlers are user-configurable and must not become a second
    failure path.
    """

    try:
        _LOGGER.warning(
            "cost batching audit %s failed for event=%s (%s); continuing without "
            "this diagnostic",
            action,
            event,
            _bounded_type_name(error),
        )
    except BaseException:
        pass


def _safe_audit_event(
    event: str,
    *,
    sink: AuditSink | None = None,
    **fields: object,
) -> None:
    """Emit one planner audit event without affecting synchronization."""

    try:
        audit_event(event, sink=sink, **fields)
    except BaseException as error:
        _best_effort_audit_log("event", event, error)


def _safe_audit_flush(*, sink: AuditSink | None = None) -> None:
    """Flush planner diagnostics best-effort, preserving the real outcome."""

    try:
        audit_flush(sink=sink)
    except BaseException as error:
        _best_effort_audit_log("flush", "audit_flush", error)


def _close_planner_iterator(iterator: Iterator[object] | None) -> Exception | None:
    """Close an owned planner iterator and return an ordinary close failure.

    The synchronized planner may own nested generators (for example the
    length-bucket executor and a reader wait).  Relying on frame destruction
    to close those generators leaves cancellation timing implementation
    dependent and can keep a worker blocked after the DataLoader consumer has
    stopped.  Closing is local cleanup only; DDP ranks must still coordinate
    iterator lifetime at the orchestrator level.
    """

    if iterator is None:
        return None
    close = getattr(iterator, "close", None)
    if callable(close):
        try:
            close()
        except Exception as error:
            _best_effort_audit_log("close", "planner_iterator_closed", error)
            return error
    return None


@runtime_checkable
class _IndexGroupSampler(Protocol):
    """Optional sampler contract for preserving source-local batch boundaries."""

    def index_groups(self) -> Iterator[Sequence[int]]: ...


@runtime_checkable
class _IndexedCostSource(Protocol):
    """Cost source that can use the stable dataset index for cache lookup."""

    def cost_for(self, index: int, row: Any, *, priority: int = 0) -> int: ...


_CostSource = _IndexedCostSource | CostReader


def _is_indexed_cost_source(value: object) -> bool:
    """Recognize indexed ``cost_for`` and strict reader surfaces."""

    # ``Mapping.get`` is a container lookup, not the indexed cost protocol.
    # Keep mappings on the normal iterable/sequence path instead of trying to
    # coerce a missing key's ``None`` into an integer cost.
    if isinstance(value, Mapping):
        return False
    return (
        isinstance(value, _IndexedCostSource)
        or callable(getattr(value, "get", None))
        or callable(getattr(value, "cost_for", None))
    )


def _is_reader_cost_source(value: object) -> bool:
    """Return whether ``value`` exposes the strict read-only ``get`` API.

    ``cost_for(index, row)`` remains a separate indexed-cost protocol, so a
    source that only exposes it cannot accidentally be treated as a
    consumer-only surface. Reader paths must never synthesize a dataset row.
    """

    return not isinstance(value, Mapping) and callable(getattr(value, "get", None))


class _CallableCosts(Sequence[int]):
    def __init__(self, dataset: _BatchDataset, cost_fn: _CostFn | _CostSource) -> None:
        self.dataset = dataset
        self.cost_fn = cost_fn
        self._sample_count = len(dataset)
        self._cache: OrderedDict[int, int] = OrderedDict()
        self._lock = RLock()
        self._wait_seconds_total = 0.0
        # A CostReader is deliberately not bound to the dataset.  Binding a
        # ``cost_row`` callback here used to create a loader-owned producer;
        # the standalone producer process owns that callback and may outlive any
        # number of loaders.  Keep all reader interaction on the read-only
        # methods below.
        self._consumed_watermark = -1

    def __len__(self) -> int:
        return self._sample_count

    @property
    def reader_supported(self) -> bool:
        """Whether this source exposes the consumer-only reader protocol."""

        return _is_reader_cost_source(self.cost_fn) and callable(
            getattr(self.cost_fn, "wait_for", None)
        )

    @property
    def cancelable_reader_supported(self) -> bool:
        """Whether a bucket wait can be interrupted without closing the reader."""

        return self.reader_supported and callable(
            getattr(self.cost_fn, "_wait_for_cancelable", None)
        )

    @property
    def wait_seconds_total(self) -> float:
        """Cumulative reader wait, including waits in bucket worker threads."""

        with self._lock:
            return self._wait_seconds_total

    def _record_wait_total(self, elapsed: float) -> None:
        with self._lock:
            self._wait_seconds_total += max(0.0, elapsed)

    def _run_cost_stage(
        self,
        stage: str,
        index: int,
        operation: Callable[[], Any],
    ) -> Any:
        """Time a synchronous cost-row/cost-fn callback for foreground audit."""

        if not audit_enabled():
            return operation()
        operation_id = f"cost-{stage}-{uuid4().hex}"
        started = time.perf_counter_ns()
        fields = {
            "stage": stage,
            "index": index,
            "operation_id": operation_id,
            "execution_scope": "foreground",
            "blocks_train_loop": True,
            "timing_schema_version": 1,
        }
        _safe_audit_event(f"{stage}_start", **fields)
        try:
            result = operation()
        except BaseException as error:
            elapsed = (time.perf_counter_ns() - started) / 1_000_000_000.0
            context = _planner_wait_seconds.get()
            if context is not None:
                context[stage] = context.get(stage, 0.0) + elapsed
            _safe_audit_event(
                f"{stage}_error",
                latency_ms=elapsed * 1000.0,
                error_type=_bounded_type_name(error),
                error=_iterable_cost_error_text(error),
                **fields,
            )
            raise
        elapsed = (time.perf_counter_ns() - started) / 1_000_000_000.0
        context = _planner_wait_seconds.get()
        if context is not None:
            context[stage] = context.get(stage, 0.0) + elapsed
        _safe_audit_event(
            f"{stage}_done",
            latency_ms=elapsed * 1000.0,
            **fields,
        )
        return result

    def wait_for(
        self,
        indexes: Iterable[int],
        *,
        timeout: float | None = None,
        cancel_event: Event | None = None,
    ) -> dict[int, int] | None:
        """Wait for a batch of durable costs and reuse returned values when available.

        A reader may implement ``wait_for`` to coalesce manifest polling or an
        IPC completion notification.  The method is intentionally called once
        per planner window (or bucket pool), never once per index.
        """

        values = tuple(
            _bounded_cost_integer(index, name="cost index")
            for index in _materialize_cost_batch(
                indexes,
                label="cost reader wait_for indexes",
            )
        )
        if not values:
            return {}
        wait_for = getattr(self.cost_fn, "wait_for", None)
        if not callable(wait_for):
            # A minimal reader may only expose ``get``.  Looking up each value
            # still remains read-only; no cost callback is available here.
            wait_started = time.perf_counter()
            try:
                for index in values:
                    self._reader_get(index, timeout=timeout)
            finally:
                elapsed = max(0.0, time.perf_counter() - wait_started)
                _record_planner_wait(wait_started)
                self._record_wait_total(elapsed)
            return None
        typed_wait = cast(Callable[..., object], wait_for)
        # Built-in manifest readers expose a private cancel-aware hook.  Keep
        # the public compatibility protocol permissive for third-party
        # readers that only accept ``timeout``.
        cancelable = getattr(self.cost_fn, "_wait_for_cancelable", None)
        wait_started = time.perf_counter()
        try:
            if cancel_event is not None and callable(cancelable):
                typed_cancelable = cast(Callable[..., object], cancelable)
                result = typed_cancelable(
                    values,
                    timeout=timeout,
                    cancel_event=cancel_event,
                )
            elif cancel_event is not None:
                raise TypeError(
                    "asynchronous length bucketing requires a cancel-aware cost "
                    "reader; use CostReader/ManifestCostSource or provide "
                    "_wait_for_cancelable(indexes, timeout=..., cancel_event=...)"
                )
            else:
                result = typed_wait(values, timeout=timeout)
        finally:
            elapsed = max(0.0, time.perf_counter() - wait_started)
            _record_planner_wait(wait_started)
            self._record_wait_total(elapsed)
        if result is None:
            return None
        if not isinstance(result, Mapping):
            raise TypeError("cost reader wait_for must return a mapping or None.")
        # Do not trust a third-party Mapping's ``items()`` view to be finite.
        # Iterate its keys through the same bounded probe used for request
        # batches, then perform point lookups.  This retains at most one
        # planner-sized result and rejects an infinite/oversized mapping after
        # the first extra key instead of growing ``published`` until OOM.
        try:
            result_keys = _materialize_cost_batch(
                result,
                label="cost reader wait_for result",
            )
        except ValueError as error:
            _write_iterable_cost_diagnostic(
                write_warning,
                "cost reader returned an oversized mapping",
                event="cost_reader_result_retention_truncated",
                fields={
                    "cost_cache_kind": "reader_result",
                    "result_type": _bounded_type_name(result),
                    "requested_entry_count": len(values),
                    "observed_entry_count": _MAX_COST_BATCH_ENTRIES + 1,
                    "result_entry_limit": _MAX_COST_BATCH_ENTRIES,
                    "retention_bounded": True,
                    "disk_retention_bounded": False,
                    "memory_retention_bounded": True,
                    "error_type": _bounded_type_name(error),
                    "error": _iterable_cost_error_text(error),
                    "process_max_rss_bytes": _iterable_cost_rss(),
                },
            )
            raise
        except BaseException as error:
            _write_iterable_cost_diagnostic(
                write_warning,
                "cost reader result mapping iteration failed",
                event="cost_reader_result_error",
                fields={
                    "cost_cache_kind": "reader_result",
                    "result_type": _bounded_type_name(result),
                    "requested_entry_count": len(values),
                    "result_entry_limit": _MAX_COST_BATCH_ENTRIES,
                    "retention_bounded": True,
                    "disk_retention_bounded": False,
                    "memory_retention_bounded": True,
                    "error_type": _bounded_type_name(error),
                    "error": _iterable_cost_error_text(error),
                    "process_max_rss_bytes": _iterable_cost_rss(),
                },
            )
            raise
        published: dict[int, int] = {}
        for raw_index in result_keys:
            # Normalize the key before asking a custom mapping for its value;
            # a hostile key must not reach a lookup/diagnostic path while it is
            # still an arbitrarily wide integer.
            resolved_index = _bounded_cost_integer(raw_index, name="cost index")
            cost = result[raw_index]
            # Bound the arbitrary-precision value before retaining it in the
            # published mapping.  A reader result is caller-controlled and can
            # otherwise bypass the normal ``_sample_cost`` path.
            resolved_cost = _bounded_cost_integer(cost, name="sample cost")
            if resolved_cost <= 0:
                raise ValueError(
                    f"sample cost must be a positive integer: index={resolved_index}."
                )
            published[resolved_index] = resolved_cost
        if published.keys() != dict.fromkeys(values).keys():
            raise ValueError(
                "cost reader wait_for result must cover exactly the requested indexes."
            )
        return published

    def declare_epoch(self, epoch: int, *, order_id: str, seed: int) -> None:
        """Declare read-side epoch/order state when the reader supports it."""

        declare = getattr(self.cost_fn, "declare_epoch", None)
        if not callable(declare):
            return
        typed_declare = cast(Callable[..., object], declare)
        typed_declare(epoch, order_id=order_id, seed=seed)

    def report_consumed(self, watermark: int) -> None:
        """Forward optional coordinator telemetry through this private adapter."""

        resolved = _bounded_cost_integer(watermark, name="consumed watermark")
        if resolved < self._consumed_watermark:
            return
        report = getattr(self.cost_fn, "report_consumed", None)
        if callable(report):
            typed_report = cast(Callable[[int], object], report)
            typed_report(resolved)
        self._consumed_watermark = resolved

    def report_consumed_indexes(self, indexes: Iterable[int]) -> None:
        """Report exact indexes handed to the DataLoader.

        Shuffled and bucketed plans are not contiguous prefixes. Older reader
        implementations retain the historical high-water fallback. Forward
        exact reports in bounded chunks so a large caller-owned iterable is
        never materialized in this adapter.
        """

        report_indexes = getattr(self.cost_fn, "report_consumed_indexes", None)
        typed_report = (
            cast(Callable[[Iterable[int]], object], report_indexes)
            if callable(report_indexes)
            else None
        )
        iterator: Iterator[object] | None = iter(indexes)
        # Keep only a bounded recent window for no-progress detection. The
        # adapter cannot know how a custom reader represents coverage, so a
        # repeated stream is recognized conservatively from values seen in
        # this window and from the hard total scan ceiling below.
        recent: OrderedDict[int, None] = OrderedDict()
        reported = 0
        no_progress_chunks = 0
        try:
            while True:
                active_iterator = iterator
                if active_iterator is None:
                    break
                values_list: list[int] = []
                exhausted = False
                try:
                    for _ in range(_CONSUMED_INDEX_REPORT_BATCH_SIZE):
                        try:
                            raw_index = next(active_iterator)
                        except StopIteration:
                            exhausted = True
                            break
                        values_list.append(
                            _bounded_cost_integer(raw_index, name="consumed index")
                        )
                finally:
                    raw_index = None
                if not values_list:
                    break
                next_reported = reported + len(values_list)
                if next_reported > _MAX_CONSUMER_REPORT_SCAN_ENTRIES:
                    _write_iterable_cost_diagnostic(
                        write_warning,
                        "custom consumed-index reporting exceeded its bounded scan limit",
                        event="cost_consumer_tracking_limit_rejected",
                        fields={
                            "reported_index_count": next_reported,
                            "scan_entry_limit": _MAX_CONSUMER_REPORT_SCAN_ENTRIES,
                            "report_batch_size": _CONSUMED_INDEX_REPORT_BATCH_SIZE,
                            "retention_bounded": True,
                            "memory_retention_bounded": True,
                            "disk_retention_bounded": True,
                            "reader_mode": "custom_adapter",
                            "exact_api_available": typed_report is not None,
                            "process_max_rss_bytes": _iterable_cost_rss(),
                        },
                    )
                    raise ValueError(
                        "consumed-index reporting exceeded the bounded scan limit "
                        f"of {_MAX_CONSUMER_REPORT_SCAN_ENTRIES} entries."
                    )
                values = tuple(values_list)
                if typed_report is not None:
                    typed_report(values)

                progress = 0
                for index in values:
                    if index not in recent:
                        progress += 1
                    recent[index] = None
                    recent.move_to_end(index)
                    while len(recent) > _CONSUMER_REPORT_RECENT_ENTRIES:
                        recent.popitem(last=False)
                reported = next_reported
                if progress == 0:
                    no_progress_chunks += 1
                else:
                    no_progress_chunks = 0
                if no_progress_chunks >= _MAX_CONSUMER_REPORT_NO_PROGRESS_CHUNKS:
                    _write_iterable_cost_diagnostic(
                        write_warning,
                        "custom consumed-index reporting made no coverage progress",
                        event="cost_consumer_tracking_no_progress",
                        fields={
                            "reported_index_count": reported,
                            "no_progress_chunks": no_progress_chunks,
                            "no_progress_chunk_limit": (
                                _MAX_CONSUMER_REPORT_NO_PROGRESS_CHUNKS
                            ),
                            "report_batch_size": _CONSUMED_INDEX_REPORT_BATCH_SIZE,
                            "retention_bounded": True,
                            "memory_retention_bounded": True,
                            "disk_retention_bounded": True,
                            "reader_mode": "custom_adapter",
                            "exact_api_available": typed_report is not None,
                            "process_max_rss_bytes": _iterable_cost_rss(),
                        },
                    )
                    raise ValueError(
                        "consumed-index reporting made no coverage progress "
                        f"for {_MAX_CONSUMER_REPORT_NO_PROGRESS_CHUNKS} chunks; "
                        "stop reporting duplicate indexes."
                    )
                if exhausted or len(values) < _CONSUMED_INDEX_REPORT_BATCH_SIZE:
                    break
        finally:
            active_iterator = iterator
            iterator = None
            # ``indexes`` may be a suspended generator retaining a caller
            # graph. Close it on normal completion and every rejection path.
            if active_iterator is not None:
                try:
                    close = getattr(active_iterator, "close", None)
                except BaseException:
                    close = None
                if callable(close):
                    try:
                        close()
                    except BaseException:
                        pass
            active_iterator = None
            recent.clear()
            indexes = ()
        # Exact shuffled/bucketed indexes do not prove a contiguous prefix.
        # Do not synthesize legacy watermark telemetry from their maximum.

    def _reader_get(self, index: int, *, timeout: float | None = None) -> int:
        """Read one cost from a consumer-only indexed source."""

        getter = getattr(self.cost_fn, "get", None)
        if not callable(getter):
            raise TypeError(
                "strict indexed cost readers must expose get(index); "
                "a cost_for-only source is producer-capable and cannot use "
                "the reader path"
            )
        typed_get = cast(Callable[..., SupportsIndex], getter)
        if timeout is None:
            value = typed_get(index)
        else:
            value = typed_get(index, timeout=timeout)
        # Keep direct reader lookups bounded as well.  Preserve the historical
        # sign semantics here; the planner's ``_sample_cost`` check remains the
        # authority for rejecting zero/negative values.
        return _bounded_cost_integer(value, name="sample cost")

    @property
    def readiness_supported(self) -> bool:
        """Return whether the indexed source exposes durable completeness."""

        return callable(getattr(self.cost_fn, "ready", None))

    def ready(self, sample_count: int) -> bool:
        """Return one source's durable readiness for the current dataset."""

        ready = getattr(self.cost_fn, "ready", None)
        if not callable(ready):
            return True
        typed_ready = cast(Callable[[int], bool], ready)
        value = typed_ready(sample_count)
        if not isinstance(value, bool):
            raise TypeError("indexed cost source ready() must return a bool.")
        return value

    @overload
    def __getitem__(self, index: int) -> int: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[int]: ...

    def __getitem__(self, index: int | slice) -> int | Sequence[int]:
        with self._lock:
            if isinstance(index, slice):
                selected = _bounded_cost_slice(index, len(self))
                return tuple(self[offset] for offset in selected)
            resolved = _bounded_cost_integer(index, name="cost index")
            if resolved < 0:
                resolved += len(self)
            if resolved < 0 or resolved >= len(self):
                raise IndexError("cost index out of range.")
            if _is_reader_cost_source(self.cost_fn):
                # Reader-backed values are cheap durable lookups, and their
                # identity/manifest generation can change independently of
                # this planner object (for example after a producer restart
                # or an explicit shard replacement).  Do not let the
                # planner's callable-cost LRU turn a later reader miss or
                # generation change into a stale in-memory hit.
                return self._reader_get(resolved)
            cached = self._cache.get(resolved)
            if cached is None:
                if _is_indexed_cost_source(self.cost_fn):
                    # Keep the indexed ``cost_for`` protocol explicit: it is
                    # not a reader and may request the dataset's
                    # declared lightweight cost row.  Crucially this branch
                    # is never reached for a source exposing ``get``.
                    row = (
                        self._run_cost_stage(
                            "cost_row",
                            resolved,
                            lambda: self.dataset.cost_row(resolved),
                        )
                        if bool(getattr(self.cost_fn, "cost_row_required", True))
                        else None
                    )
                    indexed = cast(_IndexedCostSource, self.cost_fn)
                    cached = _bounded_cost_integer(
                        self._run_cost_stage(
                            "cost_fn",
                            resolved,
                            lambda: indexed.cost_for(resolved, row),
                        ),
                        name="sample cost",
                    )
                else:
                    row = self._run_cost_stage(
                        "cost_row",
                        resolved,
                        lambda: self.dataset.cost_row(resolved),
                    )
                    # ``_is_indexed_cost_source`` is a structural runtime
                    # check, so basedpyright cannot narrow the remaining
                    # union to a plain callable on its own.  The branch is
                    # only reachable for the callable form accepted by
                    # ``_costs``; keep that contract explicit for static
                    # checkers as well.
                    typed_cost_fn = cast(Callable[[Any], int], self.cost_fn)
                    cached = _bounded_cost_integer(
                        self._run_cost_stage(
                            "cost_fn",
                            resolved,
                            lambda: typed_cost_fn(row),
                        ),
                        name="sample cost",
                    )
                self._cache[resolved] = cached
                if len(self._cache) > _MAX_CALLABLE_COST_CACHE:
                    self._cache.popitem(last=False)
            else:
                self._cache.move_to_end(resolved)
            return cached

    def advance(self, sample_count: int) -> None:
        """Expose an appended suffix without recomputing stable prefix costs."""

        with self._lock:
            current = _non_negative_int("sample_count", sample_count)
            if current < self._sample_count:
                raise ValueError(
                    "callable costs cannot shrink with an append-only dataset."
                )
            self._sample_count = current


class _IterableCosts(Sequence[int]):
    """Lazily expose a one-pass iterable as an indexable cost sequence.

    Cost metadata is conventionally supplied in global dataset-index order,
    but accepting an arbitrary ``Iterable`` historically forced ``tuple()`` at
    loader construction.  That made building a loader block on every cost row.
    This adapter consumes only the prefix requested by the planner and stores
    it in a temporary SQLite file so subsequent epochs can reuse it without
    retaining the complete prefix in Python memory.  A bounded catch-up guard
    protects the foreground path when a shuffled or sparse sampler asks for a
    far-away unseen index; such workloads still need a random-access
    ``Sequence`` or callable source.
    """

    def __init__(self, source: Iterable[int], sample_count: int) -> None:
        # Do not even initialize a potentially expensive custom iterable at
        # loader construction.  ``iter(source)`` and the temporary spool are
        # deferred until the first cost lookup (or final exact-length
        # validation).
        self._source_input = source
        self._source: Iterator[int] | None = None
        self._sample_count = _non_negative_int("sample_count", sample_count)
        self._consumed_count = 0
        self._source_exhausted = False
        self._validated = False
        self._closed = False
        self._terminal_failure: _IterableCostFailure | None = None
        self._lock = RLock()
        self._spool_directory: tempfile.TemporaryDirectory[str] | None = None
        self._spool_connection: sqlite3.Connection | None = None
        self._spool_cleanup: weakref.finalize | None = None
        self._pending_spool_writes = 0
        self._next_log_consumed = 1
        _write_iterable_cost_diagnostic(
            write_warning,
            "one-pass iterable costs use a temporary disk-backed spool",
            event="cost_iterable_cache_enabled",
            fields={
                "cost_cache_kind": "one_pass_iterable",
                "cost_cache_backend": "sqlite_tempfile",
                "retention_scope": "disk",
                # Retention is bounded in process memory by SQLite's page
                # cache; the durable temporary file grows with the dataset.
                "retention_bounded": True,
                "disk_retention_bounded": False,
                "memory_retention_bounded": True,
                "retained_cost_count": 0,
                "memory_retained_cost_count": 0,
                "spooled_cost_count": 0,
                "dataset_cost_count": self._sample_count,
                "retained_cost_upper_bound": "dataset_length",
                "bounded_catch_up": _MAX_ITERABLE_COST_CATCH_UP,
                "spool_cache_kib": _ITERABLE_COST_SPOOL_CACHE_KIB,
                "memory_retention_limit_kib": _ITERABLE_COST_SPOOL_CACHE_KIB,
                "process_max_rss_bytes": _iterable_cost_rss(),
            },
        )

    def _log_retained_prefix(self, *, force: bool = False) -> None:
        """Record retained iterable-cost state without logging every row."""

        consumed = self._consumed_count
        if not force and consumed < self._next_log_consumed:
            return
        while self._next_log_consumed <= consumed:
            self._next_log_consumed = (
                1024 if self._next_log_consumed < 1024 else self._next_log_consumed * 4
            )
        fields = {
            "cost_cache_kind": "one_pass_iterable",
            "cost_cache_backend": "sqlite_tempfile",
            "retention_scope": "disk",
            # Retention is bounded in process memory by SQLite's page cache;
            # the durable temporary file grows with the dataset.
            "retention_bounded": True,
            "disk_retention_bounded": False,
            "memory_retention_bounded": True,
            "retained_cost_count": consumed,
            "memory_retained_cost_count": 0,
            "spooled_cost_count": consumed,
            "memory_retention_limit_kib": _ITERABLE_COST_SPOOL_CACHE_KIB,
            "dataset_cost_count": self._sample_count,
            "retained_cost_upper_bound": "dataset_length",
            "bounded_catch_up": _MAX_ITERABLE_COST_CATCH_UP,
            "source_exhausted": self._source_exhausted,
            "validated": self._validated,
            "process_max_rss_bytes": _iterable_cost_rss(),
        }
        _write_iterable_cost_diagnostic(
            write_info,
            "one-pass iterable cost cache retained-prefix size",
            event="cost_iterable_cache_growth",
            fields=fields,
        )
        _safe_audit_event(
            "cost_iterable_cache_growth",
            execution_scope="foreground",
            blocks_train_loop=True,
            **fields,
        )

    def __len__(self) -> int:
        return self._sample_count

    @property
    def consumed(self) -> int:
        """Return the number of source values consumed so far (diagnostics)."""

        with self._lock:
            return self._consumed_count

    @overload
    def __getitem__(self, index: int) -> int: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[int]: ...

    def __getitem__(self, index: int | slice) -> int | Sequence[int]:
        with self._lock:
            self._raise_terminal_failure()
            if self._closed:
                raise RuntimeError("iterable costs are closed.")
            if isinstance(index, slice):
                selected = _bounded_cost_slice(index, len(self))
                return tuple(self[offset] for offset in selected)
            resolved = _bounded_cost_integer(index, name="cost index")
            if resolved < 0:
                resolved += len(self)
            if resolved < 0 or resolved >= len(self):
                raise IndexError("cost index out of range.")
            self._ensure(resolved)
            self._log_retained_prefix()
            return self._read(resolved)

    def validate_complete(self) -> None:
        """Validate that the iterable has exactly the dataset's cost count.

        Validation is deliberately deferred until the planner reaches the end
        of an epoch.  It may consume at most one additional source value to
        detect an overlong iterable; it is never called while yielding an
        intermediate batch.
        """

        with self._lock:
            self._raise_terminal_failure()
            if self._closed:
                raise RuntimeError("iterable costs are closed.")
            if self._validated:
                return
            if self._sample_count == 0:
                # There is no requested index that can prove an empty source
                # is finite.  Avoid touching a potentially blocking iterator
                # merely to probe for an extra value.  The source still must
                # be detached: a caller-owned generator can retain its entire
                # input graph even when no value was requested.
                self._validated = True
                source_error = self._release_source_after_validation()
                if source_error is not None:
                    _write_iterable_cost_diagnostic(
                        write_warning,
                        "validated iterable cost source could not be closed cleanly",
                        event="cost_iterable_source_release_error",
                        fields={
                            "cost_cache_kind": "one_pass_iterable",
                            "cost_cache_backend": "sqlite_tempfile",
                            "retention_bounded": True,
                            "disk_retention_bounded": False,
                            "memory_retention_bounded": True,
                            "retained_cost_count": self._consumed_count,
                            "resources_released": True,
                            "error_type": _bounded_type_name(source_error),
                            "error": _iterable_cost_error_text(source_error),
                            "process_max_rss_bytes": _iterable_cost_rss(),
                        },
                    )
                    _sanitize_exception_for_raise(source_error)
                self._log_retained_prefix(force=True)
                return
            if self._consumed_count < self._sample_count:
                # A custom sampler may intentionally cover only a subset of
                # the dataset.  Without observing ``StopIteration`` there is
                # no evidence that the source is short, so leave validation
                # deferred until a later epoch requests the missing prefix.
                if self._source_exhausted:
                    self._terminate_after_advance(
                        ValueError("costs and dataset must have equal length."),
                        position=self._consumed_count,
                        operation="source_exhausted",
                    )
                return
            if not self._source_exhausted:
                try:
                    next(self._iterator())
                except StopIteration:
                    self._source_exhausted = True
                except BaseException as error:
                    self._terminate_after_advance(
                        error,
                        position=self._consumed_count,
                        operation="source_iteration",
                    )
                else:
                    self._terminate_after_advance(
                        ValueError("costs and dataset must have equal length."),
                        position=self._sample_count,
                        operation="length_validation",
                    )
            self._validated = True
            try:
                self._commit_spool()
            except BaseException as error:
                self._terminate_after_advance(
                    error,
                    position=self._consumed_count,
                    operation="spool_commit",
                )
            source_error = self._release_source_after_validation()
            if source_error is not None:
                _write_iterable_cost_diagnostic(
                    write_warning,
                    "validated iterable cost source could not be closed cleanly",
                    event="cost_iterable_source_release_error",
                    fields={
                        "cost_cache_kind": "one_pass_iterable",
                        "cost_cache_backend": "sqlite_tempfile",
                        "retention_bounded": True,
                        "disk_retention_bounded": False,
                        "memory_retention_bounded": True,
                        "retained_cost_count": self._consumed_count,
                        "resources_released": True,
                        "error_type": _bounded_type_name(source_error),
                        "error": _iterable_cost_error_text(source_error),
                        "process_max_rss_bytes": _iterable_cost_rss(),
                    },
                )
                _sanitize_exception_for_raise(source_error)
            self._log_retained_prefix(force=True)

    def _ensure(self, index: int) -> None:
        missing = index + 1 - self._consumed_count
        if missing <= 0:
            return
        if missing > _MAX_ITERABLE_COST_CATCH_UP:
            _write_iterable_cost_diagnostic(
                write_warning,
                "plain iterable cost catch-up exceeded its bounded scan limit",
                event="cost_iterable_catch_up_limit_rejected",
                fields={
                    "index": index,
                    "uncached_count": missing,
                    "catch_up_limit": _MAX_ITERABLE_COST_CATCH_UP,
                    "retention_bounded": True,
                    "disk_retention_bounded": False,
                    "memory_retention_bounded": True,
                    "retained_cost_count": self._consumed_count,
                    "process_max_rss_bytes": _iterable_cost_rss(),
                },
            )
            raise RuntimeError(
                "plain iterable costs cannot satisfy a far-away index lookup "
                f"(index={index}, uncached={missing}); provide a Sequence, "
                "callable, or indexed CostSource to avoid an implicit scan."
            )
        while self._consumed_count <= index:
            if self._source_exhausted:
                self._terminate_after_advance(
                    ValueError("costs and dataset must have equal length."),
                    position=self._consumed_count,
                    operation="source_exhausted",
                )
            try:
                value = next(self._iterator())
            except StopIteration:
                self._source_exhausted = True
                self._terminate_after_advance(
                    ValueError("costs and dataset must have equal length."),
                    position=self._consumed_count,
                    operation="source_exhausted",
                )
            except BaseException as error:
                self._terminate_after_advance(
                    error,
                    position=self._consumed_count,
                    operation="source_iteration",
                )
            position = self._consumed_count
            try:
                self._append(position, value)
            except BaseException as error:
                if self._terminal_failure is not None:
                    raise
                # ``operator.index`` may have rejected a caller-owned object.
                # Drop that value before the terminal exception's traceback
                # captures this currently executing frame.
                value = None
                self._terminate_after_advance(
                    error,
                    position=position,
                    operation="spool_append",
                )
        self._log_retained_prefix()

    def _open_spool(self) -> sqlite3.Connection:
        if self._closed:
            raise RuntimeError("iterable costs are closed.")
        connection = self._spool_connection
        if connection is not None:
            return connection
        temporary = tempfile.TemporaryDirectory(prefix="anydataset-costs-")
        try:
            connection = sqlite3.connect(
                Path(temporary.name) / "costs.sqlite3",
                check_same_thread=False,
            )
            # This database is a process-local cache and is never recovered
            # after a crash.  Disable rollback journaling and cap SQLite's
            # page cache so the retained prefix lives on disk, not in the
            # Python heap or an ever-growing transaction journal.
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute("PRAGMA temp_store=FILE")
            connection.execute(f"PRAGMA cache_size={-_ITERABLE_COST_SPOOL_CACHE_KIB}")
            connection.execute("PRAGMA mmap_size=0")
            connection.execute(
                "CREATE TABLE costs (position INTEGER PRIMARY KEY, value BLOB NOT NULL)"
            )
            connection.commit()
        except BaseException as error:
            try:
                if connection is not None:
                    connection.close()
            except BaseException:
                pass
            try:
                temporary.cleanup()
            except BaseException:
                pass
            _write_iterable_cost_diagnostic(
                write_warning,
                "one-pass iterable cost spool initialization failed",
                event="cost_iterable_cache_error",
                fields={
                    "cost_cache_kind": "one_pass_iterable",
                    "cost_cache_backend": "sqlite_tempfile",
                    "retention_bounded": True,
                    "disk_retention_bounded": False,
                    "memory_retention_bounded": True,
                    "retained_cost_count": self._consumed_count,
                    "error_type": _bounded_type_name(error),
                    "error": _iterable_cost_error_text(error),
                    "process_max_rss_bytes": _iterable_cost_rss(),
                },
            )
            raise
        self._spool_directory = temporary
        self._spool_connection = connection
        self._spool_cleanup = weakref.finalize(
            self,
            _close_iterable_cost_spool,
            connection,
            temporary,
            _finalizer_reference(self._source),
            _finalizer_reference(self._source_input),
        )
        return connection

    def _append(self, position: int, value: object) -> None:
        connection = self._open_spool()
        encoded = _encode_iterable_cost(value)
        try:
            connection.execute(
                "INSERT INTO costs(position, value) VALUES (?, ?)",
                (position, sqlite3.Binary(encoded)),
            )
        except BaseException as error:
            self._log_spool_error(error, operation="append")
            raise
        self._consumed_count += 1
        self._pending_spool_writes += 1
        if self._pending_spool_writes >= _ITERABLE_COST_SPOOL_COMMIT_INTERVAL:
            try:
                self._commit_spool()
            except BaseException as error:
                # The encoded integer can be arbitrarily wide.  Neither it nor
                # its original ``__index__`` object belongs in the traceback
                # exposed to the first terminal caller.
                value = None
                encoded = b""
                self._terminate_after_advance(
                    error,
                    position=position,
                    operation="spool_commit",
                )

    def _commit_spool(self) -> None:
        connection = self._spool_connection
        if connection is None or self._pending_spool_writes == 0:
            return
        try:
            connection.commit()
        except BaseException as error:
            self._log_spool_error(error, operation="commit")
            raise
        self._pending_spool_writes = 0

    def _read(self, position: int) -> int:
        connection = self._spool_connection
        if connection is None:
            error = RuntimeError("iterable cost spool is not initialized.")
            self._log_spool_error(error, operation="read")
            self._terminate_after_advance(
                error,
                position=position,
                operation="spool_read",
            )
        try:
            cursor = connection.execute(
                "SELECT value FROM costs WHERE position = ?",
                (position,),
            )
            try:
                row = cursor.fetchone()
            finally:
                cursor.close()
        except BaseException as error:
            self._log_spool_error(error, operation="read")
            self._terminate_after_advance(
                error,
                position=position,
                operation="spool_read",
            )
        if row is None:
            error = RuntimeError(f"iterable cost spool is missing position {position}.")
            self._log_spool_error(error, operation="read_missing")
            self._terminate_after_advance(
                error,
                position=position,
                operation="spool_read_missing",
            )
        try:
            return _decode_iterable_cost(row[0])
        except BaseException as error:
            self._log_spool_error(error, operation="decode")
            row = None
            self._terminate_after_advance(
                error,
                position=position,
                operation="spool_decode",
            )

    def _log_spool_error(self, error: BaseException, *, operation: str) -> None:
        _write_iterable_cost_diagnostic(
            write_warning,
            f"one-pass iterable cost spool {operation} failed",
            event="cost_iterable_cache_error",
            fields={
                "cost_cache_kind": "one_pass_iterable",
                "cost_cache_backend": "sqlite_tempfile",
                "retention_bounded": True,
                "disk_retention_bounded": False,
                "memory_retention_bounded": True,
                "retained_cost_count": self._consumed_count,
                "error_type": _bounded_type_name(error),
                "error": _iterable_cost_error_text(error),
                "process_max_rss_bytes": _iterable_cost_rss(),
            },
        )

    def close(self) -> None:
        """Release the source iterator and temporary spool resources.

        A sampler normally keeps this adapter alive across epochs, so callers
        should invoke ``close`` only when the sampler itself is no longer
        needed.  The method is idempotent and also serves applications that
        need deterministic temporary-file cleanup instead of waiting for GC.
        """

        with self._lock:
            if self._closed:
                return
            close_error = self._release_resources(commit=True)
            if close_error is not None:
                raise close_error

    def _release_source_after_validation(self) -> BaseException | None:
        """Close and detach the one-pass source after exact-length validation.

        Once the source length is confirmed, all future reads come from the
        SQLite spool. Keeping the generator (or a non-weak-referenceable
        source captured by the finalizer) alive would retain its callback
        frame and input graph for the lifetime of the sampler.
        """

        source = self._source if self._source is not None else self._source_input
        source_input = self._source_input
        cleanup = self._spool_cleanup
        if cleanup is not None:
            cleanup.detach()
            self._spool_cleanup = None
            connection = self._spool_connection
            temporary = self._spool_directory
            if connection is not None and temporary is not None:
                self._spool_cleanup = weakref.finalize(
                    self,
                    _close_iterable_cost_spool,
                    connection,
                    temporary,
                )
        self._source = None
        self._source_input = ()
        try:
            return _close_iterable_cost_source(source, source_input)
        finally:
            # Do not leave a caller-owned object reachable from this helper's
            # frame while a close hook is unwinding.
            source = None
            source_input = None

    def _release_resources(self, *, commit: bool) -> BaseException | None:
        """Close source and spool, returning the first cleanup error."""

        first_error: BaseException | None = None
        cleanup = self._spool_cleanup
        if cleanup is not None:
            # Detach before manually closing resources so the finalizer cannot
            # race with deterministic close or terminal-failure cleanup.
            cleanup.detach()
            self._spool_cleanup = None
        source = self._source if self._source is not None else self._source_input
        source_error = _close_iterable_cost_source(source, self._source_input)
        if source_error is not None:
            first_error = source_error
        if commit:
            try:
                self._commit_spool()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        connection = self._spool_connection
        if connection is not None:
            try:
                connection.close()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        temporary = self._spool_directory
        if temporary is not None:
            try:
                temporary.cleanup()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        self._spool_connection = None
        self._spool_directory = None
        self._source = None
        # Do not retain a potentially large caller-owned iterable after either
        # deterministic close or terminal failure.
        self._source_input = ()
        self._closed = True
        return first_error

    def _terminate_after_advance(
        self,
        error: BaseException,
        *,
        position: int,
        operation: str,
    ) -> NoReturn:
        """Make an irrecoverable one-pass source or spool failure explicit."""

        failure = _IterableCostFailure(
            position=position,
            operation=operation,
            error_type=_bounded_type_name(error),
            message=_iterable_cost_error_text(error),
        )
        # Clear source/callback frames before releasing the adapter.  Merely
        # assigning ``__traceback__ = None`` would sever the link from the
        # exception but leave any already-held traceback object with its frame
        # locals intact.
        _sanitize_exception_for_raise(error)
        self._terminal_failure = failure
        cleanup_error = self._release_resources(commit=False)
        fields: dict[str, object] = {
            "cost_cache_kind": "one_pass_iterable",
            "cost_cache_backend": "sqlite_tempfile",
            "retention_bounded": True,
            "disk_retention_bounded": False,
            "memory_retention_bounded": True,
            "source_position": position,
            "operation": operation,
            "error_type": failure.error_type,
            "error": failure.message,
            "retained_cost_count": self._consumed_count,
            "resources_released": True,
            "terminal": True,
            "process_max_rss_bytes": _iterable_cost_rss(),
        }
        if cleanup_error is not None:
            fields.update(
                cleanup_error_type=_bounded_type_name(cleanup_error),
                cleanup_error=_iterable_cost_error_text(cleanup_error),
            )
            _sanitize_exception_for_raise(cleanup_error)
        _write_iterable_cost_diagnostic(
            write_warning,
            "one-pass iterable costs entered a terminal failure state",
            event="cost_iterable_source_terminal_failure",
            fields=fields,
        )
        # Preserve the original failure for the first caller, matching normal
        # spool/source error type and bounded message.  Its source traceback
        # and arbitrary payloads have been detached above; subsequent access
        # uses the bounded snapshot instead of retaining this object.
        cleanup_error = None
        fields.clear()
        raise error from None

    def _raise_terminal_failure(self) -> None:
        failure = self._terminal_failure
        if failure is not None:
            raise failure.as_exception()

    def _iterator(self) -> Iterator[int]:
        self._raise_terminal_failure()
        if self._closed:
            raise RuntimeError("iterable costs are closed.")
        source = self._source
        if source is None:
            source = iter(self._source_input)
            self._source = source
        return source


@dataclass(frozen=True)
class _Record:
    index: int
    cost: int


@dataclass(frozen=True)
class _PendingRecord:
    arrival: int
    record: _Record


@dataclass(frozen=True)
class _Plan:
    records: tuple[_Record, ...]
    cost: int


class PlanShortfall(RuntimeError):
    """Raised when an epoch yields a different number of plans than accepted.

    In distributed planning the accepted count is decided before the first
    batch.  Ending an iterator early must therefore be terminal: allowing a
    rank to enter the next epoch with fewer plans can reorder planner and model
    collectives across ranks.  The exception keeps the counts and loader epoch
    available to the training orchestrator for diagnostics.
    """

    def __init__(
        self,
        expected: int,
        actual: int,
        *,
        epoch: int | None = None,
        iteration: int | None = None,
        plan_identity: str | None = None,
    ) -> None:
        if isinstance(expected, bool) or not isinstance(expected, int):
            raise TypeError("expected plan count must be an integer.")
        if isinstance(actual, bool) or not isinstance(actual, int):
            raise TypeError("actual plan count must be an integer.")
        if expected < 0 or actual < 0:
            raise ValueError("plan counts must be non-negative.")
        if epoch is not None and (
            isinstance(epoch, bool) or not isinstance(epoch, int)
        ):
            raise TypeError("epoch must be an integer or None.")
        if iteration is not None and (
            isinstance(iteration, bool) or not isinstance(iteration, int)
        ):
            raise TypeError("iteration must be an integer or None.")
        if plan_identity is not None and not isinstance(plan_identity, str):
            raise TypeError("plan_identity must be a string or None.")
        self.expected = expected
        self.actual = actual
        self.expected_count = expected
        self.actual_count = actual
        self.epoch = epoch
        self.iteration = iteration
        self.plan_identity = plan_identity
        details = [f"expected={expected}", f"actual={actual}"]
        if epoch is not None:
            details.append(f"epoch={epoch}")
        if iteration is not None:
            details.append(f"iteration={iteration}")
        super().__init__(
            "dataloader planner epoch plan shortfall: " + ", ".join(details)
        )


@dataclass(frozen=True)
class _Candidate:
    records: tuple[_PendingRecord, ...]
    cost: int
    padding_ratio: float
    arrival: int


@dataclass(frozen=True)
class _CandidateRange:
    start: int
    stop: int
    cost: int
    padding_ratio: float
    arrival: int


class _DatasetSampler(Sampler[int]):
    """Expose dataset-owned rank-local ordering through PyTorch's sampler contract."""

    def __init__(self, batch_sampler: _BatchSampler) -> None:
        self.batch_sampler = batch_sampler

    def __iter__(self) -> Iterator[int]:
        for indexes in self.batch_sampler._dataset_index_groups():
            yield from indexes

    def set_epoch(self, epoch: int) -> None:
        self.batch_sampler.epoch = _non_negative_int("epoch", epoch)


def _qualified_identity(value: object) -> str:
    """Return a process-independent name for one type or callable."""

    module = getattr(value, "__module__", type(value).__module__)
    qualname = getattr(value, "__qualname__", type(value).__qualname__)
    if not isinstance(module, str) or not module:
        module = type(value).__module__
    if not isinstance(qualname, str) or not qualname:
        qualname = type(value).__qualname__
    return f"{module}.{qualname}"


def _validate_sampler_identity(value: object) -> str:
    """Validate one rank-invariant custom-sampler declaration.

    The declaration is metadata only.  In particular, resolving it must never
    inspect or iterate the sampler's index stream; callers with a large or
    lazy sampler should provide a compact configuration/ownership identity.
    """

    if not isinstance(value, str) or not value:
        raise TypeError(
            "sampler_identity must be a non-empty string returned by the "
            "explicit value or planner_identity hook."
        )
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError("sampler_identity must be valid UTF-8.") from error
    return value


def _resolve_sampler_identity(
    sampler: Sampler[int],
    explicit: str | None,
) -> str | None:
    """Resolve explicit or sampler-provided identity without touching indices."""

    if explicit is not None:
        return _validate_sampler_identity(explicit)
    hook = getattr(sampler, "planner_identity", _IDENTITY_MISSING)
    if hook is _IDENTITY_MISSING:
        return None
    candidate = hook() if callable(hook) else hook
    return _validate_sampler_identity(candidate)


_IDENTITY_MISSING = object()


def _direct_member(value: object, name: str) -> object:
    """Read a declaration from an object's instance state without a property."""

    state = getattr(value, "__dict__", None)
    if not isinstance(state, Mapping):
        return _IDENTITY_MISSING
    for candidate in (name, f"_{name}", f"_initial_{name}"):
        if candidate in state:
            return state[candidate]
    return _IDENTITY_MISSING


def _declared_member(value: object, name: str, *, include_live: bool) -> object:
    """Read known live declarations only after planner setup has completed."""

    direct = _direct_member(value, name)
    if direct is not _IDENTITY_MISSING:
        return direct
    if not include_live or name not in {"identity", "scope", "manifest", "producer"}:
        return _IDENTITY_MISSING
    try:
        return getattr(value, name)
    except AttributeError:
        return _IDENTITY_MISSING


def _related_cost_objects(source: object, *, include_live: bool) -> tuple[object, ...]:
    """Collect a bounded declaration graph without invoking arbitrary methods."""

    result: list[object] = []
    pending: list[tuple[object, int]] = [(source, 0)]
    seen: set[int] = set()
    while pending:
        value, depth = pending.pop(0)
        marker = id(value)
        if marker in seen:
            continue
        seen.add(marker)
        result.append(value)
        if depth >= 2:
            continue
        for name in ("producer", "reader", "manifest"):
            child = _declared_member(value, name, include_live=include_live)
            if child is _IDENTITY_MISSING or child is None or callable(child):
                continue
            pending.append((child, depth + 1))
    return tuple(result)


def _scope_projection(scope: LocalShardScope) -> dict[str, object]:
    """Return only rank-invariant fields from a complete local scope."""

    return {
        "world_size": scope.world_size,
        "dataset_revision": scope.dataset_revision,
        "sharding_version": scope.sharding_version,
    }


def _json_unique(values: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    """Deduplicate JSON-compatible declarations while keeping deterministic order."""

    encoded: dict[str, dict[str, object]] = {}
    for value in values:
        key = json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        encoded[key] = dict(value)
    return [encoded[key] for key in sorted(encoded)]


def _drop_redundant_identity_projections(
    values: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Drop declarations superseded by a richer projection.

    A reader often retains both the context supplied before producer startup
    and the complete identity published by that producer.  They describe one
    group, with the latter filling optional version fields.  Keep the richer
    declaration while preserving genuinely conflicting non-null fields so the
    DDP handshake still reports a mismatch.
    """

    def supersedes(richer: Mapping[str, object], partial: Mapping[str, object]) -> bool:
        if set(richer) != set(partial):
            return False
        has_extra = False
        for key, partial_value in partial.items():
            richer_value = richer.get(key)
            if partial_value is None and richer_value is not None:
                has_extra = True
            elif richer_value != partial_value:
                return False
        return has_extra

    return [
        value
        for value in values
        if not any(other is not value and supersedes(other, value) for other in values)
    ]


def _cost_identity_fields(
    source: object,
    *,
    include_live: bool,
    planner_world_size: int | None,
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    """Collect group, scope, and CostSpec declarations from one cost source."""

    objects = _related_cost_objects(source, include_live=include_live)
    scopes: list[LocalShardScope] = []
    identities: list[CostIdentity | CostContext] = []
    specs: list[CostSpec] = []
    for value in objects:
        if isinstance(value, CostSpec):
            specs.append(value)
        for name in ("identity", "initial_identity"):
            candidate = _declared_member(value, name, include_live=include_live)
            if isinstance(candidate, (CostIdentity, CostContext)):
                identities.append(candidate)
        for name in ("scope", "initial_scope"):
            candidate = _declared_member(value, name, include_live=include_live)
            if isinstance(candidate, LocalShardScope):
                scopes.append(candidate)

        # A live manifest group header is the authoritative declaration once a
        # producer has committed it. Reading it is intentionally deferred until
        # setup has completed so construction remains free of foreground I/O.
        if include_live and isinstance(value, CostManifest):
            group = value._read_group_identity()
            if group is not None:
                identities.append(
                    CostIdentity(
                        signature=group.signature,
                        universe_id=group.universe_id,
                        world_size=group.world_size,
                        dataset_revision=group.dataset_revision,
                        sharding_version=group.sharding_version,
                        cost_row_version=group.cost_row_version,
                        cost_fn_version=group.cost_fn_version,
                        metadata=dict(group.metadata),
                    )
                )
            else:
                context = _direct_member(value, "context")
                if isinstance(context, CostContext):
                    identities.append(context)

        # Producers may carry the CostSpec separately from the reader facade.
        candidate_spec = _declared_member(
            value,
            "cost_spec",
            include_live=include_live,
        )
        if isinstance(candidate_spec, CostSpec):
            specs.append(candidate_spec)

    scope_values = _json_unique(_scope_projection(scope) for scope in scopes)
    group_values: list[dict[str, object]] = []
    for identity in identities:
        matching_scope = next(
            (
                scope
                for scope in scopes
                if (
                    isinstance(identity, CostIdentity)
                    and scope.world_size == identity.world_size
                )
                or not isinstance(identity, CostIdentity)
            ),
            scopes[0] if scopes else None,
        )
        if isinstance(identity, CostIdentity):
            projection_world_size = (
                planner_world_size if include_live else identity.world_size
            )
        else:
            projection_world_size = (
                planner_world_size
                if planner_world_size is not None and planner_world_size > 1
                else (
                    matching_scope.world_size
                    if matching_scope is not None
                    else planner_world_size
                )
            )
        group_values.append(
            cast(
                dict[str, object],
                _planner_group_identity(
                    identity,
                    # A full CostIdentity already commits its topology. Keep
                    # it during pre-setup identity construction; live setup
                    # validates it against the actual process-group size.
                    world_size=projection_world_size,
                    dataset_revision=(
                        None
                        if matching_scope is None
                        or (isinstance(identity, CostIdentity) and not include_live)
                        else matching_scope.dataset_revision
                    ),
                    sharding_version=(
                        None
                        if matching_scope is None
                        or (isinstance(identity, CostIdentity) and not include_live)
                        else matching_scope.sharding_version
                    ),
                ),
            )
        )
    group_values = _drop_redundant_identity_projections(_json_unique(group_values))

    spec_values = _json_unique(
        {
            "provider": _qualified_identity(spec.provider),
            "domain": spec.domain,
            "version": spec.version,
            "metadata": dict(sorted(spec.metadata.items())),
            "dependencies": list(spec.dependencies),
        }
        for spec in specs
    )
    return group_values, scope_values, spec_values


def _dataset_identity_fields(
    dataset: object,
    *,
    include_live: bool,
    sample_count: int | None,
) -> dict[str, object]:
    """Collect stable dataset identity without preparing it on the early path."""

    objects = _related_cost_objects(dataset, include_live=False)
    spec_id: str | None = None
    spec_version: str | None = None
    dataset_revision: str | None = None
    sharding_version: str | None = None
    universe_id: str | None = None
    for value in objects:
        spec = _direct_member(value, "spec")
        if spec is not _IDENTITY_MISSING:
            candidate = getattr(spec, "id", None)
            if isinstance(candidate, str) and candidate:
                spec_id = candidate
            candidate = getattr(spec, "version", None)
            if isinstance(candidate, str) and candidate:
                spec_version = candidate
        for name in ("dataset_revision", "revision"):
            candidate = _direct_member(value, name)
            if isinstance(candidate, str) and candidate:
                dataset_revision = candidate
        candidate = _direct_member(value, "sharding_version")
        if isinstance(candidate, str) and candidate:
            sharding_version = candidate
        candidate = _direct_member(value, "universe_id")
        if isinstance(candidate, str) and candidate:
            universe_id = candidate

    if include_live:
        # ``universe_id()`` is a read-side identity query. It is allowed only
        # after ``refresh``/prepare has completed and is wrapped by the DDP
        # identity rendezvous so a rank-local failure cannot strand peers.
        method = getattr(dataset, "universe_id", None)
        if callable(method):
            candidate = method()
            if candidate is not None and (
                not isinstance(candidate, str) or not candidate
            ):
                raise ValueError(
                    "dataset universe_id() must return a non-empty string or None."
                )
            universe_id = candidate

        # A reader's public ``identity`` property may synchronize a deferred
        # producer declaration back onto its source.  Include that declaration
        # in the live projection even when the source graph only exposed the
        # direct reader object before setup.
        live_identity = _declared_member(dataset, "identity", include_live=True)
        if isinstance(live_identity, (CostIdentity, CostContext)):
            identity = live_identity
            if isinstance(identity, CostIdentity):
                dataset_revision = identity.dataset_revision or dataset_revision
                sharding_version = identity.sharding_version
            universe_id = identity.universe_id or universe_id

    fields: dict[str, object] = {}
    if spec_id is not None:
        fields["spec_id"] = spec_id
    if spec_version is not None:
        fields["spec_version"] = spec_version
    if dataset_revision is not None:
        fields["dataset_revision"] = dataset_revision
    if sharding_version is not None:
        fields["sharding_version"] = sharding_version
    if universe_id is not None:
        fields["universe_id"] = universe_id
    if sample_count is not None:
        fields["sample_count"] = sample_count
    return fields


def _planner_world_size() -> int | None:
    try:
        world_size, _rank_id = rank()
    except (TypeError, ValueError, RuntimeError):
        return None
    return world_size if isinstance(world_size, int) and world_size > 0 else None


def _planner_distributed_world_size() -> int | None:
    """Return the initialized DDP world size, excluding env-only sharding."""

    try:
        if not dist.is_available() or not dist.is_initialized():
            return None
        world_size = dist.get_world_size()
    except (TypeError, ValueError, RuntimeError):
        return None
    return world_size if isinstance(world_size, int) and world_size > 1 else None


def _planner_identity(
    sampler: _BatchSampler,
    iteration: int,
    *,
    sample_count: int | None = None,
    include_live: bool = False,
    sampler_identity: str | None = None,
    sampler_identity_resolved: bool = False,
) -> str:
    """Serialize the rank-invariant inputs that define one loader plan.

    This value is hashed by ``synchronized_plans`` and is intentionally kept
    free of rank, process, object-address, and live-source state.  Cost
    manifest identity is validated by the reader itself; this handshake only
    prevents ranks from entering a different planner epoch/configuration.
    """

    validate_distributed_shard_override()
    costs = sampler.costs
    if costs is None:
        cost_source = None
    elif isinstance(costs, _CallableCosts):
        cost_source = _qualified_identity(costs.cost_fn)
    else:
        cost_source = _qualified_identity(costs)
    bucket = None if sampler.length_bucket is None else sampler.length_bucket.fields()
    resolved_sampler_identity: str | None = None
    if sampler._source_sampler is not None:
        resolved_sampler_identity = (
            _validate_sampler_identity(sampler_identity)
            if sampler_identity_resolved and sampler_identity is not None
            else (
                None
                if sampler_identity_resolved
                else _resolve_sampler_identity(
                    sampler._source_sampler,
                    sampler.sampler_identity,
                )
            )
        )
        # A custom sampler's type does not describe its ownership or order.
        # In a real DDP planner handshake, accepting the type alone can let
        # ranks silently consume different index streams.
        if (
            resolved_sampler_identity is None
            and _planner_distributed_world_size() is not None
        ):
            raise ValueError(
                "distributed custom sampler requires a stable rank-invariant "
                "sampler_identity (or planner_identity hook); sampler type "
                "alone cannot verify ownership/order"
            )
    payload = {
        "schema_version": 1,
        "dataset_type": _qualified_identity(sampler.dataset),
        "audit_name": sampler.audit_name,
        "iteration": iteration,
        "epoch": sampler.epoch,
        "seed": sampler.seed,
        "shuffle": sampler.shuffle,
        "sampler_type": (
            None
            if sampler._source_sampler is None
            else _qualified_identity(sampler._source_sampler)
        ),
        "cost_source": cost_source,
        "cost_aggregation": sampler.cost_aggregation,
        "max_batch_memory": sampler.max_batch_memory,
        "planning_window": sampler.planning_window,
        "distributed_plan_window": sampler.distributed_plan_window,
        "distributed_plan_sync": sampler.distributed_plan_sync,
        "locality_window": sampler.locality_window,
        "max_batch_samples": sampler.max_batch_samples,
        "length_bucket": bucket,
        "max_padding_ratio": sampler.max_padding_ratio,
        "ordered": sampler.ordered,
        "drop_oversized": sampler.drop_oversized,
        "drop_distributed_tail": sampler.drop_distributed_tail,
    }
    # Keep the historical identity payload stable when no custom sampler is
    # involved.  The field is meaningful only for an injected sampler (where
    # it protects the DDP handshake from rank-local stream divergence), so do
    # not add a null field to every existing planner identity.
    if sampler._source_sampler is not None and resolved_sampler_identity is not None:
        payload["sampler_identity"] = resolved_sampler_identity
    world_size = _planner_world_size()
    # Keep the historical single-rank/no-cost shape stable, but commit the
    # topology whenever it can participate in a real DDP handshake.
    if include_live or (world_size is not None and world_size > 1):
        payload["world_size"] = world_size

    source = (
        None
        if costs is None
        else costs.cost_fn
        if isinstance(costs, _CallableCosts)
        else costs
    )
    if source is not None:
        group_values, scope_values, spec_values = _cost_identity_fields(
            source,
            include_live=include_live,
            planner_world_size=world_size,
        )
        if group_values:
            payload["cost_group_identity"] = (
                group_values[0] if len(group_values) == 1 else group_values
            )
        elif include_live or (world_size is not None and world_size > 1):
            payload["cost_group_identity"] = None
        if scope_values:
            payload["cost_scope"] = (
                scope_values[0] if len(scope_values) == 1 else scope_values
            )
        if spec_values:
            payload["cost_spec"] = (
                spec_values[0] if len(spec_values) == 1 else spec_values
            )

    dataset_fields = _dataset_identity_fields(
        sampler.dataset,
        include_live=include_live,
        sample_count=sample_count,
    )
    if dataset_fields and (
        include_live or costs is not None or (world_size is not None and world_size > 1)
    ):
        payload["dataset_identity"] = dataset_fields
    return json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )


class _BatchSampler(Sampler[list[int]]):
    """Plan memory-bounded batches and balance their compute across ranks."""

    def __init__(
        self,
        dataset: _BatchDataset,
        *,
        costs: None | Iterable[int] | _CostFn | _CostSource,
        max_batch_memory: int,
        cost_aggregation: CostAggregation = "sum",
        sampler: Sampler[int] | None,
        shuffle: bool,
        seed: int,
        epoch: int,
        planning_window: int = 256,
        distributed_plan_window: int = 32,
        # Windowed DDP planning uses an explicit planner process group; never
        # silently fall back to full-epoch materialization on the model group.
        distributed_plan_sync: _DistributedPlanSync = "window",
        planner_process_group: object | None = None,
        locality_window: int | None = None,
        max_batch_samples: int | None = None,
        length_bucket: LengthBucketOrder | None = None,
        max_padding_ratio: float = 0.2,
        ordered: bool = False,
        drop_oversized: bool = False,
        drop_distributed_tail: bool = True,
        plan_observer: Callable[[Sequence[int], Sequence[int], int, int], None]
        | None = None,
        length_bucket_telemetry: LengthBucketTelemetry | None = None,
        sampler_identity: str | None = None,
        audit_name: str | None = None,
        audit_sink: AuditSink | None = None,
    ) -> None:
        if not isinstance(dataset, _BatchDataset):
            raise TypeError("dataset must be a MapStyleABC.")
        self.dataset = dataset
        self.cost_aggregation: CostAggregation = _cost_aggregation(cost_aggregation)
        self.costs = _costs(costs, dataset=dataset, sample_count=len(dataset))
        self.max_batch_memory = _positive_int("max_batch_memory", max_batch_memory)
        self._source_sampler = sampler
        if sampler_identity is not None:
            sampler_identity = _validate_sampler_identity(sampler_identity)
        if sampler is None and sampler_identity is not None:
            raise ValueError("sampler_identity requires a custom sampler.")
        self.sampler_identity = sampler_identity
        if not isinstance(shuffle, bool):
            raise TypeError("shuffle must be a bool.")
        self.shuffle = shuffle
        self.seed = _int("seed", seed)
        self.epoch = _non_negative_int("epoch", epoch)
        self.planning_window = _bounded_positive_int("planning_window", planning_window)
        self.distributed_plan_window = _bounded_positive_int(
            "distributed_plan_window", distributed_plan_window
        )
        self.distributed_plan_sync: _DistributedPlanSync = _distributed_plan_sync(
            distributed_plan_sync
        )
        self.planner_process_group = planner_process_group
        self.locality_window = (
            None
            if locality_window is None
            else _bounded_positive_int("locality_window", locality_window)
        )
        self.max_batch_samples = (
            None
            if max_batch_samples is None
            else _bounded_positive_int("max_batch_samples", max_batch_samples)
        )
        if length_bucket is not None and not isinstance(
            length_bucket, LengthBucketOrder
        ):
            raise TypeError("length_bucket must be a LengthBucketOrder or None.")
        if length_bucket is not None and self.costs is None:
            raise ValueError("length_bucket requires explicit costs.")
        if length_bucket is not None and isinstance(self.costs, _CallableCosts):
            if not self.costs.reader_supported:
                raise TypeError(
                    "length_bucket does not execute foreground cost callbacks; "
                    "pass precomputed costs or an explicit CostReader"
                )
            if not self.costs.cancelable_reader_supported:
                raise TypeError(
                    "length_bucket requires a cancel-aware CostReader so closing "
                    "the bucket cannot block on an uninterruptible reader wait"
                )
        self.length_bucket = length_bucket
        self.max_padding_ratio = _non_negative_float(
            "max_padding_ratio", max_padding_ratio
        )
        if not isinstance(ordered, bool):
            raise TypeError("ordered must be a bool.")
        self.ordered = ordered
        if not isinstance(drop_oversized, bool):
            raise TypeError("drop_oversized must be a bool.")
        self.drop_oversized = drop_oversized
        if not isinstance(drop_distributed_tail, bool):
            raise TypeError("drop_distributed_tail must be a bool.")
        if plan_observer is not None and not callable(plan_observer):
            raise TypeError("plan_observer must be callable or None.")
        if length_bucket_telemetry is not None and not isinstance(
            length_bucket_telemetry,
            LengthBucketTelemetry,
        ):
            raise TypeError(
                "length_bucket_telemetry must be a LengthBucketTelemetry or None."
            )
        if length_bucket_telemetry is not None and length_bucket is None:
            raise ValueError("length_bucket_telemetry requires length_bucket.")
        self.drop_distributed_tail = drop_distributed_tail
        self.plan_observer = plan_observer
        self.length_bucket_telemetry = (
            None
            if length_bucket is None
            else (
                LengthBucketTelemetry()
                if length_bucket_telemetry is None
                else length_bucket_telemetry
            )
        )
        self._length_bucket_consumer_id = None if length_bucket is None else uuid4().hex
        self.audit_name = audit_name
        self.audit_sink = audit_sink
        self._audit_iteration = 0
        self.sampler: Sampler[int] = (
            sampler if sampler is not None else _DatasetSampler(self)
        )
        bind_epoch = getattr(self.sampler, "_bind_planner_epoch", None)
        if callable(bind_epoch):
            bind_epoch(self._set_epoch_from_sampler)

    def __iter__(self) -> Iterator[list[int]]:
        iteration = self._audit_iteration
        self._audit_iteration += 1
        planner_operation_id = (
            f"{self.audit_name or type(self.dataset).__qualname__}:epoch:{self.epoch}"
            f":iteration:{iteration}"
        )
        # The DDP configuration handshake also carries one stable identity for
        # this concrete loader epoch. Keep it limited to deterministic
        # metadata: invoking dataset methods here could perform I/O or observe
        # a rank-local live prefix before the setup sentinel has run. Identity
        # construction is still fallible (custom dataset/cost declarations),
        # so defer a failure through ``synchronized_plans`` instead of letting
        # one rank exit before its peers enter the first collective.
        initial_identity_error: BaseException | None = None
        resolved_sampler_identity: str | None = None
        try:
            if self._source_sampler is not None:
                resolved_sampler_identity = _resolve_sampler_identity(
                    self._source_sampler,
                    self.sampler_identity,
                )
            plan_identity = _planner_identity(
                self,
                iteration,
                sampler_identity=resolved_sampler_identity,
                sampler_identity_resolved=True,
            )
        except BaseException as error:
            plan_identity = None
            initial_identity_error = error

        initial_plan_identity: str | Callable[[], str] | None = plan_identity
        if initial_identity_error is not None:

            def failed_initial_identity(
                error: BaseException = initial_identity_error,
            ) -> str:
                raise error

            initial_plan_identity = failed_initial_identity
        common = {
            "dataloader": self.audit_name,
            "planner": "cost_batching",
            "planner_operation_id": planner_operation_id,
            "epoch": self.epoch,
            "iteration": iteration,
            "cost_aggregation": self.cost_aggregation,
            "max_batch_memory": self.max_batch_memory,
            "planning_window": self.planning_window,
            "distributed_plan_window": self.distributed_plan_window,
            "distributed_plan_sync": self.distributed_plan_sync,
            "planner_process_group": (
                "configured" if self.planner_process_group is not None else None
            ),
            "shuffle": self.shuffle,
            "ordered": self.ordered,
            **self._cost_retention_fields(),
        }
        _safe_audit_event(
            "planner_iterator_opened",
            sink=self.audit_sink,
            operation_id=planner_operation_id,
            status="opened",
            execution_scope="metadata",
            blocks_train_loop=False,
            **common,
        )
        planned_batches = 0
        planned_samples = 0
        plan_sequence = 0
        sample_count: int | None = None
        planner_operations = 0
        planner_errors = 0
        planner_ready_count = 0
        planner_total_ms = 0.0
        planner_wait_ms = 0.0
        planner_sync_ms = 0.0
        planner_cost_row_ms = 0.0
        planner_cost_fn_ms = 0.0
        plan_sync_timing = {"seconds": 0.0}
        # Keep percentile retention bounded even for very long epochs. The
        # aggregate totals remain exact; percentiles are computed over this
        # recent bounded sample and are explicitly labelled as such below.
        planner_ready_latencies: deque[float] = deque(maxlen=4096)

        def record_planner_operation(
            elapsed_ms: float,
            wait_ms: float,
            sync_ms: float,
            cost_row_ms: float,
            cost_fn_ms: float,
            *,
            ready: bool = False,
            error: bool = False,
        ) -> None:
            nonlocal planner_operations, planner_errors, planner_ready_count
            nonlocal planner_total_ms, planner_wait_ms, planner_sync_ms
            nonlocal planner_cost_row_ms, planner_cost_fn_ms
            planner_operations += 1
            planner_total_ms += max(0.0, elapsed_ms)
            bounded_wait_ms = max(0.0, min(elapsed_ms, wait_ms))
            planner_wait_ms += bounded_wait_ms
            remaining_ms = max(0.0, elapsed_ms - bounded_wait_ms)
            bounded_sync_ms = max(
                0.0,
                min(remaining_ms, sync_ms),
            )
            planner_sync_ms += bounded_sync_ms
            remaining_ms -= bounded_sync_ms
            bounded_cost_row_ms = max(0.0, min(remaining_ms, cost_row_ms))
            planner_cost_row_ms += bounded_cost_row_ms
            remaining_ms -= bounded_cost_row_ms
            planner_cost_fn_ms += max(0.0, min(remaining_ms, cost_fn_ms))
            if ready:
                planner_ready_count += 1
                planner_ready_latencies.append(max(0.0, elapsed_ms))
            if error:
                planner_errors += 1

        def planner_summary_fields() -> dict[str, object]:
            values = sorted(planner_ready_latencies)
            if values:
                p50 = values[(len(values) - 1) // 2]
                p95 = values[min(len(values) - 1, int(len(values) * 0.95))]
                maximum = values[-1]
            else:
                p50 = p95 = maximum = 0.0
            compute_ms = max(
                0.0,
                planner_total_ms
                - planner_wait_ms
                - planner_sync_ms
                - planner_cost_row_ms
                - planner_cost_fn_ms,
            )
            dominant = max(
                (
                    ("cost_wait", planner_wait_ms),
                    ("plan_sync", planner_sync_ms),
                    ("cost_row", planner_cost_row_ms),
                    ("cost_fn", planner_cost_fn_ms),
                    ("planner", compute_ms),
                ),
                key=lambda item: item[1],
            )
            dominant_stage = "none" if dominant[1] <= 0.0 else dominant[0]
            return {
                "planner_summary_schema_version": 1,
                "planner_operations": planner_operations,
                "planner_ready_operations": planner_ready_count,
                "planner_error_operations": planner_errors,
                "planner_total_ms": planner_total_ms,
                "planner_wait_ms": planner_wait_ms,
                "planner_sync_ms": planner_sync_ms,
                "planner_cost_row_ms": planner_cost_row_ms,
                "planner_cost_fn_ms": planner_cost_fn_ms,
                "planner_compute_ms": compute_ms,
                "planner_dominant_stage": dominant_stage,
                "dominant_stage": dominant_stage,
                "planner_wait_fraction": (
                    0.0 if planner_total_ms <= 0.0 else planner_wait_ms / planner_total_ms
                ),
                "planner_sync_fraction": (
                    0.0 if planner_total_ms <= 0.0 else planner_sync_ms / planner_total_ms
                ),
                "planner_cost_row_fraction": (
                    0.0
                    if planner_total_ms <= 0.0
                    else planner_cost_row_ms / planner_total_ms
                ),
                "planner_cost_fn_fraction": (
                    0.0
                    if planner_total_ms <= 0.0
                    else planner_cost_fn_ms / planner_total_ms
                ),
                "planner_compute_fraction": (
                    0.0 if planner_total_ms <= 0.0 else compute_ms / planner_total_ms
                ),
                "planner_latency_p50_ms": p50,
                "planner_latency_p95_ms": p95,
                "planner_latency_max_ms": maximum,
                "planner_latency_sample_count": len(planner_ready_latencies),
                "planner_latency_sample_bounded": True,
            }

        def planner_batch_timing_fields(
            elapsed_ms: float,
            timing: Mapping[str, float],
        ) -> dict[str, object]:
            wait_ms = max(0.0, min(elapsed_ms, timing.get("wait_ms", 0.0)))
            remaining_ms = max(0.0, elapsed_ms - wait_ms)
            sync_ms = max(0.0, min(remaining_ms, timing.get("sync_ms", 0.0)))
            remaining_ms -= sync_ms
            cost_row_ms = max(
                0.0,
                min(remaining_ms, timing.get("cost_row_ms", 0.0)),
            )
            remaining_ms -= cost_row_ms
            cost_fn_ms = max(
                0.0,
                min(remaining_ms, timing.get("cost_fn_ms", 0.0)),
            )
            compute_ms = max(0.0, remaining_ms - cost_fn_ms)
            dominant = max(
                (
                    ("cost_wait", wait_ms),
                    ("plan_sync", sync_ms),
                    ("cost_row", cost_row_ms),
                    ("cost_fn", cost_fn_ms),
                    ("planner", compute_ms),
                ),
                key=lambda item: item[1],
            )
            dominant_stage = "none" if dominant[1] <= 0.0 else dominant[0]
            return {
                "planner_wait_ms": wait_ms,
                "planner_sync_ms": sync_ms,
                "planner_cost_row_ms": cost_row_ms,
                "planner_cost_fn_ms": cost_fn_ms,
                "planner_compute_ms": compute_ms,
                "planner_dominant_stage": dominant_stage,
                "dominant_stage": dominant_stage,
            }
        # ``synchronized_plans`` fills this before its first DDP yield.  A
        # local path fills it when exhausted, so the same iterator contract is
        # available without a process group.
        plan_count_box: list[int] = []
        synchronized: Iterator[_Plan] | None = None
        plans: Iterator[_Plan] | None = None
        try:
            while True:
                operation_id = f"{planner_operation_id}:batch:{plan_sequence}"
                planner_started = time.perf_counter_ns()
                _safe_audit_event(
                    "planner_batch_start",
                    sink=self.audit_sink,
                    operation_id=operation_id,
                    plan_sequence=plan_sequence,
                    execution_scope="foreground",
                    blocks_train_loop=True,
                    **common,
                )
                batch_timing: dict[str, float] = {}
                try:
                    if synchronized is None:
                        plan_audit_fields: dict[str, object] = {
                            "epoch": self.epoch,
                            "iteration": iteration,
                            "plan_identity": plan_identity,
                            "sample_count": sample_count,
                            "cost_aggregation": self.cost_aggregation,
                            "planning_window": self.planning_window,
                            "distributed_plan_window": self.distributed_plan_window,
                            "distributed_plan_sync": self.distributed_plan_sync,
                            "planner_process_group": (
                                "configured"
                                if self.planner_process_group is not None
                                else None
                            ),
                        }

                        def prepare_planner() -> bool:
                            nonlocal sample_count
                            with _use_audit_sink(self.audit_sink):
                                previous_length = len(self.dataset)
                                growth = self.dataset.refresh()
                                sample_count = len(self.dataset)
                            if growth is not None and (
                                growth.previous_length != previous_length
                                or growth.current_length != sample_count
                            ):
                                raise RuntimeError(
                                    "dataset refresh returned inconsistent growth "
                                    "lengths."
                                )
                            self._advance_costs(sample_count)
                            # Epoch/order declarations are read-side metadata.  A
                            # CostProducer is started by the orchestrator and is
                            # intentionally never created or nudged here.
                            self._declare_cost_epoch()
                            plan_audit_fields["sample_count"] = sample_count
                            return True

                        def setup_and_iter_plans() -> Iterator[_Plan]:
                            nonlocal plan_identity
                            try:
                                # Refresh/reader declarations are rank-local and
                                # may fail before dataset._shuffle enters its own
                                # planning-length collective. Rendezvous here so
                                # a failing rank cannot skip that inner
                                # all-reduce/broadcast.
                                synchronized_flag(
                                    prepare_planner,
                                    context="cost planner setup",
                                    audit_name=self.audit_name,
                                    audit_sink=self.audit_sink,
                                    audit_operation_id=(
                                        f"{planner_operation_id}:setup"
                                    ),
                                    audit_fields=plan_audit_fields,
                                    process_group=self.planner_process_group,
                                )
                                # Commit live dataset/cost identity only after
                                # refresh and before any dataset-owned planning.
                                plan_identity = synchronized_plan_identity(
                                    lambda: _planner_identity(
                                        self,
                                        iteration,
                                        sample_count=sample_count,
                                        include_live=True,
                                        sampler_identity=resolved_sampler_identity,
                                        sampler_identity_resolved=True,
                                    ),
                                    context="cost planner identity",
                                    process_group=self.planner_process_group,
                                )
                            except BaseException as error:
                                # Both helpers already rendezvous every rank;
                                # prevent the outer planner from entering a
                                # second count collective after setup stops.
                                raise PlannerSetupError(error) from error
                            plan_audit_fields["plan_identity"] = plan_identity
                            yield from self._iter_plans(iteration=iteration)

                        def observe_accepted_plan(plan: _Plan) -> None:
                            observer = self.plan_observer
                            if observer is None:
                                return
                            indexes = tuple(record.index for record in plan.records)
                            observer(
                                indexes,
                                tuple(record.cost for record in plan.records),
                                (
                                    plan.cost
                                    if self.cost_aggregation == "sum"
                                    else _padded_plan_cost(plan)
                                ),
                                self.max_batch_memory,
                            )

                        # Setup is deliberately deferred into the generator
                        # consumed by ``synchronized_plans`` so mode agreement
                        # happens first. ``synchronized_flag`` then transports
                        # a rank-local setup failure before dataset-owned
                        # planning collectives; epoch count synchronization
                        # follows only after planning completes.
                        # A third-party ``refresh`` that diverges inside its own
                        # collective is outside this post-operation sentinel.
                        plans = setup_and_iter_plans()
                        synchronized = iter(
                            synchronized_plans(
                                plans,
                                drop_tail=self.drop_distributed_tail,
                                mode=self.distributed_plan_sync,
                                plan_window=self.distributed_plan_window,
                                plan_identity=initial_plan_identity,
                                balance_key=(
                                    _padded_plan_cost
                                    if self.cost_aggregation == "padded_max"
                                    else None
                                ),
                                audit_name=self.audit_name,
                                audit_sink=self.audit_sink,
                                audit_operation_id=planner_operation_id,
                                audit_fields=plan_audit_fields,
                                # DDP preflights the optional user callback
                                # before the first yield; window mode also
                                # performs the per-window sentinel without an
                                # observer so rank-local diagnostics cannot
                                # split the collective path.
                                before_yield=(
                                    observe_accepted_plan
                                    if self.plan_observer is not None
                                    else None
                                ),
                                rebatch=(
                                    _rebatch_plans_for_equal_steps
                                    if not self.drop_distributed_tail
                                    and self.distributed_plan_sync == "window"
                                    else None
                                ),
                                plan_count_out=plan_count_box,
                                process_group=self.planner_process_group,
                                _timing_out=plan_sync_timing,
                            )
                        )
                    try:
                        # Dataset-owned planning hooks (including append-only
                        # DDP length collectives) do not accept loader kwargs;
                        # carry the explicit sink through this producer call.
                        with _use_audit_sink(self.audit_sink):
                            plan = _next_planner_item(
                                synchronized,
                                wait_source=self.costs,
                                sync_timing=plan_sync_timing,
                                timing_out=batch_timing,
                            )
                    except StopIteration:
                        elapsed_ms = (time.perf_counter_ns() - planner_started) / 1_000_000.0
                        expected_count = (
                            plan_count_box[0] if len(plan_count_box) == 1 else None
                        )
                        if (
                            expected_count is not None
                            and planned_batches != expected_count
                        ):
                            shortfall = PlanShortfall(
                                expected_count,
                                planned_batches,
                                epoch=self.epoch,
                                iteration=iteration,
                                plan_identity=plan_identity,
                            )
                            _safe_audit_event(
                                "planner_shortfall",
                                sink=self.audit_sink,
                                operation_id=operation_id,
                                plan_sequence=plan_sequence,
                                sample_count=sample_count,
                                expected_plans=expected_count,
                                actual_plans=planned_batches,
                                expected_count=expected_count,
                                actual_count=planned_batches,
                                status="error",
                                error_type=_bounded_type_name(shortfall),
                                error=_iterable_cost_error_text(shortfall),
                                execution_scope="foreground",
                                blocks_train_loop=True,
                                **common,
                            )
                            raise shortfall
                        record_planner_operation(
                            elapsed_ms,
                            batch_timing.get("wait_ms", 0.0),
                            batch_timing.get("sync_ms", 0.0),
                            batch_timing.get("cost_row_ms", 0.0),
                            batch_timing.get("cost_fn_ms", 0.0),
                        )
                        _safe_audit_event(
                            "planner_batch_done",
                            sink=self.audit_sink,
                            operation_id=operation_id,
                            plan_sequence=plan_sequence,
                            sample_count=sample_count,
                            planned_batches=planned_batches,
                            planned_samples=planned_samples,
                            status="exhausted",
                            latency_ms=elapsed_ms,
                            **planner_batch_timing_fields(elapsed_ms, batch_timing),
                            execution_scope="foreground",
                            blocks_train_loop=True,
                            **common,
                        )
                        _safe_audit_event(
                            "planner_iterator_closed",
                            sink=self.audit_sink,
                            operation_id=planner_operation_id,
                            sample_count=sample_count,
                            planned_batches=planned_batches,
                            planned_samples=planned_samples,
                            status="exhausted",
                            reason="source_exhausted",
                            execution_scope="metadata",
                            blocks_train_loop=False,
                            **planner_summary_fields(),
                            **common,
                        )
                        return
                    indexes = tuple(record.index for record in plan.records)
                    batch = list(indexes)
                    planned_batches += 1
                    planned_samples += len(batch)
                    elapsed_ms = (time.perf_counter_ns() - planner_started) / 1_000_000.0
                    record_planner_operation(
                        elapsed_ms,
                        batch_timing.get("wait_ms", 0.0),
                        batch_timing.get("sync_ms", 0.0),
                        batch_timing.get("cost_row_ms", 0.0),
                        batch_timing.get("cost_fn_ms", 0.0),
                        ready=True,
                    )
                    _safe_audit_event(
                        "planner_batch_done",
                        sink=self.audit_sink,
                        operation_id=operation_id,
                        plan_sequence=plan_sequence,
                        sample_count=sample_count,
                        batch_samples=len(batch),
                        planned_batches=planned_batches,
                        planned_samples=planned_samples,
                        status="ready",
                        latency_ms=elapsed_ms,
                        **planner_batch_timing_fields(elapsed_ms, batch_timing),
                        execution_scope="foreground",
                        blocks_train_loop=True,
                        **common,
                    )
                except BaseException as error:
                    elapsed_ms = (time.perf_counter_ns() - planner_started) / 1_000_000.0
                    record_planner_operation(
                        elapsed_ms,
                        batch_timing.get("wait_ms", 0.0),
                        batch_timing.get("sync_ms", 0.0),
                        batch_timing.get("cost_row_ms", 0.0),
                        batch_timing.get("cost_fn_ms", 0.0),
                        error=True,
                    )
                    _safe_audit_event(
                        "planner_batch_error",
                        sink=self.audit_sink,
                        operation_id=operation_id,
                        plan_sequence=plan_sequence,
                        sample_count=sample_count,
                        planned_batches=planned_batches,
                        planned_samples=planned_samples,
                        status="error",
                        latency_ms=elapsed_ms,
                        **planner_batch_timing_fields(elapsed_ms, batch_timing),
                        error_type=_bounded_type_name(error),
                        error=_iterable_cost_error_text(error),
                        execution_scope="foreground",
                        blocks_train_loop=True,
                        **common,
                    )
                    _safe_audit_event(
                        "planner_iterator_closed",
                        sink=self.audit_sink,
                        operation_id=planner_operation_id,
                        sample_count=sample_count,
                        planned_batches=planned_batches,
                        planned_samples=planned_samples,
                        status="error",
                        reason="planning_error",
                        error_type=_bounded_type_name(error),
                        error=_iterable_cost_error_text(error),
                        execution_scope="metadata",
                        blocks_train_loop=False,
                        **planner_summary_fields(),
                        **common,
                    )
                    _safe_audit_flush(sink=self.audit_sink)
                    raise
                plan_sequence += 1
                yield batch
        except GeneratorExit:
            _safe_audit_event(
                "planner_iterator_closed",
                sink=self.audit_sink,
                operation_id=planner_operation_id,
                sample_count=sample_count,
                planned_batches=planned_batches,
                planned_samples=planned_samples,
                **planner_summary_fields(),
                status="cancelled",
                reason="consumer_closed",
                execution_scope="metadata",
                blocks_train_loop=False,
                **common,
            )
            _safe_audit_flush(sink=self.audit_sink)
            raise
        finally:
            primary_error = sys.exception()
            close_errors = tuple(
                error
                for error in (
                    _close_planner_iterator(synchronized),
                    _close_planner_iterator(plans),
                )
                if error is not None
            )
            # ``synchronized_plans`` owns synchronization, while this sampler
            # owns the source generator. Close both explicitly: the windowed
            # synchronizer can be suspended while yielding a balanced prefix,
            # before it asks the source for the next window.
            # When iteration otherwise ended normally, cleanup failure is the
            # real outcome and must remain visible. While a planning/consumer
            # exception is already unwinding, preserve that primary failure.
            if primary_error is None and close_errors:
                raise close_errors[0]

    def close(self) -> None:
        """Release planner-owned cost resources after the loader is retired."""

        costs = self.costs
        close = getattr(costs, "close", None)
        if not callable(close):
            return
        close()

    def _advance_costs(self, sample_count: int) -> None:
        if isinstance(self.costs, _CallableCosts):
            self.costs.advance(sample_count)
            return
        if self.costs is not None and len(self.costs) != sample_count:
            raise ValueError(
                "fixed costs cannot follow append-only dataset growth; "
                "use callable costs or an appendable sequence."
            )

    def _cost_retention_fields(self) -> dict[str, object]:
        """Describe planner-owned cost retention for audit diagnostics."""

        costs = self.costs
        if costs is None:
            return {
                "cost_cache_kind": "unit_cost",
                "cost_cache_retention_bounded": True,
                "retained_cost_count": 0,
                "retained_cost_limit": 0,
            }
        if isinstance(costs, _IterableCosts):
            return {
                "cost_cache_kind": "one_pass_iterable",
                "cost_cache_backend": "sqlite_tempfile",
                "retention_scope": "disk",
                "cost_cache_retention_bounded": True,
                "disk_retention_bounded": False,
                "memory_retention_bounded": True,
                "retained_cost_count": costs.consumed,
                "retained_cost_limit": len(costs),
                "memory_retained_cost_count": 0,
                "memory_retention_limit_kib": _ITERABLE_COST_SPOOL_CACHE_KIB,
            }
        if isinstance(costs, _CallableCosts):
            reader = costs.reader_supported
            return {
                "cost_cache_kind": "durable_reader" if reader else "callable_lru",
                "cost_cache_retention_bounded": True,
                "retained_cost_count": 0 if reader else len(costs._cache),
                "retained_cost_limit": 0 if reader else _MAX_CALLABLE_COST_CACHE,
            }
        return {
            "cost_cache_kind": "caller_sequence",
            "cost_cache_retention_bounded": True,
            "retained_cost_count": 0,
            "retained_cost_limit": 0,
        }

    def _declare_cost_epoch(self) -> None:
        costs = self.costs
        if not isinstance(costs, _CallableCosts):
            return
        costs.declare_epoch(
            self.epoch,
            order_id=(
                f"{self.audit_name or type(self.dataset).__qualname__}:"
                f"seed:{self.seed}:shuffle:{int(self.shuffle)}"
            ),
            seed=self.seed,
        )

    def _iter_plans(self, *, iteration: int) -> Iterator[_Plan]:
        costs = self.costs
        # A singleton-batch planner has no useful lookahead.  Keep its reader
        # request stream equally bounded; otherwise a large planning_window
        # would make the first step wait for unrelated costs.
        record_window = 1 if self.max_batch_samples == 1 else self.planning_window
        bucket_stream_number = 0
        for indexes in self._index_groups():
            for local_indexes in _locality_index_groups(
                indexes,
                self.locality_window,
            ):
                if self.length_bucket is None:
                    records = _records(
                        costs,
                        local_indexes,
                        planning_window=record_window,
                    )
                else:
                    records = _length_bucket_records(
                        costs,
                        local_indexes,
                        order=self.length_bucket,
                        seed=self.seed,
                        epoch=self.epoch,
                        iteration=iteration,
                        stream_number=bucket_stream_number,
                        consumer_id=self._length_bucket_consumer_id,
                        telemetry=self.length_bucket_telemetry,
                    )
                    bucket_stream_number += 1
                yield from _plans(
                    records,
                    max_batch_memory=self.max_batch_memory,
                    cost_aggregation=self.cost_aggregation,
                    planning_window=self.planning_window,
                    max_batch_samples=self.max_batch_samples,
                    max_padding_ratio=self.max_padding_ratio,
                    ordered=self.ordered,
                    drop_oversized=self.drop_oversized,
                )
        if isinstance(costs, _IterableCosts):
            # Do the exact-length check only after the index stream is
            # exhausted.  In particular, never turn a first-batch request into
            # a complete metadata scan merely to validate an iterable's tail.
            costs.validate_complete()

    def __len__(self) -> int:
        raise TypeError("dataloader batch count is unavailable before planning.")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = _non_negative_int("epoch", epoch)
        set_epoch = getattr(self._source_sampler, "set_epoch", None)
        if callable(set_epoch):
            set_epoch(epoch)

    def length_bucket_status(self) -> LengthBucketStatus | None:
        """Return this sampler's local bucket-delivery counters, if enabled."""

        telemetry = self.length_bucket_telemetry
        if telemetry is None:
            return None
        return telemetry.status()

    def _set_epoch_from_sampler(self, epoch: int) -> None:
        """Mirror a direct ``batch_sampler.sampler.set_epoch`` call."""

        self.epoch = _non_negative_int("epoch", epoch)

    def _index_groups(self) -> Iterator[Iterable[int]]:
        if self._source_sampler is not None:
            if isinstance(self._source_sampler, _IndexGroupSampler):
                yield from self._source_sampler.index_groups()
            else:
                yield self._source_sampler
            return
        # The requested shuffle/order is never changed because a manifest is
        # incomplete.  Reader waits are explicit and bounded instead.
        yield from self._dataset_index_groups()

    def _dataset_index_groups(
        self,
        *,
        shuffle: bool | None = None,
    ) -> Iterator[Sequence[int]]:
        num_replicas, rank_id = rank()
        effective_shuffle = (
            self.shuffle if shuffle is None else self.shuffle and shuffle
        )
        groups = self.dataset._shuffle(
            shuffle=effective_shuffle,
            seed=self.seed,
            epoch=self.epoch,
            num_replicas=num_replicas,
            rank=rank_id,
        )
        if debug_plans_enabled():
            yield from self._debug_dataset_index_groups(
                groups,
                num_replicas=num_replicas,
                rank_id=rank_id,
                shuffle=effective_shuffle,
            )
            return
        yield from groups

    def _debug_dataset_index_groups(
        self,
        groups: Iterable[Sequence[int]],
        *,
        num_replicas: int,
        rank_id: int,
        shuffle: bool,
    ) -> Iterator[Sequence[int]]:
        log_debug_plan(
            "rank-local dataset index groups "
            f"rank={rank_id} world_size={num_replicas} "
            f"dataset_length={len(self.dataset)} shuffle={shuffle} "
            f"seed={self.seed} epoch={self.epoch}"
        )
        count = 0
        for indexes in groups:
            if count < 3:
                log_debug_plan(
                    "rank-local dataset index group "
                    f"rank={rank_id} group={count} length={len(indexes)} "
                    f"head={_index_group_head(indexes)}"
                )
            count += 1
            yield indexes
        if count == 0:
            log_debug_plan(
                "rank-local dataset index groups empty "
                f"rank={rank_id} world_size={num_replicas} "
                f"dataset_length={len(self.dataset)}"
            )


def _records(
    costs: _Costs,
    indexes: Iterable[int],
    *,
    planning_window: int,
) -> Iterator[_Record]:
    # ``0`` is an internal sentinel used by the bucket join to request one
    # already-materialized pool.  All external windows still have the shared
    # hard ceiling, so a direct helper call cannot turn ``tuple(source)`` into
    # an unbounded read.
    planning_window = _bounded_non_negative_int("planning_window", planning_window)
    # A reader-backed source is consumer-only.  Coalesce the requested index
    # window into one bounded wait, then perform cheap point lookups from the
    # durable manifest. In particular, do not call any per-index demand API:
    # production is an explicit whole-shard
    # CostProducer lifecycle owned by the orchestrator.
    source = iter(indexes)
    try:
        if isinstance(costs, _CallableCosts) and costs.reader_supported:
            # ``planning_window=0`` is used by the length-bucket stage, whose
            # caller has already materialized one bounded pool.  Treat that as
            # a single batch request rather than degrading to one reader wait
            # per index.
            if planning_window <= 0:
                group = tuple(
                    _bounded_cost_integer(index, name="cost index")
                    for index in _materialize_cost_batch(
                        source,
                        label="cost reader wait_for indexes",
                    )
                )
                if group:
                    published = costs.wait_for(group)
                    if published is None:
                        yield from (_record(costs, index) for index in group)
                    else:
                        yield from (
                            _Record(index=index, cost=published[index])
                            for index in group
                        )
                return
            window = planning_window
            while True:
                group = tuple(
                    _bounded_cost_integer(index, name="cost index")
                    for index in islice(source, window)
                )
                if not group:
                    return
                published = costs.wait_for(group)
                if published is None:
                    yield from (_record(costs, index) for index in group)
                else:
                    yield from (
                        _Record(index=index, cost=published[index]) for index in group
                    )
            return
        yield from (_record(costs, index) for index in source)
    finally:
        # ``indexes`` is often a caller-owned generator carrying dataset
        # payloads.  Explicitly closing it when the planner is exhausted or
        # cancelled releases that graph deterministically; close failures are
        # diagnostic only and must not replace a planning exception.
        source_error = _close_iterable_cost_source(source)
        if source_error is not None:
            _write_iterable_cost_diagnostic(
                write_warning,
                "cost index iterator could not be closed cleanly",
                event="cost_index_iterator_release_error",
                fields={
                    "cost_cache_kind": "reader"
                    if isinstance(costs, _CallableCosts)
                    else "direct",
                    "retention_bounded": True,
                    "memory_retention_bounded": True,
                    "disk_retention_bounded": True,
                    "error_type": _bounded_type_name(source_error),
                    "error": _iterable_cost_error_text(source_error),
                    "process_max_rss_bytes": _iterable_cost_rss(),
                },
            )
        source = iter(())
        indexes = ()


def _length_bucket_records(
    costs: _Costs,
    indexes: Iterable[int],
    *,
    order: LengthBucketOrder,
    seed: int,
    epoch: int,
    iteration: int = 0,
    stream_number: int = 0,
    consumer_id: str | None = None,
    telemetry: LengthBucketTelemetry | None = None,
) -> Iterator[_Record]:
    # These metadata values are interpolated into pool identities and audit
    # records.  Bound them at this private entry point too, since integrations
    # can call it without constructing a ``_BatchSampler`` first.
    seed = _bounded_cost_integer(seed, name="seed")
    epoch = _bounded_cost_integer(epoch, name="epoch")
    iteration = _bounded_cost_integer(iteration, name="iteration")
    stream_number = _bounded_cost_integer(stream_number, name="stream_number")
    _validate_bucket_buffer_config(order.pool_size, order.prefetch_pools)
    source = iter(indexes)
    prefetched_pool_limit = order.prefetch_pools + 1
    _write_cost_diagnostic(
        write_info,
        "length bucket initialized bounded pool buffering",
        event="cost_bucket_buffer_config",
        fields={
            "epoch": epoch,
            "iteration": iteration,
            "stream_number": stream_number,
            "pool_size": order.pool_size,
            "prefetch_pools": order.prefetch_pools,
            "prefetched_pool_limit": prefetched_pool_limit,
            "config_entry_limit": _MAX_COST_CONFIG_ENTRIES,
            "resident_pool_entry_limit": _MAX_COST_BUCKET_RESIDENT_ENTRIES,
            # The active sort can briefly hold its input tuple, working record
            # list, and result tuple while the remaining pools are queued.
            "resident_pool_entry_reference_upper_bound": order.pool_size
            * (prefetched_pool_limit + 2),
            "retention_bounded": True,
            "process_max_rss_bytes": _iterable_cost_rss(),
            **_bucket_scope_fields(costs),
        },
    )
    executor = ThreadPoolExecutor(
        max_workers=1,
        thread_name_prefix="anydataset-length-bucket",
    )
    bucket_telemetry = LengthBucketTelemetry() if telemetry is None else telemetry
    pending: deque[tuple[int, str, Future[tuple[_Record, ...]]]] = deque()
    active: Future[tuple[_Record, ...]] | None = None
    future: Future[tuple[_Record, ...]] | None = None
    records: tuple[_Record, ...] = ()
    pool_number = 0
    bucket_consumer_id = uuid4().hex if consumer_id is None else consumer_id
    cancel_event = Event()

    def submit_next() -> bool:
        nonlocal pool_number
        pool = tuple(
            _bounded_cost_integer(index, name="cost index")
            for index in islice(source, order.pool_size)
        )
        if not pool:
            return False
        current_pool_number = pool_number
        pool_id = _bucket_pool_id(
            costs,
            order=order,
            seed=seed,
            epoch=epoch,
            iteration=iteration,
            stream_number=stream_number,
            consumer_id=bucket_consumer_id,
            pool_number=current_pool_number,
        )
        pending.append(
            (
                current_pool_number,
                pool_id,
                executor.submit(
                    _sort_length_bucket,
                    costs,
                    pool,
                    shuffle_ties=order.shuffle_ties,
                    seed=seed,
                    epoch=epoch,
                    pool_number=current_pool_number,
                    pool_id=pool_id,
                    cancel_event=cancel_event,
                    telemetry=bucket_telemetry,
                ),
            )
        )
        pool_number += 1
        return True

    try:
        for _ in range(order.prefetch_pools + 1):
            if not submit_next():
                break
        while pending:
            current_pool_number, current_pool_id, future = pending.popleft()
            active = future
            future_done_at_demand = future.done()
            demand_started = time.perf_counter()
            failed = False
            cancelled = False
            try:
                records = future.result()
            except (CancelledError, CostProducerCancelled):
                cancelled = True
                raise
            except BaseException:
                failed = True
                # Keep the failed/dequeued future visible to cleanup so its
                # exception is explicitly settled along with queued sibling
                # pools before the executor is shut down.
                raise
            finally:
                elapsed = time.perf_counter() - demand_started
                bucket_telemetry._record_demand(
                    ready_at_demand=future_done_at_demand,
                    elapsed=elapsed,
                    failed=failed,
                    cancelled=cancelled,
                )
                _report_bucket_demand(
                    costs,
                    pool_id=current_pool_id,
                    epoch=epoch,
                    pool_number=current_pool_number,
                    future_done_at_demand=future_done_at_demand,
                    elapsed=elapsed,
                    failed=failed,
                    cancelled=cancelled,
                )
            if not failed and not cancelled:
                if not future_done_at_demand:
                    _report_bucket_demand_slow(
                        costs,
                        telemetry=bucket_telemetry,
                        pool_id=current_pool_id,
                        epoch=epoch,
                        pool_number=current_pool_number,
                        elapsed=elapsed,
                    )
                # The worker has returned a complete tuple and its exception
                # has been consumed. A consumer may still close the generator
                # while yielding that tuple, in which case ``active`` remains
                # visible until the outer cleanup below.
                yield from records
                active = None
            submit_next()
    finally:
        # Wake a pool currently blocked in a reader wait before asking the
        # executor to join.  The shared CostProducer/CostReader remains owned
        # by the orchestrator and is intentionally not closed here.
        cancel_event.set()
        to_settle: list[Future[tuple[_Record, ...]]] = []
        if active is not None:
            to_settle.append(active)
        to_settle.extend(future for _, _, future in pending)
        for future in to_settle:
            future.cancel()
        # There is one worker per bucket stream, so after the current future
        # has yielded or failed all remaining futures are queued.  Wait for
        # that worker to observe cancellation before returning; otherwise a
        # failed pool can leave a live executor thread that continues polling
        # the producer after the planner has already raised.
        try:
            executor.shutdown(wait=True, cancel_futures=True)
        finally:
            # Consume every sibling outcome explicitly. ``Future.result`` is
            # idempotent for already-consumed futures and prevents an
            # exception from a concurrently started pool from remaining
            # unobserved.  Keep this in a nested ``finally`` so a rare
            # executor shutdown failure cannot skip reference cleanup.
            for settled_future in to_settle:
                try:
                    settled_future.result()
                except BaseException:
                    # The future owns the exception until it is released
                    # below.  Do not mutate it here: when this is the active
                    # demand failure it is the exact ``CostBucketError``
                    # object promised to the caller.  The exception target is
                    # cleared by Python at the end of this ``except`` block,
                    # and the future is dropped below.
                    pass
                settled_future = None
            to_settle.clear()
            pending.clear()
            active = None
            future = None
            records = ()
            # Closing the input iterator gives caller-owned generators a
            # deterministic chance to release their own payloads.  A source
            # may not implement ``close`` or may reject close during teardown;
            # either way, dropping the reference is the important bound.
            try:
                source_close = getattr(source, "close", None)
                if callable(source_close):
                    source_close()
            except BaseException as source_error:
                _sanitize_exception_for_raise(source_error)
                source_error = None
            source_close = None
            source = iter(())
            indexes = ()
            # ``submit_next`` closes over source/pending/executor.  Clearing
            # the function releases those cells when a traceback keeps this
            # generator frame alive after an upstream failure.
            del submit_next
            settled_future = None
            costs = None
            executor = cast(ThreadPoolExecutor, None)
            bucket_telemetry = cast(LengthBucketTelemetry, None)
            cancel_event = cast(Event, None)
            bucket_consumer_id = ""


def _bucket_scope_fields(costs: _Costs) -> dict[str, object]:
    """Return rank-local context for bucket diagnostics without doing I/O."""

    try:
        world_size, rank_id = rank()
    except (TypeError, ValueError, RuntimeError):
        world_size = rank_id = None
    if not isinstance(costs, _CallableCosts):
        return {
            "rank": rank_id,
            "rank_id": rank_id,
            "world_size": world_size,
            "scope_digest": None,
        }
    source = costs.cost_fn
    manifest = getattr(source, "manifest", None)
    source_rank_id = getattr(source, "rank_id", None)
    if source_rank_id is None and manifest is not None:
        source_rank_id = getattr(manifest, "rank", None)
    if source_rank_id is not None:
        rank_id = source_rank_id
    scope = getattr(source, "scope", None)
    if scope is None:
        scope = getattr(source, "_scope", None)
    scope_world_size = getattr(scope, "world_size", None)
    if scope_world_size is not None:
        world_size = scope_world_size
    fields: dict[str, object] = {
        "rank": rank_id,
        "rank_id": rank_id,
        "world_size": world_size,
        "scope_digest": getattr(scope, "digest", None),
    }
    return fields


def _bucket_pool_id(
    costs: _Costs,
    *,
    order: LengthBucketOrder,
    seed: int,
    epoch: int,
    iteration: int,
    stream_number: int,
    consumer_id: str,
    pool_number: int,
) -> str:
    """Build one unique rank-local identity shared by all pool events."""

    scope = _bucket_scope_fields(costs)
    return (
        f"rank={scope.get('rank_id')}/scope={scope.get('scope_digest')}/"
        f"consumer={consumer_id}/"
        f"epoch={epoch}/iteration={iteration}/seed={seed}/"
        f"stream={stream_number}/pool={pool_number}/"
        f"config=v{_LENGTH_BUCKET_CONFIG_VERSION}:size={order.pool_size}:"
        f"shuffle_ties={int(order.shuffle_ties)}:prefetch={order.prefetch_pools}"
    )


def _bucket_warn_after(costs: _Costs) -> float:
    """Return the producer/read-side warning budget for bucket work."""

    if not isinstance(costs, _CallableCosts):
        return 0.0
    source = costs.cost_fn
    producer = getattr(source, "producer", None)
    if producer is None:
        producer = getattr(source, "producer_session", None)
    value = getattr(producer, "warn_after", None)
    if value is None:
        value = getattr(source, "warn_after", None)
    if value is None:
        return 0.0
    try:
        resolved = float(value)
    except (TypeError, ValueError):
        return 0.0
    return resolved if isfinite(resolved) and resolved > 0.0 else 0.0


def _report_bucket_stage_slow(
    costs: _Costs,
    *,
    telemetry: LengthBucketTelemetry | None,
    pool_id: str,
    epoch: int,
    pool_number: int,
    indexes: Sequence[int],
    stage: str,
    elapsed: float,
) -> None:
    """Emit a diagnostic when read-side bucket work exceeds its budget."""

    threshold = _bucket_warn_after(costs)
    if threshold <= 0.0 or elapsed < threshold:
        return
    if telemetry is not None and not telemetry._claim_warning(
        epoch=epoch,
        reason="stage_latency",
        stage=stage,
    ):
        return
    _write_cost_diagnostic(
        write_warning,
        "length bucket stage is slow",
        event="bucket_stage_slow",
        fields={
            "reason": "stage_latency",
            "pool_id": pool_id,
            "epoch": epoch,
            "pool_number": pool_number,
            "stage": stage,
            "elapsed_seconds": elapsed,
            "warn_after_seconds": threshold,
            "execution_scope": "background",
            "blocks_train_loop": False,
            **_bucket_index_fields(indexes),
            **_bucket_scope_fields(costs),
        },
    )


def _report_bucket_demand_slow(
    costs: _Costs,
    *,
    telemetry: LengthBucketTelemetry | None,
    pool_id: str,
    epoch: int,
    pool_number: int,
    elapsed: float,
) -> None:
    """Warn when the foreground planner waits for a bucket future."""

    threshold = _bucket_warn_after(costs)
    if threshold <= 0.0 or elapsed < threshold:
        return
    if telemetry is not None and not telemetry._claim_warning(
        epoch=epoch,
        reason="consumer_visible_wait",
    ):
        return
    _write_cost_diagnostic(
        write_warning,
        "length bucket was not ready when demanded by the planner",
        event="bucket_demand_slow",
        fields={
            "reason": "consumer_visible_wait",
            "pool_id": pool_id,
            "epoch": epoch,
            "pool_number": pool_number,
            "elapsed_seconds": elapsed,
            "warn_after_seconds": threshold,
            "execution_scope": "foreground",
            "blocks_train_loop": True,
            **_bucket_scope_fields(costs),
        },
    )


def _report_bucket_demand(
    costs: _Costs,
    *,
    pool_id: str,
    epoch: int,
    pool_number: int,
    future_done_at_demand: bool,
    elapsed: float,
    failed: bool,
    cancelled: bool,
) -> None:
    """Record the foreground bucket-delivery edge independently of reads."""

    scope = _bucket_scope_fields(costs)
    ready_at_demand = future_done_at_demand and not failed and not cancelled
    blocked_at_demand = not future_done_at_demand and not failed and not cancelled
    status = "cancelled" if cancelled else "error" if failed else "ready"
    _safe_audit_event(
        "bucket_pool_demand_done",
        pool_id=pool_id,
        epoch=epoch,
        pool_number=pool_number,
        future_done_at_demand=future_done_at_demand,
        ready_at_demand=ready_at_demand,
        blocked_at_demand=blocked_at_demand,
        failed_at_demand=failed,
        cancelled_at_demand=cancelled,
        latency_ms=elapsed * 1000.0,
        status=status,
        execution_scope="foreground",
        # Only a successful future that was not ready at the demand boundary
        # proves a foreground planner stall.  A failed or cancelled future can
        # be observed after the caller has already unwound and must not be
        # mislabeled as having blocked the training loop.
        blocks_train_loop=blocked_at_demand,
        rank=scope.get("rank"),
        rank_id=scope.get("rank_id"),
        world_size=scope.get("world_size"),
        scope_digest=scope.get("scope_digest"),
    )


def _raise_bucket_error_clean(bucket_error: CostBucketError) -> NoReturn:
    """Raise a bucket failure without reattaching worker-frame payloads."""

    cause = bucket_error.cause
    _sanitize_exception_for_raise(cause)
    try:
        # ``CostBucketError`` normally has no chain until it leaves this
        # helper.  Set it explicitly so callers retain the historical cause
        # identity while suppressing the ambient ``except`` context.
        bucket_error.__cause__ = cause
        bucket_error.__context__ = None
        bucket_error.__suppress_context__ = True
        bucket_error.__traceback__ = None
    except BaseException:
        pass
    raise bucket_error


def _raise_bucket_validation_error(
    message: str,
    cause: BaseException,
) -> NoReturn:
    """Raise bounded pool-validation failures from a payload-free frame."""

    _sanitize_exception_for_raise(cause)
    raise ValueError(message) from cause


def _sort_length_bucket(
    costs: _Costs,
    indexes: Sequence[int],
    *,
    shuffle_ties: bool,
    seed: int,
    epoch: int,
    pool_number: int,
    pool_id: str,
    cancel_event: Event | None = None,
    telemetry: LengthBucketTelemetry | None = None,
) -> tuple[_Record, ...]:
    seed = _bounded_cost_integer(seed, name="seed")
    epoch = _bounded_cost_integer(epoch, name="epoch")
    pool_number = _bounded_cost_integer(pool_number, name="pool number")
    indexes = tuple(
        _bounded_cost_integer(index, name="cost index")
        for index in _materialize_cost_batch(
            indexes,
            label="length bucket pool indexes",
        )
    )
    if cancel_event is not None and not isinstance(cancel_event, Event):
        raise TypeError("cancel_event must be a threading.Event or None.")
    try:
        _validate_bucket_indexes(indexes)
    except ValueError as error:
        message = (
            "length bucket pool indexes must be unique: "
            f"pool_id={pool_id!r}, "
            f"indexes={_index_group_head(indexes, _MAX_BUCKET_INDEX_PREVIEW)!r}, "
            f"index_count={len(indexes)}"
        )
        indexes = cast(Sequence[int], ())
        _raise_bucket_validation_error(message, error)
    # A bucket is a keyed join over one complete pool.  Reader-backed costs
    # therefore wait once for the whole pool, rather than issuing one wait per
    # index (and, critically, never starting a producer from this executor).
    join_started = time.monotonic()
    join_failure: CostBucketError | None = None
    try:
        if isinstance(costs, _CallableCosts) and costs.reader_supported:
            published = costs.wait_for(indexes, cancel_event=cancel_event)
            records = (
                [_record(costs, index) for index in indexes]
                if published is None
                else [_Record(index=index, cost=published[index]) for index in indexes]
            )
        else:
            records = list(_records(costs, indexes, planning_window=0))
    except CostProducerCancelled:
        # Producer/session cancellation is a lifecycle signal, not a bucket
        # derivation failure. Preserve the typed exception so teardown can
        # distinguish it from a join timeout or malformed pool.
        if telemetry is not None:
            telemetry._record_stage("join", time.monotonic() - join_started)
        raise
    except BaseException as error:
        if telemetry is not None:
            telemetry._record_stage("join", time.monotonic() - join_started)
        scope_fields = _bucket_scope_fields(costs)
        join_failure = CostBucketError(
            pool_id=pool_id,
            epoch=epoch,
            indexes=indexes,
            stage="join",
            cause=error,
            seed=seed,
            rank_id=cast(int | None, scope_fields.get("rank_id")),
            world_size=cast(int | None, scope_fields.get("world_size")),
            scope_digest=cast(str | None, scope_fields.get("scope_digest")),
        )
        _write_cost_diagnostic(
            # ``_write_cost_diagnostic`` swallows logging failures so the
            # original producer/reader exception remains authoritative.
            write_warning,
            "length bucket join failed",
            event="cost_bucket_error",
            fields={
                "pool_id": pool_id,
                "epoch": epoch,
                "seed": seed,
                "pool_number": pool_number,
                "stage": "join",
                "error_type": _bounded_type_name(error),
                "error": _iterable_cost_error_text(error),
                **_bucket_index_fields(indexes),
                **scope_fields,
            },
        )
        published = None
        records = []
        indexes = cast(Sequence[int], ())
        costs = None
        telemetry = None
        scope_fields = {}
    if join_failure is not None:
        # Raise after leaving the ``except`` block.  Raising a fresh wrapper
        # while an exception is still active implicitly stores that exception
        # in ``__context__`` even when ``__suppress_context__`` is true.
        _raise_bucket_error_clean(join_failure)
    join_elapsed = time.monotonic() - join_started
    if telemetry is not None:
        telemetry._record_stage("join", join_elapsed)
    _report_bucket_stage_slow(
        costs,
        telemetry=telemetry,
        pool_id=pool_id,
        epoch=epoch,
        pool_number=pool_number,
        indexes=indexes,
        stage="join",
        elapsed=join_elapsed,
    )
    sort_started = time.monotonic()
    result: tuple[_Record, ...] = ()
    sort_failure: CostBucketError | None = None
    try:
        if shuffle_ties:
            random.Random(f"{seed}:{epoch}:{pool_number}:{indexes[0]}").shuffle(records)
        records.sort(key=lambda record: record.cost, reverse=True)
        result = tuple(records)
    except CostProducerCancelled:
        # Do not turn producer cancellation into a misleading sort failure.
        if telemetry is not None:
            telemetry._record_stage("sort", time.monotonic() - sort_started)
        raise
    except BaseException as error:
        if telemetry is not None:
            telemetry._record_stage("sort", time.monotonic() - sort_started)
        scope_fields = _bucket_scope_fields(costs)
        sort_failure = CostBucketError(
            pool_id=pool_id,
            epoch=epoch,
            indexes=indexes,
            stage="sort",
            cause=error,
            seed=seed,
            rank_id=cast(int | None, scope_fields.get("rank_id")),
            world_size=cast(int | None, scope_fields.get("world_size")),
            scope_digest=cast(str | None, scope_fields.get("scope_digest")),
        )
        _write_cost_diagnostic(
            write_warning,
            "length bucket sort failed",
            event="cost_bucket_error",
            fields={
                "pool_id": pool_id,
                "epoch": epoch,
                "seed": seed,
                "pool_number": pool_number,
                "stage": "sort",
                "error_type": _bounded_type_name(error),
                "error": _iterable_cost_error_text(error),
                **_bucket_index_fields(indexes),
                **scope_fields,
            },
        )
        records = []
        indexes = cast(Sequence[int], ())
        costs = None
        telemetry = None
        scope_fields = {}
    if sort_failure is not None:
        _raise_bucket_error_clean(sort_failure)
    sort_elapsed = time.monotonic() - sort_started
    if telemetry is not None:
        telemetry._record_stage("sort", sort_elapsed)
    _report_bucket_stage_slow(
        costs,
        telemetry=telemetry,
        pool_id=pool_id,
        epoch=epoch,
        pool_number=pool_number,
        indexes=indexes,
        stage="sort",
        elapsed=sort_elapsed,
    )
    return result


class _DataLoader(AuditedDataLoader):
    """Materialize batches planned from index-level sample costs."""

    def __init__(
        self,
        dataset: _BatchDataset,
        *,
        costs: None | Iterable[int] | _CostFn | _CostSource,
        max_batch_memory: int,
        cost_aggregation: CostAggregation = "sum",
        shuffle: bool = False,
        sampler: Sampler[int] | None = None,
        seed: int = 0,
        epoch: int = 0,
        planning_window: int = 256,
        distributed_plan_window: int = 32,
        # Match _BatchSampler's bounded DDP synchronization default.
        distributed_plan_sync: _DistributedPlanSync = "window",
        planner_process_group: object | None = None,
        locality_window: int | None = None,
        max_batch_samples: int | None = None,
        length_bucket: LengthBucketOrder | None = None,
        max_padding_ratio: float = 0.2,
        ordered: bool = False,
        drop_oversized: bool = False,
        drop_distributed_tail: bool = True,
        plan_observer: Callable[[Sequence[int], Sequence[int], int, int], None]
        | None = None,
        length_bucket_telemetry: LengthBucketTelemetry | None = None,
        sampler_identity: str | None = None,
        audit_name: str | None = None,
        audit_sink: AuditSink | None = None,
        batch_report: BatchReporter | None = None,
        wait_recorder: Callable[[object, float], None] | None = None,
        **loader_kwargs: Any,
    ) -> None:
        validate_dataloader_cost_producer_fork(
            num_workers=loader_kwargs.get("num_workers", 0),
            multiprocessing_context=loader_kwargs.get("multiprocessing_context"),
        )
        conflicts = {"batch_sampler", "batch_size", "drop_last"} & loader_kwargs.keys()
        if conflicts:
            names = ", ".join(sorted(conflicts))
            raise ValueError(f"dataloader owns loader kwargs: {names}.")
        if sampler is not None and shuffle:
            raise ValueError("sampler and shuffle define overlapping sample order.")
        effective_audit_name = audit_name or type(dataset).__qualname__
        batch_sampler = _BatchSampler(
            dataset,
            costs=costs,
            max_batch_memory=max_batch_memory,
            cost_aggregation=cost_aggregation,
            sampler=sampler,
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            planning_window=planning_window,
            distributed_plan_window=distributed_plan_window,
            distributed_plan_sync=distributed_plan_sync,
            planner_process_group=planner_process_group,
            locality_window=locality_window,
            max_batch_samples=max_batch_samples,
            length_bucket=length_bucket,
            max_padding_ratio=max_padding_ratio,
            ordered=ordered,
            drop_oversized=drop_oversized,
            drop_distributed_tail=drop_distributed_tail,
            plan_observer=plan_observer,
            length_bucket_telemetry=length_bucket_telemetry,
            sampler_identity=sampler_identity,
            audit_name=effective_audit_name,
            audit_sink=audit_sink,
        )
        self._batch_sampler = batch_sampler
        self.audit_name = effective_audit_name
        self.audit_sink = audit_sink
        super().__init__(
            dataset=cast(Dataset[Any], dataset),
            batch_sampler=batch_sampler,
            audit_name=effective_audit_name,
            audit_sink=audit_sink,
            batch_report=batch_report,
            wait_recorder=wait_recorder,
            **loader_kwargs,
        )

    def __len__(self) -> int:
        raise TypeError("dataloader batch count is unavailable before planning.")

    def set_epoch(self, epoch: int) -> None:
        """Advance the underlying distributed sampler before the next iteration."""
        self._batch_sampler.set_epoch(epoch)

    def length_bucket_status(self) -> LengthBucketStatus | None:
        """Return rank-local foreground bucket wait counters, if enabled."""

        return self._batch_sampler.length_bucket_status()

    def close(self) -> None:
        """Release planner-owned resources without touching DataLoader workers."""

        self._batch_sampler.close()


def _plans(
    records: Iterable[_Record],
    *,
    max_batch_memory: int,
    cost_aggregation: CostAggregation = "sum",
    planning_window: int,
    max_batch_samples: int | None,
    max_padding_ratio: float = 0.2,
    ordered: bool = False,
    drop_oversized: bool = False,
) -> Iterator[_Plan]:
    # This helper is private but directly callable by integrations.  Validate
    # the budget here as well as in ``_BatchSampler`` so subtraction/division
    # below cannot carry an unbounded caller-supplied integer.
    max_batch_memory = _positive_int("max_batch_memory", max_batch_memory)
    planning_window = _bounded_positive_int("planning_window", planning_window)
    if max_batch_samples is not None:
        max_batch_samples = _bounded_positive_int(
            "max_batch_samples",
            max_batch_samples,
        )
    if not isinstance(ordered, bool):
        raise TypeError("ordered must be a bool.")
    if not isinstance(drop_oversized, bool):
        raise TypeError("drop_oversized must be a bool.")
    source = iter(records)
    pending: list[_PendingRecord] = []
    next_arrival = 0
    source_exhausted = False
    window = 1 if max_batch_samples == 1 else planning_window
    try:
        while True:
            while len(pending) < window and not source_exhausted:
                try:
                    record = next(source)
                except StopIteration:
                    source_exhausted = True
                    break
                # ``_plans`` is also exercised as a private standalone helper in
                # downstream code/tests, so do not assume every caller came
                # through ``_sample_cost``.  Normalize before the first budget
                # comparison or prefix-sum operation; this also prevents an
                # oversized integer from being interpolated into an error string.
                record = _Record(
                    index=_bounded_cost_integer(record.index, name="cost index"),
                    cost=_bounded_cost_integer(record.cost, name="sample cost"),
                )
                pending.append(_PendingRecord(arrival=next_arrival, record=record))
                next_arrival += 1
            if not pending:
                return
            oldest = min(pending, key=lambda item: item.arrival)
            if oldest.record.cost > max_batch_memory:
                if drop_oversized:
                    warnings.warn(
                        "Dropped oversized sample: "
                        f"index={oldest.record.index} memory={oldest.record.cost} "
                        f"budget={max_batch_memory}.",
                        RuntimeWarning,
                        stacklevel=3,
                    )
                    pending = [
                        item for item in pending if item.arrival != oldest.arrival
                    ]
                    continue
                raise ValueError(
                    "A sample exceeds max_batch_memory: "
                    f"index={oldest.record.index} memory={oldest.record.cost} "
                    f"budget={max_batch_memory}."
                )
            if ordered:
                # Contiguous arrival-order prefix: maximize effective cost under
                # budget. Materializers use this for dense prefix progress.
                candidate = _select_ordered_prefix(
                    pending,
                    max_batch_memory=max_batch_memory,
                    cost_aggregation=cost_aggregation,
                    max_batch_samples=max_batch_samples,
                    max_padding_ratio=max_padding_ratio,
                )
            else:
                # Free packing over the whole window; early samples may wait.
                candidate = _select_candidate(
                    pending,
                    max_batch_memory=max_batch_memory,
                    cost_aggregation=cost_aggregation,
                    max_batch_samples=max_batch_samples,
                    max_padding_ratio=max_padding_ratio,
                )
            selected_arrivals = {item.arrival for item in candidate.records}
            pending = [
                item for item in pending if item.arrival not in selected_arrivals
            ]
            selected = tuple(
                item.record
                for item in sorted(candidate.records, key=lambda item: item.arrival)
            )
            yield _Plan(records=selected, cost=candidate.cost)
    finally:
        # ``_plans`` is also used directly by integrations.  Close a caller
        # generator when the plan stream is cancelled/closed before exhaustion;
        # otherwise its suspended frame can retain the dataset/cost graph until
        # cyclic GC.  Cleanup is diagnostic-only and never replaces a planning
        # exception.
        close_error = _close_iterable_cost_source(source)
        if close_error is not None:
            _write_iterable_cost_diagnostic(
                write_warning,
                "cost plan source iterator could not be closed cleanly",
                event="cost_plan_iterator_release_error",
                fields={
                    "retention_bounded": True,
                    "memory_retention_bounded": True,
                    "disk_retention_bounded": True,
                    "error_type": _bounded_type_name(close_error),
                    "error": _iterable_cost_error_text(close_error),
                    "process_max_rss_bytes": _iterable_cost_rss(),
                },
            )
        close_error = None
        pending.clear()
        source = iter(())
        records = ()


def _select_ordered_prefix(
    pending: Sequence[_PendingRecord],
    *,
    max_batch_memory: int,
    cost_aggregation: CostAggregation,
    max_batch_samples: int | None,
    max_padding_ratio: float,
) -> _Candidate:
    """Pick a contiguous arrival-order prefix that maximizes effective cost."""

    ordered_pending = sorted(pending, key=lambda item: item.arrival)
    best_threshold: _Candidate | None = None
    best_fallback: _Candidate | None = None
    singleton: _Candidate | None = None
    total_cost = 0
    max_cost = 0
    for stop, item in enumerate(ordered_pending):
        count = stop + 1
        if max_batch_samples is not None and count > max_batch_samples:
            break
        total_cost += item.record.cost
        max_cost = max(max_cost, item.record.cost)
        memory = total_cost if cost_aggregation == "sum" else max_cost * count
        if memory > max_batch_memory:
            break
        padding_ratio = _padding_ratio(total_cost, max_cost, count)
        candidate = _Candidate(
            records=tuple(ordered_pending[:count]),
            cost=total_cost,
            padding_ratio=padding_ratio,
            arrival=ordered_pending[0].arrival,
        )
        if count == 1:
            singleton = candidate
            continue
        if padding_ratio <= max_padding_ratio:
            if best_threshold is None or (
                candidate.cost,
                -candidate.padding_ratio,
            ) > (
                best_threshold.cost,
                -best_threshold.padding_ratio,
            ):
                best_threshold = candidate
        elif best_fallback is None or (
            -candidate.padding_ratio,
            candidate.cost,
        ) > (
            -best_fallback.padding_ratio,
            best_fallback.cost,
        ):
            best_fallback = candidate
    if best_threshold is not None:
        return best_threshold
    if best_fallback is not None:
        return best_fallback
    if singleton is not None:
        return singleton
    oldest = ordered_pending[0]
    raise ValueError(
        "A sample exceeds max_batch_memory: "
        f"index={oldest.record.index} memory={oldest.record.cost} "
        f"budget={max_batch_memory}."
    )


def _select_candidate(
    pending: Sequence[_PendingRecord],
    *,
    max_batch_memory: int,
    cost_aggregation: CostAggregation,
    max_batch_samples: int | None,
    max_padding_ratio: float,
) -> _Candidate:
    sorted_pending = sorted(
        pending,
        key=lambda item: (item.record.cost, item.arrival),
    )
    prefix_costs = [0]
    for item in sorted_pending:
        prefix_costs.append(prefix_costs[-1] + item.record.cost)

    tree_size = 1 << (len(sorted_pending) - 1).bit_length()
    arrival_sentinel = max(item.arrival for item in sorted_pending) + 1
    arrival_tree = [arrival_sentinel] * (tree_size * 2)
    for offset, item in enumerate(sorted_pending):
        arrival_tree[tree_size + offset] = item.arrival
    for offset in range(tree_size - 1, 0, -1):
        arrival_tree[offset] = min(
            arrival_tree[offset * 2], arrival_tree[offset * 2 + 1]
        )

    def minimum_arrival(start: int, stop: int) -> int:
        left = tree_size + start
        right = tree_size + stop + 1
        result = arrival_sentinel
        while left < right:
            if left & 1:
                result = min(result, arrival_tree[left])
                left += 1
            if right & 1:
                right -= 1
                result = min(result, arrival_tree[right])
            left //= 2
            right //= 2
        return result

    def first_start_with_padding_at_most(
        start: int,
        stop: int,
        maximum: float,
    ) -> int:
        left = start
        right = stop - 1
        while left < right:
            middle = (left + right) // 2
            count = stop - middle + 1
            cost = prefix_costs[stop + 1] - prefix_costs[middle]
            if (
                _padding_ratio(
                    cost,
                    sorted_pending[stop].record.cost,
                    count,
                )
                <= maximum
            ):
                right = middle
            else:
                left = middle + 1
        return left

    def candidate_range(start: int, stop: int) -> _CandidateRange:
        total_cost = prefix_costs[stop + 1] - prefix_costs[start]
        count = stop - start + 1
        max_cost = sorted_pending[stop].record.cost
        return _CandidateRange(
            start=start,
            stop=stop,
            cost=total_cost,
            padding_ratio=_padding_ratio(
                total_cost,
                max_cost,
                count,
            ),
            arrival=minimum_arrival(start, stop),
        )

    best_threshold: _CandidateRange | None = None
    feasible_ranges: list[tuple[int, int, float]] = []
    if max_batch_samples is None or max_batch_samples >= 2:
        for stop in range(1, len(sorted_pending)):
            # For a fixed maximum cost, both budget feasibility and padding
            # improve monotonically as the range start moves right.
            if cost_aggregation == "sum":
                start = bisect_left(
                    prefix_costs,
                    prefix_costs[stop + 1] - max_batch_memory,
                    0,
                    stop,
                )
            else:
                max_count = max_batch_memory // sorted_pending[stop].record.cost
                start = max(0, stop - max_count + 1)
            if max_batch_samples is not None:
                start = max(start, stop - max_batch_samples + 1)
            if start >= stop:
                continue

            pair_start = stop - 1
            pair_cost = prefix_costs[stop + 1] - prefix_costs[pair_start]
            pair_padding = _padding_ratio(
                pair_cost,
                sorted_pending[stop].record.cost,
                2,
            )
            feasible_ranges.append((start, stop, pair_padding))
            if pair_padding > max_padding_ratio:
                continue
            threshold_start = first_start_with_padding_at_most(
                start,
                stop,
                max_padding_ratio,
            )
            threshold = candidate_range(threshold_start, stop)
            if best_threshold is None or (
                threshold.cost,
                -threshold.padding_ratio,
                -threshold.arrival,
                -threshold.start,
                -threshold.stop,
            ) > (
                best_threshold.cost,
                -best_threshold.padding_ratio,
                -best_threshold.arrival,
                -best_threshold.start,
                -best_threshold.stop,
            ):
                best_threshold = threshold

    best_fallback: _CandidateRange | None = None
    if best_threshold is None:
        for start, stop, pair_padding in feasible_ranges:
            # Preserve the largest cost on a rounded minimum-padding plateau.
            fallback = candidate_range(
                first_start_with_padding_at_most(
                    start,
                    stop,
                    pair_padding,
                ),
                stop,
            )
            if best_fallback is None or (
                -fallback.padding_ratio,
                fallback.cost,
                -fallback.arrival,
                -fallback.start,
                -fallback.stop,
            ) > (
                -best_fallback.padding_ratio,
                best_fallback.cost,
                -best_fallback.arrival,
                -best_fallback.start,
                -best_fallback.stop,
            ):
                best_fallback = fallback

    selected = best_threshold if best_threshold is not None else best_fallback
    if selected is not None:
        return _Candidate(
            records=tuple(sorted_pending[selected.start : selected.stop + 1]),
            cost=selected.cost,
            padding_ratio=selected.padding_ratio,
            arrival=selected.arrival,
        )

    single = max(
        (item for item in sorted_pending if item.record.cost <= max_batch_memory),
        key=lambda item: (item.record.cost, -item.arrival),
        default=None,
    )
    if single is not None:
        return _single_candidate(single)
    oldest = min(pending, key=lambda item: item.arrival)
    raise ValueError(
        "A sample exceeds max_batch_memory: "
        f"index={oldest.record.index} memory={oldest.record.cost} "
        f"budget={max_batch_memory}."
    )


def _locality_index_groups(
    indexes: Iterable[int],
    locality_window: int | None,
) -> Iterator[Iterable[int]]:
    if locality_window is None:
        yield indexes
        return
    locality_window = _bounded_positive_int("locality_window", locality_window)
    batch: list[int] = []
    for index in indexes:
        batch.append(index)
        if len(batch) == locality_window:
            yield tuple(batch)
            batch = []
    if batch:
        yield tuple(batch)


def _padded_plan_cost(plan: _Plan) -> int:
    count = _bounded_cost_integer(len(plan.records), name="batch count")
    max_cost = max(
        _bounded_cost_integer(record.cost, name="sample cost")
        for record in plan.records
    )
    return count * max_cost


def _rebatch_plans_for_equal_steps(
    plans: Sequence[_Plan],
    target_count: int,
) -> tuple[_Plan, ...]:
    """Split rank-local plans without changing their sample coverage.

    Splitting is safe for both supported cost aggregations: every output plan
    is a subset of one already accepted input plan, so neither the padded nor
    summed memory bound can increase.  The planner never duplicates records or
    moves them across rank ownership.
    """

    target_count = _bounded_positive_int("target plan count", target_count)
    source = tuple(plans)
    if target_count < len(source):
        raise RuntimeError(
            "dataloader tail rebatch cannot merge plans above the memory bound: "
            f"local_count={len(source)} target_count={target_count}."
        )
    if not source:
        raise RuntimeError(
            "dataloader cannot preserve an uneven distributed tail because this "
            "rank has no samples to split. Use larger chunks, fewer ranks, or an "
            "orchestrator with explicit uneven-input support."
        )
    record_counts = [len(plan.records) for plan in source]
    capacity = sum(record_counts)
    if target_count > capacity:
        raise RuntimeError(
            "dataloader cannot preserve an uneven distributed tail within the "
            "configured batch bound: "
            f"local_plans={len(source)} local_samples={capacity} "
            f"required_plans={target_count}. Use larger chunks, fewer ranks, or "
            "an orchestrator with explicit uneven-input support."
        )
    part_counts = [1] * len(source)
    remaining = target_count - len(source)
    while remaining:
        candidates = (
            index
            for index, (parts, records) in enumerate(
                zip(part_counts, record_counts, strict=True)
            )
            if parts < records
        )
        selected = max(
            candidates,
            key=lambda index: (
                (record_counts[index] + part_counts[index] - 1)
                // part_counts[index],
                source[index].cost // part_counts[index],
                -index,
            ),
            default=None,
        )
        if selected is None:
            raise RuntimeError(
                "dataloader tail rebatch exhausted its local split capacity."
            )
        part_counts[selected] += 1
        remaining -= 1

    output: list[_Plan] = []
    for plan, parts in zip(source, part_counts, strict=True):
        width, larger = divmod(len(plan.records), parts)
        start = 0
        for part in range(parts):
            stop = start + width + (1 if part < larger else 0)
            records = plan.records[start:stop]
            if not records:
                raise RuntimeError("dataloader tail rebatch produced an empty plan.")
            output.append(
                _Plan(
                    records=records,
                    cost=sum(record.cost for record in records),
                )
            )
            start = stop
    if len(output) != target_count:
        raise RuntimeError(
            "dataloader tail rebatch produced an inconsistent plan count: "
            f"expected={target_count} actual={len(output)}."
        )
    return tuple(output)


def _padding_ratio(cost: int, max_cost: int, count: int) -> float:
    cost = _bounded_cost_integer(cost, name="batch cost")
    max_cost = _bounded_cost_integer(max_cost, name="sample cost")
    count = _bounded_cost_integer(count, name="batch count", require_non_negative=True)
    padded = max_cost * count
    return 0.0 if padded == 0 else (padded - cost) / padded


def _single_candidate(record: _PendingRecord) -> _Candidate:
    return _Candidate(
        records=(record,),
        cost=record.record.cost,
        padding_ratio=0.0,
        arrival=record.arrival,
    )


def _int(name: str, value: int) -> int:
    # All planner integers eventually participate in identity strings,
    # arithmetic, or bounded container sizes.  Use the shared cost guard so a
    # caller-supplied seed/epoch/budget cannot carry an unbounded bigint into
    # one of those paths.
    return _bounded_cost_integer(value, name=name)


def _non_negative_int(name: str, value: int) -> int:
    resolved = _int(name, value)
    if resolved < 0:
        raise ValueError(f"{name} must be non-negative.")
    return resolved


def _positive_int(name: str, value: int) -> int:
    resolved = _int(name, value)
    if resolved <= 0:
        raise ValueError(f"{name} must be positive.")
    return resolved


def _bounded_non_negative_int(
    name: str,
    value: int,
    *,
    maximum: int = _MAX_COST_CONFIG_ENTRIES,
) -> int:
    """Validate an optional planner count, including its upper bound."""

    resolved = _non_negative_int(name, value)
    if resolved > maximum:
        _write_iterable_cost_diagnostic(
            write_warning,
            f"{name} exceeds the bounded configuration limit",
            event="cost_config_limit_rejected",
            fields={
                "field": name,
                "config_limit": maximum,
                "observed_value": resolved,
                "retention_bounded": True,
                "disk_retention_bounded": True,
                "memory_retention_bounded": True,
                "process_max_rss_bytes": _iterable_cost_rss(),
            },
        )
        raise ValueError(
            f"{name} must not exceed {maximum} to keep cost buffers bounded."
        )
    return resolved


def _distributed_plan_sync(value: object) -> _DistributedPlanSync:
    if not isinstance(value, str):
        raise TypeError("distributed_plan_sync must be a string.")
    if value == "epoch":
        return "epoch"
    if value == "window":
        return "window"
    raise ValueError("distributed_plan_sync must be 'epoch' or 'window'.")


def _costs(
    costs: None | Iterable[int] | _CostFn | _CostSource,
    *,
    dataset: _BatchDataset,
    sample_count: int,
) -> _Costs:
    if isinstance(costs, bool) or isinstance(costs, int):
        raise TypeError("costs must be None, an iterable of integers, or a callable.")
    if costs is None:
        return None
    if isinstance(costs, CostSpec) and costs.domain == "sample":
        raise TypeError(
            "sample-domain CostSpec is producer-only; pass a CostReader or "
            "row-domain CostSpec to the DataLoader"
        )
    if _is_reader_cost_source(costs):
        return _CallableCosts(
            dataset,
            cast(_CostFn | _CostSource, costs),
        )
    if _is_indexed_cost_source(costs):
        raise TypeError(
            "cost_for-only sources are producer-capable and cannot run in the "
            "DataLoader planner; pass a read-only CostReader exposing get(index)"
        )
    if callable(costs):
        warnings.warn(
            "callable costs execute synchronously in the DataLoader planner; "
            "run anydataset-cost-producer separately and use a detached "
            "CostReader for continuous asynchronous whole-shard production",
            RuntimeWarning,
            stacklevel=3,
        )
        return _CallableCosts(
            dataset,
            cast(_CostFn | _CostSource, costs),
        )
    if isinstance(costs, (str, bytes, bytearray)) or not isinstance(costs, Iterable):
        raise TypeError("costs must be None, an iterable of integers, or a callable.")
    if isinstance(costs, Sequence):
        if len(costs) != sample_count:
            raise ValueError("costs and dataset must have equal length.")
        return costs
    # A one-pass iterable used to be eagerly converted to ``tuple`` here,
    # blocking loader construction on every cost row.  Keep it as a lazy,
    # disk-backed sequence; values are consumed only when the planner requests
    # the corresponding prefix index.
    return _IterableCosts(costs, sample_count)


def _index_group_head(indexes: Sequence[int], limit: int = 8) -> tuple[int, ...]:
    return tuple(islice(iter(indexes), limit))


def _bucket_index_fields(indexes: Sequence[int]) -> dict[str, object]:
    """Return bounded index diagnostics for one explicit bucket pool."""

    count = len(indexes)
    preview = tuple(islice(iter(indexes), _MAX_BUCKET_INDEX_PREVIEW))
    return {
        # Preserve the historical key for small pools; large pools receive a
        # bounded tuple rather than copying the complete pool into telemetry.
        "indexes": preview,
        "index_count": count,
        "indexes_truncated": count > len(preview),
    }


def _validate_bucket_indexes(indexes: Sequence[int]) -> None:
    """Reject duplicate indexes with one pool-bounded membership set."""

    try:
        count = len(indexes)
    except (TypeError, OverflowError) as error:
        raise ValueError(
            "length bucket pool indexes must have a bounded length."
        ) from error
    if count > _MAX_COST_BATCH_ENTRIES:
        raise ValueError(
            "length bucket pool indexes exceed the bounded materialization limit "
            f"of {_MAX_COST_BATCH_ENTRIES} entries."
        )
    if len(set(indexes)) != count:
        preview = _index_group_head(indexes, _MAX_BUCKET_INDEX_PREVIEW)
        raise ValueError(
            "length bucket pool indexes must be unique: "
            f"indexes={preview!r}, index_count={count}, "
            f"indexes_truncated={count > len(preview)}"
        )


def _record(costs: _Costs, index: int) -> _Record:
    resolved = _bounded_cost_integer(index, name="cost index")
    return _Record(index=resolved, cost=_sample_cost(costs, resolved))


def _sample_cost(costs: _Costs, index: int) -> int:
    cost = (
        1 if costs is None else _bounded_cost_integer(costs[index], name="sample cost")
    )
    if cost <= 0:
        raise ValueError(f"sample cost must be a positive integer: index={index}.")
    return cost
