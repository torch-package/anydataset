# Persistent Cost Sources

CostContext names one immutable cost universe. It should include a stable
dataset revision and an explicit cost-function version. CostManifest stores
rows by stable sample id, and ManifestCostSource exposes those rows to the
existing lazy LoadingPlan without changing batch-budget semantics.

Ranks write independent costs.rank-N.jsonl shards under one manifest
directory. A rank-local producer receives the planner's actual rank-local
index order, and only a bounded suffix after the current planning window is
submitted. The blocking `cost_for()` path still computes a miss synchronously
and writes it before returning, so a full queue or a stopped producer cannot
change the planned cost. This is important for shuffled datasets: prefetching
index+1 from each lookup would create overlapping windows and overproduce
metadata. Changing the context signature requires a new manifest namespace and
is rejected when opening an existing directory.

The source and cost roots are separate deployment concerns. `anydataset_home()`
continues to own source, store, filter, and runtime caches. `anydataset_cost_home()`
uses `ANYDATASET_COST_HOME` when set and otherwise resolves to
`<ANYDATASET_HOME>/cache/costs`. Every DDP rank must receive the same override
when sharing a manifest; a rank-local NVMe override is an intentional isolated
cache and will recompute missing rows independently.

The JSONL shards and `claims.jsonl` are append-only recovery logs.
`costs.index.sqlite3` is a persistent random-access index over those logs. It
stores costs, active claims, and durable byte cursors with file fingerprints.
Reopening a stable manifest uses that index for point lookups and does not
parse either historical log. An older manifest directory without the SQLite
sidecar must be opened with `allow_scan=True` in an explicit migration or
maintenance process; the default constructor fails fast instead of replaying
every historical row on a foreground request. Later opens reuse the index.
Appends import only the suffix after the durable cursor. Replacing or
truncating a cost shard invalidates that shard's rows and rebuilds only that
shard from offset zero.

Metadata creation/validation and `put()` take an OS-level `flock` on
`.costs.lock`, so separate processes may safely use independent
`CostManifest` instances for the same directory and context. Stable indexed
lookups do not acquire that process lock. When a shard fingerprint changes,
the reader briefly takes the lock to import its new complete rows and advance
the SQLite cursor atomically; an incomplete EOF row remains pending for the
next refresh. Cost calculation still runs outside the lock. The manifest
object itself is not a process-shared handle; for a process-backed producer,
construct the manifest inside the worker (or pass only its path, context, and
rank).

`ManifestCostSource` also coordinates misses across processes. It records a
short-lived ownership claim in `claims.jsonl` under the same `.costs.lock`, then
runs `cost_fn` after releasing the lock and publishes the cost with the claim's
random token. A foreground `cost_for()` computes an exact fallback outside the
manifest lock when an active owner is present; it does not silently skip a
planner index. The `compute_if_missing(index, row)` entry point follows the
same policy. Background workers that can move on to independent work should
instead call `try_compute_if_missing(index, row)`: it returns
`None` immediately when another process owns an active claim, so the worker can
continue with the next sample. It also returns `None` if the worker loses its
lease before durable publication; cached, newly published, and concurrently
published costs are returned as integers. Cost-function, validation, and I/O
failures still propagate after the worker releases any claim it owns.

Foreground callers default to `busy_policy="compute"`, so they never wait behind
an asynchronous warm. On an active claim or a bounded lock/index contention,
`cost_for()` computes the exact row outside the manifest lock and returns it
immediately; the background owner may still publish the durable value later.
This can duplicate a cost calculation, but it prevents a single slow producer
from holding every DDP rank outside the window collective. Set
`busy_policy="wait"` only for callers that require single-flight computation
and explicitly accept the wait. Manifest lock and SQLite busy waits
are bounded by `CostManifest(lock_wait_timeout=...)` (one second by default).

A crashed or overdue owner can be replaced after `claim_timeout` seconds, and a
late owner cannot publish over the replacement because its token is no longer
current. `wait_timeout` bounds foreground waiting (`None` waits through the
lease), and `poll_interval` controls the lock-free polling interval. Prefetch
submission filters currently cached or actively claimed samples as a
best-effort queue optimization. It scans the supplied candidates until it fills
`prefetch_window` accepted submissions or exhausts the iterator, allowing busy
samples to be replaced by later independent work. The worker still claims each
sample atomically when it calls `try_compute_if_missing(index, row)`. Claim,
release, and publication transitions reuse `.costs.lock`; the nonblocking path
does not require a second lock or hold the lock while computing a cost.

When `rank` is omitted, the shard number is resolved once at construction: an
initialized `torch.distributed` process group is preferred, then `RANK`, and
finally `0` for single-process use. The resolved rank is stored on the
manifest, so workers using that manifest keep the main process's target shard;
distributed callers must still pass the resolved rank when a child reconstructs
a new manifest after changing its process environment.

The locking and incomplete-tail guarantees apply to writes through
`CostManifest`. Directly editing or appending to the JSONL files bypasses the
manifest lock and is unsupported; a complete malformed newline-terminated row
still raises `ValueError` by design.

`CostManifest.refresh()` persists a byte cursor for each shard and streams only
the newly appended suffix. It parses newline-terminated rows and retries an
incomplete trailing row on the next refresh, so a growing manifest does not
require rescanning its historical rows.
