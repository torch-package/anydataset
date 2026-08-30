# Persistent Cost Sources

CostContext names one immutable cost universe. It should include a stable
dataset revision and an explicit cost-function version. CostManifest stores
rows by stable sample id, and ManifestCostSource exposes those rows to the
existing lazy LoadingPlan without changing batch-budget semantics.

Ranks write independent costs.rank-N.jsonl shards under one manifest
directory. A rank-local producer receives the planner's actual rank-local
index order, and only a bounded suffix after the current planning window is
submitted. `cost_for()` is synchronous in its return value, but with the
default `busy_policy="compute"` it never waits behind a producer or performs
an unbounded manifest refresh: an uncontended caller claims, computes, and
persists the row, while a caller that encounters a busy owner or bounded
lock/index contention computes the exact value directly and lets the owner
persist it later. A full queue or a stopped producer therefore cannot change
the planned cost. This is important for shuffled datasets: prefetching index+1
from each lookup would create overlapping windows and overproduce metadata.
Changing the context signature requires a new manifest namespace and is
rejected when opening an existing directory.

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
every historical row on a foreground request. If the sidecar exists but a
writer has an unindexed suffix, normal opens still succeed and leave that
suffix for a later maintenance refresh; foreground misses may recompute the
exact value. Later opens reuse the index. Appends import only the suffix after
the durable cursor. Replacing or
truncating a cost shard invalidates that shard's rows and rebuilds only that
shard from offset zero.

Metadata and SQLite schema creation takes an OS-level `flock` on
`.manifest.lock`. A constructor first validates an already committed schema
without taking that lock. When the schema is missing, concurrent openers poll
for the initializer's committed schema and nonblocking contenders can take over
if the initializer exits. The whole wait remains bounded by the configured
`lock_wait_timeout`; ready manifests do not queue every rank through the setup
lock.
Each shard append or refresh uses the lock for that shard
(`.costs.rank-N.lock`), while the shared claim log uses `.claims.lock`; this
lets different ranks write and refresh different shards concurrently. A reader
may refresh more than its own shard, but it takes the corresponding shard lock
for each one. Stable indexed lookups do not acquire a process lock when their
cursors are current. SQLite transactions remain short and use its own bounded
busy timeout. Cost calculation always runs outside all manifest locks. The
manifest object itself is not a process-shared handle; for a process-backed
producer, construct the manifest inside the worker (or pass only its path,
context, and rank).

`ManifestCostSource` also coordinates misses across processes. It records a
short-lived ownership claim in `claims.jsonl` under `.claims.lock`, then
runs `cost_fn` after releasing the lock and publishes the cost with the claim's
random token. A foreground `cost_for()` computes an exact fallback outside the
manifest lock when an active owner is present; it does not silently skip a
planner index. The `compute_if_missing(index, row)` entry point follows the
same policy. Background workers that can move on to independent work should
instead call `try_compute_if_missing(index, row)`: it returns
`None` immediately when another process owns an active claim, so the worker can
continue with the next sample. It also returns `None` on bounded
local/file/SQLite contention or if the worker loses its lease before durable
publication; cached, newly published, and concurrently published costs are
returned as integers. Cost-function, validation, and non-contention I/O failures
still propagate after the worker releases any claim it owns.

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
sample atomically when it calls `try_compute_if_missing(index, row)`. Claim and
release transitions use `.claims.lock`; publication takes the rank-local shard
and claims locks for the short ownership/append transition, then releases the
claim. The nonblocking path does not hold any lock while computing a cost.

`ManifestCostSource.fallback_stats` exposes cumulative direct-fallback
observations (`count`, `total_seconds`, and `average_seconds`) plus the
`active_claims`, `lock_contention`, and `lost_claims` categories. These
categories are reasons for bypassing a wait, not a proof that every fallback
duplicated another completed calculation: lock contention can occur before an
owner is visible, and a direct value is not necessarily persisted. The source
emits an INFO summary through the standard Python logger on the first fallback
and every 32nd fallback, so callers must configure logging for that record to
appear in a production log. The summary exposes the same cumulative counters
without emitting one record per sample.

The split-lock layout is a single protocol for one manifest. Do not run a
writer using the legacy `.costs.lock` protocol concurrently with a writer using
`.manifest.lock`/`.claims.lock`/`.costs.rank-N.lock`: the protocols do not
mutually exclude one another and can leave JSONL and SQLite state inconsistent.
An old manifest may be read or migrated while no writer is active; complete the
migration before mixing versions, and give all DDP ranks and producers the same
protocol and manifest root.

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
