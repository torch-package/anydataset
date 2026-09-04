# Persistent Cost Sources

CostContext names one immutable cost universe. It should include a stable
dataset revision and an explicit cost-function version. CostManifest stores
rows by stable sample id, and ManifestCostSource exposes those rows to the
existing lazy LoadingPlan without changing batch-budget semantics.

Ranks write independent `costs.rank-N.jsonl` shards under one manifest
directory. When a `ManifestCostSource` is bound to a loader, the loader starts
an automatic producer backed by a bounded in-memory work queue. The producer
claims, computes, and publishes missing rows; the planner-facing `cost_for()`
is consumer-only and performs random-access manifest lookups. A miss waits for
the producer's durable publication within `wait_timeout`; it never runs
`cost_fn` in the planner thread. A stopped producer, an exhausted timeout, or
persistent manifest/index contention is therefore visible as an explicit
error. Changing the context signature requires a new manifest namespace and is
rejected when opening an existing directory.

Cost state has three distinct lifetimes:

- The `CostManifest` directory is persistent and reusable across loaders,
  epochs, and training runs. `anydataset_cost_home()` uses
  `ANYDATASET_COST_HOME` when set and otherwise resolves to
  `<ANYDATASET_HOME>/cache/costs`.
- The loader-bound producer queue is bounded, process-local intermediate state.
  It is not written into the manifest, is discarded when its source is closed,
  when the producer goes idle, or when the process exits, and need not remain
  available after training. Published cost rows remain available because they
  live in the manifest.
- Producer waits, timeouts, warmup decisions, and elapsed wait time are written
  to the persistent run logs under
  `<ANYDATASET_HOME>/logs/<timestamp>-<pid>/`, independently of both the
  manifest and the in-memory queue.

Every DDP rank sharing a manifest must receive the same cost-root override. A
rank-local NVMe override is an intentional isolated manifest and recomputes
missing rows independently.

The JSONL shards and `claims.jsonl` are append-only recovery logs.
`costs.index.sqlite3` is a persistent random-access index over those logs. It
stores costs, active claims, and durable byte cursors with file fingerprints.
The manifest metadata, index, logs, and coordination locks use their requested
creation modes and remain subject to the process `umask`; atomic replacement
does not change this policy.
Reopening a stable manifest uses that index for point lookups and does not
parse either historical log. An older manifest directory without the SQLite
sidecar must be opened with `allow_scan=True` in an explicit migration or
maintenance process; the default constructor fails fast instead of replaying
every historical row on a foreground request. If the sidecar exists but a
writer has an unindexed suffix, normal opens still succeed and leave that
suffix for a later maintenance refresh; a consumer miss waits for indexed
publication and eventually times out instead of recomputing the value. Later
opens reuse the index. Appends import only the suffix after the durable cursor.
Replacing or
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

`ManifestCostSource` coordinates producer misses across processes. A producer
records a short-lived ownership claim in `claims.jsonl` under `.claims.lock`,
runs `cost_fn` after releasing the lock, and publishes the cost with the
claim's random token. `compute_if_missing(index, row)` is the synchronous
producer entrance. Producers that can move on to independent work use
`try_compute_if_missing(index, row)`: it returns `None` immediately when
another process owns an active claim, on bounded local/file/SQLite contention,
or when the caller loses its lease before publication. Cached, newly
published, and concurrently published costs are returned as integers.
Cost-function, validation, and non-contention I/O failures propagate after the
producer releases any claim it owns.

Within one process, claim and publication transitions for the same manifest
path are serialized through a short-lived durable-write gate. This gate does
not cover `cost_fn`: independent samples may still calculate concurrently. If
the built-in FIFO producer has several ready entries, it appends their cost
rows and release events in one short shard/claims transaction. If publication
meets bounded file/SQLite contention, a blocking producer retries the same
claims and computed values instead of releasing them and running the expensive
cost function a second time. The gate is process-local; the manifest file locks
and SQLite transaction remain the cross-process protocol.

`cost_for(index, row)` never claims a miss and never invokes `cost_fn`. It polls
the persistent point index without holding a manifest lock between probes, and
`wait_timeout` bounds the complete consumer wait. Successful waits and timeout
failures record elapsed wait time in the persistent run log. Manifest lock and
SQLite busy waits remain separately bounded by
`CostManifest(lock_wait_timeout=...)`.

If shuffle was requested while the manifest is incomplete, a loader-bound
source emits a warning and runs that epoch as an ordered, non-shuffled warmup:
effective `shuffle=False` and `ordered=True`. The automatic producer advances
in stable dataset-index order while the consumer waits only when it catches up.
Across `W` ranks, this path assigns rank `r` the contiguous interval
`[r * ceil(N / W), min((r + 1) * ceil(N / W), N))`, so planning, prefetch, and
warm cost reads share the same rank-local order. Shuffled epochs retain the
group-local stride assignment.
The loader does not change ordering in the middle of an epoch. At the next
epoch boundary, complete manifest coverage restores the caller's requested
shuffle and ordered settings; an interrupted or still-incomplete warmup stays
in warmup mode.

The built-in loader producer is a single FIFO worker, so it executes cost rows
one at a time in rank-local stream order while batching their durable
publication. `prefetch_window` controls lookahead and queue size, not worker
count. An explicit `prefetch=` callback, or a caller that invokes
`compute_if_missing()` from its own thread pool, owns its worker count and
execution order; use a synchronous/FIFO callback or one worker when
payload-group locality matters.

A crashed or overdue owner can be replaced after `claim_timeout` seconds, and a
late owner cannot publish over the replacement because its token is no longer
current. `poll_interval` controls consumer point-lookup polling. Queue
submission filters cached or actively claimed samples and stays within the
configured prefetch bound. The worker still claims each sample atomically when
it calls `compute_if_missing(index, row)` and waits for an active owner to
finish or release the claim. Claim and release transitions
use `.claims.lock`; publication takes the rank-local shard and claims locks for
the short ownership/append transition, then releases the claim. The producer
does not hold either lock while computing a cost.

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
