# Persistent Cost Sources

CostContext names one immutable cost universe. It includes the dataset revision,
stable sample identity, rank-local shard identity, and an explicit cost/schema
version (plus any model, codec, tokenizer, or runtime identity that changes the
value). `CostManifest` stores one durable cost row per index in that universe;
`ManifestCostSource` exposes those rows through a read-only lookup surface.

There is one explicit `CostProducer` for each rank-local whole-shard scope. It
continuously walks that scope, computes and publishes every missing row, and
keeps going when no loader request is pending. Its lifecycle is owned by the
training/workflow orchestrator and is independent of `DataLoader` creation or
teardown. A durable manifest can therefore be reused by later epochs and runs
while its identity is unchanged. The first training step may wait for the
producer, but every wait is bounded and observable.

The planner and `DataLoader` do not run `cost_row`/`cost_fn`, submit a per-index
demand lane, or implicitly start a producer. Their control messages are limited
to scope/epoch declarations, bucket-pool requests, a consumption watermark, and
`cancel`/`close`. A cost miss waits for the producer's durable publication
within `wait_timeout`; a stopped producer, exhausted timeout, failed index, or
manifest/index contention is an explicit error rather than a fallback or a
silent change of ordering. Changing the context signature requires a new
manifest namespace and is rejected when opening an existing directory.

Cost state has three distinct lifetimes:

- The `CostManifest` directory is persistent and reusable across loaders,
  epochs, and training runs. `anydataset_cost_home()` uses
  `ANYDATASET_COST_HOME` when set and otherwise resolves to
  `<ANYDATASET_HOME>/cache/costs`.
- Producer session state (cursor, in-flight work, claims, and publication
  buffers) is process-local intermediate state. It is not written into the
  manifest and may be reconstructed from the durable cursor and claim table
  after a restart. Published cost rows remain available because they live in
  the manifest; they are not tied to an epoch or loader lifetime.
- Producer waits, stage timings, timeouts, and cancellation/failure decisions
  are written to the persistent run logs under
  `<ANYDATASET_HOME>/logs/<timestamp>-<pid>/`, independently of both the
  manifest and the in-memory session state.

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
producer, construct the manifest inside the producer process (or pass only its
path, context, and rank).

`CostProducer` records a short-lived ownership claim in `claims.jsonl` under
`.claims.lock`, runs `cost_fn` after releasing the lock, and publishes the cost
with the claim's random token. `compute_if_missing(index, row)` is a
producer-side entrance; `try_compute_if_missing(index, row)` lets a producer
move on when another owner holds an active claim or when bounded contention
prevents progress. Neither entrance is called by the planner or a
`DataLoader` worker. Cached, newly published, and concurrently published costs
are returned as integers. Cost-function, validation, and non-contention I/O
failures propagate after the producer releases any claim it owns and remain
sticky for readers of that index.

Within one process, claim and publication transitions for the same manifest
path are serialized through a short-lived durable-write gate. This gate does
not cover `cost_fn`: independent samples may still calculate concurrently. If
the built-in FIFO producer has several ready entries, it appends their cost
rows and release events in one short shard/claims transaction. If publication
meets bounded file/SQLite contention, a blocking producer retries the same
claims and computed values instead of releasing them and running the expensive
cost function a second time. The gate is process-local; the manifest file locks
and SQLite transaction remain the cross-process protocol.

`cost_for(index, row)` never claims a miss, invokes `cost_row`, invokes
`cost_fn`, or starts a producer. It polls the persistent point index without
holding a manifest lock between probes, and `wait_timeout` bounds the complete
consumer wait. Successful waits and timeout failures record elapsed wait time
and the producer stage that was last making progress in the persistent run log.
Manifest lock and SQLite busy waits remain separately bounded by
`CostManifest(lock_wait_timeout=...)`.

The producer's scope is the entire rank-local shard, not the current epoch's
sampler subset. It continues from its canonical cursor until the shard is
complete, regardless of shuffle order or whether a reader is currently
waiting. An epoch declaration supplies order and pool membership to the
read-side planner; it does not change the cost universe or make the producer
jump to individual indexes. If a requested cost is not yet published, the
planner waits within the configured bound and preserves the requested ordering.
It never silently switches to ordered mode, drops the sample, or computes a
foreground fallback.

Producer parallelism and publication batch size are independent settings. The
producer may calculate independent rows concurrently and batch durable writes;
the rank-local cursor remains monotonic. A producer can serve multiple readers
on the same identity, and closing one reader does not stop it. Only an explicit
orchestrator `cancel`/`close` ends production.

Reader registration is checked against the producer's current rank-local scope
and persisted identity. A reader may attach while production is active or replay
a completed producer when the declarations match; attachment after cancellation,
failure, or producer close is rejected. Closing the producer closes every
attached reader, not only its canonical convenience reader, and wakes blocked
waiters before returning from the lifecycle transition.

A crashed or overdue owner can be replaced after `claim_timeout` seconds, and a
late owner cannot publish over the replacement because its token is no longer
current. `poll_interval` controls consumer point-lookup polling. The producer
claims each sample atomically as it advances through the local scope. Claim and
release transitions use `.claims.lock`; publication takes the rank-local shard
and claims locks for the short ownership/append transition, then releases the
claim. The producer does not hold either lock while computing a cost. Readers
only poll the indexed durable publication and never submit work to this
protocol.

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
a new manifest after changing its process environment. `world_size` and the
sharding algorithm/version are part of the manifest identity; a rank-local
manifest must not be reused after either changes.

The locking and incomplete-tail guarantees apply to writes through
`CostManifest`. Directly editing or appending to the JSONL files bypasses the
manifest lock and is unsupported; a complete malformed newline-terminated row
still raises `ValueError` by design.

`CostManifest.refresh()` persists a byte cursor for each shard and streams only
the newly appended suffix. It parses newline-terminated rows and retries an
incomplete trailing row on the next refresh, so a growing manifest does not
require rescanning its historical rows.

## Cost and bucket boundary

Cost and length-bucket work share one producer runtime substrate (lifecycle,
keyed completion, backpressure, bounded waits, cancellation, and failure
propagation), but they remain separate stages with separate result contracts:

```text
rank-local index
    -> cost_row -> cost_fn -> durable CostManifest (one row per index)

epoch order + pool membership + published costs
    -> keyed pool join -> cost sort -> bucket result
    -> memory-budget batch planner
```

`CostManifest` contains only per-index costs and the immutable identity that
made them valid. It must not contain epoch, shuffle seed, pool membership, or
sorted order. Bucket output is an epoch/seed-dependent derived result, keyed at
least by `(rank_id, epoch, order_id/seed, pool_id, bucket_config_version)`; it is
normally read-side and need not be durable. If it is persisted later, it uses a
separate derived-manifest namespace. The bucket stage never reruns
`cost_row`/`cost_fn`: it waits for the corresponding cost completions and
propagates a failed index with its pool context.

The planner sends pool requests in batches and reports a consumption watermark;
it does not request individual cost indexes. DDP step counts, tail policy, and
cross-rank shape agreement remain the orchestrator's responsibility. Bucket
membership and sorting are rank-local and cannot cross the local-shard scope.

## Observability and bounded waits

Every producer run records separate elapsed time and throughput for
`cost_row`, `cost_fn`, durable manifest publication, and scheduler/queue waits,
along with the current cursor/frontier, in-flight count, publication batch size,
and reader consumption watermark. Bucket reports add pool-join wait, sort time,
and the index/pool for any failure. A timeout includes the rank, identity,
index or pool, producer state, published frontier, queue depth, last-progress
stage, and last error; it never changes shuffle semantics or drops work.

Emit a structured warning when the consumption watermark is ahead of the
published frontier for the configured interval, when bounded reader waits
exceed their threshold, or when producer throughput falls below reader demand.
The warning names the dominant stage (`cost_row`, `cost_fn`, `publish`, or
`schedule`) and includes p50/p95/p99 latency. Emit a rank-outlier warning when
one rank's frontier lag or stage latency is materially above the rank median;
include the rank and comparison window so a slow local shard is identifiable.
Structural errors, failed indexes, exhausted waits, and producer death are
fail-fast/explicit. There is no silent fallback to `self[index]`, ordered
warmup, request-on-read computation, or sample dropping.
