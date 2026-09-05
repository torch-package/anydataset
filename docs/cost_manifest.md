# Persistent Cost Sources

`CostContext` names the rank-invariant portion of one immutable cost universe:
the signature, universe/dataset revision, schema/callback versions, and any
model, codec, tokenizer, or runtime identity that changes the value. The full
`CostIdentity` adds `rank_id`, `world_size`, `sharding_version`, and the local
scope digest. `CostManifest` stores durable rows in rank shards;
`ManifestCostSource` exposes a reader facade plus explicitly named legacy
producer-side compatibility methods.

There is one explicit `CostProducer` for each rank-local whole-shard scope. It
continuously walks that scope, computes and publishes every missing row, and
keeps going when no loader request is pending. Its lifecycle is owned by the
training/workflow orchestrator and is independent of `DataLoader` creation or
teardown. A durable manifest can therefore be reused by later epochs and runs
while its identity is unchanged. The first training step may wait for the
producer, but every wait is bounded and observable.

Coverage is strict by default. If `cost_row` or `cost_fn` exhausts its retry
budget for an index, the failure is durably recorded and the producer ends in
`FAILED`; it never publishes a successful `COMPLETED` marker for a shard
containing unresolved failures. Readers raise the typed `CostProductionError`
for that index immediately. A workflow that intentionally accepts sparse
coverage must construct the producer with `allow_degraded=True`; that opt-in
leaves the terminal phase as `COMPLETED` only together with
`status.degraded=True` and the same durable per-index errors, so the sample-set
policy is visible to orchestration and logs.

On the explicit producer/reader path, the planner and `DataLoader` do not run
`cost_row`/`cost_fn`, submit a per-index demand lane, implicitly start a
producer, or control its lifecycle. The planner main process may declare
epoch/order metadata and performs one bounded reader wait per planning window
or bucket pool before point lookups. A cost miss waits for the producer's
durable publication within `wait_timeout`; a stopped producer, exhausted
timeout, failed index, or manifest/index contention is an explicit error rather
than a fallback or a silent change of ordering. Changing the context signature
requires a new manifest namespace and is rejected when opening an existing
directory.

For compatibility, a loader may instead receive a plain callable or row-domain
`CostSpec`. Loader construction emits `RuntimeWarning` and that callback runs
synchronously in the planner. This separate path has no manifest reader miss to
recover from and is rejected by length bucketing, which requires precomputed
costs or a cancel-aware reader.

Cost state has three distinct lifetimes:

- The `CostManifest` directory is persistent and reusable across loaders,
  epochs, and training runs. `anydataset_cost_home()` uses
  `ANYDATASET_COST_HOME` when set and otherwise resolves to
  `<ANYDATASET_HOME>/cache/costs`.
- The active cursor, in-flight callback, and publication buffers are
  process-local. The rank-local `producer-session.rank-N.json` marker durably
  records startup/terminal phase, identity, scope, coverage, and terminal
  error, but not a per-row cursor. After a restart the explicit producer scans
  its declared scope and skips durable costs/failures. Published rows are not
  tied to an epoch or loader lifetime.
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
manifest object itself is not a process-shared handle and is intentionally not
picklable. The same applies to `CostProducer` and `CostReader`: their SQLite
connections, locks, conditions, and live lease/session state belong to the
process that created them. For a process-backed producer, construct the
manifest and producer inside that process (or pass only a lightweight
descriptor such as path, context/identity, rank, and scope indexes), then
construct a fresh read-only `CostReader` in each consumer process. A
`DataLoader` worker must never receive a live producer or manifest handle via
`spawn`/`fork`; use the reader protocol from the owning rank's coordinator and
open any worker-local read handles explicitly after process startup.

The explicit whole-shard `CostProducer` does not use `claims.jsonl` or a
per-sample token. It owns the rank lane with an exclusive producer lease,
walks its scope, and publishes each durable result directly. Claims are
retained for the legacy `ManifestCostSource.compute_if_missing()`,
`try_compute_if_missing()`, and explicit prefetch worker APIs. Those
producer-side compatibility entrances claim one sample, run `cost_fn` outside
the claim lock, and publish with the random claim token. They may wait briefly
for another legacy owner, but bounded contention or an expired `wait_timeout`
is explicit rather than an indefinite spin. None of these entrances is called
by the planner or a `DataLoader` worker.

Within one process, legacy claim and publication transitions for the same
manifest path are serialized through a short-lived durable-write gate. This
gate does not cover `cost_fn`: independent legacy samples may still calculate
concurrently. If the legacy FIFO worker has several ready entries, it appends
their cost rows and release events in one short shard/claims transaction. On
bounded file/SQLite contention it retries those computed values rather than
running the expensive callback again. The explicit whole-shard producer uses
its own publication boundary instead. Manifest locks and SQLite transactions
remain the cross-process durability protocol for both lanes.

`cost_for(index, row)` never claims a miss, invokes `cost_row`, invokes
`cost_fn`, or starts a producer. It polls the persistent point index without
holding a manifest lock between probes, and `wait_timeout` bounds the complete
consumer wait. Successful waits and timeout failures record elapsed wait time
and the producer stage that was last making progress in structured run logs.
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

For built-in map-style datasets,
`LocalShardScope.contiguous(sample_count, rank_id=..., world_size=...)` uses the
same canonical contiguous ownership as DataLoader planning; epoch shuffle only
permutes indexes inside that ownership. It retains that interval as an
immutable `range`, avoiding a Python object per index; digest construction
still validates and hashes the full ownership stream once. The helper does not
inspect a custom sampler or custom `_shuffle()` override. Such integrations
must pass an explicit complete scope whose logical indexes exactly match the
loader's stable rank ownership. An out-of-scope read raises `CostScopeError`;
the reader never widens or repartitions the producer scope.

Producer parallelism and publication batching are independent concerns. The
explicit rank-local `CostProducer` currently calculates and durably publishes
one row at a time; its cursor remains monotonic and each successful return from
the publish stage is already a durable success boundary. The manifest also
exposes a batched publication primitive for claim-based/legacy writers, but it
is not implicitly used by the explicit producer (which has no per-row claims).
This distinction is intentional: grouping explicit rows would widen the
cancellation and failure-visibility window and therefore requires a separate
commit protocol. A producer can serve multiple readers on the same identity,
and closing one reader does not stop it. Only an explicit orchestrator
`cancel`/`close` ends production.

`cancel()` is a prompt cancellation request: it wakes readers immediately but
cannot forcibly interrupt an arbitrary `cost_row` or `cost_fn` callback. The
rank-local producer lease remains held until that callback exits and the worker
reaches a terminal state. `close(drain=False)` cancels the remaining cursor and
then joins the worker; it may therefore wait for the active callback, but once it
returns the caller may safely close the producer's `CostManifest` handle and no
late publication can use that handle. `close(drain=True)` instead lets the whole
declared scope finish before joining.

Reader registration is checked against the producer's current rank-local scope
and persisted identity. A reader may attach while production is active or replay
a completed producer when the declarations match; attachment after cancellation,
failure, or producer close is rejected. Closing the producer closes every
attached reader, not only its canonical convenience reader, and wakes blocked
waiters before returning from the lifecycle transition.

Before invoking a callback, a legacy demand writer acquires a shared lease on
the same rank path that the whole-shard producer holds exclusively. Multiple
legacy writers may coexist, but neither legacy lane can begin new work while an
explicit producer owns the rank. Within that legacy lane, a crashed or overdue
per-sample owner can be replaced after `claim_timeout`; its old token cannot
publish over the replacement. Claim/release transitions use `.claims.lock`,
and callback execution holds no manifest data lock. Readers only poll indexed
durable publication and never submit work to either producer protocol.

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
When a multi-rank process group is already initialized, any
`ANYDATASET_SHARD_COUNT` / `ANYDATASET_SHARD_INDEX` override must match its
`world_size` / `rank` exactly; conflicting or partial overrides are rejected.
A cost-aware DDP planner transports that rank-local validation failure through
its first configuration sentinel; the generic rank resolver uses the
process-group topology and never inserts a hidden collective.
A single-rank isolated materializer/filter worker may retain its explicit
private dataset shard while its model-facing group remains `(1, 0)`.

The locking and incomplete-tail guarantees apply to writes through
`CostManifest`. Directly editing or appending to the JSONL files bypasses the
manifest lock and is unsupported; a complete malformed newline-terminated row
still raises `ValueError` by design.

`CostManifest.refresh()` persists a byte cursor for each shard and streams only
the newly appended suffix. It parses newline-terminated rows and retries an
incomplete trailing row on the next refresh, so a growing manifest does not
require rescanning its historical rows.

## Durable Producer Session State

The manifest also has one rank-local session snapshot at
`producer-session.rank-N.json`. This file is a control-plane handshake, not a
second cost index and not a row-by-row progress log. Its minimum fields are:

```json
{
  "schema_version": 1,
  "session_id": "random opaque id",
  "phase": "STARTING|RUNNING|COMPLETED|CANCELLED|FAILED",
  "rank_id": 0,
  "world_size": 1,
  "scope_digest": "...",
  "identity": {"...": "complete CostIdentity"},
  "started_at": 0.0,
  "updated_at": 0.0,
  "completed_at": 0.0,
  "published_count": 0,
  "failed_count": 0,
  "total_count": 0,
  "error": {"stage": "...", "type": "...", "message": "..."}
}
```

`session_id`, identity, rank, world size, and scope digest bind a snapshot to
one producer session. A new producer session generates a new id and first
publishes `STARTING` while holding the rank-local exclusive producer lease;
therefore an old `FAILED` or `CANCELLED` snapshot can never be interpreted as
the terminal state of the new session. The reader must re-read the snapshot
when its observed `session_id` changes and may only apply a terminal result to
the id it observed.

Session snapshots are written with `atomic_write_text` (temporary file,
`fsync`, atomic replace, and directory `fsync`). The producer writes only the
startup snapshot and the terminal snapshot; it does not perform session-file
I/O for every row. The terminal sequence is strict:

```text
last durable cost/failure row
    -> whole-shard coverage validation
    -> atomic terminal session snapshot
    -> release rank-local producer lease
```

If terminal snapshot publication fails, the producer must not claim a clean
terminal handshake. It reports the publication error locally and leaves the
lease held until the worker exits; a detached reader will then classify the
remaining `RUNNING` snapshot as stale after the operating system releases the
lease.

The producer lease remains the liveness authority. A detached reader that sees
`STARTING` or `RUNNING` probes the same rank-local lease without taking it over:

- an active exclusive lease means the producer is healthy (possibly slow), so
  the reader waits up to its configured deadline and emits a throttled warning;
- a missing lease means the owner exited or crashed before publishing a
  terminal snapshot, so the reader raises an explicit stale-session producer
  error instead of waiting for the normal reader timeout;
- marker age alone never declares a live callback dead.

The reader validates marker schema, identity, rank, world size, and scope
digest before using any state. A malformed marker or an identity mismatch is a
`CostManifestMismatch`. A durable cost row still wins over a stale terminal
error; a durable per-index failure is surfaced as `CostProductionError`.
Otherwise, `COMPLETED` with missing requested coverage is an explicit coverage
error, `FAILED` carries the recorded stage/type/message in `CostProducerError`,
and `CANCELLED` raises `CostProducerCancelled`. An absent marker means that no
session has established a read-side terminal contract; a detached scoped reader
waits for startup only when the identity handshake is also absent, and then
fails explicitly when its deadline expires.

The session snapshot is intentionally an internal wire format. The existing
`CostProducerStatus`, `CostReaderStatus`, and exception classes remain the
public API; no public dataclass is required for detached-session inspection.
If a later orchestration API needs structured cross-process status, it can add
a frozen `CostProducerSessionStatus` after this on-disk schema has a migration
policy. Readers must never write, repair, or delete a session snapshot.

## Cost and bucket boundary

Cost production and length bucketing share the same durable completion,
bounded-wait, cancellation, and failure contracts, but they remain separate
stages with separate result contracts. The current in-process bucket stage
uses a bounded, single-thread read-side prefetch executor; it does not own or
throttle the whole-shard cost producer. Pool execution deliberately remains in
that planner-owned executor:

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

The planner waits for each complete pool with one bounded `wait_for(indexes)`;
it does not request individual cost indexes for production and does not
automatically report a consumption watermark. DDP step counts, tail policy, and
cross-rank shape agreement remain the orchestrator's responsibility. Bucket
membership and sorting are rank-local and cannot cross the local-shard scope.

## Observability and bounded waits

Every producer run records count, total, average, and latest elapsed time for
`cost_row`, `cost_fn`, and durable manifest publication, together with the
current cursor/frontier and reader waits. `CostReader.report_consumed()` remains
optional coordinator telemetry for a proven monotonic raw-index prefix; the
planner never derives it from shuffled or bucketed batches. The explicit FIFO
producer has no request queue and currently publishes one row per transaction,
so its reported queue depth is zero and its publication batch size is one.
Bucket reports add pool-join wait, sort time, and the index/pool for any
failure. A timeout includes the rank, identity, index or pool, producer state,
published frontier, last-progress stage, and last error; it never changes
shuffle semantics or drops work.

Emit a structured warning when bounded reader waits exceed their threshold.
When an external coordinator supplies a valid monotonic consumption watermark,
sustained watermark-derived lag is an additional advisory trigger. The warning
names the dominant stage (`cost_row`, `cost_fn`, `publish`, or `schedule`) and
includes aggregate counters, producer rate, actual reader-wait latency, and any
valid optional consumer rate/frontier fields. Producers do not run collectives,
so the library does not compute cross-rank percentiles or rank-outlier
comparisons; an orchestrator can compare the rank-tagged structured events
without coupling producer progress to DDP.
Structural errors, failed indexes, exhausted waits, and producer death are
fail-fast/explicit. There is no silent fallback to `self[index]`, ordered
warmup, request-on-read computation, or sample dropping.
