# Persistent Cost Sources

> Historical design, retired 2026-09-20. The runtime described below has been
> removed. Current APIs and migration instructions are in
> [dataset metadata and downstream cost functions](dataset_metadata_cost.md).


CostContext names one immutable cost universe. It includes the dataset revision,
stable sample identity, rank-local shard identity, and an explicit cost/schema
version (plus any model, codec, tokenizer, or runtime identity that changes the
value). `CostManifest` stores one durable cost row per index in that universe;
`ManifestCostSource` exposes those rows through a read-only lookup surface.

There is one standalone cost-producer process for each rank-local whole-shard
scope. It continuously walks that scope, computes and publishes every missing
row, and keeps going when no loader request is pending. Training owns only a
detached `CostReader`/`ManifestCostSource`; it cannot construct, attach, or
spawn a producer. A durable manifest can therefore be reused by later epochs
and runs while its identity is unchanged. The first training step may wait for
the producer, but every wait is bounded and observable.

The planner and `DataLoader` do not run `cost_row`/`cost_fn`, submit a per-index
demand lane, or implicitly start a producer. Their control messages are limited
to scope/epoch declarations, bucket-pool requests, exact consumed-index reports,
and `cancel`/`close`. A legacy contiguous-prefix watermark remains available for
compatible external coordinators. A cost miss waits for the producer's durable publication
within `wait_timeout`; a stopped producer, exhausted timeout, failed index, or
manifest/index contention is an explicit error rather than a fallback or a
silent change of ordering. Changing the context signature requires a new
manifest namespace and is rejected when opening an existing directory.

## Reuse policy: strict versus sample identity

`CostManifest(reuse=...)` (and `anydataset-cost-producer --reuse`) selects how
strictly a reader or producer is bound to the persisted identity:

- `CostReuse.STRICT` (default) rejects any drift, including a changed
  `dataset_revision`, `scope_digest`, `cost_row_version`, or `cost_fn_version`.
- `CostReuse.SAMPLE_IDENTITY` keeps only sample identity hard: a durable row is
  reused by its stable `sample_id` while the soft provenance fields may drift.
  The newer values are written back to the per-rank identity file and the drift
  is a diagnostic, not an error. `signature`, `universe_id`, `rank_id`,
  `world_size`, `sharding_version`, and ordinary metadata stay hard.

Use the opt-in policy only for costs whose value is a planning hint that may be
recomputed at a different quality (for example an approximate length estimate).
An exact or model-derived cost should keep the strict default; changing the
cost function then requires a fresh namespace, which the caller derives from
the context signature.

## Follow mode for append-only sources

`anydataset-cost-producer --follow --sample-count-fn module:count_fn` keeps one
rank-local manifest current as a growing source commits. Each cycle:

1. calls `count_fn()` for the current committed length (`None` means the source
   is sealed and ends the loop);
2. builds the canonical contiguous scope for this rank and world size;
3. runs a whole-shard producer for that scope, skipping already durable rows;
4. waits `--follow-interval` seconds and repeats.

The follow invocation holds the rank's exclusive producer lease across all
cycles, including the idle interval. A caught-up cycle remains `RUNNING` with
stage `follow_wait`; only source sealing publishes `COMPLETED` and releases the
lease. A detached reader can start before the CLI and extend its declared scope
to a wider prefix under `CostReuse.SAMPLE_IDENTITY` (configure this policy on
both the producer and training manifest; `--follow` selects it by default).
If training sees new rows before the next producer cycle, missing costs wait
within the reader's existing deadline. The source and cost callbacks must expose
the same stable IDs and refresh committed source rows as the scope grows.

The count callback must return the final committed length before returning
`None`: sealing ends follow and does not discover an unreported final suffix.
`SIGTERM`/`SIGINT` request a cooperative shutdown and leave every durable row in
place. Cancellation and callback failure publish terminal state before releasing
the lease; a hard exit leaves an inactive lease and is reported as a stale
session. Sealed sessions still reject missing coverage. Fixed-scope production
and strict identity checks retain their existing terminal behavior.

Training does not need whole-shard `ready()` before starting. It waits only for
its requested batch/pool costs; shuffled requests far ahead of the producer's
sequential cursor can still delay the first batch. Dataset growth is refreshed
at iteration preparation, rather than extending an active finite epoch forever.
When using an explicitly scoped reader/source, the caller must also call
`declare_scope(LocalShardScope.contiguous(new_count, rank_id=..., world_size=...))`
before consuming the new range, or construct a new source with that scope. The
loader's length refresh does not infer or rewrite a caller-owned shard scope.

## Streaming ID-keyed backend

`DurableCostBackend` is the separate persistence primitive for an iterable
session. It reuses `CostIdentity`, stable IDs, append-only JSONL recovery, a
derived SQLite index, batch publish/lookup, and sticky failures, but it does
not declare a finite `LocalShardScope`, whole-shard `ready()` frontier, or
historical payload replay guarantee. `VirtualDisk.open_cost_backend()` binds
it to the fixed metadata slot and the full metadata quota. Its two checksummed
header records (`header.a.json`/`header.b.json`) are selected by an atomic
`header.pointer`; recovery chooses the newest valid generation if the pointer
is torn. `compact()` is explicit and rebuilds the logs from SQLite.

Scheduling priority belongs only to streaming demand. `StreamingCostAdapter`
and `StreamingMapWindow` accept it on `get()`/`wait_for()` and age pending rows
to prevent starvation. Finite `ManifestCostSource` exposes read-only `get`/`wait_for`; it has no
priority argument or `cost_for` compatibility alias.

Cost state has three distinct lifetimes:

- The `CostManifest` directory is persistent and reusable across loaders,
  epochs, and training runs. `anydataset_cost_home()` uses
  `ANYDATASET_COST_HOME` when set and otherwise resolves to
  `<ANYDATASET_HOME>/cache/costs`.
- Producer session state (cursor, in-flight work, and publication buffers) is
  process-local intermediate state. The explicit whole-shard producer owns its
  lane with an exclusive lease and does not claim individual rows. A bounded
  rank-local session snapshot persists identity, progress and terminal status
  for detached readers; queued work and publication buffers are reconstructed
  after a restart. Published cost rows remain available independently of the
  session snapshot and are not tied to an epoch or loader lifetime.
- Producer waits, stage timings, timeouts, and cancellation/failure decisions
  are written to the persistent run logs under
  `<ANYDATASET_HOME>/logs/<timestamp>-<pid>/`, independently of both the
  manifest and the in-memory session state.

Every DDP rank sharing a manifest must receive the same cost-root override. A
rank-local NVMe override is an intentional isolated manifest and recomputes
missing rows independently.

Internally, the private session codec owns bounded snapshot I/O and schema
validation; the manifest applies its identity/reuse policy. Readiness cursors
belong to individual consumers but query identity, index revisions and local
coverage through the manifest boundary. Readiness probes never recover JSONL
rows or acquire persistent writer locks. These are implementation boundaries,
not additional public APIs or changes to the persisted format.

Shared storage/identity primitives have no reader or producer dependencies.
The manifest imports those primitives, and reader/producer code imports the
concrete manifest normally. The package facade exports public names explicitly;
it no longer injects placeholder classes or forwards diagnostic monkeypatches
between modules. Internal tests patch the module that owns each capability.

The JSONL shards are append-only recovery logs. `costs.index.sqlite3` is a
persistent random-access index over those logs. It stores costs and durable
byte cursors with file fingerprints. A directory containing the removed
producer-side `claims.jsonl` format is rejected; migrate its published costs
into a fresh manifest before opening it.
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
Producer reconciliation or explicit `refresh()` invalidates and rebuilds a
replaced or truncated cost shard from offset zero.

`ManifestCostSource.ready(sample_count)` checks only committed index coverage
for the declared scope (or the manifest-wide prefix when no scope is declared).
It never takes the manifest/index/shard writer locks, replays JSONL, or modifies
the persistent index. Unindexed suffixes cannot make it ready; changes to the
recovery logs become visible only after producer or maintenance publication.
Cached coverage is invalidated by local index changes and commits from other
SQLite connections. Exact duplicate detection uses a connection-local temporary
table with bounded Python memory; it does not write to the shared sidecar.

Metadata and SQLite schema creation takes an OS-level `flock` on
`.manifest.lock`. A constructor first validates an already committed schema
without taking that lock. When the schema is missing, concurrent openers poll
for the initializer's committed schema and nonblocking contenders can take over
if the initializer exits. The whole wait remains bounded by the configured
`lock_wait_timeout`; ready manifests do not queue every rank through the setup
lock.
Each shard append or refresh uses the lock for that shard
(`.costs.rank-N.lock`), while every shared-sidecar SQLite mutation (producer publication,
rank-local or global failure updates, suffix replay/refresh, and maintenance
deletes) also takes the manifest-wide `.costs.index.lock` gate. JSONL appends
remain rank-local; the gate only serializes those derived-index transactions
so independent rank writers do not repeatedly collide in SQLite's busy
timeout. Write paths use the fixed lock order `manifest -> local handle ->
index gate -> shard` (with the manifest/local prefixes omitted when they are
not needed), and write transactions start with `BEGIN IMMEDIATE` to avoid a
deferred read-to-write upgrade. File-lock polling defaults to 10ms and can be
overridden with `lock_poll_interval=` or `ANYDATASET_COST_LOCK_POLL_SECONDS`;
the generic `FileLock` default remains independent. Explicit manifest maintenance
(`refresh()`, `len(manifest)`, and legacy `lookup()`) may refresh more than its
own shard, taking the corresponding shard lock for each one.
Stable indexed lookups do not acquire a process lock when their cursors are
current. SQLite transactions use their own bounded busy timeout, and
slow/failed append transactions emit structured
`cost_manifest_index_transaction` diagnostics with row count, elapsed time,
and sidecar size. The gate relies on kernel `flock` semantics; a network
filesystem whose locking is advisory or unreliable is not a supported
shared-sidecar topology. Cost calculation always runs outside all manifest
locks. The manifest object itself is not a process-shared handle and is
intentionally not picklable. The same applies to `CostProducer` and
`CostReader`: their SQLite connections, locks, conditions, and live
lease/session state belong to the process that created them. For a
process-backed producer, the standalone command constructs the manifest and
producer in that process, then training constructs fresh read-only `CostReader`
handles in each consumer process. A `DataLoader` worker must never receive a
live producer or manifest handle via `spawn`/`fork`; open any worker-local read
handles explicitly after process startup.

The shipped producer entry point is the standalone
`anydataset-cost-producer` command (equivalently
`python -m anydataset.dataset.cost.produce`). It resolves callbacks by dotted
import path (`module:attribute`), builds the rank-local scope from
`--sample-count` or `--scope-indexes`, and exits `0` only when the whole shard
reaches `COMPLETED`. The training process receives no producer handle, thread,
callback, or manifest writer. A supervisor may restart the command using only
its lightweight descriptor; already durable rows remain reusable.

The producer implementation owns the rank lane with an exclusive producer
lease, walks its scope, and publishes computed costs in rank-local batches.
There is no producer-side `ManifestCostSource` callback, claim token,
per-index prefetch API, or foreground computation fallback. A
`ManifestCostSource` is a read-only facade over a detached `CostReader`; its
life cycle is independent from any loader and it never starts production.

Publication has two independent ceilings: `publish_batch_size` (default 256)
limits rows per durable commit, while `publish_interval` (default 0.25 seconds)
flushes a partial batch even when callbacks are slow or sparse. Set the
interval to `0` for count-only publication. Producer completion logs include
publication count, rows per publication, producer/consumer rates, and the
configured ceilings, so first-visible latency can be compared with training
consumption without waiting for the full scan.

`get(index)` never claims a miss, invokes `cost_row`, invokes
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

Producer calculation and publication batching are independent concerns. The
standalone producer calculates monotonically, buffers at most
`publish_batch_size` computed costs (default 256), and appends/indexes the
complete buffer under one shard lock and one SQLite transaction. The final
partial batch is flushed before completion. Its JSONL append precedes the
SQLite commit, so a failed commit leaves a replayable suffix rather than
silently losing computed rows. `queue_depth` reports this unpublished buffer;
it is not a reader-demand queue. Multiple detached readers can use the same
identity. Stopping the producer is an external process-supervisor action.

The planner accepts only read-only cost readers, with no callable LRU or
one-pass iterable spool. Callbacks and both CostSpec domains belong to the
standalone producer; precomputed sequences and iterables must be published
before loading. The loader does not silently convert them into a manifest.

Failure details use a bounded policy: `CostProducerStatus.errors` retains only
a recent preview (128 entries by default, configurable with
`failure_detail_limit`). The complete failure record remains authoritative in
SQLite and is looked up by sample ID when a preview entry has been evicted.
`failed_count`, `retained_error_count`, and `errors_truncated` distinguish
total failures from the in-memory preview.
`cost_producer_failure_retention_growth` and
`cost_producer_failure_retention_truncated` report these counts and peak RSS at
geometric milestones. They are diagnostics about memory policy, not a claim
that the durable manifest is incomplete.

Producer cancellation and restart are process-supervisor operations. The
rank-local producer lease remains held until the isolated callback process
exits; already durable rows remain reusable after termination. A live producer
owns the rank lane with an exclusive lease, and a second producer for that
rank fails fast. `poll_interval` controls detached consumer point-lookup
polling. Readers only poll indexed durable publications and never submit work
to a producer. An old `claims.jsonl` manifest is not replayed or silently
upgraded; the constructor rejects it and an explicit migration must publish the
desired rows into a new manifest.

The split-lock layout is a single protocol for one manifest. Do not run a
writer using an old `.costs.lock` protocol concurrently with a writer using
`.manifest.lock`/`.costs.rank-N.lock`: the protocols do not mutually exclude
one another and can leave JSONL and SQLite state inconsistent. Complete an old
manifest migration while no writer is active, then give all DDP ranks and
producers the same protocol and manifest root.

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

If terminal snapshot publication fails, the producer must not advertise a
clean terminal handshake. It reports the publication error locally and leaves the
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
stages with separate result contracts. A bounded read-side transport thread
joins metadata; bucket sorting and all explicit-cost batch selection run in
required CPU subprocesses. They do not own or throttle the whole-shard cost
producer. See [process planning](process_planning.md) for startup, lifecycle,
prefetch bounds and measured overhead:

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

The planner waits for complete pools in batches and consumes the returned
`index -> cost` mapping directly; it does not request individual indexes for
production. When a plan is handed to the DataLoader, it reports that exact
index set, so shuffled and bucketed batches do not inflate coverage to
`max(index) + 1`. Readers that only report a contiguous prefix receive an
exclusive raw-index watermark fallback. The private subprocess transport
does not change the cost manifest or expose a second public bucket API. DDP step counts,
tail policy, and cross-rank shape agreement remain the orchestrator's
responsibility. Bucket membership and sorting are rank-local and cannot cross
the local-shard scope.

## Streaming cost adapter

Unknown-length iterable sources use `StreamingCostAdapter` instead of declaring
a fake complete `LocalShardScope`. The adapter keeps a bounded queue of
`(source_index, sample_id, row)` entries and exposes a pinned
`StreamingMapWindow` for one planner window. A window is map-style for the
duration of its lease (`len`, `__getitem__`, `sample_id`, `cost_row`, and
indexed cost lookup), while the stream may continue appending after the window
is opened.

Producers that receive a chunk at a time should use `append_many()` to enqueue
the `(sample_id, row)` pairs with one queue synchronization; it preserves
source order and returns the corresponding monotonic indexes. `append()`
remains available when rows need different priorities or individual backpressure
timeouts.

Durable streaming reuse is provided by the internal `DurableCostBackend`.
It owns its identity header, append-only JSONL recovery logs, SQLite sidecar,
batch publication, and sticky failure rows, but rejects `scope_digest` because
it must not claim finite coverage. The streaming session owns watermark,
open/closed state, expiry, priority, and payload retention. It is intentionally
not an alias for the finite `CostManifest` implementation; old finite
manifests are never opened as streaming state.
`VirtualDisk.open_cost_backend()` places this backend below the fixed metadata
directory; rotating payload slots never contain the cost log.

Cost requests accept an optional non-negative `priority` through the indexed
`cost_for(index, row, priority=...)` interface. Higher priority
entries run first; pending entries gain one effective priority point per
`aging_interval`, so a continuous flow of new urgent rows cannot starve an
older row forever. The adapter never evicts pinned or in-flight entries. When
the bounded queue is full, append waits up to its timeout and then raises
`StreamingQueueFull`. An index evicted after its window closes raises
`StreamingSampleExpired`, rather than silently becoming an ordinary cache miss.

If a fixed metadata store is supplied (for example the virtual-disk metadata
slot), completed costs are written by stable `sample_id`. `get_by_id()` can
then recover the cost after the row leaves the active queue; the row payload
itself remains unavailable and must be re-fetched from the source if training
needs it again. This separates “cost is reusable” from “payload is retained”.

The streaming adapter keeps cumulative counters for appended rows, durable
cache hits/misses, reloads, cost-function compute time, and demand wait time in
`StreamingCostStatus`. When a `DurableCostBackend` is attached, each append is
also recorded in its fixed metadata SQLite history. A stable ID's history
contains `access_count`, `reload_count`, `cache_hits`, `cache_misses`, and the
latest source index, so a row that was evicted and later fetched again remains
auditable even though its payload was not retained. History is diagnostic
metadata: if the metadata quota is full, the adapter records a warning and
continues using the durable cost truth.

Runtime summaries are emitted as `streaming_cost_summary` events in the active
run's `events.jsonl`. They include `cache_enabled`, per-window `cache_hit`,
cumulative hit/miss and reload counts, a bounded `reload_sample_ids` preview,
append/compute samples-per-second, wait seconds, and retained-queue state. A
final summary is written on `close()`. The streaming benchmark writes its
fixed map-style, fixed-window, full-stream, and durable lookup rates as a
separate `speed_summary` event; these rates must not be combined into one
number because full-stream throughput includes append, eviction, and cost
production work.

## Observability and bounded waits

Every producer run records count, total, average, and latest elapsed time for
`cost_row`, `cost_fn`, and durable manifest publication, together with the
current cursor/frontier, distinct consumed coverage, and the diagnostic reader
high-water mark. `CostReader.report_consumed_indexes()` is the normal planner
path; `report_consumed()` remains compatibility telemetry for a proven
monotonic raw-index prefix. Exact and prefix reports form a monotonic set union
without double counting. The explicit FIFO
producer has no request queue. Its reported `queue_depth` is the number of
computed costs waiting for the next durable batch commit, bounded by
`publish_batch_size`; the default publication batch size is 256.
Bucket reports add pool-join wait, sort time, and the index/pool for any
failure. Generated pool IDs include the rank, epoch/seed, bucket configuration
version, and pool number; the structured error also carries the scope digest.
Producer cancellation remains `CostProducerCancelled` rather than being
converted into a generic bucket derivation error. A timeout includes the rank,
identity, index or pool, producer state,
published frontier, last-progress stage, and last error; it never changes
shuffle semantics or drops work. For a detached reader the timeout additionally
carries an advisory probe of the rank-local producer lease and the durable
session phase, so the message distinguishes a slow live producer from a
deployment where no producer was ever started. The default `wait_timeout` is
60 seconds; pass it explicitly when a cold shard is known to need longer for
its first shuffled pool.

Emit a structured warning when distinct reported consumption is ahead of the
published coverage for the configured interval, when bounded reader waits
exceed their threshold, or when producer throughput falls below reader demand.
The warning names the dominant stage (`cost_row`, `cost_fn`, `publish`, or
`schedule`) and includes its aggregate counters, producer/consumer rates, and
frontier lag. Producers do not run collectives, so the library does not compute
cross-rank percentiles or rank-outlier comparisons; an orchestrator can compare
the rank-tagged structured events without coupling producer progress to DDP.
Structural errors, failed indexes, exhausted waits, and producer death are
fail-fast/explicit. There is no silent fallback to `self[index]`, ordered
warmup, request-on-read computation, or sample dropping.
