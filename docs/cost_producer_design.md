# Cost Producer Design

Batch execution update: sorting, candidate selection and packing for explicit
costs are now mandatory subprocess work; metadata joins remain read-side.
[Process planning](process_planning.md) supersedes this document's historical
in-process bucket placement and pending cross-process runtime statements.
The separate cost-producer ownership and durable manifest contracts below
remain unchanged.

> Status: implemented core contract. `CostProducer` now advances a complete
> rank-local scope independently of the planner, and `CostReader`/bucketing
> only wait for and read published rows. The shipped producer is a
> caller-owned background thread in the rank process that creates it. An
> orchestrator may place that handle in a dedicated process per rank, but that
> process placement is deployment policy rather than an implicit library
> behavior. The dedicated cross-process bucket request API and migration of
> older tests are still integration work. The sections below describe the
> implemented behavior and the remaining boundaries explicitly.

## Goals

The design has four requirements:

- cost calculation is asynchronous and independent from the DataLoader
  lifetime;
- one producer on each DDP rank continuously computes the complete
  rank-local shard;
- the first training step may wait for cost production, while later steps
  consume the already published result and the same result is reusable across
  epochs;
- a producer is expected to be faster than the DataLoader. If that assumption
  is violated, structured warnings identify whether the delay is in
  `cost_row`, `cost_fn`, manifest publication, scheduling, or bucket work.

The durable cost manifest is the reusable per-index result. It is a data
artifact, not a control queue and not a dataset snapshot. A producer is
started for one immutable local-shard scope and runs forward until that scope
is complete, unless it is cancelled or fails.

## Non-goals

The cost producer does not own payload batching, DataLoader workers, DDP
collectives, model training, or final batch packing. It does not choose the
epoch shuffle order. The training orchestrator owns step-count and tail
policies (drop or pad), and the planner owns the memory-budget batch plan.

The producer also does not merge rank shards. Cost is a rank-local contract;
there is no cross-rank merger or global frontier.

## Terminology and scope

`LocalShardScope` is the canonical, replayable sequence of indexes owned by one
rank for one dataset revision:

```text
(dataset_revision, rank_id, world_size, sharding_version)
    -> [local_index_0, local_index_1, ..., local_index_n - 1]
```

The sequence is the whole local shard, not an epoch sampler subset. Epoch
shuffle, seed, and bucket pool membership are read-side consumers of this
sequence and never change the producer's scope. The scope is snapshotted at
startup (or at an explicit revision boundary); an append-only dataset change
creates a new scope declaration after the current epoch rather than changing
the index universe in place.

`local_index` is the rank-local index used by the source. The manifest records
the stable sample identity as well, so a changed source revision cannot reuse a
row accidentally.

## Topology

There is one producer handle per `(rank, local-shard scope, cost identity)` in
the owning rank process by default. The shipped handle runs a background
thread, opens the manifest in that process, and writes only that rank's
manifest shard. A deployment may instead create the handle inside a dedicated
producer process for the rank; in that topology the manifest must also be
opened in that process, and only path/context/rank configuration should cross
the process boundary. `SubprocessCostProducer` and the
`python -m anydataset.dataset.cost.produce` CLI are the shipped forms of that
placement. The planner (or a rank-local coordinator) owns a
read-only `CostReader`. Creating or destroying a DataLoader does not implicitly
start or stop the producer. A producer can serve multiple loaders on the same
rank when they declare the same immutable scope and cost identity.

```text
rank r
  rank process: CostProducer + background thread
    canonical local-shard cursor
      -> lookup (producer thread)
      -> bounded callback pool: cost_row -> cost_fn
      -> FIFO result hand-off -> publication buffer (producer thread)
                                  |
                         batched JSONL + SQLite commit
                                  |
                         rank-r CostManifest shard
                                  |
                         CostReader (read-only)
                                  |
                epoch order + pool requests
                                  |
                         Bucket stage (same runtime)
                                  |
                              planner
                                  |
                           DataLoader workers
```

The source must expose a replayable rank-local scope (for example,
`iter_cost_scope(rank, world_size, data_revision)`). If it cannot do so, the
orchestrator must materialize an explicit local-shard index list before
starting the producer. A DataLoader sampler is not a producer scope and may
not silently become one.

## Producer scheduling

### Continuous whole-shard lane

At `start`, the producer validates the scope and manifest identity, reuses
already published rows, and advances a single canonical cursor through every
index in the local shard. It keeps computing while the control queue is empty
and exits only after all indexes are durably published or durably marked
failed. Production has no lookahead quota, priority lane, non-sequential jump,
or read-triggered computation in the target protocol.

The producer keeps a bounded publication buffer to amortize JSONL and SQLite
durability overhead. `publish_batch_size` defaults to 256 and may be reduced
when lower visibility latency matters more than write throughput. The buffer
does not add payload-decoding concurrency and is not a semantic limit on how
far production may advance. Its current depth is observable and no index is
dropped on saturation.

Callback calculation can be opted into with `compute_workers > 1`. The
producer then uses a bounded FIFO window (at most `compute_workers` admitted
callback futures) for `cost_row` and `cost_fn`; the default `compute_workers=1`
keeps the historical synchronous behavior. Lookup, durable failure recording,
manifest publication, session-marker writes, and all cursor/coverage counters
remain on the producer thread. Results are consumed and published in scope
order even when callbacks finish out of order. The publication buffer is a
separate bounded window controlled by `publish_batch_size`, so the callback
window cannot turn into an unbounded executor queue. The worker count is
capped by the runtime configuration limit. Callbacks used with multiple
workers must be thread-safe and reentrant.

Threaded callback computation is an explicit latency-hiding option, not a
universal throughput default. It is intended for blocking I/O or native work
that releases the Python GIL; cheap or pure-Python CPU callbacks may regress
because executor scheduling remains additional overhead. The producer keeps
terminal-state SQLite lookup batching independent from the callback admission
window, so enabling multiple workers does not turn a warm manifest into
per-index lookup queries.

Row fetching can be batched with an optional `cost_rows` callback
(`indexes -> rows`, in request order) on the serial producer
(`compute_workers=1`). When provided, the producer fetches one row batch per
lookup window for the window's misses instead of calling `cost_row` once per
index; this matters for physical sources where each row read is a storage
round-trip (materialized tokenized stores measured 2-8 rows/s per-row versus
thousands of rows/s with row-group reads). A terminal batch failure, a wrong
result length, or a non-sequence return degrades the window back to per-index
`cost_row` fetches, so durable failure semantics are unchanged and the batch
mode is not part of cost identity. `cost_rows` is rejected with a
sample-domain `CostSpec` and with `compute_workers > 1`.

Identity resolution has the same window batching: an optional `sample_ids`
callback (`indexes -> ids`, in request order, serial producer only) resolves
one lookup window's candidate identities in a single call instead of one
`sample_id(index)` per index. This matters for the same storage-round-trip
reason as `cost_rows` (positional store identity was measured at ~8 ids/s
per-row). Per-entry validation and duplicate-scope detection are unchanged;
a terminal batch error, a wrong length, or a non-string entry degrades the
window to per-index `sample_id` resolution with a diagnostic warning.
`sample_ids` is rejected with `compute_workers > 1`. With both callbacks
provided, the serial producer's per-index storage traffic collapses to two
windowed reads per lookup window (identity + rows).

On cancellation, queued futures are cancelled and a running user callback is
allowed to return because Python threads cannot be safely interrupted. A
callback result that loses the cancellation boundary is discarded rather than
written to the manifest or failure ledger. `cancel()` therefore requests a
prompt transition but may return while callback work is still active;
`close(drain=False)` joins the executor before returning, which is the resource
boundary at which the caller may safely close the manifest.

Already published rows are skipped after identity verification. A restart
rescans the declared scope and resumes from durable coverage; it does not
invalidate rows that were published before the restart.

### Consumer overlap

The planner and DataLoader are allowed to start before the local shard is
complete. The first plan waits for the costs required by its requested pools,
with a finite deadline. Once a cost row is published, it is available to all
later epochs without recomputation. The normal steady state is therefore a
producer that stays ahead of reported DataLoader consumption; a lagging
producer is a diagnostic condition, not a reason to change shuffle semantics
or skip costs.

## Request and read protocol

The cost calculation itself is producer-driven. Control requests are
batch-level declarations and progress notifications only; they do not name
individual cost indexes to compute.

Conceptual interfaces:

```python
class CostProducer:
    def start(self, scope: LocalShardScope, identity: CostIdentity) -> ProducerHandle: ...
    def status(self) -> CostProducerStatus: ...
    def cancel(self) -> None: ...
    def close(self, *, drain: bool = True) -> None: ...

class CostReader:
    def get(self, index: int, *, timeout: float | None = None) -> int: ...
    def wait_for(
        self,
        indexes: Iterable[int],
        *,
        timeout: float | None = None,
    ) -> Mapping[int, int]: ...
    def try_get(self, index: int) -> int | None: ...
    def report_consumed_indexes(self, indexes: Iterable[int]) -> None: ...
    def report_consumed(self, watermark: int) -> None: ...
    def status(self) -> CostReaderStatus: ...
    def close(self) -> None: ...

class BucketReader:
    def declare_epoch(self, epoch: int, *, order_id: str, seed: int) -> None: ...
    def request_pool(self, pool_id: str, indexes: Iterable[int], *, epoch: int) -> RequestId: ...
    def get_pool(self, request_id: RequestId, *, timeout: float | None = None) -> BucketPool: ...
```

The coordinator sends `declare_epoch`, batched `request_pool`, exact consumed
index sets, and lifecycle messages. A proven contiguous-prefix watermark
remains a compatibility path. A pool request identifies the indexes to join
and sort, but it never asks the cost stage to calculate an index. `wait_for`
returns the values from the same bounded wait so the bucket join and ordinary
planner do not repeat the point lookups. The request response reports accepted,
already-complete, and rejected pool counts, queue depth, and producer coverage.
DataLoader workers only consume completed plans and load payload samples; they
do not own a producer, claim manifest rows, or write cost shards.

`CostReader.get()` may poll the manifest or wait on a completion notification,
but it never invokes `cost_row`, `cost_fn`, starts a producer, or changes the
shuffle/order policy. A request for an index outside the declared local shard,
or for a row that is neither published nor durably failed by the deadline,
raises an explicit error with scope and producer status. The target protocol
has no per-index production request or read-triggered compatibility path.

Reader registration is validated against the producer's current scope and
identity under the producer lock. Readers may join an active producer (or
replay a completed producer) only when those declarations match; registration
after cancellation, failure, or producer close is rejected. `close()` closes
all attached reader views, including readers constructed directly with the
producer, while `cancel()` wakes existing waiters before the worker finishes
its current callback. `cancel()` only requests that prompt transition; the
rank-local producer lease remains held until the callback actually exits.
`close(drain=False)` cancels the remaining cursor and joins that worker, so it
may wait for an uninterruptible callback but guarantees that the caller-owned
manifest handle is no longer in use when it returns.

## Cost and bucket pipeline

The target cross-process design lets cost and length bucketing share one
request runtime (lifecycle, keyed completion, queue accounting, backpressure,
cancellation, status, and error transport), while keeping distinct stage/result
contracts. The currently shipped in-process path instead reuses `CostReader`
completion and error semantics from a bounded single-thread bucket executor;
the dedicated request runtime remains integration work:

```text
whole local shard
    -> cost_row -> cost_fn -> CostManifest(index -> cost)
    -> [epoch order + pool membership]
       -> keyed cost join -> cost sort -> BucketPool
       -> memory-budget planner -> batches
```

The bucket stage consumes published cost rows; it never calls `cost_row` or
`cost_fn` again. A pool is complete only when every requested index has either
a published cost or a sticky failure. It must not infer completion from a
contiguous cost frontier because the producer may publish out of order after
internal parallel work.

The bucket key is epoch-local and includes at least
`(rank_id, epoch, order_id/seed, pool_id, bucket_config_version)`. Pool
membership and ordering are therefore allowed to change between epochs while
the cost manifest remains reusable. Bucket output is not stored in the cost
manifest. If bucket results need durability for replay, they use a separate
derived-manifest namespace keyed by that bucket identity; a missing or stale
derived result is rebuilt from the cost manifest.

In the target runtime, bucket joins and sorting may execute asynchronously when
sorting throughput warrants it. They have a separate queue and status counter
so a slow sort cannot be misreported as a slow cost function. Today the
planner-owned executor provides that bounded overlap and emits bucket-specific
diagnostics. The planner still owns final memory-budget packing, tail handling,
and DDP shape coordination.

## State and failure semantics

The producer state is monotonic at the session level:

```text
IDLE -> STARTING -> RUNNING -> COMPLETED
                    |            \
                    |             -> CANCELLED
                    -> FAILED
```

`RUNNING` may expose a `DEGRADED` flag when individual indexes have retryable
failures. Structural errors are fail-fast: invalid cost capability, identity
mismatch, an incompatible manifest context, an unpicklable configuration, or
an invalid local-shard declaration stops startup.

For each index, the producer records stage and attempt metadata. A
`cost_row` or `cost_fn` exception is retried only under the configured policy;
after exhaustion, that index is durably marked failed with the original cause,
stage, and coverage metadata. The reader re-raises the same failure for that
index. It never invokes a foreground fallback and never silently skips a
sample. A workflow that accepts sparse coverage must opt into a separately
named policy and make the resulting sample-set change explicit.

Manifest publication errors are distinct from cost-function errors. The
producer retries publication when configured, but an index is not considered
complete until its row is durable. A terminal publication error fails the
producer (and wakes readers) instead of allowing a reader to treat the row as
missing.

Bucket failures raise `CostBucketError` carrying `pool_id`, epoch/order
identity, a bounded preview of the affected indexes, and the failing stage
(`join` or `sort`). For pools larger than the in-memory preview cap,
`index_count` and `indexes_truncated` report the complete pool size without
retaining the full index sequence in the exception or diagnostic record.
Generated pool IDs include rank, epoch/seed, bucket configuration version, and
pool number; the structured error also carries the scope digest. The original
reader/producer exception identity is available as `cause` without retaining
its traceback frames, and the failure cannot be converted into an empty bucket.
Producer cancellation remains the typed
`CostProducerCancelled` outcome rather than being wrapped as a bucket error.
Producer death and terminal errors wake every blocked reader. All waits have finite,
configurable deadlines; timeout diagnostics include rank, scope, producer
state, requested pool/indexes, published coverage, queue depth, and the last
stage error.

## Manifest identity and purity

Every cost manifest is bound to a complete `CostIdentity` containing at least:

- `rank_id` and `world_size`;
- `sharding_version` and the immutable `dataset_revision`;
- stable sample-identity/schema and `cost_row`/`cost_fn` implementation
  versions;
- tokenizer, codec, model/checkpoint, and runtime versions that can change the
  numerical cost;
- manifest schema/version and the local-shard scope digest.

Rank and sharding fields are mandatory even when a particular function is
currently sample-intrinsic: this design's cost contract is rank-local, and a
future rank-local dependency must not accidentally reuse another rank's row.
`epoch`, shuffle seed, sampler order, and bucket configuration are deliberately
not part of `CostIdentity`.

The cost capability must declare that its output is pure with respect to
epoch, seed, sampler order, and pool membership. Bind/start performs a
purity guard: a cost provider that declares those inputs as dependencies is
rejected rather than producing a manifest that would be invalid across
epochs. If the cost really changes with one of them, it requires a new
explicitly versioned cost identity and cannot use this cross-epoch manifest.

## Strict cost capabilities

The implicit `cost_row -> __getitem__` fallback is not part of this protocol.
Cost domains are declared explicitly:

```python
CostSpec.from_row(row_cost_fn)       # requires CostRowProvider
CostSpec.from_sample(sample_cost_fn) # producer-only payload access
```

`from_row` is intended for cheap metadata and is validated during bind/build. A
composition or view may forward it only when it preserves the cost-relevant
row semantics. A transforming wrapper must declare how it recomputes the cost
capability. Missing capability names the offending wrapper in the startup
error instead of failing inside a DataLoader worker.

`from_sample` is the explicit escape hatch for costs that require decoding a
payload or running a model. It is allowed only in the producer-owned execution
context (the shipped background thread, or an explicitly dedicated producer
process) and is never a reason for the planner or a DataLoader worker to load a
full sample.

## DDP and DataLoader boundaries

Each rank computes and publishes only its own local shard. Producers perform no
collectives and do not wait for another rank's cost frontier. The orchestrator
must nevertheless synchronize the number of planned training steps and the
batch shape/tail policy. A rank whose producer is slower may block its own
planner, but it must surface a rank-local warning and participate in the
orchestrator's explicit timeout/fail-fast policy rather than silently changing
the global sample order.

For the default windowed planner, the orchestrator creates a dedicated planner
process group containing the same training ranks, in the same rank order, before
any DataLoader iterator is entered. `LoadingPlan.batching` receives that group
as `planner_process_group`. At each iterator start, one declaration handshake on
the quiescent default group verifies that every rank selected the same planner
group before any rank enters it. The orchestrator must complete this iterator
preflight in the same order on every rank and before model collectives resume.
All subsequent planner count and preflight collectives use the planner group;
the default process group then remains reserved for model collectives. The loader
never calls `dist.new_group()` lazily: group creation is itself collective and
would be vulnerable to rank-dependent DataLoader entry order. If a multi-rank
window plan has no explicit planner group, it fails before planning rather than
silently scanning the whole local shard. Explicit `distributed_plan_sync="epoch"`
is available as a conservative full-rank planning mode and is expected to have
full-rank first-step latency.

A separate planner group does not remove the backend's global ordering
requirement across process groups. The orchestrator must invoke planner and
model collectives in the same order on every rank, must not overlap collectives
from different groups on independent threads, and must wait for asynchronous
work before entering the other group. Multiple loaders must be started and
consumed in the same rank-global order. Early termination is likewise an
orchestrator-owned quiescent-boundary operation: closing one iterator releases
its local nested planner and bucket resources, but cannot safely enter a
rank-local cancellation collective or wake a peer that no longer reaches the
same planner window. In multi-rank iteration, closing only one rank early is a
protocol violation and may leave peers blocked at their next planner window;
all ranks must stop at the same orchestrated quiescent boundary.

The planner/coordinator sends cost progress and bucket pool requests from the
main process. DataLoader worker lifecycle is independent of producer
lifecycle; worker restart must not cause cost recomputation or manifest
mutation.

The shipped producer is thread-backed, so a rank must not fork DataLoader
workers after that producer is active: inherited Python/SQLite locks are not a
valid process boundary. The runtime rejects an effective `fork` context while
any `CostProducer` worker is live. Concurrent training must use
`multiprocessing_context="spawn"` or `"forkserver"` (or `num_workers=0`), and
every rank must make the same choice. A dedicated producer-process deployment
keeps the same rule inside the process that owns its manifest handle.

Two process-backed entry points remove that constraint from the training
process without changing the manifest protocol. `SubprocessCostProducer`
spawns a dedicated producer child (always with the `spawn` multiprocessing
context) from a lightweight descriptor — manifest path, context/identity,
rank, scope, and picklable callbacks — and the child constructs its own
manifest and producer handles; the parent keeps only the child-process handle
(`wait`/`poll`/`stop`, plus a best-effort read of the durable session marker)
and no producer thread, so an effective `fork` loader context stays valid in
the training process. `ManifestCostSource.spawn_producer(...)` is the facade
convenience that reuses the source's manifest descriptor, declared scope,
identity, and `sample_id`. Callbacks must be importable module-level functions
or picklable objects because they cross the spawn boundary; from a REPL or
notebook use the CLI instead. The equivalent standalone process is
`python -m anydataset.dataset.cost.produce`, which resolves callbacks by
dotted import path (`module:attribute`), builds the scope from
`--sample-count`/`--scope-indexes`, runs the whole shard to its terminal
state, and exits `0` only on `COMPLETED`. The child is a daemon: the OS
releases the rank-local lease if the parent dies, and `stop()` terminates it
abruptly, leaving already-durable rows and a replayable JSONL tail.

## Observability and slow-producer diagnostics

Producer and bucket events carry the identifiers applicable to that event:
`rank_id` and `scope_digest` for producer work, `epoch` and `pool_id` for bucket
work, and `index` for per-index failures. The implemented runtime records:

- time from producer start to first published cost and to complete local-shard
  coverage;
- per-stage count, total, average, and latest latency for `cost_row`, `cost_fn`,
  manifest publication, bucket join, and bucket sort;
- published and consumer rates for the current rank-local producer lifecycle;
- reader wait count, cumulative wait time, timeout diagnostics, and bucket-pool
  wait time; a bucket executor can wait speculatively while earlier pools are
  still ready, so reader waits are publication-latency diagnostics rather
  than bucket foreground-stall counters;
- loader-local length-bucket demand, ready-at-demand, blocked-at-demand,
  failed-demand, cancelled-demand, and synchronous demand-wait counters. The
  four outcomes are mutually exclusive, so an already-failed future is never
  reported as ready and cancellation cannot pollute the foreground-stall gate.
  Bucket join/sort stage totals are recorded on the same collector, while each
  pool keeps a unique rank/scope/consumer/epoch/stream/config identity across
  sibling loaders, audit, and failure events;
- non-lossy request/hit/wait counters, split at the first yielded batch into
  waits completed before and after that observable boundary; a bounded
  256-event diagnostic ring additionally records the requested index and its
  canonical local-shard position, producer cursor/publication state at miss
  and resolution, publication-buffer depth, and the active producer stage;
- optional exact-index coverage lag, pending publication depth, and producer
  coverage; consumption fields are unset or advisory when no coordinator report
  is available;
- distinct reported consumption versus published coverage (coverage lag), the
  raw index high-water mark for diagnostics, and computed-but-not-consumed rows;
  the legacy prefix report forms a set union with exact reports, and
  shuffled/bucketed order never treats `max(index) + 1` as contiguous
  consumption;
- failed-index and failed-pool coverage.

The producer emits a `cost_producer_slow` warning when a reader wait or sustained
coverage lag exceeds the configured threshold. The warning includes the
dominant stage, aggregate stage counters, waiting/current index, producer and
consumer rates, and local frontier lag. A reader wait is explicitly marked as
having unknown foreground/background scope. `bucket_stage_slow` identifies
background join/sort work, while `bucket_demand_slow` identifies the narrower
case where the foreground planner actually blocks waiting for that work.
Warnings are throttled per epoch/reason/stage. Producers deliberately perform no
cross-rank collective, so rank-median/outlier aggregation belongs to the
orchestrator over these rank-tagged events. These warnings are diagnostic only;
they do not enable a fallback, skip rows, or alter shuffle semantics. Terminal
timeouts remain errors.

The wait-event ring is diagnostic, not an acceptance counter: eviction is
reported, and timeouts still fail the benchmark directly. A wait event's
position gap is `scope_position + 1 - producer.next_position`; it does not use
request count as a frontier, because request order changes under shuffle and
pool prefetch. Positive values mean the canonical producer cursor had not yet
covered the requested row. Non-positive values identify a publication or
visibility delay after that cursor position. Producer and consumer average
rates alone never prove that no individual request stalled.

The first-batch target is overlap, not zero latency: producer startup and its
first publication batch run concurrently with planner/DataLoader setup. A
reader may wait until the batch containing its index commits. The irreducible
cost-function latency is measured separately from IPC, batched manifest
publication, bucket, and worker startup time.

For a cold length-bucket pass, the strict performance boundary is the first
batch returned to the caller on each rank. Any pool demand that blocked before
that boundary is startup latency. After that boundary,
`blocked_at_demand_count` must not increase when the producer is expected to
stay ahead. A speculative executor wait may still complete after the first
yield without failing this gate if its future is ready when the foreground
planner demands it. Failed or cancelled pool demands always fail acceptance,
and the outcome counters must partition the total demand count. Non-bucket
ordered cost-aware planning has no executor read-ahead and continues to use
post-first-yield reader waits as its foreground signal. Every rank evaluates
its own first-yield boundary; the producer and bucket paths introduce no new
collective.

## Cross-Process Session Handshake

An in-memory `CostProducerStatus` wakes readers in the same process, but it
cannot carry a terminal reason to a detached reader in another process. The
rank-local manifest therefore keeps one atomic session snapshot at
`producer-session.rank-N.json`. It is deliberately separate from the durable
cost rows and SQLite index: it describes one producer lifecycle, not one
sample.

The snapshot contains a schema version, a fresh opaque `session_id`, phase,
rank/world size, scope digest, complete `CostIdentity`, timestamps, final
coverage counters, and an optional structured terminal error. The identity and
scope fields are checked against the reader's declaration before the phase is
trusted. Rank N never reads rank M's snapshot, and a different scope or cost
identity is rejected rather than treated as a cache miss.

Lifecycle ordering is the key invariant:

```text
acquire exclusive rank lease
    -> atomically publish STARTING/RUNNING(session_id)
    -> calculate and durably publish rows/failures
    -> validate whole-shard coverage
    -> atomically publish COMPLETED/CANCELLED/FAILED(session_id)
    -> release exclusive rank lease
```

The marker is not updated for every row. Startup and terminal writes are
bounded, atomic snapshots, so the hot path remains cost-row calculation plus
one durable publication per bounded cost batch. The terminal marker is published while the
producer lease is still held. A crash can therefore leave only an old
`STARTING`/`RUNNING` marker; once the process dies, the OS releases the lease
and a detached reader can distinguish that stale owner from a healthy, slow
callback.

Detached-reader handling is:

1. Return a durable cost row immediately, or raise its durable per-index
   failure.
2. Read and validate the rank-local session snapshot. Corrupt JSON, an unknown
   schema, or identity/scope mismatch raises `CostManifestMismatch`.
3. For `STARTING`/`RUNNING`, probe the rank lease. An active lease means wait
   with bounded polling and a slow-producer warning; no lease means raise a
   stale-session `CostProducerError` immediately.
4. For `COMPLETED`, require requested coverage and raise an explicit coverage
   error if it is absent. For `FAILED`, raise `CostProducerError` with the
   recorded terminal reason. For `CANCELLED`, raise `CostProducerCancelled`.
5. If a new `session_id` appears while waiting, discard the previous terminal
   interpretation and evaluate the new snapshot. An old terminal marker is
   never reused for a later session.

The existing public status and exception types are sufficient. The JSON
snapshot and its parser are internal until a caller needs a stable public
cross-process status contract; publishing a new dataclass prematurely would
couple training code to the on-disk schema. The session protocol needs tests
for terminal propagation, stale `RUNNING` after process death, active-lease
waiting, replacement by a new session, rank isolation, corruption, identity
mismatch, and the reader's one-time persisted-identity validation latch.

## Migration stages

The first four stages are implemented in the current library surface. The
remaining items are deliberately caller/orchestrator work rather than hidden
DataLoader behavior:

1. **Completed:** typed cost domains, complete `CostIdentity`, startup
   capability/purity validation, and removal of the silent `__getitem__`
   fallback.
2. **Completed:** read-only `CostReader` plus an explicit per-rank
   `CostProducer`, with durable rows, sticky failures, identity checks, and
   bounded waits.
3. **Completed:** continuous traversal of the declared whole local shard,
   restart by rescanning the scope and skipping durable coverage, cancellation,
   retries, batched rank-local publication, and stage-specific diagnostics. The
   explicit producer does not use per-row claims. The shipped producer is
   thread-backed; a process-per-rank launcher remains the orchestrator's
   responsibility.
4. **Completed (in-process):** length bucketing reuses the reader and waits
   once per pool before its independent join/sort work. Bucket output remains
   separate from the cost manifest. A standalone cross-process `BucketReader`
   or durable derived bucket namespace is not yet exposed.
5. **Remaining integration:** wire producer startup, lifetime, and explicit
   local-shard declarations into the training orchestrator, and make
   DataLoader/worker setup consume the reader without owning producer state.
6. **Completed validation:** tests cover explicit producer/reader startup,
   rank-local scope, lag warnings, timeout/error propagation, removal of
   producer-side claim/prefetch entrances, and the shared manifest/store I/O
   failure modes.
