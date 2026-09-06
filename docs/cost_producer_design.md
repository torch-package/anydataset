# Cost Producer Design

> Status: implemented. `CostProducer` advances a complete
> rank-local scope independently of the planner, and `CostReader`/bucketing
> only wait for and read published rows. The shipped producer is a
> caller-owned background thread in the rank process that creates it. An
> orchestrator may place that handle in a dedicated process per rank, but that
> process placement is deployment policy rather than an implicit library
> behavior. Length bucketing is the implemented bounded, in-process read-side
> stage. The sections below describe the implemented behavior and its explicit
> boundaries.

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
sequence and never change the producer's scope. Caller-mutable iterables are
snapshotted at startup (or at an explicit revision boundary), while the
canonical contiguous form retains an immutable `range` so its resident index
storage is O(1). Scope identity still streams every owned index once into the
canonical digest. An append-only dataset change creates a new scope declaration
after the current epoch rather than changing the index universe in place.

The entries are logical indexes in the dataset view consumed by the producer
and loader. `LocalShardScope.contiguous(sample_count, rank_id=..., world_size=...)`
constructs the canonical contiguous ownership used by the built-in map-style
datasets. It does not inspect a custom sampler or a custom `_shuffle()` override.
Those integrations must provide an explicit complete scope with exactly the
same stable ownership, and must keep that ownership fixed across epochs. The
manifest records stable sample identity as well, so a changed source revision
cannot reuse a row accidentally.

## Topology

There is one producer handle per `(rank, local-shard scope, cost identity)` in
the owning rank process by default. The shipped handle runs a background
thread, opens the manifest in that process, and writes only that rank's
manifest shard. A deployment may instead create the handle inside a dedicated
producer process for the rank; in that topology the manifest must also be
opened in that process, and only path/context/rank configuration should cross
the process boundary. The planner (or a rank-local coordinator) owns a
read-only `CostReader`. Creating or destroying a DataLoader does not implicitly
start or stop the producer. A producer can serve multiple loaders on the same
rank when they declare the same immutable scope and cost identity.

When several distributed loaders share the default process group, their
iterators are separate collective lanes from the application's point of view.
Every rank must enter those iterators in the same stable order; identical
`plan_identity` values do not establish ordering or create a new process group.
Do not overlap planner collectives from different loaders or interleave them
with model collectives. A dedicated planner process group is required for a
different ordering policy, and is outside this implementation.

A multi-rank `torch.distributed` process group is authoritative for rank
ownership. `ANYDATASET_SHARD_COUNT` / `ANYDATASET_SHARD_INDEX` may remain
present only when they exactly match `(world_size, rank)`; a conflicting worker
override is carried through the planner configuration sentinel so every rank
fails before planning instead of silently duplicating, omitting, or hanging on
a shard. Construction uses the process-group topology while that synchronized
validation is pending. The existing single-rank isolated materializer/filter worker is the
explicit exception: its model group is `(1, 0)` while the private dataset shard
override retains outer worker ownership.

The standard loader setup and preflight sentinels cannot protect an arbitrary
custom `_shuffle()`/`_planning_length()` hook that raises on one rank before
entering its own collective while another rank has already entered it. Such
hooks must perform matching local validation and enter collectives in the same
order on every rank; otherwise the hook violates the caller-owned DDP
contract.

```text
rank r
  rank process: CostProducer + background thread
    canonical local-shard cursor
      -> cost_row -> cost_fn -> bounded publication buffer
                                  |
                         batched JSONL + SQLite commit
                                  |
                         rank-r CostManifest shard
                                  |
                         CostReader (read-only)
                                  |
                epoch order + bounded pool waits
                                  |
                    Bucket stage (read-side executor)
                                  |
                              planner
                                  |
                           DataLoader workers
```

The orchestrator must construct a replayable rank-local scope before starting
the producer. Built-in map-style ownership uses `LocalShardScope.contiguous()`;
a custom sampler or ownership override must materialize the complete explicit
index sequence instead. A DataLoader sampler is not automatically a producer
scope and may not silently become one. A reader request outside its declared
scope fails with `CostScopeError` rather than changing ownership.

## Producer scheduling

### Continuous whole-shard lane

At `start`, the producer validates the scope and manifest identity, preserves
any valid durable cost/failure rows, and advances a single canonical cursor
through every index in the local shard. It keeps computing while the control
queue is empty and exits only after all indexes are durably published or
durably marked failed. Production has no lookahead quota, priority lane,
non-sequential jump, or read-triggered computation.

The producer keeps a bounded publication buffer to amortize JSONL and SQLite
durability overhead. `publish_batch_size` defaults to 256 and may be reduced
when lower visibility latency matters more than write throughput. The buffer
does not add payload-decoding concurrency and is not a semantic limit on how
far production may advance. Its current depth is observable and no index is
dropped on saturation.

Already published rows and durable failures are skipped after identity
verification. A restart traverses the declared scope again and advances past
that durable coverage; the explicit producer has no persisted cursor or
per-row claim table. Claims belong only to the separately named legacy demand
writer APIs. Restart never invalidates rows published by an earlier session.

### Consumer overlap

The planner and DataLoader are allowed to start before the local shard is
complete. The first plan waits for the costs required by its requested pools,
with a finite deadline. Once a cost row is published, it is available to all
later epochs without recomputation. The normal steady state is therefore a
producer that satisfies each DataLoader pool without a material reader wait; a
lagging producer is a diagnostic condition, not a reason to change shuffle
semantics or skip costs.

## Read and optional progress protocol

The cost calculation itself is producer-driven. Reader operations wait for and
fetch already published rows; they never name individual indexes for the
producer to compute.

Conceptual interfaces:

```python
class CostProducer:
    def start(self, scope: LocalShardScope, identity: CostIdentity) -> ProducerHandle: ...
    def status(self) -> CostProducerStatus: ...
    def cancel(self) -> None: ...
    def close(self, *, drain: bool = True) -> None: ...

class CostReader:
    def get(self, index: int, *, timeout: float | None = None) -> int: ...
    def wait_for(self, indexes: Iterable[int], *, timeout: float | None = None) -> None: ...
    def try_get(self, index: int) -> int | None: ...
    # Optional coordinator telemetry for a proven monotonic raw-index prefix.
    def report_consumed(self, watermark: int) -> None: ...
    def status(self) -> CostReaderStatus: ...
    def close(self) -> None: ...
```

The planner's main process calls `declare_epoch`, one bounded
`wait_for(indexes)` per planning window or bucket pool, and then point lookups.
The bucket pool identifies the indexes to join and sort locally, but the wait
never asks the cost stage to calculate an index. DataLoader workers only consume
completed plans and load payload samples; they do not own a producer, claim
manifest rows, or write cost shards. Producer `cancel`/`close` remains an
orchestrator lifecycle operation, not a planner message.

`report_consumed(watermark)` is optional coordinator telemetry. Its argument is
an exclusive raw-index high-water mark and is only a valid coverage proxy when
the coordinator can prove a monotonic index-prefix traversal. The planner does
not synthesize it from batches: after shuffle, selection, or length bucketing,
`max(batch_index) + 1` can greatly overstate consumed prefix coverage and emit a
false producer-lag warning. When that proof is unavailable, omit the report;
actual `CostReader.wait_for()` latency and producer stage metrics are the
authoritative automatic slow-producer signals.

`CostReader.get()` may poll the manifest or wait on a completion notification,
but it never invokes `cost_row`, `cost_fn`, starts a producer, or changes the
shuffle/order policy. A request for an index outside the declared local shard,
or for a row that is neither published nor durably failed by the deadline,
raises an explicit error with scope and producer status. The reader protocol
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

Cost and length bucketing share `CostReader` completion, bounded-wait,
cancellation, status, and error semantics while keeping distinct stage/result
contracts. The shipped bucket path uses a bounded single-thread read-side
executor and no separate producer:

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

Bucket joins and sorting execute asynchronously in the planner-owned executor.
Its bounded future queue and bucket-specific diagnostics keep a slow join or
sort from being misreported as a slow cost function. The planner still owns
final memory-budget packing, tail handling, and DDP shape coordination.

## State and failure semantics

The producer state is monotonic at the session level:

```text
IDLE -> STARTING -> RUNNING -> COMPLETED
                    |            \
                    |             -> CANCELLED
                    -> FAILED
```

`RUNNING` may expose a `DEGRADED` flag when individual indexes have retryable
failures, but the default terminal policy is strict: a producer with any
durable per-index failure ends in `FAILED`, not `COMPLETED`. Structural errors
are fail-fast: invalid cost capability, identity mismatch, an incompatible
manifest context, an unpicklable configuration, or an invalid local-shard
declaration stops startup. The only opt-in exception is
`CostProducer(..., allow_degraded=True)`, which makes a `COMPLETED` marker with
`status.degraded=True` explicit; readers still raise the typed failure for the
affected index.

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
identity, the affected indexes, and the failing stage (`join` or `sort`). The
original reader/producer exception is available as `cause`, and the failure
cannot be converted into an empty bucket. Producer death, cancellation,
and terminal errors wake every blocked reader. All waits have finite,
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

The loader still accepts a plain callable or row-domain `CostSpec` as an
explicit compatibility path. That path emits `RuntimeWarning` at construction
and executes synchronously in the planner; it is not a `CostProducer` /
`CostReader` implementation. A reader miss never switches to that path, and
length bucketing rejects it because bucket cancellation requires a
cancel-aware reader (or already precomputed costs).

## DDP and DataLoader boundaries

Each rank computes and publishes only its own local shard. Producers perform no
collectives and do not wait for another rank's cost frontier. The orchestrator
must nevertheless synchronize the number of planned training steps and the
batch shape/tail policy. A rank whose producer is slower may block its own
planner, but it must surface a rank-local warning and participate in the
orchestrator's explicit timeout/fail-fast policy rather than silently changing
the global sample order.

For the default DDP process group, an epoch loader follows one fixed pre-yield
sequence: `mode agreement -> setup -> full rank-local plan/count -> final
preflight -> first yield`. Setup failures (including refresh and epoch
declaration) are transported by a sentinel before dataset-owned planning
collectives. The rank-local plan is then fully materialized, so its first reader
wait and any later bounded waits happen before the plan-count collective. After
count/tail validation, accepted-plan observers and diagnostics are preflighted
on every rank; only the final sentinel permits the first batch. The loader
passes a deterministic `plan_identity` containing dataset/type and epoch/order
configuration through the existing mode handshake. A mismatch fails all ranks
before consuming plans; rank and process identity are deliberately excluded.

The planner main process declares epoch/order metadata and performs bounded
reader waits for planning windows or bucket pools. It does not automatically
publish a consumption watermark. DataLoader worker lifecycle is independent of
producer lifecycle; worker restart must not cause cost recomputation, demand
submission, or manifest mutation.

## Observability and slow-producer diagnostics

Producer and bucket events carry the identifiers applicable to that event:
`rank_id` and `scope_digest` for producer work, `epoch` and `pool_id` for bucket
work, and `index` for per-index failures. The implemented runtime records:

- time from producer start to first published cost and to complete local-shard
  coverage;
- per-stage count, total, average, and latest latency for `cost_row`, `cost_fn`,
  manifest publication, bucket join, and bucket sort;
- published rate, plus optional coordinator-reported consumer rate when a
  monotonic watermark is valid;
- reader wait count, cumulative wait time, timeout diagnostics, and bucket-pool
  wait time;
- optional watermark-derived coverage lag, pending publication depth, and producer
  coverage; watermark fields are unset or advisory when no coordinator report
  is available;
- failed-index and failed-pool coverage.

The producer emits a `cost_producer_slow` warning when an actual reader wait
exceeds the configured threshold. It may also warn on sustained coverage lag
when an external coordinator supplied a valid monotonic watermark. The warning
includes the dominant stage, aggregate stage counters, waiting/current index,
producer rate, and any valid optional consumer telemetry. A separate
`bucket_stage_slow` warning identifies join/sort bottlenecks. Producers
deliberately perform no cross-rank collective, so rank-median/outlier aggregation
belongs to the orchestrator over these rank-tagged events. These warnings are
diagnostic only; they do not enable a fallback, skip rows, or alter shuffle
semantics. Terminal timeouts remain errors.

The first-batch target is overlap, not zero latency: producer startup and its
first publication batch run concurrently with planner/DataLoader setup. A
reader may wait until the batch containing its index commits. The irreducible
cost-function latency is measured separately from IPC, batched manifest
publication, bucket, and worker startup time.

## Cross-Process Session Handshake

An in-memory `CostProducerStatus` wakes readers in the same process, but it
cannot carry a terminal reason to a detached reader in another process. The
rank-local manifest therefore keeps one atomic session snapshot at
`producer-session.rank-N.json`. It is deliberately separate from the durable
cost rows, claim log, and SQLite index: it describes one producer lifecycle,
not one sample.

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
couple training code to the on-disk schema. Tests cover terminal propagation,
stale `RUNNING` after process death, active-lease waiting, replacement by a new
session, rank isolation, corruption, identity mismatch, and the reader's
one-time persisted-identity validation latch.

## Implementation status

The runtime and validation stages are implemented in the current library
surface. Deployment remains explicit caller/orchestrator work rather than
hidden DataLoader behavior:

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
4. **Completed:** length bucketing reuses the reader and waits
   once per pool before its independent join/sort work. Bucket output remains
   separate from the cost manifest and execution remains in the bounded
   planner-owned executor.
5. **Completed:** tests cover explicit producer/reader startup, immutable
   rank-local scope, reader waits and stage diagnostics, timeout/error
   propagation, strict versus explicitly degraded completion, cancellation,
   leases, and DDP planning contracts.
6. **Caller integration:** the training orchestrator starts and closes one
   producer per rank, supplies the explicit local-shard declaration, and passes
   only its reader to loader planning. The library does not infer that lifecycle
   from DataLoader construction.
