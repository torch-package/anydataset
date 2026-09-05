# Cost Producer Design

> Status: implemented core contract. `CostProducer` now advances a complete
> rank-local scope independently of the planner, and `CostReader`/bucketing
> only wait for and read published rows. The current producer is a
> caller-owned background thread; process-per-rank orchestration, the
> dedicated cross-process bucket request API, and migration of older tests are
> still integration work. The sections below describe the implemented
> behavior and the remaining boundaries explicitly.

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

There is one producer process per `(rank, local-shard scope, cost identity)` by
default. It opens its own manifest handle and writes only the manifest shard
for that rank. The planner (or a rank-local coordinator) owns a read-only
`CostReader`. Creating or destroying a DataLoader does not implicitly start or
stop the producer. A producer can serve multiple loaders on the same rank when
they declare the same immutable scope and cost identity.

```text
rank r
  CostProducer process
    canonical local-shard cursor
      -> cost_row -> cost_fn -> publish
             |                    |
             |          rank-r CostManifest shard
             |                    |
             +----------> CostReader (read-only)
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

At `start`, the producer validates the scope and manifest identity, resumes
any valid claim/publish state, and advances a single canonical cursor through
every index in the local shard. It keeps computing while the control queue is
empty and exits only after all indexes are durably published or durably marked
failed. Production has no lookahead quota, priority lane, non-sequential jump,
or read-triggered computation in the target protocol.

The producer may use an internal bounded work queue to cap memory and payload
decoding concurrency. This is an implementation backpressure limit, not a
semantic limit on how far production may advance. Queue saturation is
observable and must never drop an index.

Already published rows are skipped after identity verification. A restart
resumes from the persisted cursor/claim table; it does not invalidate rows
that were published before the restart.

### Consumer overlap

The planner and DataLoader are allowed to start before the local shard is
complete. The first plan waits for the costs required by its requested pools,
with a finite deadline. Once a cost row is published, it is available to all
later epochs without recomputation. The normal steady state is therefore a
producer that stays ahead of the DataLoader watermark; a lagging producer is a
diagnostic condition, not a reason to change shuffle semantics or skip costs.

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
    def wait_for(self, indexes: Iterable[int], *, timeout: float | None = None) -> None: ...
    def try_get(self, index: int) -> int | None: ...
    def report_consumed(self, watermark: int) -> None: ...
    def status(self) -> CostReaderStatus: ...
    def close(self) -> None: ...

class BucketReader:
    def declare_epoch(self, epoch: int, *, order_id: str, seed: int) -> None: ...
    def request_pool(self, pool_id: str, indexes: Iterable[int], *, epoch: int) -> RequestId: ...
    def get_pool(self, request_id: RequestId, *, timeout: float | None = None) -> BucketPool: ...
```

The coordinator sends `declare_epoch`, batched `request_pool`, consumed
watermarks, and lifecycle messages. A pool request identifies the indexes to
join and sort, but it never asks the cost stage to calculate an index. The
request response reports accepted, already-complete, and rejected pool counts,
queue depth, and the producer coverage watermark. DataLoader workers only
consume completed plans and load payload samples; they do not own a producer,
claim manifest rows, or write cost shards.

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
its current callback.

## Cost and bucket pipeline

Cost and length bucketing share one producer runtime (lifecycle, keyed
completion, queue accounting, backpressure, cancellation, status, and error
transport), but they remain distinct stages with distinct result contracts:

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

Bucket joins and sorting may execute asynchronously in the same runtime when
sorting throughput warrants it. They have a separate queue and status counter
so a slow sort cannot be misreported as a slow cost function. The planner
still owns final memory-budget packing, tail handling, and DDP shape
coordination.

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
payload or running a model. It is allowed only in the producer process and is
never a reason for the planner or a DataLoader worker to load a full sample.

## DDP and DataLoader boundaries

Each rank computes and publishes only its own local shard. Producers perform no
collectives and do not wait for another rank's cost frontier. The orchestrator
must nevertheless synchronize the number of planned training steps and the
batch shape/tail policy. A rank whose producer is slower may block its own
planner, but it must surface a rank-local warning and participate in the
orchestrator's explicit timeout/fail-fast policy rather than silently changing
the global sample order.

The planner/coordinator sends cost progress and bucket pool requests from the
main process. DataLoader worker lifecycle is independent of producer
lifecycle; worker restart must not cause cost recomputation or claim-table
mutation.

## Observability and slow-producer diagnostics

All producer and bucket events carry `rank_id`, `scope_digest`, `epoch` (when
applicable), `pool_id` (for bucket work), `index` (for per-index failures),
`stage`, and a correlation/request id. At minimum, record:

- time from producer start to first published cost and to complete local-shard
  coverage;
- per-stage latency and throughput for `cost_row`, `cost_fn`, manifest
  publication, scheduler/queue wait, bucket join, and bucket sort (p50/p95/p99);
- published costs per second per rank, manifest hit ratio, and restart/resume
  counts;
- reader wait-time distribution, timeout count, and bucket-pool wait time;
- `consumer_watermark - published_coverage` (coverage lag), in-flight queue
  depth, and computed-but-not-consumed rows;
- failed-index and failed-pool coverage.

The coordinator emits a `cost_producer_slow` warning when a reader waits longer
than `warn_after_ms`, when coverage lag grows for `lag_window`, or when the
producer falls below the configured expected throughput. The warning includes
the slowest stage and its p95, the oldest waiting index/pool, producer and
consumer rates, and the rank delta from the fastest rank. A separate
`bucket_stage_slow` warning identifies join/sort bottlenecks. These warnings
are diagnostic only; they do not enable a fallback, skip rows, or alter
shuffle semantics. Terminal timeouts remain errors.

The first-batch target is overlap, not zero latency: producer startup and first
window computation run concurrently with planner/DataLoader setup, and the
irreducible cost-function latency is measured separately from IPC, manifest,
bucket, and worker startup time.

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
   restart/resume through the manifest claim state, cancellation, retries, and
   stage-specific diagnostics. The shipped producer is thread-backed; a
   process-per-rank launcher remains the orchestrator's responsibility.
4. **Completed (in-process):** length bucketing reuses the reader and waits
   once per pool before its independent join/sort work. Bucket output remains
   separate from the cost manifest. A standalone cross-process `BucketReader`
   or durable derived bucket namespace is not yet exposed.
5. **Remaining integration:** wire producer startup, lifetime, and explicit
   local-shard declarations into the training orchestrator, and make
   DataLoader/worker setup consume the reader without owning producer state.
6. **Remaining validation:** replace legacy tests that assert automatic
   producer creation, per-index prefetch, foreground cost callbacks, or
   shuffle fallback with tests for explicit producer/reader startup,
   rank-local scope, lag warnings, timeout/error propagation, and DDP step
   contracts.
