# Public API Boundaries

Optional cross-resource process reuse is documented in
[Reusable reader sessions](reader-session.md):
`anydataset.dataset.reader_session.ReaderSession` and
`LoadingPlan.build(session=..., reader_factory=...)`. The ordinary fixed-dataset
DataLoader remains the default; callers continue to own storage leases.

This document defines which import paths are stable for users and which paths
are internal implementation details. Python may allow importing an internal
module, but only the public paths below are covered by compatibility promises.

## Stability contract

- **Stable public API** follows semantic-versioning expectations.
- **Extension API** is public for advanced integrations, but changes may require
  migration notes when source/provider/runtime contracts evolve.
- **Internal API** is private to anydataset. Do not use it from application code;
  tests may import it to exercise implementation details.

As a rule, stable public names are exported from a package `__all__` and are
documented in README/docs examples. Incidental module attributes are not public
API unless they are listed here.

## Stable public API

Use these paths for application code:

- `anydataset`: top-level dataset construction, specs, presets, filters, and
  language helpers, plus monolingual text and multi-branch machine-translation
  workflow builders.
- `anydataset.types`: canonical sample, item, schema, role, modality, view,
  metadata, source, preset, language types, encoded `FileBytes` payloads, and
  the structured audio-token `SemanticAcousticView` and `SemanticGlobalView`
  mapping contracts.
- `anydataset.presets`: built-in dataset preset classes.
- `anydataset.dataset`: dataset base classes including `AppendOnlyMapStyleABC`
  and `LiveMapStyleABC`, plus `DatasetGrowth`, the `LoadingPlan` builder and immutable `CostBatching`
  planner configuration, index selection, explicit-order `OrderedIndexView`,
  ordered lineage lookup through `select_sample_ids(...)` /
  `MissingSampleIdsError`, `CostContext`, `CostManifest`,
  and the read-only `ManifestCostSource` / detached `CostReader` contract (with
  `CostBucketError` for pool join/sort failures); generic collate
  helpers, fixed `SelectionView`, and morphology
  collate/view contracts, plus `SegmentedDataset` / `DatasetSegment` for
  composing immutable dense segment prefixes. Focused universe and selection
  extension contracts are listed below.
- `anydataset.filter`: cached filter rules, published-prefix `DecisionView` /
  `DecisionStatus`, typed `DecisionRecord` metrics, scalar and batch predicate
  contracts, blocking selection, and online reject / replace filtering.
- `anydataset.store`: canonical store writing; permission-bound view, modality,
  and complete-sample materialization bindings and provider protocols; scalar and batch transform types;
  read-only `inspect_store(...)` / `StoreInfo` metadata inspection without
  exposing private manifest readers;
  transactional item-metadata patches bound to sample identity;
  materialization status and the fixed-prefix segment-backed map-style datasets
  returned by a READ binding's `open()`;
  explicit store migration; payload integrity checks; and retained-file leasing
  and cleanup. A selected input may return a `SelectionView` projected onto the
  committed prefix rather than the bare concatenated segment dataset.
- `anydataset.virtual_disk`: the explicit two-data-slot ring and fixed metadata
  slot for oversized training datasets. `VirtualDisk.staging()` yields a
  `StagingChunk`; `stage.prepare(dataset)` contains opt-in physical-source caches
  under the same lease, closes sources and reclaims scratch before publication.
  `AnyDataset.prepared(cache_dir, max_bytes=...)` is the lower-level caller-owned
  context; it closes rows but does not delete directories or impose a hard quota.
  Scoped datasets are process-local and cannot reopen after close. `VirtualDisk` publishes complete
  prefetched chunks, leases active readers, rotates roles atomically, and
  persists reusable metadata/cost values. Import it from this focused module
  rather than from the top-level facade.
- `anydataset.dataset.cost`: `StreamingCostAdapter` and
  `StreamingMapWindow` provide the bounded pseudo-map cost surface for
  unknown-length iterable sources. Use them instead of fabricating a complete
  `LocalShardScope`.
- `pack_materialization_segments()` and `pack_materializer_fragments()` create a
  new packed root from materialization segments or private resume fragments.
  Segment packing captures the catalog under the source producer lock, releases
  it during normal payload work, and preserves the catalog's `sealed` state
  (a separate pack lock serializes pack/cleanup jobs, and
  `cleanup_source=True` remains exclusive through deletion). Both packers
  merge raw payload bytes without decoding samples; `payload_mode="reuse"`
  instead keeps immutable tar/index shards by hardlink or copy fallback.
  Repacking an unsealed packed segment root reuses stable prefix groups and
  rewrites only its open tail plus newly appended segments. Legacy packed roots
  without the incremental sidecar detect and reuse their historical bare-shard
  prefix when a producer has appended new segments. `target_segment_samples=N`
  adds a soft sample-count bound alongside `group_size`.
  Fragment packing defaults to the legacy variable layout;
  `layout="fixed"` plus `fragment_samples=K` validates a dense prefix and
  records fixed ranges in `layout.json`. Repacking a fixed root with the same
  K rewrites only its tail and variable delta; changing K performs a full
  repartition and emits a `RuntimeWarning`. Fragment packing requires quiescent
  staging; both operations leave source data immutable and return an independent
  snapshot/fork by default. Pass `cleanup_source=True` for a one-shot task that
  removes the quiescent source only after atomic publication; cleanup failures
  are raised with both roots retained for retry. The CLI exposes the same
  contract through `--layout`, `--fragment-samples`, `--payload-mode`,
  `--target-segment-samples`, and `--cleanup-source`.
  When the original segment root is much larger than the newly materialized
  suffix, pass `base=...` (or CLI `--base`) with the earlier packed root; the
  base watermark is copied/linked and only the suffix is packed.
  Interrupted segment packs automatically resume deterministic staging for an
  identical source/base snapshot, output, policy and explicit permissions.
  Completed groups are checkpointed and validated before reuse; incomplete
  groups are rebuilt before atomic root publication. A changed request starts
  separate staging. Legacy random temporary roots are not adopted. See
  [segment pack recovery](online_materializing_view.md#restarting-an-interrupted-segment-pack).
  Fixed-prefix fragments remain physically retained by the online publisher
  for same-K reuse; published variable deltas live in the canonical segment
  catalog and may be reclaimed from staging.
- `anydataset.runtime`: process/device runtime configuration, the
  `resolve_devices(...)` boundary for freezing `"auto"` to concrete visible
  device names before process or location-specific routing, and
  `ProducerHandle` / `ProducerStatus` lifecycle contracts returned by background
  materialization and decision producers.
- `anydataset.provider`: built-in model/provider classes, including canonical
  translation request/provider helpers, the device-aware
  `TranslationProviderFactory`, named audio-tokenizer providers, pinned
  structured audio-tokenizer descriptors/factories, and the
  `audio_view_for_tokenizer(...)` built-in output binding lookup, plus the
  `CosyVoiceTTSProvider` / `PairedCosyVoiceTTSProvider` waveform providers,
  plus the model-neutral `SourceReferenceTTSBackend` /
  `SourceReferenceTTSProvider` complete-sample composition contract, and
  waveform-to-file provider composition with the optional Ogg/Opus encoder.
- `anydataset.provider_service`: provider process server and remote provider /
  filter client factories.
- `anydataset.quality`: quality rule-building utilities for text,
  translation, and speech filters.

Cost-aware loading accepts only read-only `CostSource.get(index)` readers
(or `None` for unit costs). Callbacks, `CostSpec`, sequences and iterables are
rejected at configuration time, including materialization and translation
options. Both `CostSpec` domains are producer-only. Use a persistent manifest
and an optional dedicated cache root:

```python
from anydataset import CostContext, CostManifest, ManifestCostSource
from anydataset import anydataset_cost_home

manifest = CostManifest(
    anydataset_cost_home() / "my-manifest",
    CostContext(signature="my-cost-v1", universe_id="dataset-revision"),
)
```

`anydataset_cost_home()` reads `ANYDATASET_COST_HOME` when set and otherwise
uses the cost subdirectory under `ANYDATASET_HOME`; all DDP ranks sharing a
manifest must use the same override. Cost production runs in one standalone
`anydataset-cost-producer` process per rank-local whole-shard scope. Training
uses only the read-only `ManifestCostSource` facade; it does not construct or
own producer state. Durable rows can be reused across epochs and runs when the
cost identity is unchanged. The producer batches rank-local publication by
default (`publish_batch_size=256`) and flushes a partial batch at
`publish_interval=0.25` seconds; lower limits reduce first-result visibility
latency at the cost of more JSONL flushes and SQLite transactions.
For callback-heavy costs, pass `compute_workers > 1` to run `cost_row` and
`cost_fn` concurrently in a bounded FIFO window. Only those user callbacks
run in the pool: lookup, durable failure records, publication, session
markers, and producer counters remain on the producer process. Results are
consumed and committed in local-shard order, even when later callbacks finish
first. At most `compute_workers` callback futures are admitted at once, while
the separate publication buffer remains bounded by `publish_batch_size`. The
default is `compute_workers=1`, preserving the historical synchronous
callback path; values above the bounded worker limit are rejected. Callbacks
used with multiple workers must be thread-safe and reentrant. Multiple workers
primarily benefit blocking I/O or native operations that release the Python
GIL; cheap or pure-Python CPU callbacks can be slower and should remain at the
default until benchmarked. `cancel()` may
return while an already-running callback finishes; `close(drain=False)` joins
that work before the caller closes the manifest, and callback results that
lose the cancellation race are discarded rather than persisted.
`CostReaderStatus` exposes non-lossy wait counters plus a bounded tuple of
`CostReaderWaitEvent` diagnostics; event eviction is counted separately, so
the event tuple must not be used as the acceptance counter.
`LengthBucketTelemetry` is a loader-local collector that can be passed through
`LoadingPlan.batching(length_bucket_telemetry=...)` when callers need stable
before/after snapshots. `LengthBucketStatus` separates executor work from the
foreground delivery edge with monotonic demand, ready-at-demand,
blocked-at-demand, failed-demand, cancelled-demand, demand-wait, and join/sort
stage counters. Ready, blocked, failed, and cancelled are mutually exclusive
outcomes whose sum equals the demand count. The built loader also exposes
`length_bucket_status()`; it returns `None` when length bucketing is disabled.
`LoadingPlan.effective_config()` reports this ownership as `loader_local` or
`injected` (and `None` when bucketing is disabled).
Reader waits remain useful publication-latency diagnostics; bucket read-ahead
does not prove that a bucket blocked the caller.

Training-side cost APIs are consumer-only. `CostReader` and
`ManifestCostSource` poll durable rows and never construct, attach, or spawn a
producer. Run `anydataset-cost-producer` (equivalently
`python -m anydataset.dataset.cost.produce`) as a separate supervised process;
it resolves callbacks by dotted import path and exits `0` only on `COMPLETED`.
This keeps DataLoader worker creation independent from cost production. Its
`--publish-batch-size` and `--publish-interval` options bound durable commit
size and first-visible publication latency independently.

An unresolved durable per-index failure makes the producer terminally
`FAILED` by default; this prevents a successful marker from hiding missing
costs. Callers that intentionally accept sparse coverage must pass
`allow_degraded=True` and inspect `status.degraded`; readers still surface the
typed failure for each affected index.

`get()` is a consumer-only point lookup: on a miss it waits up to
`wait_timeout` for a durable producer publication and never computes in the
planner or worker process. Producer session state is a bounded durable
rank-local startup/terminal snapshot; cost rows remain the reusable data plane.
Planner control messages are limited to scope/epoch declarations, batched
bucket-pool requests, exact consumed-index reports, and `cancel`/`close`; a
an external coordinator may also report a proven contiguous
consumption prefix. Exact and prefix reports form a monotonic set union. There is no
implicit producer startup or per-index
request-on-read path. An incomplete manifest preserves the requested shuffle
and ordering semantics and either waits within the configured bound or fails
explicitly; it does not silently enter an ordered warmup. Wait, stage, and
rank-lag diagnostics remain in the persistent run logs under
`$ANYDATASET_HOME/logs`.

Direct `CostManifest.lookup()`, `refresh()`, and `len()` calls remain blocking
maintenance/read APIs and may replay an unindexed suffix; keep them off a
latency-sensitive training path. Explicit legacy-log migration may also opt
into a full replay with `allow_scan=True`; do not use that mode on a
foreground training path.

Inspect a published canonical store without opening its sample payloads:

```python
from anydataset.store import inspect_store

info = inspect_store("/data/canonical-store")
print(info.dataset_id, info.sample_count, info.views)
```

`inspect_store(...)` accepts only sealed canonical stores. Legacy stores are
rejected by default and require an explicit `legacy_policy="warn"` or
`legacy_policy="allow"` opt-in.

`read_store_dataset(...)` and `AnyDataset.from_store(...)` accept the operational
`max_cached_groups` option (default `2`) to control the per-process LRU capacity
for sample/view manifest Parquet row groups. Increase it for workloads with a
larger random-access working set; it does not change `Spec.id`, the store
manifest format, or persisted data.

Built-in presets are map-style and are constructed through
`AnyDataset.preset()`. `IterableAnyDataset` is constructed directly for custom
streaming sources; it does not expose a preset constructor. Emilia additionally
offers `Emilia(...).streaming()` as an explicit typed iterable view while its
default constructor remains map-style.

## POSIX write permissions

`WritePermissions` is stable from `anydataset.store`:

```python
from anydataset.store import WritePermissions

permissions = WritePermissions(file=0o640, directory=0o750)
```

The two public keywords have distinct ownership boundaries:

- `permissions=` controls workflow output. It is accepted by `DatasetWriter`,
  `AnyDataset.write()`, materialization bindings/materializers,
  `FilterRule.apply()` / `bind()`, `machine_translation()`, and write-producing
  store maintenance functions (`migrate_store()`, `patch_item_metadata()`, and
  `rebuild_store_payload_indexes()`).
- `cache_permissions=` explicitly enables and controls persistent support files
  created while reading or preparing data. It is accepted by dataset constructors, materialization
  bindings/materializers, `machine_translation()`, read-backed maintenance
  functions, `lease_store_files()`, and `cleanup_store_files()`.

`file` accepts requested modes through `0o777` that include owner read and
write (`mode & 0o600 == 0o600`). `directory` accepts requested modes through
`0o7777` that include owner read, write, and search
(`mode & 0o700 == 0o700`). These checks apply to the requested values because
AnyDataset-owned outputs may be reopened for atomic publication, lock reuse,
recovery, or cleanup. Staging, fragments, catalogs, generations, locks, and
store files use the requested mode at creation and remain subject to the
process `umask`, default ACLs, and filesystem semantics. `None` keeps the
operation's default requested mode and `umask` behavior for every path.
The `anydataset-store` CLI exposes paired
`--file-mode` / `--directory-mode` flags for workflow output and paired
`--cache-file-mode` / `--cache-directory-mode` flags where a command also reads
a store.

Materializer and filter resume metadata record the selected requested value,
including `None`. Reusing staging state with a different value fails explicitly
before mixing requested modes in one resumable output. Resume metadata does not
record or compare `umask` or effective modes; callers that require uniform
effective modes must keep the launcher `umask` stable across runs. Existing
paths, including source stores and parent directories, are not chmodded merely
because an operation selects a permission policy; only newly created filter and
translation coordination paths receive the requested mode at creation.

`cache_permissions` is an operational setting and does not enter preset load
options, `Spec.id`, provenance, or cache identity. Canonical store readers with
`cache_permissions=None` validate the sample manifest in process memory and do
not create a persistent marker or lock. Supplying `cache_permissions` opts into
the persistent validation marker. Source preparation still uses source metadata,
locks, and converted tabular Parquet as required by that source.

Canonical store `AudioView.FILE` values default to `FileBytes`, which reads the
archive without an extraction cache or lease. `file_mode="path"` explicitly
requests a filesystem path and therefore creates an extracted payload cache and
lease under `ANYDATASET_HOME`; cache write or permission failures are exposed
rather than falling back to bytes. `cache_permissions` controls those explicitly
requested artifacts. It does not control caches
managed internally by `datasets` or `huggingface_hub`, writes performed
independently by a custom source or provider, or structured runtime logs.

Process-private writer parts and temporary SQLite databases use private runtime
permissions because they are not durable output and may cross worker-process
boundaries before publication. Final stores and recoverable staging, fragments,
catalogs, and locks are created with the public requested mode.

Automatic SQLite spill files used for large validation scans live in a system
temporary directory and are removed when the scan ends. Provider-service Unix
sockets are runtime IPC endpoints. Neither is a persistent dataset/cache
artifact, so neither permission keyword governs them.

`WritePermissions` supplies requested POSIX mode bits only. It does not manage
the process `umask`, default or access ACLs, filesystem-specific mode handling,
ownership, UID, GID, or third-party files. Applications that need those policies
must configure the filesystem, parent directory, launcher, or third-party
library that owns them.

Freeze automatic device selection at the owning process boundary when later
routing must be deterministic:

```python
from anydataset.runtime import resolve_devices

devices = resolve_devices("auto")
```

The result is a non-empty tuple such as `("cuda:0", "cuda:1")` or `("cpu",)`.
It records the currently visible devices; it does not reserve them, start a
worker, or move a model.

`Materialized*Binding.start()` and `DecisionView.start()` return a
`ProducerHandle`. `status()` is non-blocking; `wait(timeout=...)` returns the
same domain status as synchronous `produce()`; `cancel()` terminates the producer
while preserving already committed publications; and `close()` releases process resources,
cancelling first when still active. On POSIX, producer descendants share its cancellation process
group. A wait timeout does not cancel implicitly.

Canonical item payloads remain passive mappings so dataset construction and
field selection do not scan unused tensors. Consumers that cross a payload
boundary should use the typed, validated accessors on `AudioItem` and
`TextItem`: `waveform()`, `tokenizer_codes(view)`, `frame_codes(view)`,
`semantic_acoustic()`, `semantic_global()`, `duration()`, `text()`, and
`language()`. `tokenizer_codes(view)` is the discriminated entrance for views
that have both legacy packed and structured payload variants. Structured code
accessors require exact field sets and non-empty non-negative integer matrices.
`semantic_acoustic(frame_aligned=True)` additionally requires a shared frame
axis; the default also supports a fixed-unit acoustic axis. BiCodec semantic and
global axes are intentionally independent.

`anydataset.provider` and `anydataset.provider_service` are intentionally
separate public surfaces. Provider modules define model/data transformation
objects; provider service defines process isolation, server lifecycle, and
remote client factories for executing those objects out of process. Wire
commands, request/response envelopes, connection loops, and serialization
helpers live under private implementation modules such as
`anydataset.provider._protocol` and are not public API.

Batch-aware integrations can type their filter predicates with
`anydataset.filter.BatchFilterPredicate`. The optional
`PreparedBatchFilterPredicate` extension lets a model-backed predicate prepare one
CPU batch ahead while keeping model scoring ordered and falling back to the normal
OOM-splitting path. After its initial main-thread call, `prepare_batch()` must
be CPU-only and thread-safe with `score_prepared()` and another preparation
call on the same predicate instance. Store providers can import
`BatchOutput`, `BatchViewTransform`, and `BatchModalityTransform` directly from
`anydataset.store`. Complete-sample integrations can type providers with
`SampleProvider` and `BatchSampleProvider`; callers do not need to depend on
the internal materializer modules that consume those contracts.

## Dynamic view composition

Derived operations distinguish decision coverage, provider input, and returned
selection:

- internal partitioning belongs to the dataset prefix, independently of any
  filter; materializers and decision producers consume
  that dataset-owned boundary without exposing it as application state;
- a non-empty map-style dataset without explicit partition metadata is treated
  as one logical committed prefix; an empty dataset is the complete empty prefix;
- filters execute over their bound complete `DatasetUniverse`;
- a materializer consumes exactly what `dataset_factory()` returns, so a
  `SelectionView` creates a selected, densely indexed output store;
- `selection_factory()` remains a reader-only projection and never changes
  provider coverage;
- an unpublished decision suffix is unresolved, not reject;
- one-to-one transforms preserve stable `sample_id`; reader projections align by
  that ID;
- `sample_index` is only a dense ordinal within one universe/store;
- decision-cache identity excludes terminal labels, while selected
  materialization identity includes them through `DecisionView.selection_id`.

`FilterRule.bind(max_new_samples=...)` returns a `DecisionView` over one input
prefix and sets its maximum committed window size. Each `produce()` call
atomically publishes at most the next missing sample window. `DecisionView.open()`
pins and joins the longest contiguous published decision prefix (fixed view);
`DecisionView.open_live()` returns a growing prefix that re-checks publications
before each access, warns and blocks when indexing past the published watermark
(optional timeout), and supports `wait_until(count, timeout=None)`. A reader never
sees the private writer tail, and an already opened fixed view never grows; a
later `open()` sees a newer committed watermark. Every published window preserves
input count, order, and `sample_id`; selection is terminal and may return fewer
samples. `select()` changes labels without rerunning predicates, and the default
label is `accept`. Source visibility is inherited from `dataset_factory`:
returning a materializer `open()` result fixes the source segment prefix, while
returning `open_live()` lets the live decision reader follow newly committed
source segments as well as decision publications. It seals only when that live
source is sealed and all committed segments have decisions.

For a source that is initially empty or whose physical catalog identity may be
published later, bind one explicit `DecisionSource`. That logical source contract
anchors `status()`, `produce()`, `open()`, `open_live()`, and source-free mapping
to the same decision catalog. Each catalog entry publishes a separate immutable
lineage sidecar before the entry becomes visible. `selection()` and
`map_selection()` join a target universe to those persisted `sample_id` values,
so a target may be a sparse subset and may reorder IDs; dense positions are never
used as cross-store lineage. A fixed mapping leaves an unpublished target ID
unselected, while a live mapping can resolve it after a later catalog publication.
Legacy complete filter generations without persisted sample lineage are not
interpreted positionally; publish a decision catalog before using source-free
mapping.

The live selection view returned by incremental readers composes multiple
selections without blocking `len()` and publishes only their common resolved
universe prefix, so returned indexes are append-only.
An `IncrementalSelection` exposes a non-blocking `resolved_length()` for its
append-only index prefix. A single live incremental selection delegates that
count and its `selected_index()` mapping directly; selections without this
capability and intersections of multiple selections retain the shared
incremental scan. Opening a large terminal decision selection therefore does
not rescan every covered universe row, while a lineage selection whose full
length waits for sealing remains non-blocking.
A READ binding's `open_live()` projects an upstream fixed
or live selection onto a growing one-to-one materialized universe with
incremental `sample_id` validation. A downstream `DecisionView` unwraps that
view for full-universe decision production and reapplies the upstream selection
only when opening the final reader.

`DecisionStatus` reports one catalog observation as `total_samples`,
`completed_samples`, and immutable all-label `counts`. It intentionally has no
`complete` or `pending_samples` aliases because a growing source may append
after the observation.

`FilterPipeline.append(rule, labels=None, metrics=False)` records an ordered
stage. `metrics` is part of that stage's decision-catalog contract. Bind or open
the pipeline with the shared `input_id` and `max_new_samples` used by every
stage's producer:

```python
pipeline = FilterPipeline().append(quality_rule, metrics=True)
with pipeline.open(
    dataset_factory=dataset_factory,
    input_id="published-source-v1",
    max_new_samples=4096,
) as selected:
    consume(selected)
```

`bind()`, `selection_factory()`, and `open()` validate these values before
opening the source and only read committed decisions. They never run a filter
predicate or choose device, batching, worker, or writer execution options.
`BoundFilterPipeline.selection_id` folds the ordered stage rule identities and
labels over its concrete upstream `input_id` for downstream selected
materialization.

`FilterRule.bind()` returns a `DecisionView`; `FilterRule.apply()` is the
blocking convenience and returns `SelectionView`. Incremental resources use `bind()` and
explicit `produce()` or background `start()` calls, then read through
`DecisionView.open()` (fixed prefix) or `DecisionView.open_live()` (growing prefix).
When that fixed selection is the next materializer's `dataset_factory`, bind the
filter with an explicit upstream `input_id` and pass
`DecisionView.selection_id` as the materializer `input_id`. The stable value
combines upstream input identity, rule identity, and selected labels.

`MaterializedViewBinding.open()` under READ access is a fixed-prefix consumer entrance. It opens a
legacy ready store or a fixed committed prefix without
constructing a provider, writer, or lease. Reopen at an epoch boundary to see
later publications; an opened dataset has stable length. With `input_id_factory`,
only the input identity object is constructed to validate provenance, and a
selection is projected by stable `sample_id` onto the published subset.
The READ binding's `open_live()` is the growing consumer entrance: `len()` returns
the current committed length and grows as the producer commits new segments;
indexing past the committed watermark emits a `RuntimeWarning` and blocks until
the producer commits that position (optional `timeout`), and `wait_until(count,
timeout=None)` waits explicitly. The WRITE binding's `produce()` is the separate
producer entrance; `start()` runs the same bounded operation in a background
process and returns a `ProducerHandle`. Both own the
provider/device for one bounded call and atomically append a durable dense
sample prefix. Repeated explicit calls advance coverage. An optional logical
`dataset_id` decouples catalog and universe identity from the physical
`output_dir` basename.

A READ binding may explicitly set
`identity_ignore_keys=frozenset({"dataset_id"})` for a caller-proven,
read-only compatibility case. Supported keys are `dataset_id`, `split`,
`input_id`, and `provider_id`. The `output_id` is the sole persisted digest of
the output view and schema contract, so it remains strict and cannot be
ignored. Non-ignored failures report each expected and observed field. A
successful compatible reader retains the complete identity stored on disk for
universe and decision-cache hashes; before that identity exists, compatibility
readers return no identity hash. WRITE bindings reject ignored identity keys
and require an explicit migration instead.

Application and workspace descriptors use `MaterializedViewBinding`,
`MaterializedSampleBinding`, or `MaterializedModalityBinding` and declare their permission role explicitly with
`MaterializedViewAccess.READ` or `MaterializedViewAccess.WRITE`. Read bindings
have no provider factory and expose fixed/live readers; write bindings require
one and expose production. READ `open()`, `open_live()`, and `status()` inspect
published state without creating an access lock. Write leases serialize
write-role sessions; `access_wait_timeout` and `access_poll_interval` make write
contention behavior explicit. The producer lock remains the authority that
serializes physical publication, while readers can consume concurrently.

Both fixed and live committed-prefix readers route catalog entries through lazy
segment datasets. Physical stores open only when a sample, lineage ID, or cost
row in that segment is accessed, and an internal bounded LRU closes older store
resources. Open file descriptors therefore scale with active readers rather
than with the number of committed segments.

`provider_id` is global operation provenance for the AnyTrain backend plus the
AnyDataset adapter and semantic model recipe. It is unrelated to a sample,
filter, or selection and is never sample metadata.

## Extension API

These paths are intended for users extending anydataset:

- `anydataset.dataset.universe` exports `DatasetUniverse`, `SampleIdentity`,
  `BatchSampleIdentity`, and `IndexIdentity`. `DatasetUniverse` is the complete
  map-style sample space for operation coverage; stable lineage must come from
  `sample_id()`, not a dense position. Implementing the optional
  `sample_ids(indexes)` extension lets composed views resolve an ordered identity
  batch without repeated scalar metadata refreshes; callers retain a scalar
  compatibility fallback.
- `anydataset.dataset.select_sample_ids(dataset, sample_ids)` scans a fixed
  map-style dataset's stable lineage and returns an `OrderedIndexView` in exact
  caller order. Requested IDs must be unique. Missing IDs are collected before
  `MissingSampleIdsError` is raised and remain available as
  `error.sample_ids` in request order; duplicate IDs in the source dataset are
  a structural error. An empty request returns an empty view without scanning.
  `follow=True` requires a live reader with append-only `sample_id`, `sealed`,
  and `wait_until(...)` contracts. It incrementally indexes newly visible
  suffixes until every requested ID appears. A sealed reader reports every ID
  still missing through `MissingSampleIdsError`; a timeout raises
  `TimeoutError` whose message names the same pending IDs.
- `anydataset.dataset.SegmentedDataset` and `DatasetSegment` compose a
  fixed dense prefix from immutable map-style datasets. Dataset-specific
  catalog schemas, generation stages and publication policies remain in the
  owning workspace or downstream project.
- `anydataset.dataset.NamespacedConcatDataset` composes fixed logical branches
  while qualifying each `sample_id()` with its branch namespace.
  `AudioWaveformView` lazily decodes selected canonical `AudioView.FILE` items
  and preserves the underlying identity, ordering, cost, and lifecycle
  contracts. Fixed and growing segmented sources expose the same immutable
  segment identities; growing sources also preserve append-only catalog state
  for downstream decision production.
- `anydataset.dataset.view` exports the `Selection` protocol, `DecisionSet`,
  `StaticSelection`, `SelectionView`, and `UnknownDecisionError`. These types
  describe membership and ordered return-boundary intersection; they do not
  authorize transforms to scan only selected rows.

- `anydataset.dataset.source.DatasetSource`, `DirectDatasetSource`, and
  `ShardingSource` define source contracts. `DirectDatasetSource.open()` opts an
  existing-resource source out of the AnyDataset prepare-cache directory.
- `anydataset.register_source(...)` / `anydataset.dataset.source.register_source(...)`
  register custom physical sources. Their optional `operational_load_options`
  names source-specific load options that do not participate in `Spec.id`.
- Source keys identify physical access categories such as Hugging Face datasets,
  Hugging Face Hub file trees, stores, and tabular files. Dataset-specific logic
  belongs in `anydataset.presets`, not in `anydataset.dataset.source`.
- Built-in source classes under `anydataset.dataset.source` represent generic
  physical source categories, not concrete datasets. New concrete built-in
  datasets should live under `anydataset.presets` and map onto these generic
  sources with a preset-local parser.
- Prefer `Spec`, presets, category source shorthands such as `hf://`,
  `hf-files://`, `hf-disk://`, and `store://`, and registration helpers in
  ordinary application code; source implementation modules remain outside the
  stable application API unless exported here.
- `anydataset.rowmap` contains helpers for mapping raw rows to canonical
  samples in presets and user-defined parsers.
- Provider protocols and wrapper classes exported from `anydataset.store`
  define view, modality, and complete-sample materialization contracts.
- Quality rule classes should be imported from `anydataset.quality` by default.
  Focused submodules such as `anydataset.quality.rules`,
  `anydataset.quality.text`, `anydataset.quality.translation`, and
  `anydataset.quality.speech` remain public extension paths.

## Internal API

Do not depend on these paths from user code:

- `anydataset._immutable`, `anydataset._io.*`,
  `anydataset._runtime.*`, and `anydataset._validation`.
- `anydataset.dataset._shuffle` and source-specific prepare helpers or
  prepared-row implementation details.
- `anydataset.dataset.source.registry`; this is source registry plumbing used by
  resolver/dataset internals, not an application extension point.
- Concrete dataset helpers embedded in presets, such as FSD50K parser/load
  helpers, unless they are explicitly exported from `anydataset.presets`.
- `anydataset.filter._catalog`, `anydataset.filter._selection`,
  `anydataset.filter.cache.*`, and `anydataset.filter.runtime.*` are internal
  filter plumbing and are not public API.
- `anydataset.store.config`, `anydataset.store.jsonio`,
  `anydataset.store.paths`, `anydataset.store.reader`,
  `anydataset.store.manifest.*`, `anydataset.store.materialize.*`,
  `anydataset.store.part.*`, and `anydataset.store.payload.*`.
- `anydataset.presets.registry` and preset-private parser/helper functions.
- `anydataset.provider._protocol` and provider service wire protocol /
  connection-loop helpers.
- Names or modules that start with `_`.

## Store migration policy

The canonical physical format remains Parquet manifests plus tar payload shards.
Online filter decision/selection fragments use Arrow IPC as private in-progress
control-plane records, while completed filter generations remain Parquet.
Arrow IPC fragments are not a public sample-payload format. Any migration of
waveform, token, or heterogeneous payloads to Arrow requires the benchmark gate
recorded in [`experiments/todo.md`](experiments/todo.md) and a new versioned store
contract.

Legacy store formats are not read through silent compatibility layers. Store
readers use an explicit `legacy_policy` when a legacy format is still readable:
the default is `reject`, while deliberate audits may opt in with `allow` or
`warn`. Strict publishing and cache-sensitive paths must continue to reject
legacy inputs. Upgrade a schema-v1 store with
`anydataset.store.migrate_store(source, output, permissions=permissions,
cache_permissions=cache_permissions)` or `anydataset-store migrate source
output --file-mode 640 --directory-mode 750 --cache-file-mode 600
--cache-directory-mode 700`. Each CLI file/directory mode pair is optional but
must be provided together. Schema-v2 stores lack provenance and
must be rematerialized to schema-v3; `migrate_store` does not upgrade them.
Store internals such as manifest readers, payload index writers, part commit
helpers, and JSON path helpers remain private implementation details.

## Runtime pickle policy

The store directory schema is the long-lived persisted data format. In
contrast, `StoreDataset`, `DatasetWriter`, and the retained-file lease carried
by store readers use independently versioned pickle states as runtime transport
contracts for process spawn and `DataLoader` workers. Do not retain those
pickles as durable dataset assets. Unversioned legacy runtime states follow the
explicit v0 migration path; unsupported versions, fields, and field types fail
instead of being guessed.

## Adding public names

When promoting a helper to public API:

1. Export it from the nearest stable package `__init__.py`.
2. Add it to that package's `__all__`.
3. Document the import path in README or focused docs.
4. Add a regression test that the public import path works.
5. Avoid exposing lower-level implementation modules when a package-level
   wrapper can preserve future refactoring freedom.
