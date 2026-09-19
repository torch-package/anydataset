# Online Materializing View

## Status

An online materialized view has explicit permission-bound roles:

- READ binding `open()` — read-only fixed-prefix consumer.
- READ binding `open_live()` — read-only live consumer (growing prefix).
- WRITE binding `produce()` — synchronous bounded producer entrance.
- WRITE binding `start()` — background bounded producer entrance.

The physical output root is their coordination address. Entrances configured
with the same root and compatible logical identity observe the same committed
object. They do not coordinate through a provider instance, process-local
state, device policy, or a caller-visible update check.

Repeated consumer scans read committed segment payloads without invoking the
provider. The unused former `MaterializingViewDataset`, which recomputed values
on access, has been removed. Its proposed private staged-payload replay is no
longer a pending task for this producer/consumer architecture. Partial staging
remains private; only committed segments are visible to consumers.

`MaterializedViewBinding` adds an explicit permission role above those
entrances. `access=MaterializedViewAccess.READ` permits `open()`, `open_live()`
and `status()` and requires `provider_factory=None`.
`access=MaterializedViewAccess.WRITE` permits `produce()`, `start()`, and `status()`;
it requires a provider factory. Passing raw strings, configuring a provider on a
read binding, omitting one on a write binding, or calling an entrance outside
the binding role fails at the public boundary.

READ `open()`, `open_live()`, and `status()` inspect published state without
creating an access-lock file. This lets consumers open a root whose parent is
read-only and avoids giving an observation-only operation a write requirement.
Write leases are exclusive against other write bindings and cover the complete
bounded `produce()` call, including one started through `start()`. The existing
`<root>/.producer.lock` remains the
authority that serializes actual producers. `access_wait_timeout=None` fails
immediately on a conflicting write lease; a positive value waits with
`access_poll_interval` polling and raises `TimeoutError` on expiry. A live
reader remains compatible with concurrent producer publication.

A fixed consumer opens the catalog once and receives the logical prefix committed at
that instant. Its length remains fixed for the dataset lifetime. Training code
reopens the entrance at each epoch boundary and therefore sees the newest
prefix without first asking whether the root changed.

The catalog plus its immutable segment stores is the canonical dataset format.
No compact or merge step is required after full coverage; readers keep routing
the fixed prefix across its segments.

For workloads that perform high-volume random access, keep the segment count
bounded. Explicitly configuring `fragment_samples < 1000` emits a
`RuntimeWarning`; opening a catalog with more than 1000 committed segments also
emits a warning because the segment-store LRU may churn. The warning is a
performance signal, not a correctness failure.

The repository provides an explicit pack operation:

```bash
python scripts/pack_materialization.py segments OLD_ROOT NEW_ROOT --group-size 8
# Bound output by source fan-in and a soft sample-count target:
python scripts/pack_materialization.py segments OLD_ROOT NEW_ROOT \
  --group-size 8 --target-segment-samples 50000
# Keep immutable payload tar/index files instead of physically re-sharding:
python scripts/pack_materialization.py segments OLD_ROOT NEW_ROOT \
  --group-size 8 --payload-mode reuse
# Extend an earlier packed root while OLD_ROOT still contains the full raw history:
python scripts/pack_materialization.py segments OLD_ROOT NEW_ROOT \
  --base PREVIOUS_PACKED_ROOT --group-size 8
python scripts/pack_materialization.py fragments OLD_FRAGMENTS NEW_FRAGMENTS --group-size 8
# Fixed fragment layout (the source is validated as a dense prefix):
python scripts/pack_materialization.py fragments OLD_FRAGMENTS NEW_FRAGMENTS \
  --layout fixed --fragment-samples 4096
# One-shot task with explicit source cleanup:
python scripts/pack_materialization.py segments OLD_ROOT NEW_ROOT --group-size 8 --cleanup-source
```

`--group-size K` merges at most K consecutive source units;
`--target-segment-samples N` adds a stable soft sample-count cap for segment
output. The default `--payload-mode repack` re-shards raw payload bytes without
deserializing `Sample`, tensor, image, or audio values. `--payload-mode reuse`
rewrites only manifests and hardlinks immutable payload tar/index files when the
source and output share a filesystem (with copy fallback); shard-count limits
therefore apply only to `repack`. Variable fragment packing supports the same
payload modes. Fragment packing also accepts
`--layout fixed --fragment-samples K`: it validates a dense prefix, records
`layout.json`, and keeps complete fixed fragments immutable when a later pack
adds a variable delta. A different fixed size triggers a full repartition and
emits a `RuntimeWarning` performance signal. The fixed layout also records its
payload shard policy; changing that policy repartitions the prefix. Old fixed
layouts without the optional policy field remain readable and retain the old
no-override behavior.

Segment packing takes the existing producer lock only while capturing an
append-only catalog snapshot, so normal packing no longer blocks payload work
in a concurrent producer. A separate pack lock serializes pack/cleanup jobs so
one job cannot delete a snapshot another is still reading;
`cleanup_source=True` retains the producer lock through pack and cleanup.
Packing works for both sealed and growing catalogs, and the new
catalog inherits the source `sealed` state. Fragment
packing preserves the resume metadata and requires a quiescent staging directory
because a fragments path alone cannot identify the producer lock that owns it.
Neither command modifies source catalog entries, segments, fragments, or
payloads by default; locking a legacy/manual catalog may create its missing
coordination file. For a one-shot task, `--cleanup-source` (or
`cleanup_source=True`) deletes the source only after the new root is atomically
published. Source cleanup is intentionally explicit and requires a quiescent
source, especially for fragment staging. A cleanup error fails the task while
leaving both roots in place so the cleanup can be retried. Readers can continue
using the old segment root while packing runs; do not enable source cleanup
until those readers and producer leases are gone.

Packing always writes to a separate root. A live workflow can pack a snapshot,
switch new epochs to that root, and reclaim the old root only after its readers
and producer leases are gone. The returned root is a fork, not an automatic
producer handoff: resuming both old and new roots intentionally creates two
diverging catalogs. On the first producer resume of a packed segment root, its
packed prefix is checked against physical manifest row counts before appending;
packed staging fragments receive the same length check when materialization
resume selects new work.

New segment packs write an internal `pack-state.json`. If more segments are
materialized into that unsealed packed root, the next pack hardlinks every
closed prefix group and combines only the previous open tail with newly
appended segments. A policy change deliberately performs a full regroup. Packed
roots created by older versions have no sidecar; the historical bare-shard
prefix is detected and reused when new producer segments are appended, so a
large legacy prefix is not rebuilt. When the old packed root and the complete
raw source are separate roots, pass it as `base=...` to reuse the same
watermark explicitly. Both paths write a sidecar for later incremental packs.

### Restarting an interrupted segment pack

Segment packing now keeps a deterministic sibling directory named
`.<output>.pack-<sha256>.tmp`. The digest binds the resolved source/base paths
and root identities, captured catalogs and incremental pack state, output path,
packing policy, and explicit output permissions. Repeating the same command
against the same immutable snapshot automatically resumes that directory; no
new API argument or CLI flag is needed. Source catalog append/seal changes,
different bases or policies select another staging directory and retain the old
one. Fragment packing still uses its existing non-resumable temporary roots.

Each completed output group (including a copied base prefix) is flushed before
an atomic, versioned `.pack-progress/<revision>.json` checkpoint is written.
`pack-staging.json` identifies the complete request. On restart, checkpoints
and each group's file inventory are validated before skipping payload work.
Missing, replaced, truncated or modified checkpointed files fail explicitly;
the inventory uses file identity, size, mtime and mode, not full payload hashes.
This relies on the existing immutable-source segment contract and is not a
replacement for an integrity audit.

A group without a checkpoint is rebuilt, even if its directory looks complete.
Only that group's uncommitted directory and abandoned temporary directories are
removed. The final `catalog.json` and `pack-state.json` are reconstructed from
the same grouping plan, and the whole staging root is atomically renamed to the
output. Checkpoint metadata stays in the published root; readers ignore it.
The output remains unavailable until publication, and `cleanup_source=True`
still removes source data only after publication. A destination lock also
prevents different source/policy requests from publishing to the same output
concurrently.

Logs identify the staging path (`segment_pack_staging`), newly checkpointed
groups (`segment_pack_group_completed`) and reused groups
(`segment_pack_group_reused`). Interrupted runs retain their staging data on
exceptions and process death. Legacy UUID-named `.tmp` directories have no
verifiable checkpoints and are never adopted automatically; this feature does
not salvage previous interrupted packs. For a staging validation error, keep
the reported directory for diagnosis or explicitly remove that exact staging
directory to start again. Already published, nonempty output roots remain
protected against overwrite.

Segmentation is a dataset property, not a filter feature. Other
one-to-one operations may consume the same fixed segment sequence, while a
non-empty plain map-style dataset is adapted as one logical segment. An empty
dataset is already the complete empty prefix.

## Logical model

`catalog.json` is an atomic append-only manifest. Each entry names one
immutable canonical store below `segments/` and records its global
`[start, stop)` range. A segment contains only that delta and uses local dense
indexes `0..stop-start-1`; the consumer concatenates all catalog entries into
the logical dataset `0..latest`.

The segment layout uses catalog schema version 2. Version-1 catalogs are
rejected explicitly and must be regenerated; they are never opened through
path or type aliases.

```text
physical root
├── catalog.json
└── segments/
    ├── 00000000-000000000000-000000050000/  # [0, 50k)
    ├── 00000001-000000050000-000000100000/  # [50k, 100k)
    └── 00000002-000000100000-000000127381/  # [100k, 127381)

consumer opened after revision 1 -> fixed logical dataset [0, 100k)
consumer opened after revision 2 -> fixed logical dataset [0, 127381)
```

An absent root or catalog is the valid empty prefix. A READ binding creates no
parent directory, access lock, dataset state, provider, or writer before
inspection. A legacy compatible ready store remains readable as one sealed
store.

## Public entrances

There are two read-only consumer views plus one producer entrance, sharing one
concurrency contract: **readers only see published segments; private fragments
are never exposed**. The API is aligned with the filtering
side (`DecisionView.open()` / `open_live()` / `produce()`):

| Read view | Semantics | Entrance |
| --- | --- | --- |
| Fixed | Fixed prefix at open time; length never changes; reopen sees newer commits | `open()` |
| Live | Prefix grows as the producer commits; length is monotonic; readers always see every committed fragment | `open_live()` |

```python
from anydataset.store import MaterializedViewAccess, MaterializedViewBinding

write_binding = MaterializedViewBinding(
    output_dir=store_root,
    access=MaterializedViewAccess.WRITE,
    dataset_factory=source_factory,
    provider_factory=provider_factory,
    dataset_id=logical_dataset_id,
    staging_dir=staging_dir,
    input_id=input_id,
    provider_id=provider_id,
    keep_schema=keep_schema,
    output=AudioView.LONGCAT,
    schema=output_schema,
)

# Dedicated producer job.
write_binding.produce(
    device=("cuda:0", "cuda:1"),
    max_new_samples=50_000,
)

# Or run the same bounded call in a background process.
handle = write_binding.start(device="cuda:0", max_new_samples=50_000)
status = handle.wait(timeout=3600)

# Repeat explicitly when the job intends to advance the committed prefix.

# Training process: reopen this at every epoch boundary.
read_binding = MaterializedViewBinding(
    output_dir=store_root,
    access=MaterializedViewAccess.READ,
    dataset_factory=source_factory,
    dataset_id=logical_dataset_id,
    staging_dir=staging_dir,
    input_id=input_id,
    provider_id=provider_id,
    keep_schema=keep_schema,
    output=AudioView.LONGCAT,
    schema=output_schema,
)
with read_binding.open() as dataset:
    train_one_epoch(dataset)
```

`open()` never accepts a provider or device. READ `status()` also inspects only
the committed prefix and never calls `dataset_factory`: an unsealed catalog
reports `expected_samples=None`, while a sealed catalog reports its committed
count as the expected count. WRITE `status()` deliberately calls
`dataset_factory` to validate and report exact source coverage. `produce()` owns
device selection, one provider process per selected device, staging writes, and
commits.

The selected catalog revision is fixed when `open()` returns. A concurrent
producer may append later revisions, but an already opened fixed dataset does
not observe them and does not need to synchronize with them.

`open_live()` returns a growing dataset instead: it re-reads the catalog before
each access, appends newly committed segments (append-only, never replays old
ones), and freezes once the catalog is sealed. `len()` returns the current
committed length without blocking. Indexing an already committed position
returns immediately; indexing beyond the committed prefix emits a `RuntimeWarning`
stating that the position is not committed yet and then blocks until the
producer watermark passes that index (an optional `timeout` raises on expiry).
`wait_until(count, timeout=None)` waits for at least `count` committed samples
explicitly. Waiting polls `catalog.json` revisions; it never observes private
fragments. Each `segments` read is a complete, dense, immutable snapshot of one
committed prefix; a later read may append newly committed segments.

## Universe and selection

The producer materializes the exact map-style dataset supplied by
`dataset_factory`. If it returns a `SelectionView`, only selected rows are
provider inputs; the output uses its own dense `sample_index` values and
inherits the selected `sample_id` lineage. The selected input requires a
concrete identity such as `DecisionView.selection_id` and a new physical output
version rather than reusing a full-universe store.

`selection_factory` is the separate consumer-only index map. It changes neither
provider coverage nor materialization identity. `None` is an O(1) identity map;
a mapper receives the same physical `DatasetUniverse` and returns accepted
physical positions. Decision-backed maps may cover only a committed prefix;
the uncovered suffix is excluded by fixed readers and remains unresolved for
live readers.

`open()` and `open_live()` use the same physical reader and mapping path. The
only difference is metadata liveness: fixed mode captures the segment catalog
and index-map catalog once, while live mode refreshes their append-only
prefixes. A stable decision source descriptor lets the mapper locate existing
catalogs without constructing the original dataset or preparing its cache.
`binding.segment_catalog_id()` exposes the materialized catalog descriptor
without opening the store. Multiple decision pipelines with distinct source
catalogs can be intersected over the same physical universe with
`BoundSelection`; this does not add another reader path.
For physical sources, `DecisionSource.dataset(..., spec=...)` can also resolve
an already complete standard filter generation when no decision catalog was
published. The generation remains in place and is held through its existing
read-only shared lease.

## Identity

One materialization is identified by:

- `dataset_id`, the stable logical dataset name;
- `split`;
- `input_id`, the semantic input identity;
- `provider_id`, the semantic transform implementation and model identity;
- the output view and schema contract.

Every catalog entry and delta store must match this identity. Reusing a
physical root with a different identity is a hard error. Physical paths,
device, batch size, process topology, cache location, service endpoint,
segment size, and writer concurrency are execution details and do not enter
the semantic identity.

When an explicit semantic ID is absent, resume compatibility fingerprints the
corresponding factory. With an explicit `input_id` or `provider_id`, that ID is
authoritative; callers must change it whenever source or provider semantics
change.

`sample_id` is the stable cross-stage lineage key. `sample_index` is only the
dense ordinal within a universe or one physical delta store. Each commit
renumbers every segment locally while preserving each source `sample_id`.

## Producer execution

Each `produce()` call holds `<root>/.producer.lock` for that bounded invocation.
A second producer for the same root is rejected. The call computes at most
`max_new_samples` rows and may commit multiple internal segments before it
returns. If computation is needed, one provider is constructed per selected
device and each device receives a disjoint shard of the bounded missing-index
window. Providers are independent; the producer does not initialize a
distributed process group.

The parent captures one source watermark during setup and passes that exact
prefix length to every worker. For DDP loader setup, rank 0 broadcasts the
captured `open_live()` prefix so every rank plans the same committed range. A
worker reopening an `open_live()` source waits if it is behind and caps planning
if it already observes a newer catalog revision. Generic materialization keeps
source order by default (`shuffle=False`); workflows that need a deterministic
source-owned shuffle plan must opt in with `shuffle=True` and a fixed `seed`.

Provider output first enters private resumable fragments. `fragment_samples`
controls the maximum in-memory checkpoint batch before one immutable fragment
is written. Every durable fragment is reported to the producer immediately.
The completion callback only advances the dense watermark and wakes one lazy
background publisher; it does not wait for segment repacking, checksums, or the
catalog write. That publisher serializes commits and coalesces newer watermarks
while the provider continues computing. It writes each newly readable range as
one immutable segment and atomically advances the catalog watermark.
Out-of-order durable rows beyond a gap remain private until the gap is filled.
For a complete fragment range, publication rewrites the segment manifests and
links the immutable payload tar/index files into the segment when the staging
and output roots share a filesystem. This avoids a second payload-byte copy;
cross-device links, explicit permission policies, and fragments crossing the
published range safely fall back to copy/repack. Online fragment writers
already enforce the configured shard limits, so this fast path preserves the
requested layout while keeping the segment's sample indexes dense and local.
One call computes at most `max_new_samples` missing rows, and every catalog
publication becomes visible to growing readers immediately. Catalog writes are
atomic, so consumers see either the previous catalog or the next complete
catalog entry, never a partial entry.
Once the catalog advances, fragments whose complete index range lies below its
watermark are garbage-collected from staging. In a fixed-layout staging root,
the physical fixed-prefix fragments are retained as the reusable input for a
later same-size fragment pack; variable delta fragments are still reclaimed
after publication because the catalog segment is their canonical copy. The
catalog watermark remains the authoritative resume prefix, so a crash during
cleanup is safe: the next producer retries cleanup and does not recompute or
require already published samples. A fragment crossing the watermark is
retained until its suffix is published. To repack already published deltas,
pack the canonical segment catalog rather than the reclaimed staging delta.

Before `produce()` returns, it drains the watermark observed at the end of the
run and joins the publisher. The returned status therefore describes durable
catalog state, and no publisher thread outlives the producer lease. The same
join happens on provider or worker failure, without replacing that primary
error with a secondary close error.

With multiple devices, workers report each durable fragment to the parent
producer that owns the lease and catalog. The configured `fragment_samples` is
the private durable threshold for each worker and is not divided by the device
count; publication has no second size threshold and advances whenever those
reports extend the dense prefix.

A failed provider run leaves only its uncommitted fragments private. A later run
with compatible identity reuses durable coverage and computes only missing
indexes. It may reopen the same input identity with a monotonically larger
sample count and append the new suffix. Shrinking the input or changing its
identity is rejected.

If the source exposes `sealed=True` and complete coverage is committed, the
catalog is sealed. Ordinary map-style sources without a `sealed` property are
also treated as fixed and sealed after complete commit. Only a source that
explicitly exposes `sealed=False` remains appendable across producer runs.

## Consumer execution

The consumer validates that catalog entries form one dense append-only prefix,
that paths stay inside the root, and that every referenced store has matching
identity, range length, schema, and provenance. It then opens the immutable
segments as one map-style dataset.

Scalar access, negative indexes, and `__getitems__` requests with arbitrary
order or duplicates are routed to segment-local indexes without changing the
request order. Closing the dataset only closes its segment readers; it never
waits for, signals, or releases a producer.

## Failure contract

- A missing catalog is an empty prefix, not a request to generate data.
- An unrecognized non-empty root is an error.
- Catalog gaps, overlaps, rewrites, path escapes, or corrupt delta stores are
  errors.
- Store, input, provider, or output-contract identity mismatch is an error.
- Provider startup or execution failure is returned only by the producer.
- Partial fragments are never exposed to consumers.
- A producer lease is exclusive per physical root.
- A selection map joins target rows to persisted decision lineage by stable
  `sample_id`; it never infers cross-store lineage from dense positions.

## Offline boundary

The existing `write()` and `preview()` APIs remain offline materialization
tools. They do not define
the online consumer lifecycle. Online callers should use only `open()` or
`open_live()` for consumption and `produce()` for generation.

## Validation checklist

- Opening an uninitialized root returns length zero and performs no writes.
- Opening the same compatible root returns the prefix named by its catalog.
- A dataset opened before a later commit keeps its original length.
- Reopening at the next epoch observes the latest committed prefix.
- Every committed segment is an immutable delta, while the logical dataset is the
  concatenation from index zero through the latest segment.
- Provider failure cannot expose an uncommitted fragment.
- Every durable fragment completion schedules the newly available dense prefix
  without blocking provider work; repeated calls continue from the committed
  watermark.
- Published staging fragments below the catalog watermark are reclaimed; a
  fragment crossing that watermark remains until its full range is committed.
- Producer reruns reuse durable fragments and support append-only input growth.
- A second producer and every identity mismatch fail explicitly.
- Fixed and live readers share the same optional index-map path; fixed metadata
  freezes at open, while live metadata grows only by append.
- Read-only store and decision access creates or modifies no path; shared
  generation locks use an already existing `.lease` file.
