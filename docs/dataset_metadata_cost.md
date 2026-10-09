# Dataset metadata and downstream cost functions

The dataset owns immutable facts. A downstream `cost_fn` interprets them when
planning batches. There is no independent cost producer, CLI, cost manifest,
reader polling loop, producer session, or persistent derived-cost cache.
Materialization producers and the CPU batch planner still have separate jobs:
produce samples, and sort/pack their batch plans, respectively.

## Capture and read

`anydataset.dataset.metadata` provides `Field`, `Column`, `Metadata`, `Key`,
`Row`, and `Indexes`. Keys are `(Role, Modality, View, name)`; fields declare
numeric/bool or `utf8` dtype, shapes with fixed or variable dimensions, optional
units and nullability. `None` in a shape declares a variable-length list axis. A missing value
has a separate validity flag and is never silently replaced by zero.

`dataset.metadata.read_many(indexes, fields=...)` reads only existing facts,
preserves order and duplicates, and returns owned arrays. It never calls
`dataset[index]`, a parser, a provider, or a cost function. The default capability
raises explicitly. `Metadata.from_columns(fields, columns)` copies a bounded
in-memory column set, suitable for a caller-owned streaming window; it does not
assert that an iterable has a complete index universe.

```python
from anydataset import AnyDataset
from anydataset.dataset.metadata import Field
from anydataset.store import DatasetWriter
from anydataset.types.item import Role, Modality, TextView

length = (Role.DEFAULT, Modality.TEXT, TextView.TEXT, "num_chars")

def facts(sample):
    return {length: len(sample[Role.DEFAULT, Modality.TEXT].text())}

DatasetWriter("output").write(
    samples,
    metadata_fields=(Field(length, unit="characters"),),
    metadata_fn=facts,
    metadata_block_samples=8192,
)

with AnyDataset.from_store("output") as dataset:
    columns = dataset.metadata.read_many([7, 1, 7], fields=[length])
```

Capture occurs in the payload-writing traversal, including parallel parts and
materializer fragments.

Resuming a materialization whose committed rows predate capture requires
`ViewMaterializationOptions(metadata_backfill=True)`: the resume re-reads the
committed payloads once on CPU, publishes the catalog snapshot up to the
sample watermark, and continues with live capture from there. Without the
option, changing the capture configuration on an existing catalog fails
loudly; a plain catalog rebuild would re-run the provider instead. Multiprocess capture requires picklable callbacks and
an explicit `dataset_factory`. Raw merges and packing move metadata by source
manifest row ordinal; sparse global sample indexes are never used as column
positions. Payloads are not decoded during metadata merge.

`OrderedIndexView`, dataset universes and selection views project metadata with
their row mappings. Pure concatenation requires identical schemas. Content
changes such as resampling, crop, or online replacement cannot silently reuse
facts; they must supply a corresponding projection or materialize new facts.
Arbitrary parsed/transformed physical sources still require an explicit metadata
implementation. Presets own source-field semantics; Source does not guess them.

## Strings, variable lists, and post-hoc fields

A scalar string uses `Field(key, dtype="utf8")`. A list of integer IDs uses
`Field(key, shape=(None,))`. Translation hotword pairs use:

```python
hotwords = (Role.TARGET, Modality.TEXT, TextView.TEXT, "hotword_pairs")
field = Field(hotwords, dtype="utf8", shape=(None, 2), nullable=True)
# Examples for one metadata_fn row:
# {hotwords: [("机器学习", "machine learning"), ("网络", "network")]}
# {hotwords: []}    # evaluated, no matches
# {hotwords: None}  # missing, represented by false row validity
```

Numeric fixed-shape `Column.values` keeps its dense NumPy layout. Variable
columns return an object array `[N]` of immutable strings/nested tuples; this is
an owned decoded batch, not an on-disk object array or pickle. All dimensions
and leaf types are checked. Nested nulls are not supported; nullability applies
to the whole row. For direct `Column` writes, null rows require a false validity
entry. When using stable hotword IDs, the caller versions the corresponding
vocabulary with `metadata_id`; the extension does not invent or mutate an ID table.

Variable fields retain fixed row-reference columns inside `metadata.bin`.
Each write allocates one immutable Arrow IPC chunk holding all variable fields
for that batch. Its list/string offsets point into values/UTF-8 byte buffers.
The row-reference mmap and byte allocations have independent extents; neither
is resized after publication. Chunk bytes become durable before the row prefix
is published. Requested-field reads map only the needed chunks; numeric-only
reads do not open Arrow chunks. Commit batches bound allocation size and
working memory; there is no fixed byte limit on an individual row. Prefer
batched reads and avoid one-row publication for production-sized datasets.

Use `MetadataBinding` to add fields to existing payloads. A complete example
for a translation store carrying SOURCE and TARGET text:

```python
from anydataset import AnyDataset
from anydataset.store import MetadataBinding

GLOSSARY = (("机器学习", "machine learning"), ("网络", "network"))

def translations():
    return AnyDataset.from_store("translations-v1")

def match_hotwords(sample):
    source = sample[Role.SOURCE, Modality.TEXT].text()
    target = sample[Role.TARGET, Modality.TEXT].text()
    return {hotwords: tuple((a, b) for a, b in GLOSSARY if a in source and b in target)}

binding = MetadataBinding(
    output_dir="translations-hotwords-v1",
    dataset_factory=translations,
    input_id="translations-v1",
    metadata_id="glossary-v1+substring-match-v1",
    fields=(field,),
    metadata_fn=match_hotwords,
)
with binding.start(max_new_samples=100_000, commit_samples=512) as job:
    status = job.wait()

with binding.open_live() as dataset:
    dataset.refresh()
    facts = dataset.metadata.read_many([0, 2], fields=(hotwords,))
```

Each `produce()`/`start()` processes one bounded window. Call again to continue;
upstream growth is consumed by subsequent calls. It owns an exclusive producer
lease, while readers and `status()` remain independent. Status reports
`completed_samples`, `sealed`, and advisory `writer_active`. READ bindings may
omit `metadata_fn`. `open()` pins a prefix; `open_live()`/`refresh()`/`wait_until()`
follow the established explicit-refresh contract.

The extension records source sample IDs with its published rows. Opening and
resuming validate that prefix in bounded 512-row batches (total work is linear
in published row count, so opening is not constant-time). Reordered/shrunk
inputs and duplicate inherited keys are rejected. `input_id` and `metadata_id`
are explicit revision contracts: changed content under unchanged sample IDs
requires a new input revision, and changed vocabulary/matching logic requires
a new metadata revision and output root.

The returned dataset delegates payload reads to the original source and joins
its inherited facts with new columns. Source files must remain available.
Extensions can be stacked by using a prior binding's `open` as the next factory.
To export a standalone copy, materialize this dataset with metadata inheritance.
Original payload files are never rewritten. Interrupted runs resume from the
extension's authoritative snapshot, ignoring unpublished suffixes. Old snapshots
and abandoned chunks are retained conservatively; reclamation remains separate.

## Cost interpretation

```python
def cost_fn(columns):
    return columns[length].values + 1

loader = (
    dataset.loading("cost_aware")
    .costs(cost_fn, max_batch_memory=4096)
    .batching(planning_window=512)
    .runtime(collate_fn=list)
    .build()
)
```

The callback receives a batch of metadata columns and returns positive integers
shaped `[N]`, within int64 range. It must be cheap and deterministic. NumPy
vectorized arithmetic is supported; no matrix multiplication or device transfer
is required by this contract. Null handling and units belong to the callback. Fixed numeric fields are gathered
in one batch; variable fields are fetched lazily only if the callback accesses
them. Adding hotword strings does not make a numeric-only cost formula decode them.
The same `costs=cost_fn` boundary is available to materialization and translation.
An explicitly supplied indexed `CostSource` remains supported for application
owned lookup tables; AnyDataset never starts a service for it.

Callbacks are evaluated only inside requested planner windows or bucket pools.
Changing a formula does not write artifacts or rescan payloads. Formula identity
participates in the DDP planning handshake, not a durable cost version. Sorting,
packing, shuffle, padding, DDP ownership/tail agreement and planner cancellation
remain planner concerns. Metadata storage has no positive-cost constraint.

## Dynamic materialization and inheritance

`ViewMaterializationOptions` accepts `metadata_fields`, `metadata_fn`,
`metadata_block_samples` and `inherit_metadata` (default true). Local fields
are captured from provider output. Existing parent fields are copied by explicit
source index projection, so a tokenized view retains waveform/text facts while
adding its codes facts. Derived names cannot overwrite inherited names. If an
output replaces a view for which facts were inherited, explicitly disable
inheritance and capture the changed facts instead.

Materialized exports own the inherited numeric columns. They therefore remain
usable after the parent store is retired. The low-level block primitive also
supports pinned parent references; those references require their owner to
retain parent files and are not used to hide a parent lifetime dependency in
ordinary exports.

For fixed numeric columns, one preallocated mmap belongs to one bounded
random-access block. Block capacity
and publication size are independent: many commits can append to a block, and
only a full block causes the next claim. A final partial block may seal. Writers
never resize/truncate mapped files, rewrite committed slots, or use validity
bitmap bytes shared by old and new rows.

The authoritative materialization catalog publishes an immutable metadata
snapshot reference together with the payload/index segment prefix. Metadata
files may be ahead internally, but readers only see the referenced count.
Fixed numeric block/catalog files retain schema version 1. Blocks/catalogs
containing variable fields explicitly use version 2; existing version 1 files
remain readable without reinterpretation. Materialization catalogs now
write schema version 3 and explicitly decode schema version 2 without metadata.
Static canonical store schema remains version 3.

Recovery starts from the authoritative sample catalog, never the newest staged
metadata descriptor. Full immutable blocks are hardlinked (copied when required
by permissions/filesystem); the partial tail is copied into a fresh allocation.
Unpublished suffixes are abandoned. Existing snapshots retain their original
paths and bytes. Old generations are conservatively retained; automatic pruning
of unreferenced metadata generations is not implemented.

Readers have bounded process-local block caches, pinned descriptor pickles,
spawn/fork reopening, and owned-array reads. Old metadata snapshots stay valid
until their dataset is closed. Local kill tests cover death after payload write,
after metadata write, and immediately after joint catalog publication. Shared
filesystem visibility and durability still require target-environment testing.

## Asynchronous publication and observation

Materialization and filtering each expose an independent `start()` and bounded
`produce()` operation. Cost evaluation runs from metadata in the downstream
planner, including its existing background planning mode; it needs no producer.
Intermediate committed prefixes are directly readable while other stages run.
There is no central task lifecycle or implicit rescheduling after a bounded call.

A live reader captures a committed snapshot on open. Call `dataset.refresh()`
to install the latest published prefix without waiting for future rows. It
returns `DatasetGrowth` on growth, otherwise `None` (sealing can still change).
Between refreshes, `len`, metadata, identities and scalar/batch access use that
snapshot. Negative indexes use its length; out-of-range access raises
`IndexError`. A previously obtained metadata object stays pinned after refresh.
Pickle/spawn also preserves the saved prefix, including an initially empty one.

```python
with read_binding.open_live() as dataset:
    dataset.refresh()
    n = len(dataset)
    columns = dataset.metadata.read_many(range(n), fields=[length])
    # Explicit waiting is separate from random access:
    dataset.wait_until(n + 1, timeout=30)
```

`wait_until`, `wait_decision`, and `wait_complete` explicitly refresh while
waiting. Loader planning retains its explicit refresh boundary and DDP prefix
agreement. Serialize refresh and access on a shared reader if multiple threads
need one coherent application-level snapshot.

Materialization and decision `status()` report committed counts, `sealed`, and
`writer_active`. The last field probes an existing exclusive kernel writer lock
without waiting, creating a directory, or starting a provider. It is an advisory
observation, separate from the catalog snapshot. A stale lock file is inactive;
a killed writer releases its kernel lock. An incomplete idle catalog remains
resumable. Use the stage's `ProducerHandle` for its own process result or error.

## Migration and maintenance

Existing stores remain readable, but do not silently acquire metadata. Prepare
a new root with `DatasetWriter(...).write(existing_dataset,
metadata_fields=..., metadata_fn=...)`, validate it, then switch the application
binding. The old root is not changed. In-place item-metadata patching on a store
with immutable facts is rejected; corrections require an explicit new revision.

Remove application construction of `CostManifest`, `CostReader`,
`ManifestCostSource`, `CostContext`, `CostSpec`, `LocalShardScope`, and producer
processes. `cost_row`/`cost_rows` and their raw-row fallback are removed. Replace
them with dataset metadata and the batched callback above. Old cost files are
not deleted or automatically interpreted as physical facts.

`StreamingCostAdapter` and its persistent ID backend are removed. Streaming
consumers supply facts for the bounded map-style window they own (for example
with `Metadata.from_columns`); no complete shard scope or background compute
queue is required. `VirtualDisk` retains its general fixed metadata slot and
`put_metadata`/`get_metadata`; cost-specific SQLite methods are removed. Numeric
metadata allocations can live in that fixed slot independently of rotating
payload directories.

Fixed numeric facts, UTF-8 strings, nested typed lists, local filesystems, and
indexed-tar payloads are supported. Arbitrary dictionaries/Python objects are
not serialized. Automatic metadata-generation reclamation and source-specific
projections beyond explicit capture remain separate work.
Performance evidence and its limits are recorded in
[metadata validation](experiments/results/006_metadata_blocks.md).
