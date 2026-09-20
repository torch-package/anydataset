# Migrating to anydataset 2.0

> Historical record: cost producer/manifest/reader APIs described below have
> been removed. See [dataset metadata and cost functions](dataset_metadata_cost.md)
> for the current contract and migration.

anydataset 2.0 removes overlapping public entrances and task-specific wrappers.
The release is intentionally breaking at the Python API boundary. It does not
silently add compatibility aliases for the removed names.

## Compatibility boundary

The 2.0 Python API cleanup does not change the canonical `Sample` mapping, enum
values, `Spec` identity, stable sample IDs, translation identities, or the
canonical store schema. Existing store migration and legacy-read policies still
apply according to the store's own schema version. A Python major-version bump
does not authorize rewriting or relabeling persisted data.

Private filter catalogs, materialization catalogs, process messages, and cache
paths are implementation details. Applications should reopen them through the
public workflow that owns them rather than retaining private paths or handles.

## Public API changes

| Before 2.0 | 2.0 | Migration |
| --- | --- | --- |
| `resolve_dataset(...)` | `resolve_spec(...)` | The function returns a physical `Spec`, not a parsed dataset. |
| Concrete classes from `anydataset.dataset.source` | `Source`, `Spec`, source shorthands, or `register_source(...)` | Concrete built-in source implementations are registry details. |
| Store `AudioView.FILE` implicitly extracted to a path | Store `AudioView.FILE` returns `FileBytes` by default | Pass `file_mode="path"` only when a downstream API strictly requires a filesystem path and provide a writable `ANYDATASET_HOME`. |
| `Batch` | `SchemaBatch` | `collate_fn(schema)` still constructs the generic schema-driven batch. |
| `batch.field_lengths(...)` or public `field_lengths(...)` | `batch.lengths(field)` | Length derivation belongs to `SchemaBatch`. |
| `dataset.dataloader(...)` | `dataset.loading(...).costs(...).batching(...).runtime(...).build()` | `LoadingPlan` is the only public DataLoader configuration entrance. |
| loading preset `remote_audio` | `locality_aware` | The policy is payload-agnostic and still requires explicit costs. |
| `IndexSelection(dataset, indices)` as a dataset wrapper | `IndexSelection(DatasetUniverse(dataset), indices)` plus `universe.select(selection)` | `IndexSelection` now represents membership; `SelectionView` remains the selected dataset. |
| `Morphology`, `build_toy_*`, and `speech_grid_batch(...)` | `AudioBatch`, `SpeechBatch`, `SpeechGridBatch`, `SpeechGridView`, and their collators | Test builders and intermediate grid representations are not public API. |
| `FilteredDataset` and `select_by(...)` | `DecisionView.select(...).open()` | All selected datasets use `SelectionView`. |
| `FilterRule.apply_with_report()` and `FilterApply*` values | `FilterRule.apply()` or `bind()` / `produce()` / `open()` | `produce()` returns `DecisionStatus`; structured logs own operational diagnostics. |
| `cleanup_filter_generations(path)` | No public replacement | Generation paths and cleanup are private publication details. |
| `QualityRule` | `FilterPredicate` for the callable contract; `quality.Rule` for named quality composition | Filtering owns predicate execution, while quality owns rule policy. |
| `TranslationMaterializer` and store-level translation schema helpers | `machine_translation(...)` or a configured `MaterializedSampleBinding` | Translation is a workflow; store exposes generic materialization bindings with explicit READ/WRITE access. |

`anydataset.filter` also adds `FilterPipeline`, `FilterStage`,
`BoundFilterPipeline`, and `DecisionRecord`. `anydataset.store` adds reusable
materialized-view binding and item-metadata patch contracts. Provider additions
include pinned audio-tokenizer bindings and waveform-to-file composition.

The removed `MossTTSProvider(max_reference_files=...)` option has no provider
replacement. Remove it from callers; `anytrain` owns temporary reference-file
materialization.

## Runtime compatibility boundaries

The following names are no longer emitted or exposed: `MissingSampleIdsError.missing_sample_ids`
(use `sample_ids`), and the generic worker field `samples_per_second`
(use the stage-specific `*_service_samples_per_second` or
`wall_clock_samples_per_second` fields).
`ManifestCostSource.busy_policy` and the public `CostFallbackStats` counters are
removed. Delete the `busy_policy` argument rather than translating its value.
The `materialize_callable_costs` loading option is also removed. Callable costs
are produced by the standalone rank-local cost process and consumed through a
detached `ManifestCostSource` reader for asynchronous precomputation and
cross-epoch reuse.
`ManifestCostSource.cost_for(index, row)` is removed; use `get(index)`,
a consumer-only operation: it performs bounded
point-lookup polling until the standalone rank-local whole-shard process
durably publishes the cost, and it never invokes `cost_row` or `cost_fn` as a
foreground fallback. The producer process is independent of `DataLoader`
lifetime; it continuously advances through the whole local shard and its
durable rows are reusable across epochs when the identity is unchanged. An
incomplete manifest preserves the requested shuffle
and ordering semantics and either waits within the configured bound or fails
explicitly; it does not silently enter an ordered warmup or drop samples. The
producer now commits computed costs in batches (`publish_batch_size=256` by
default); configure a smaller value only when lower first-publication latency
outweighs durable write throughput.

The producer-side `ManifestCostSource.compute_if_missing()`,
`try_compute_if_missing()`, claim state, and per-index prefetch APIs are
removed. Cost production now runs only in the standalone
`anydataset-cost-producer` process (or its module equivalent), while training
opens a detached read-only `CostReader`/`ManifestCostSource`. A cost miss waits
for durable publication within the configured reader timeout; it never computes
in the planner or a `DataLoader` worker. `publish_batch_size` and
`publish_interval` control commit size and visibility latency. An old
`claims.jsonl` manifest is rejected and must be migrated by publishing the
desired costs into a fresh manifest.

Compatibility that protects an external or persisted contract stays at its
boundary: scalar `sample_id(index)` implementations are expanded only by
`resolve_sample_ids()`; old runtime pickle state is migrated in
`__setstate__`; and malformed materializer resume JSON is quarantined at
metadata loading. A complete filter generation without persisted sample-ID
lineage is rejected before a source-free selection is opened. Store schema and
runtime-pickle migrations continue to require their explicit version/policy
paths; permission and other I/O errors propagate instead of being treated as
missing resume state.

## Loading migration

Before:

```python
loader = dataset.dataloader(
    costs=costs,
    max_batch_memory=64_000,
    shuffle=True,
    collate_fn=collate,
    num_workers=4,
)
```

After:

```python
loader = (
    dataset.loading("cost_aware")
    .costs(costs, max_batch_memory=64_000)
    .batching(shuffle=True)
    .runtime(collate_fn=collate, num_workers=4)
    .build()
)
```

For shard-local planning, use `dataset.loading("locality_aware")` and provide
explicit costs. Unit-cost loading starts with `dataset.loading()` and sets
`batch_size` through `.batching(...)`.

## Filtering migration

Before:

```python
applied = rule.apply_with_report(dataset_factory=dataset_factory, device="cpu")
filtered = applied.dataset.select_by("accept")
report = applied.report
```

After, for the blocking case:

```python
selected = rule.apply(
    dataset_factory=dataset_factory,
    labels="accept",
    device="cpu",
)
```

After, when status, metrics, or incremental publication is needed:

```python
decisions = rule.bind(
    dataset_factory=dataset_factory,
    labels="accept",
    metrics=True,
)
status = decisions.produce(device="cpu")
selected = decisions.open()
records = tuple(decisions.iter_metrics())
```

`DecisionStatus.counts` describes every label in one published-prefix
observation. `DecisionRecord` carries stable `sample_id`, label, and JSON metrics.
Neither API exposes physical generation paths.

For multiple published rules, use `FilterPipeline`. Record `metrics=True` on
the stages whose catalogs were produced with metrics, then pass the same shared
`input_id` and `max_new_samples` when opening the pipeline. The pipeline is a
read-only intersection; produce each stage explicitly through its own
`DecisionView` before opening it.

## Source and preset migration

Import only the source extension contracts:

```python
from anydataset import Source, Spec, register_source, resolve_spec
from anydataset.dataset.source import (
    DatasetSource,
    DirectDatasetSource,
    ShardingSource,
)
```

Use `CommonVoice(languages=...)`; the `language` and `langs` aliases are removed.
Use `WMT19(source_lang=..., target_lang=...)` and `Fleurs(locale=...)`. Preset-owned
physical options such as `config_name` cannot be overridden through untyped load
options; construct a raw `Spec` when intentionally bypassing a preset contract.
Custom sources that only open an existing resource may implement
`DirectDatasetSource.open(spec)` to avoid creating a source prepare cache.

## Canonical store read migration

`read_store_dataset(...)`, `AnyDataset.from_store(...)`, and `Source.STORE` now
default `AudioView.FILE` to `FileBytes`. Default canonical-store reads validate
the sample manifest in process memory and do not create persistent validation
markers, extraction caches, or access locks. Supplying `cache_permissions=`
opts into a reusable persistent validation marker. Supplying
`file_mode="path"` explicitly requests extraction plus a retained-file lease;
failure to create that cache is reported and never silently changes the payload
type. Existing serialized `StoreDataset` readers retain the file mode recorded
in their pickle state.

## Release checklist

1. Replace removed imports and loader calls.
2. Stop retaining filter cache paths or apply-report objects.
3. Confirm custom sources use `register_source(...)` and stable source keys.
4. Run application tests against `SchemaBatch` and the new selection model.
5. Validate persisted stores with the existing store integrity and migration
   tools; do not infer a physical schema migration from the package version.
