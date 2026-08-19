# Filter Decisions and Cached Partitions

A filter materializes one decision for every sample in a complete
`DatasetUniverse`. It does not copy payloads or shrink the input of later
operations. Labels become a `Selection` only at the consumer boundary, and the
opened dataset is always a `SelectionView`.

## Blocking selection

`FilterRule.apply()` is the short blocking workflow:

```python
from anydataset.filter import FilterRule


def dataset_factory():
    return build_dataset()


rule = FilterRule("quality-v2", quality_factory, version="model-2026-08")
train = rule.apply(
    dataset_factory=dataset_factory,
    labels="accept",
    device="cpu",
    batch_size=256,
)
```

It binds the rule, produces missing windows until the currently visible
universe is covered, selects the requested labels, and returns a fixed
`SelectionView`. The returned dataset owns payload access only. It does not
expose rule metadata, counts, metrics files, cache paths, or generations.

## Explicit production and reading

Keep the `DecisionView` when the caller needs incremental production, status,
reselection, live reads, or metrics:

```python
decisions = rule.bind(
    dataset_factory=dataset_factory,
    labels="accept",
    metrics=True,
    max_new_samples=100_000,
)

status = decisions.status()
while status.completed_samples < status.total_samples:
    status = decisions.produce(
        device="cpu",
        batch_size=256,
        num_workers=2,
    )

print(status.counts)
with decisions.open() as train:
    first = train[0]
with decisions.select("review").open() as review:
    first_review = review[0]
```

One `produce()` call publishes at most the next missing decision window. It may
also publish a contiguous ready generation into the decision catalog without
rerunning the predicate. Calls on one `DecisionView` reuse one predicate per
device in single-device execution.

`DecisionStatus` is one consistent catalog observation:

- `total_samples` is the current bound-universe length;
- `completed_samples` is the published contiguous prefix;
- `counts` is an immutable distribution over every terminal label in that
  prefix, independent of `DecisionView.labels`.

Pending coverage is `total_samples - completed_samples`. A growing source may
append after a status call, so status intentionally has no `complete` or
`sealed` property.

## Fixed and live readers

`open()` pins the published prefix visible when it opens. Reopening may observe
later publications, but an existing fixed reader never grows.

`open_live()` returns the shared dataset-level `LiveMapStyleABC` contract. It
follows source segments and decision publications, supports
`wait_until(count, timeout=...)`, and exposes `sealed`. Its `len()` is the
currently selected prefix. Access beyond that prefix waits for publication and
honors the reader timeout.

If `dataset_factory()` returns a `SelectionView`, decision production unwraps
and scans its complete universe. Opening the result reapplies that upstream
selection and intersects it with the new decision selection. Selection labels
therefore never enter predicate coverage or decision identity.

Across a one-to-one transform, selection projection validates stable
`sample_id` lineage. Dense `sample_index` values are coordinates within one
universe and are not cross-stage identifiers.

## Labels and rule identity

Predicate outputs normalize as follows:

- `True` becomes `"accept"`;
- `False` becomes `"reject"`;
- strings are used directly;
- enums use their string value, or their member name for non-string values;
- `FilterDecision` carries a label and JSON metrics.

The predicate factory is a zero-argument, worker-safe construction boundary.
It is called in the process that owns predicate execution and receives complete
canonical `Sample` values.

`FilterRule.name`, `rule_id`, `version`, and `content_id` define declared rule
identity. Change `version` or `content_id` whenever model weights, thresholds,
parsing, or preprocessing can change outputs. The library does not infer those
semantic changes.

The complete universe identity is the other identity input. For an
application-owned logical dataset without `universe_id()`, pass a non-empty
`input_id` and change it when content, order, or sample lineage changes.
Selections are excluded from identity.

When a terminal selection becomes the physical input of a downstream
materializer, it needs a distinct identity. Bind the filter with an explicit
upstream `input_id`, then use `DecisionView.selection_id`; the value combines
that upstream identity, declared rule identity, and selected labels without
depending on a callable representation:

```python
decisions = rule.bind(
    dataset_factory=dataset_factory,
    input_id="translated-text-v3",
    labels="accept",
)
tts_input_id = decisions.selection_id
```

The decision cache still excludes labels. The derived selection ID is a
downstream materialization identity, not a decision-cache key.

## Metrics

Metrics require an explicit decision handle:

```python
from anydataset.filter import FilterDecision


def metric_factory():
    return lambda sample: FilterDecision(
        label=is_good(sample),
        metrics={"score": quality_score(sample)},
    )


decisions = FilterRule("quality-score-v2", metric_factory).bind(
    dataset_factory=dataset_factory,
    metrics=True,
)
status = decisions.status()
while status.completed_samples < status.total_samples:
    status = decisions.produce(device="cpu")

for record in decisions.iter_metrics():
    export(record.sample_id, record.label, record.metrics)
```

`iter_metrics()` requires `metrics=True`, fixes the published prefix when
iteration starts, visits every label in universe order, and ignores the current
selection labels. It yields frozen `DecisionRecord(sample_id, label, metrics)`
values. Callers needing the current dense coordinate can use `enumerate()`.

Metrics mappings must have string keys and JSON values. NaN and infinity are
rejected. Physical Parquet columns, manifests, generation leases, and cache
paths are private persistence details; `iter_metrics()` is the supported export
boundary.

## Publication and recovery

Decision data is stored as immutable filter generations referenced by a
versioned append-only decision catalog. A writer publishes a complete
generation before atomically advancing the catalog. Readers see only committed
prefixes and lease each generation while reading one window.

Completed scan fragments remain in a private resume area until publication. A
retry validates and replays those fragments, so already committed scan ranges
do not rerun. After publication, writers remove unreferenced and unleased
obsolete generations. Generations referenced by a decision catalog are
committed data and are retained. There is no public path-based generation
cleanup function; destructive whole-cache maintenance belongs to a separate
future maintenance facade.

`FilterRule.apply(..., permissions=...)` and `bind(..., permissions=...)`
accept `WritePermissions(file=..., directory=...)`. The bound `DecisionView`
uses the value for AnyDataset-owned resume fragments, generations, catalogs,
and locks. Resume fragments and generations use the requested mode at creation
and remain subject to the process `umask`, default ACLs, and filesystem
semantics. Decision catalogs, lineage sidecars, and their catalog lock apply an
explicit value exactly after creation, so `umask` cannot remove its bits.
`None` uses each operation's default requested mode and ordinary `umask`
behavior.
Requested file modes must include owner `rw` (`0o600`) and requested directory
modes owner `rwx` (`0o700`); an overly restrictive `umask` can still remove that
access and make a later step fail. Resume metadata includes the requested value
and rejects a different value before reusing fragments, but does not record or
compare `umask`; keep the launcher `umask` stable when effective modes must be
uniform. Existing paths are not chmodded. Predicate/provider-created files and
structured runtime logs remain outside this policy.

Catalog schema, generation identity, decision partitions, and physical metrics
schema are versioned independently of the Python 2.0 API cleanup. Unsupported
catalog versions and malformed manifests fail explicitly.

## Execution options

`device="auto"` selects all CUDA devices visible to PyTorch, or CPU when CUDA
is unavailable. It respects `CUDA_VISIBLE_DEVICES`. A spawned CUDA worker sees
only its assigned physical device and executes on process-local `cuda:0`.

Pass `device="cpu"` for one CPU process or an iterable such as
`("cpu:0", "cpu:1")` or `("cuda:0", "cuda:1")` for explicit parallel
execution. Multi-device execution uses `Runtime.process_start_method`, defaults
to `spawn`, and requires picklable module-level dataset and predicate factories.
Each worker is an isolated full-model replica: its model runtime receives
`RANK=0` and `WORLD_SIZE=1`, while AnyDataset keeps sample ownership in private
`ANYDATASET_SHARD_*` variables. A device list is replica/data parallel execution,
not DDP or one model split across devices.

`batch_size` controls predicate input batches. A predicate may implement
`call_batch(samples)` and must return one ordered output per input sample.
Predicate OOM errors split batches recursively while preserving order; other
exceptions propagate unchanged. `num_workers` controls per-process DataLoader
workers.

`commit_samples` bounds decision fragments, `max_shard_samples` bounds physical
Parquet shards, and `write_workers` / `write_prefetch` control asynchronous
fragment writing. Structured runtime logs record cache hits/misses, generation
publication, timing, progress, worker failures, and log locations. These are
operational diagnostics rather than public result objects.

## Online safety net

For rare CPU-only rejects after opening an accepted offline selection, wrap the
`SelectionView` with `RejectReplaceDataset`. It does not participate in decision
identity and hard-fails when reject rates are high. See
[`online_filter.md`](online_filter.md).
