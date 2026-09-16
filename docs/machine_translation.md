# Machine Translation

Machine translation is an append-only collection of sequential sources. One
source binds one replayable map-style `AnyDataset` factory and may contain
several language branches. Branches within the current source can run
concurrently; the next source can be added only after the current source is
complete and explicitly sealed.

## Source lifecycle

```text
add_source -> add lang branches -> produce concurrently -> seal -> add_source
```

The lifecycle has the following invariants:

- one `source_id` is bound once per runtime configuration to one factory;
- the factory must be replayable because production workers and
  `production_status()` may call it independently;
- only the last source may be unsealed;
- an unsealed source blocks `add_source()`;
- a sealed source cannot add languages or produce more samples;
- source growth or changed physical contents require a new versioned
  `source_id`.

The durable `sources.json` catalog records source and branch order. It does not
serialize Python factories and is not a dataset snapshot. Reconstructing a
process binds the same source IDs and branches again; each materializer still
validates its physical catalog identity and provenance.

Read-only reconstruction omits `provider_factory`. In that mode `add_source()`
and `lang()` only bind and validate definitions already present in
`sources.json`; missing definitions fail without creating `.sources.lock` or
modifying the catalog. `provider_id` remains required because it validates
published branch provenance. Supplying `provider_factory` enables catalog
registration and production; only that write-capable configuration may seal a
source.
`TranslationBranch.status()` reads only the committed branch store. An
unsealed branch therefore reports `expected_samples=None`; a producer that
needs the exact remaining source count uses `production_status()`, which
requires the configured provider and deliberately opens the source factory.

## WMT19 in both directions

One WMT19 factory is one source. Its Chinese and English roles become two
language branches that can be assigned to different devices:

```python
from anydataset import AnyDataset, Lang, machine_translation
from anydataset.dataset import CostBatching
from anydataset.provider import TranslationProviderFactory
from anydataset.store import WritePermissions
from anydataset.types import Role


def wmt19():
    return AnyDataset.preset(
        "wmt19",
        source_lang=Lang.ZH,
        target_lang=Lang.EN,
    )


translations = machine_translation(
    output_dir="/data/translations",
    provider_factory=TranslationProviderFactory(backend_factory),
    provider_id="qwen-translation-v3",
    batch_size=32,
    cost_batching=CostBatching(ordered=True),
    shuffle=True,
    seed=0,
    fragment_samples=1024,
    permissions=WritePermissions(file=0o640, directory=0o750),
    cache_permissions=WritePermissions(file=0o600, directory=0o700),
)

wmt = translations.add_source("wmt19-zh-en-v1", wmt19)
wmt.lang(
    Lang.EN,
    from_role=Role.SOURCE,
    into=Role.TARGET,
    selection_factory=zh_selection_factory,
    costs=zh_cost_reader,
    cost_name="prompt_tokens",
    max_batch_memory=16_384,
    work_metrics={"target_tokens": target_token_counter},
)
wmt.lang(
    Lang.ZH,
    from_role=Role.TARGET,
    into=Role.SOURCE,
    selection_factory=en_selection_factory,
    costs=en_cost_reader,
    max_batch_memory=16_384,
)

status = wmt.produce(
    assignments={
        Lang.EN: "cuda:0",
        Lang.ZH: ("cuda:1", "cuda:2"),
    },
    max_new_samples=50_000,
)
while not all(branch.sealed for branch in status.values()):
    status = wmt.produce(
        assignments={Lang.EN: "cuda:0", Lang.ZH: ("cuda:1", "cuda:2")},
        max_new_samples=50_000,
    )
wmt.seal()
```

The first branch projects WMT19's Chinese `Role.SOURCE` item and generates an
English `Role.TARGET` item. The second projects the English `Role.TARGET` item
and generates a Chinese `Role.SOURCE` item. The unused role is not passed to the
provider as a reference translation.

After `wmt.seal()`, another physical corpus can be appended:

```python
web = translations.add_source("web-zh-v4", web_zh_factory)
web.lang(Lang.EN)
```

Calling `add_source()` before `wmt.seal()` is an error. Adding another language
to `wmt` after sealing is also an error.

## Unsupervised corpora

Inputs do not need a source/target role pair. The defaults read
`Role.DEFAULT` and add generated `Role.TARGET` text:

```python
web = translations.add_source("web-zh-v4", web_zh_factory)
web.lang(
    Lang.EN,
    costs=text_cost_reader,
    max_batch_memory=16_384,
)
```

Source languages are read from each selected `TextItem`'s `TextMeta.LANG`.
Paths, source IDs, and role names never substitute for canonical language
metadata.

## Selection and costs

Each `lang()` may provide its own `selection_factory`, allowing different role-
or language-specific quality rules over the same source. Production ignores
this consumer-only map and covers the complete source universe, so changing
accepted labels does not invalidate generated translations. Both fixed
`open()` and `open_live()` apply the same optional map to the materialized
branch; omitting it is an identity map.

`BoundFilterPipeline` implements the generic `map_selection(universe,
follow=...)` contract. Its `DecisionSource` locates committed decision metadata
without reopening the original dataset factory, and its accepted physical
IDs join onto the translation output by stable `sample_id`, so the target may be
a sparse or reordered subset. A fixed reader freezes
both physical and decision metadata at open time; a live reader follows both
append-only catalogs. Decision coverage may be shorter than translation
coverage while a filter producer is stopped or resuming.

`TranslationBranch.segment_catalog_id()` returns that branch's stable catalog
identity without opening payloads, including before the first segment is
published. Use it to bind `DecisionSource.segment_catalog(...)` when filtering
and branch materialization need to advance independently.

If the source factory itself returns a `SelectionView`, that view is instead the
branch materializer's exact provider input and only selected rows are translated.
Its `source_id` must therefore be versioned with the selected-input identity;
do not reuse a full-universe source ID or output root. Branch-specific reader
selections remain preferable when languages use different rules or translation
generation should stay complete.

Role projection delegates source `sample_id`, `global_index`, `cost_row`, and
dataset-owned shuffle ordering. `costs` accepts a read-only `CostSource`
(such as `CostReader`/`ManifestCostSource`) aligned to the branch materializer
input indexes. Cost callbacks run in the standalone cost producer; callbacks,
sequences and iterables are rejected by branch configuration.
`max_batch_memory` controls the cost budget and the
collection's `batch_size` remains the maximum number of samples per provider
call. Oversized samples are rejected by default; an ordinary DataLoader may
opt into `CostBatching(drop_oversized=True)` to warn and skip them, but
materialization keeps the strict default because it requires complete index
coverage. `machine_translation()` passes `shuffle` and `seed` to every branch
materializer; the defaults ask each source for its deterministic seed-0 shuffle
plan, while `shuffle=False` keeps source order. Resume and fragment publication
continue to use global source indexes even when planning changes batch composition.
`cost_name` labels the planner unit in reports. `work_metrics` optionally maps
caller-owned output counters (for example, tokenizer-backed target tokens) to
names; the materializer aggregates those units and reports unit throughput
without embedding a tokenizer in AnyDataset.

## Production ownership

Each `(source_id, branch_id)` owns an independent output directory, producer
lock, fragment resume area, and segment catalog. Language branches within the
current source run in independent non-daemon processes. Assigning several
devices to one branch additionally enables materializer index sharding.

Language assignment keys are accepted only when exactly one branch in the
source generates that language. Use an explicit `branch_id` when a source has
several branches for the same target language. Dataset, backend, provider, and
cost reader configurations must be picklable for process-backed execution.
Live `CostReader`/manifest handles cannot cross a process boundary; custom
readers must reopen their read handles in the owning process.

`permissions=` applies to the collection catalog and each branch's staging,
fragments, locks, segment catalogs, and published stores. `cache_permissions=`
is separate: it follows source and materialized-store reads and explicitly
enables anydataset-owned persistent validation markers. `AudioView.FILE`
extraction and its cache locks occur only when a caller selects
`file_mode="path"`; the store default is in-memory `FileBytes`.
Both values reach branch worker processes. `None` leaves creation modes to the
operation's default requested modes and `umask` behavior. An explicit
`WritePermissions` supplies the requested mode to the collection/source
catalogs and their locks; staging, fragments, segment catalogs, and published
stores retain ordinary creation semantics under `umask`, default ACLs, and
filesystem rules.
Existing paths are not chmodded. Reusing a branch's materializer resume state
requires the same requested `permissions` value that created it. Resume state
does not track `umask`; keep the launcher `umask` stable when effective modes
must be uniform.

Neither setting controls provider-created files, third-party dataset/model
caches, structured runtime logs, or provider-service sockets. Those artifacts
remain under their owning component's policy.

## Reading and indexes

`MachineTranslation.open()` follows durable source order and branch order,
capturing each branch's current fixed segment prefix. New sources are appended
at the end, so indexes belonging to sealed sources never move. Every global
`sample_id` is qualified as `source_id:branch_id:source_sample_id`.

```python
with translations.open() as dataset:
    sample = dataset[0]

with wmt.open() as wmt_dataset:
    sample = wmt_dataset[0]

with wmt.branch(Lang.EN).open() as zh_to_en:
    sample = zh_to_en[0]
```

An already opened dataset remains a fixed prefix when another source is later
registered. `TranslationBranch.open_live()` exposes the growing branch through
the same optional selection configured for `open()`. There is no flat
collection live view.

## Materialization reuse

Translation remains a specialization of complete-sample materialization:

1. a branch projection retains its configured source text role and adds an
   empty generated text item with the requested language;
2. `TranslationProvider` returns sparse generated text for the configured role;
3. `TranslationBranch` configures a write binding with that branch's role pair
   and canonical text schema;
4. The internal sample materialization engine owns merge, lineage, cost-aware loading, fragments,
   resume, segments, and publication.

Later text-to-waveform and waveform-to-codes stages use the same internal
materialization engine through their corresponding permission-bound bindings.
