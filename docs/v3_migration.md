# Migrating to anydataset 3.0

anydataset 3.0 tightens correctness defaults: identity that can silently
misalign, unbounded waits, and unsafe local IPC defaults now fail closed. The
release is intentionally breaking at the behavioral boundary; it does not add
compatibility flags for the old lax defaults.

## Compatibility boundary

The 3.0 changes do not rewrite or relabel persisted data. The canonical
`Sample` mapping, enum values, the canonical store schema, and stored stable
sample IDs are unchanged. Two cache identities intentionally change (TSV
`root_field`, machine-translation collection `universe_id` v4): old caches are
not corrupt, they simply re-prepare and re-derive under the new identity.

## Behavioral changes

| Area | Before 3.0 | 3.0 | Migration |
| --- | --- | --- | --- |
| Durable filter decisions | Any dataset could bind; positional `spec:<id>:<position>` fallback IDs were persisted silently | `FilterRule.bind()` refuses datasets whose source lacks native `sample_id()` | Provide a source with `sample_id()`, or pass `allow_positional_sample_ids=True` for throwaway caches |
| Cost production | `compute_if_missing` / `try_compute_if_missing`, per-index prefetch, and the callback bind could start implicit production | Removed; every cost read requires an explicitly owned whole-shard `CostProducer` | Use `SubprocessCostProducer`, `ManifestCostSource.spawn_producer(...)`, `run_cost_producer(...)`, or the `python -m anydataset.dataset.cost.produce` CLI |
| Consumer cost waits | Default `wait_timeout` 300s | 60s | Tune `wait_timeout` explicitly for slow producers |
| Provider transport | TCP endpoints could bind any host; no request timeout; unpinned wire format | Non-loopback TCP requires `allow_unsafe_tcp=True`; `request_timeout` bounds each call; the wire protocol is versioned | Run remote providers behind a trusted encrypted boundary and update both ends together |
| TSV `root_field` | Operational option excluded from `Spec.id` | Part of the physical identity | Datasets differing only in `root_field` re-prepare under separate cache paths |
| Live store readers | A shrunken or replaced catalog prefix could mix old and new tails | Fails closed with `ValueError` | Repair or re-publish the catalog; readers never mix generations |
| Windowed DDP loading | Misconfiguration surfaced at the first `__iter__` | `LoadingPlan.build()` fails fast once `torch.distributed` is initialized with more than one rank | Pass an explicit non-default `planner_process_group` before `build()` |
| Machine-translation collection identity | `universe_id` v3 name/count concatenation | v4 digest over ordered branch definitions, counts, and catalog identities | Derived identity only; reopen collections to recompute |

## Additive highlights

Built-in speech corpus presets (`AISHELL_1`, `AISHELL_3`, `GIGASPEECH`,
`HIFITTS2`, `LJ_SPEECH`, `TEDLIUM`, `VCTK`, `VOXPOPULI`, `WENETSPEECH`,
`WENETSPEECH4TTS`), process-backed cost producer entrances that keep a `fork`
DataLoader context valid, shared decoded manifest row-group caches, and
bounded translation branch production with explicit timeouts.
