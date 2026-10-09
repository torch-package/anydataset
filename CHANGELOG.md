# Changelog

## Unreleased

- Add opt-in metadata backfill for segment-materialization resumes. Declaring
  `metadata_backfill` in `ViewMaterializationOptions` lets a resume with
  metadata capture start from a catalog whose committed rows were produced
  without capture: the committed payloads are re-read once on CPU, the
  prefix catalog is published up to the sample watermark, and live capture
  continues from there. Facts are captured over the committed output rows
  the same way live capture sees them, never over the materialization
  input; payload reads run on worker threads; partial progress is committed
  and published every `publish_interval` rows so an interrupted backfill
  resumes from its last snapshot; `metadata_backfill_replace` rebinds a
  catalog whose captured facts are stale or wrong. Without the option, the
  changed capture configuration keeps failing loudly as before.

- Keep the cost follow producer's rank lease across idle cycles. Training may
  wait for newly appended costs before the next cycle starts; only source
  sealing completes the session. Preserve timeout, cancellation and crash
  detection, and honor sample-identity reuse in detached session checks.

- Add opt-in synchronous `DatasetWriter.write(..., profile=True)` timing with
  bounded aggregate spans for source iteration, serialization, payload and
  manifest I/O, and publication. Reject parallel profiling and preserve store
  artifacts, durability and original write failures.

- Prevent duplicate payload keys when repacking across multiple merge levels.
  Generate rewritten keys from output sample indexes even when intermediate
  stores have already absorbed index offsets; preserve encoding suffixes and
  keep payload-reuse behavior unchanged.

- Resume interrupted segment packs from deterministic staging for the same
  source/base snapshot, output, policy and permissions. Flush and checkpoint
  each completed group, validate it before reuse, and rebuild unacknowledged
  groups before atomic publication. Reject damaged checkpoints and serialize
  competing destinations; legacy random temporary roots are not adopted.

- Apply one socket deadline to provider connection, authentication, send and
  complete response reads; close timed-out connections without background
  request workers. Keep the existing authentication and message wire format.
- Replace cost runtime class injection and module monkeypatch forwarding with
  direct imports through shared storage primitives. Extract planner iteration
  telemetry and expose private selection index capabilities. Refresh the type
  completeness baseline and normalize repository Python formatting.

- Remove the unused access-time materializing dataset and its cleanup helper.
  Isolate producer-session snapshot validation and keep per-consumer readiness
  cursors inside the cost manifest implementation. Public APIs and persisted
  formats remain unchanged; the Chinese quick start now uses a detached cost
  reader.

- End a windowed DDP epoch when any rank exhausts its local plans instead of
  failing on the resulting zero-count window. Ranks keep the full windows they
  already share, the current window is truncated to `min(counts)`, and the
  dropped batches are reported through a promotable `RuntimeWarning`, the new
  run-level `warnings.log`, a `plan_sync_truncated` audit record, and a
  `cost_plan_rank_tail_truncated` log event with `dropped_batches` and
  `epoch_ended_early`. A zero count in the first window still fails loudly, and
  `distributed_plan_sync="epoch"` still requires native equal counts. This makes
  the default `drop_distributed_tail=True` policy usable with small
  `distributed_plan_window` values without a full-epoch scan.

- Consolidate every cost identity check into one declarative key/value
  comparison (`compare_identity_fields`): hard fields reject any mismatch,
  soft provenance fields reject under `STRICT` and warn under
  `SAMPLE_IDENTITY`, and fields omitted on one side merge. Manifest, reader,
  producer, group-header and scope validation now share that primitive instead
  of repeating per-field branches.

- Add an explicit `CostReuse.SAMPLE_IDENTITY` manifest policy and `--reuse`
  producer flag. Under it, durable cost rows are reused by stable `sample_id`
  while the soft provenance fields (`dataset_revision`, `scope_digest`,
  `cost_row_version`, `cost_fn_version`) may drift; the newer values are
  recorded instead of raising. `STRICT` remains the default.

- Add `anydataset-cost-producer --follow` with `--sample-count-fn` and
  `--follow-interval`. The standalone producer keeps one rank shard current as
  an append-only source grows, reusing the published prefix and ending when the
  callback reports the source sealed. Under sample-identity reuse a declared
  reader scope may also be extended to the wider prefix.

- Release `SampleManifestSequence` and `StoreViews` locks around every yield.
  A suspended manifest iterator no longer pins the sequence lock against a
  second reader (the batch planner's cost transport), which previously
  deadlocked store-backed cost-aware loaders before their first batch.

- Make `ManifestCostSource.ready()` read committed index coverage without
  taking shared writer locks or replaying recovery logs. Invalidate cached
  coverage after other connections publish or rebuild the index; keep recovery
  in producer reconciliation and explicit manifest maintenance.

- Require bounded subprocess sorting and batch selection for every explicit-cost
  loader, including precomputed duration sequences. Preserve lazy first-window
  delivery and reuse workers across epochs; keep DDP/accepted-plan callbacks in
  the owning rank. See `docs/process_planning.md` for lifecycle and timings.

- Cache fully decoded store manifest row groups instead of their intermediate
  Parquet dictionaries, so repeated cost-row reads reuse parsed `items` JSON.
- Serialize all shared cost-manifest SQLite mutations through a manifest-wide
  writer gate, use `BEGIN IMMEDIATE` for append/replay/failure transactions,
  and add bounded contention/transaction diagnostics. JSONL remains the
  crash-recovery source of truth; unsupported network-filesystem locking is
  documented explicitly.
- Allow explicit Hugging Face `streaming=True` through a replayable native-
  sharding facade, without changing source identity, and add
  `Emilia(...).streaming()` while preserving the preset's map-style default.
- Add `StreamingCostAdapter` and pinned `StreamingMapWindow` for unknown-length
  iterable sources. Streaming costs use bounded retention, explicit
  `StreamingQueueFull`/`StreamingSampleExpired` states, stable-ID metadata
  reuse, and priority plus aging to prevent old rows from starvation.
- Add the explicit `VirtualDisk` three-slot ring for datasets whose complete
  payloads do not fit on the local/NAS volume. Two bounded data slots rotate
  between leased `active` training I/O and background `prefetch`; a third
  metadata slot is fixed across rotations and persists JSON metadata plus
  reusable cost values. Chunk publication is quota-checked, symlink-safe, and
  atomic; active leases prevent a swap from invalidating readers. See
  [`docs/virtual_disk.md`](docs/virtual_disk.md). Repeated ID lookups can use
  the warm `open_cost_reader()` handle and bounded batch reads.
- Make streaming cost persistence durable and quota-aware: the independent
  ID-keyed backend now uses checksummed A/B header generations, torn-pointer
  recovery, explicit log compaction, sticky-failure rollback, and whole-
  metadata-slot accounting when opened through `VirtualDisk`. Add explicit
  streaming `demand()`/`demand_many()` aliases while keeping finite manifest
  priority compatibility read-only.
- Keep the 3.0 finite map-style cost path as the compatibility boundary;
  4.0 streaming state uses only `DurableCostBackend` and never opens a finite
  manifest as an iterable session.
- Isolate finite cost production behind the standalone
  `anydataset-cost-producer` process. Training-side `CostReader` and
  `ManifestCostSource` are detached readers only; the producer-construction
  symbols are no longer public. Add count- and time-based publication
  controls (`publish_batch_size` and `publish_interval`) and record publication
  count, rows/publication, producer/consumer rates, cache state, and wait
  counters in diagnostics so partial scans are observable.
- Cache validated sample-manifest row groups: `SampleManifestSequence` now
  retains the validated entry tuple per row group (bounded by
  `max_cached_groups`) instead of re-running `validate_sample_entry` over the
  whole group on every random access. Per-index storage round-trips were
  dominated by that repeated validation (a 4096-row group validated once per
  access); the instance fingerprint still pins the store revision each cache
  is valid for.
- Add the `cost_rows` batch surface to the store read path:
  `StoreDataset.cost_rows(indexes)` mirrors `sample_ids` (row-group-ordered
  batch read), `SegmentedDataset.cost_rows` groups a request per immutable
  segment and forwards to the segment's batch accessor (degrading to per-row
  `cost_row` when absent), and `AnyDataset.cost_rows` forwards to the physical
  source's batch accessor with the same per-row degradation.
- Add optional batch identity resolution to the serial cost producer,
  symmetric to `cost_rows`; the standalone CLI (`--sample-ids`) accepts a
  `sample_ids` callback
  (`indexes -> ids`, in request order, `compute_workers=1` only) that
  resolves one lookup window's candidate identities in a single call
  instead of one `sample_id(index)` per index. Per-entry validation,
  duplicate-scope detection, and failure semantics are unchanged; a batch
  error or malformed result degrades the window to per-index resolution
  with a diagnostic warning. Together with `cost_rows` this removes the
  per-index storage round-trips from the whole-shard production loop.
- Add optional batch row fetching to the serial cost producer; the
  `python -m anydataset.dataset.cost.produce` CLI accepts a `cost_rows`
  callback (`indexes -> rows`, in request order, `compute_workers=1` only)
  that fetches one row batch per lookup window for the window's misses
  instead of calling `cost_row` per index. A terminal batch failure or a
  malformed batch result degrades the window to the historical per-index
  fetch, so durable failure semantics and cost identity are unchanged; the
  combination with a sample-domain `CostSpec` or `compute_workers > 1` is
  rejected. Restores the fork's bulk row-group warm throughput for physical
  sources whose per-row read is a storage round-trip.
- Restore the total `cost_row` contract on wrapper layers: `AnyDataset.cost_row`
  falls back to the unparsed physical row (skipping `parse_fn`, which
  materializes large tensors and bottlenecked UniST / HF warm cost scanning)
  when the physical source has no dedicated `cost_row`, instead of raising
  `NotImplementedError`; `AuditedMapDataset.cost_row` degrades to the wrapped
  dataset's row the same way while keeping the read audited. The
  speaker / index-view / online-filter / materializer wrappers still raise
  pending an equivalent upstream decision.

## 3.0.0 - 2026-09-12

- Tighten correctness defaults across identity, waits, and local IPC:
  durable filter decisions reject positional sample identity by default,
  cost reads require an explicitly owned whole-shard producer, provider
  transport refuses non-loopback TCP without an explicit opt-in, live store
  readers fail closed on catalog prefix changes, and windowed DDP loading
  misconfiguration fails at `LoadingPlan.build()`. Existing persisted data
  and stable identities are untouched; two derived cache identities (TSV
  `root_field`, machine-translation `universe_id` v4) intentionally change.
- Document all breaking replacements in
  [`docs/v3_migration.md`](docs/v3_migration.md).
- Pass the complete 3.0 release checker: tests, Ruff, BasedPyright, type
  completeness, sdist/wheel build, `twine check`, and isolated wheel smoke.

- Reject positional fallback sample identity in durable filter production by
  default. `MapStyleABC.sample_identity_stable` reports whether
  `sample_id()` values are native lineage keys; `AnyDataset` reports `False`
  while its physical source lacks `sample_id()` because the
  `spec:<id>:<position>` fallback silently misaligns after source reordering.
  `FilterRule.bind()` refuses such datasets unless the new
  `allow_positional_sample_ids=True` opt-in is passed, and the decision
  lineage write boundary additionally rejects resolved positional ids even
  when a delegating wrapper reported stable identity.
- Harden the provider service protocol: pin a wire protocol version on every
  request/response, expose `ProviderServiceDescriptor` so `RemoteProvider`
  and `ProviderServer` verify the bound service identity, bound each request
  and shutdown with `request_timeout`/`startup_timeout`, refuse non-loopback
  TCP addresses unless `allow_unsafe_tcp=True`, and never unlink a provider
  address that is not the same socket inode it validated.
- Bound machine-translation branch production: `TranslationSource.produce()`
  accepts `timeout` covering the whole multi-branch run (including a single
  blocking branch), worker teardown uses bounded terminate→kill→join, and the
  collection `universe_id` is now a v4 digest over the ordered branch
  definitions, per-branch sample counts, and segment catalog identities
  instead of a plain name/count concatenation.
- Fail closed when a live materialization catalog shrinks or replaces its
  already-loaded prefix between refreshes, instead of mixing the old loaded
  prefix with a new tail; a vanished catalog also raises for live readers.
- Make the TSV `root_field` load option part of the physical `Spec` identity:
  it changes every enriched row, so two datasets that only differ in
  `root_field` no longer share one cache/lineage identity.
- Pre-check windowed DDP planning configuration in `LoadingPlan.build()`:
  when `torch.distributed` is already initialized with more than one rank,
  building without an explicit `planner_process_group` (or with the default
  WORLD group) fails immediately instead of at the first `__iter__`.
- Add built-in speech corpus presets: `AISHELL_1`, `AISHELL_3`,
  `GIGASPEECH`, `HIFITTS2`, `LJ_SPEECH`, `TEDLIUM`, `VCTK`, `VOXPOPULI`,
  `WENETSPEECH`, and `WENETSPEECH4TTS`, built on a shared speech preset
  helper. HiFiTTS-2 and WenetSpeech4TTS load JSON manifests whose audio
  paths reference external distributions, so their samples expose
  `AudioView.FILE` views.
- Require an explicitly owned whole-shard `CostProducer` for every cost read.
  Remove the legacy producer-side claim/demand protocol and its entrances
  (`compute_if_missing`, `try_compute_if_missing`, per-index prefetch, and the
  callback bind); `ManifestCostSource` is a read-only facade whose misses wait
  within a bounded timeout or fail explicitly instead of entering ordered
  warmup.
- Add process-backed producer entrances that keep a `fork` DataLoader context
  valid in the training process: `SubprocessCostProducer`,
  `ManifestCostSource.spawn_producer(...)`, `run_cost_producer(...)`, and the
  `python -m anydataset.dataset.cost.produce` CLI, all reusing the existing
  rank-local lease and session-marker protocol.
- Tighten the default consumer `wait_timeout` from 300s to 60s and include an
  advisory producer-lease/session probe in detached-reader timeout errors so a
  missing producer is distinguishable from a slow one.
- Share decoded store sample/view manifest row groups through a process-global
  fork-safe `ManifestRowGroupCache` (16 groups by default) while keeping the
  per-dataset `max_cached_groups` bound; abandoned read streams release their
  manifest cache lock and transient Parquet read errors are retried before
  failing.
- Make audit streams and persistent catalogs, manifests, lineage sidecars, and
  their coordination locks use ordinary requested creation modes under the
  process `umask`; remove the previous exact-mode catalog exception.
- Let `CostManifest` constructors validate a ready schema without taking the
  setup lock. Concurrent first openers poll the committed schema or take over
  initialization within the existing bounded runtime lock budget.
- Add `ANYDATASET_COST_HOME` for placing lock-heavy cost manifests on a
  dedicated volume, bound manifest/SQLite and consumer cost waits, and make
  `ManifestCostSource.cost_for()` consume only durable point-index rows instead
  of running `cost_fn` as a foreground fallback.
- Split cost-manifest coordination into a metadata lock and one
  append/refresh lock per rank shard. The legacy `.costs.lock` writer protocol
  must not be mixed concurrently with the split-lock protocol. Remove the
  obsolete `busy_policy` option and `CostFallbackStats` public counters.
- Synchronize windowed DDP planning errors before re-raising so a rank-local
  cost failure cannot strand healthy ranks in a collective.
- Make the `locality_aware` loading preset keep callable costs lazy and use
  windowed DDP plan synchronization by default, so first-batch planning stays
  bounded. Dense callable-cost materialization remains an explicit opt-in.
- Persist `CostManifest` cost indexes in a shared SQLite sidecar, so stable
  reopen and live cross-task reuse do not replay historical JSONL rows.
  Existing manifests are imported once and then advance by suffix.
- Add explicit `CostBatching.drop_oversized` policy: strict mode remains the
  default, while opt-in mode warns and drops samples whose cost exceeds the
  batch budget. Materializers reject drop mode to preserve complete coverage.
- Double the default data-read capacity of filter and materialization production
  entrances to two reader workers with four prefetched batches per worker.
- Add process-backed `start()` entrances for materialized bindings and
  `DecisionView`. The returned `ProducerHandle` supports non-blocking status,
  bounded waits, producer cancellation, explicit cleanup, and cross-process
  error propagation while preserving the existing synchronous `produce()` API.

## 2.0.0 - 2026-08-12

- Replace the generic `Batch` result with `SchemaBatch`, make
  `dataset.loading(...).build()` the only public DataLoader entrance, and rename
  the generic locality preset from `remote_audio` to `locality_aware`.
- Make `IndexSelection` a universe-bound selection, keep `SelectionView` as the
  only selected dataset, and reduce speech-grid consumption to the direct
  speaker-first `SpeechGridView` / `SpeechGridBatch` contract.
- Rename `resolve_dataset(...)` to `resolve_spec(...)`, consolidate source
  registration in `source.registry`, and remove concrete built-in source classes
  from the package facade. Tighten Common Voice, FLEURS, WMT19, LibriSpeech, and
  NSynth preset option ownership.
- Replace the legacy `FilteredDataset` and apply-report surfaces with
  `DecisionView`, `DecisionStatus`, `DecisionRecord`, `SelectionView`, and the
  explicit `bind()` / `produce()` / `open()` workflow. Add composable
  `FilterStage` and `FilterPipeline` contracts.
- Remove the task-specific `TranslationMaterializer` and translation schema
  helpers from store. Machine translation now configures `SampleMaterializer`
  behind its public workflow and keeps catalog, dataset, and execution details
  private.
- Remove the duplicate public `QualityRule` alias and add structured text and
  translation inspection, batched scorer contracts, and explicit final versus
  reviewable quality transitions.
- Add pinned audio-tokenizer bindings, reusable materialized-view bindings,
  transactional item-metadata patches, CoVoST2 and LibriTTS presets,
  waveform-to-file providers, and source-reference TTS composition.
- Validate the audio-tokenizer provider against real AnyTrain structured
  `AudioCodeSpec.streams` for frame, semantic/acoustic, semantic/global, and
  fixed-unit layouts while preserving published v1 provider identities.
- Add opt-in padded-max cost aggregation, `RejectReplaceDataset`, store integrity
  levels, lazy payload indexes, bounded writer queues, allocation-efficient
  collation, and large-dataset weighted sampling. Harden tar/cache validation and
  improve source and store hot paths without changing public data identity.
- Remove the legacy public `Task` enum and `anydataset.dataset.write` entrance;
  use explicit schemas with `collate_fn(schema)` and `DatasetWriter`.
- Preserve the canonical store schema and stable identities across the Python
  API major-version change. Schema-v2 reads still warn because those stores lack
  provenance; physical migrations remain explicitly versioned store operations.
- Document all breaking replacements in
  [`docs/v2_migration.md`](docs/v2_migration.md).
- Pass the complete 2.0 release checker: tests, Ruff, BasedPyright, type
  completeness, sdist/wheel build, `twine check`, and isolated wheel smoke.

## 1.0.0 - 2026-07-03

- Stabilize the canonical `Sample = Mapping[tuple[Role, Modality], Item]`
  public data model.
- Stabilize map-style and iterable dataset entry points, built-in presets, and
  source registry shorthands.
- Stabilize cached filter partitions with resumable construction, metrics side
  output, and multi-device execution.
- Stabilize canonical store read/write APIs, logical store merge, and
  materialized view or modality delta stores.
- Document v1 release checks through `scripts/check_release.py`, which gates on
  version consistency, pytest, clean builds, `twine check`, and wheel-install
  smoke tests.
