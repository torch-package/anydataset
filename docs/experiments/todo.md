# Pending Validation

## Rank-local cost producer performance acceptance

- **Status:** completed for the declared host-121 local-sidecar topology.
- **Entry:** `scripts/benchmark_unist_local_parquet.py` with
  `scripts/benchmark_cost_producer_ddp.py` on a declared per-rank-local or
  shared-NAS sidecar topology.
- **Completed evidence:** 100,032-row cached-UniST DDP producer terminal-lookup
  batching on/off A/B, including reverse-order runs. The A/B reduces point
  lookups from 50,016 to 196 per rank and isolates the lookup stage at about
  0.2 seconds; end-to-end benefit is preliminary at about 3.5%.
- **Completed runs:** three reverse-phase ordered/shuffled warm trials and a
  real 100,032-row bucket-planner wait/throughput run (commit `3416f12`;
  pool size 2,048; two prefetched pools).
- **Completed run:** `unist-bucket-100032-121f738` with producer-faster
  steady-state control, strict loader-edge gate, and two-rank Gloo.
- **Completed baseline:** repeated same-host/config runs
  `unist-absolute-baseline-ea99d3e` and `unist-absolute-baseline2-ea99d3e`
  define per-mode absolute floors at 95% of the minimum repeat:
  5,354.827 ordered plan-only, 5,139.655 shuffled plan-only, 1,052.079 ordered
  full-loader, and 1,220.212 shuffled full-loader samples/s. These floors apply
  only to host 121, the shared host-local `/tmp` sidecar, and this configuration.
- **Completed negative control:** `unist-slow-negative-ea99d3e` with a 20 ms
  producer callback delay produced five post-first-yield foreground blocked
  demands per rank, about 21.4--21.7 s blocked wait, dominant `cost_fn`, and
  exit code 1; no failed/cancelled demands or coverage downgrade.
- **Required telemetry:** request-time immediate hits versus waited misses,
  waits completed before versus after the first yielded batch, non-lossy wait
  count/total/max, and bounded per-wait index/scope-position, miss/resolve
  producer cursor/publication, publication-buffer and stage diagnostics;
  loader-local bucket demand/ready/blocked/failed/cancelled counts and demand
  wait total/max; producer rows/s, consumer samples/s, producer stage
  totals/dominant stage, and exact rank-local scope/completion status.
- **Acceptance (met):** the ordered first pass completes the exact whole local shard
  without coverage downgrade; after the allowed first-batch delay, a producer
  that is faster than the consumer causes no bucket future to be unready when
  demanded by the foreground planner in the final 4,096- and 100,032-row
  controls; background speculative reader waits remain diagnostic and
  average-rate comparison alone is insufficient; failed/cancelled demand counts
  are zero and all demand
  outcomes are accounted for;
  warm shuffled/ordered throughput is at least 0.95 of the ordered reference
  and all four warm modes clear the completed same-host absolute floors above;
  and lookup batching or its rejection is supported by the recorded
  isolated A/B result. The final 100,032-row run has zero post-first-yield foreground
  blocked demands on both ranks, zero failed/cancelled demands, strict
  `COMPLETED`, and random hit ratio 1.0; warm ratios are `0.9572` (plan-only)
  and `1.0759` (full loader).

## Versioned physical Parquet shards for distributed reads

- **Status:** design and benchmark pending.
- **Constraint:** preserve dense global modulo `sample_index` semantics within the
  physical dataset and stable `sample_id` lineage across one-to-one stages;
  filter, resume, and ordering behavior must remain unchanged.
- **Candidate design:** introduce a schema-versioned physical Parquet shard layout
  with an explicit global-index mapping, so ranks can decode disjoint row groups
  instead of redundantly decoding the same row group.
- **Design requirements:** define the index mapping, schema version, and an
  explicit migration path; do not add silent compatibility for an incompatible
  physical format.
- **Ready gate:** run a representative multi-rank benchmark that measures row-group
  decode count, I/O, CPU cost, and end-to-end throughput, and confirms repeated
  row-group decoding is a material bottleneck before implementing the redesign.
- **Acceptance:** reduce aggregate decode work or improve end-to-end throughput
  while preserving exact sample ownership and the existing filter/resume/index
  semantics.

## Arrow-backed canonical payload shards

- **Status:** benchmark and format design pending; do not implement yet.
- **Current contract:** canonical sample/view manifests are Parquet and
  heterogeneous payloads are tar shards. Online filter decision fragments may
  use Arrow IPC, but they are control-plane records rather than sample payloads.
- **Candidate design:** evaluate a versioned Arrow IPC payload layout for
  waveform, token, and structured tensor views without changing stable
  `sample_id` lineage or dense store-local `sample_index` semantics.
- **Ready gate:** benchmark representative Common Voice and two-waveform S2ST/TTS
  stores for scalar random access, reordered `__getitems__`, sequential scan,
  multi-rank reads, open-file pressure, storage size, write/finalize cost, and
  memory use. Compare against the existing Parquet-manifest/tar-payload store
  with offset sidecars.
- **Acceptance:** adopt Arrow payloads only if the benchmark shows a material
  end-to-end benefit without weakening payload type coverage, integrity checks,
  resumable publication, or explicit schema migration. Otherwise retain tar.

## Private staged-payload replay for online materializers

- **Status:** reader/index design and implementation pending.
- **Problem:** `MaterializingViewDataset` tracks completed coverage but does not
  retain completed payload values. A post-filter full scan followed by a
  tokenizer scan over the same online lifecycle can therefore invoke an
  expensive synthesis provider more than once per supplied materializer-input
  sample.
- **Constraint:** do not solve this with an unbounded in-memory waveform/token
  cache, and do not expose partial staging as a public dataset mode. Provider,
  writer, and replay failures must remain sticky.
- **Candidate design:** add a private immutable-fragment replay layer with a
  dedicated mapping from universe-global sparse `sample_index` to
  fragment-local dense row. Define writer-completion visibility before replay,
  validate fragment identity and lineage, and bound open fragment handles and
  decoded payload cache independently of universe size.
- **Ready gate:** verify one provider call per materializer-input sample across sequential
  filter/synthesis/tokenizer reads in one online lifecycle, replay from resumed
  fragments, scalar/batch order and duplicates, async writer failure, close and
  handle cleanup, and FILE/tensor payload behavior. Re-run materializer, filter,
  lineage, store-reader, ruff, and basedpyright regression suites.
- **Acceptance:** reuse durable staged outputs without recomputation or unbounded
  payload memory, while keeping canonical publication explicit and partial
  staging private.
