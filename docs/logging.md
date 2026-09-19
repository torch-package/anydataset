# Production Logging

`anydataset` separates operational logs from dataset audit data:

- Runtime logs live under `$ANYDATASET_HOME/logs/<timestamp>-<pid>/`.
- `run.json` records the run id, process id, working directory, command argv,
  package version, and resolved `ANYDATASET_HOME`.
- `<source>.log` files remain human-readable text logs for warnings, resume
  summaries, cache decisions, lifecycle messages, and failures. They interleave
  INFO and WARNING lines and carry the level as the second whitespace token.
- `warnings.log` is a single run-level severity log that mirrors every
  WARNING-level record — both `write_warning` and
  `write_event(..., level="WARNING")` — as
  `<timestamp> WARNING <source> <message-or-event>`. It keeps the actionable
  surface short no matter how many INFO lifecycle lines a source emits; it
  never replaces `<source>.log` or the structured stream.
- `events.jsonl` mirrors those operational messages as structured JSON lines
  with `source`, `event`, `level`, `run_id`, `pid`, and event-specific
  `fields`.
- Materializer run summaries also write immutable JSON sidecars to
  `reports/materializer-run-summary-*.json`. They use `schema_version: 1` and
  preserve the same summary fields without requiring consumers to replay a
  mixed event stream.

The runtime log files are bounded retention stores. `events.jsonl`, each
human-readable source log, and `warnings.log` rotate at 16 MiB and retain four
numbered backups; the active file can exceed the threshold only by one
already-bounded event or message. Reports retain at most 256 recent JSON files
and 256 MiB in total.
Older reports are removed after a successful write, so high-frequency cost
diagnostics cannot make the run directory grow without limit. These limits are
process-local housekeeping safeguards and do not change the durable cost
manifest or resume artifacts.

The runtime logging helpers do not configure Python's root logger and do not
store sample-level audit metrics. Per-sample filter decisions and metrics remain
part of filter cache artifacts; store provenance remains part of store
manifests.

## Training Stall Audit

For long-running training, opt in to the task-agnostic JSONL audit stream with
the same run id and directory used by `anytrain`:

```bash
export ANY_AUDIT_RUN_ID="${JOB_ID}"
export ANYDATASET_AUDIT_DIR="${RUN_DIR}/audit"
export ANYDATASET_AUDIT_KEEP_STEPS=128
```

The stream is bounded and flushed asynchronously. When auditing is enabled,
the DataLoader built by `dataset.loading(...).build()` automatically wraps
map-style datasets and explicit `collate_fn` callables. `LoadingPlan` remains
the only public DataLoader configuration entrance. Explicit
`audit_dataset`/`audit_collate` wrappers remain available for custom names or
sinks; an explicit sink is also active during nested raw-read, parse, collate,
`batch_report`, and wait-recorder work, so hook events stay in the same audit
stream.
`batch_fetch_start`/`done` measure
foreground waits for the next batch; `dataset_read_*` and `collate_*` measure
worker-side work; `raw_read_*` covers only physical item access and `parse_*`
covers only parsing plus transforms. `dataloader_iterator_*` measures worker startup/reset and
initial prefetch submission before the first fetch; `planner_batch_*` measures
one cost-aware planning operation; and `plan_sync_*` records per-rank planning
counts, skew, and collective time. Every paired span record includes
`schema_version`, `run_id`, host/rank/worker identity, process id, step hint,
operation id, execution scope, and `blocks_train_loop`; unpaired lifecycle and
failure markers carry the applicable subset.

Worker-side reads intentionally leave `step_hint` unset because DataLoader
prefetch can execute ahead of the training step that eventually consumes a
sample. Join those records to the foreground `batch_fetch_done`/batch-report
record using the stable `sample_ids` (and the read operation identifiers), then
attach the consumer's step.

`dataset_read_done`/`error` records also expose `timing_schema_version=1` with
`identity_latency_ms` (sample/global-index bookkeeping), `reader_latency_ms`
(the wrapped dataset operation), and `overhead_latency_ms`. For normal
operation, a native `__getitems__` implementation is measured as one
authoritative batch span. Callers that need exact scalar child timings can pass
`getitems_breakdown=True` to `AuditedDataLoader`/`audit_dataset`; this explicit
debugging mode bypasses native `__getitems__` and emits
linked scalar `dataset_read_*` child spans with `parent_operation_id` and
`item_position` (and may change reader batching).

If a `batch_report` or wait recorder fails after a batch was produced, the
corresponding collate/fetch span closes with `stage=batch_report` or
`stage=wait_recorder` before the exception is re-raised. A reporting bug
therefore cannot masquerade as an open DataLoader stall.

`dataloader_iterator_*` includes `num_workers`, `persistent_workers`,
`prefetch_factor`, multiprocessing start method, and
`worker_restart_expected`. A recurring epoch-boundary span with
`worker_restart_expected=true` identifies worker recreation or initial prefetch
rather than a slow batch fetch. `planner_iterator_opened` and
`planner_iterator_closed` are lifecycle metadata; the blocking spans are the
paired `planner_batch_start` and `planner_batch_done`/`error` records, which
close before the batch is yielded to the consumer.

`planner_batch_done`/`error` records split their latency into
`planner_wait_ms`, `planner_sync_ms`, and residual `planner_compute_ms`, and
name the largest component in `dominant_stage`. The terminal `planner_iterator_closed` record
uses `planner_summary_schema_version=2` and carries all three aggregate totals
and fractions, ready/error counts, and p50/p95/max latency. `planner_sync_ms` matches the count-collective time
exposed by `plan_sync_*`; setup and batch packing remain part of the residual
planner work. Percentiles are computed over at most the most recent 4,096 ready
operations; totals remain exact. This lets downstream consumers distinguish
cost-readiness wait, DDP synchronization, and planner work
without replaying every span.

Training-side callable costs are rejected; the former `planner_cost_row_*`
and `planner_cost_fn_*` fields are removed. Background reader waits are
reported by the reader and are not credited as foreground cost work.
Standalone `CostProducer` runs retain their cumulative `stage_metrics`;
every threshold-triggered `cost_producer_slow` stage warning now includes that
complete snapshot, so consumers do not need to wait for producer completion to
compare `cost_row`, `cost_fn`, publish, and scheduling time.

`plan_sync_start` is emitted after rank-local planning and immediately before
the count collective. Its `planning_ms` field reports the preceding local work;
terminal `latency_ms` equals `plan_sync_ms` and therefore measures only the
collective wait. `plan_sync_done` is emitted only after count validation passes.
`plan_sync_error.stage` locates the failure as `local_planning`,
`count_collective`, `remote_planning`, `count_validation`, or `rank_balance`;
the same record includes `counts`, `local_count`, `error_type`, and `error`.

Equal-step tail truncation is data loss, so it is reported twice: a
`plan_sync_truncated` audit record and a `cost_plan_rank_tail_truncated` run-log
event, both carrying `mode`, `chunk`, `window`, `rank`, `local_count`,
`kept_count`, `counts`, `count_skew`, `dropped_batches`,
`local_dropped_batches`, `epoch_ended_early`, and `data_loss=true`. The warning
also stays a promotable `RuntimeWarning`, so a caller can turn data loss into a
hard failure; the durable writers swallow their own errors so a broken log path
cannot change the collective route on a single rank.

Cost-planner retention diagnostics are emitted even when the audit sink is not
configured. `cost_iterable_cache_enabled` identifies a one-pass iterable cost
source whose consumed prefix is retained in a temporary SQLite spool for later
index lookups; `cost_iterable_cache_growth` records geometric retained-prefix
milestones. Both carry `retention_bounded=true` for the in-process footprint,
`disk_retention_bounded=false` (the disk prefix still grows with the dataset),
`memory_retention_bounded=true`, `retention_scope="disk"`, `cost_cache_backend`,
`retained_cost_count`, the dataset-length upper bound, and
`process_max_rss_bytes` when the host exposes peak RSS. The
`planner_iterator_opened` audit event repeats the cost-cache kind, backend and
memory bound so the retention policy is visible alongside each planner
operation. The temporary spool is removed when the adapter is explicitly
closed or garbage-collected. A spool allocation/read/write failure emits
`cost_iterable_cache_error` before the original error is re-raised.

Length-bucket and readiness guards expose their own bounded-memory contracts.
`cost_bucket_buffer_config` is emitted once per bucket iterator and records
`pool_size`, the prefetched-pool limit, and a conservative upper bound on
resident pool-entry references. `cost_readiness_tracking_enabled` is emitted
once per manifest handle when exact readiness checking first spills duplicate
IDs to a SQLite temporary table; geometric
`cost_readiness_tracking_growth` events then report the on-disk ID count,
fixed Python query-chunk limit, and peak process RSS. These events never carry
the full pool or sample-ID stream. Their `disk_retention_bounded=false` field
means the temporary table may grow to the readiness request size, while
`memory_retention_bounded=true` describes the process heap.

`cost_producer_failure_retention_growth` reports the in-memory per-index
failure-detail preview. The preview is bounded to 128 entries by default (or
the configured `failure_detail_limit`); complete failure rows remain
authoritative in SQLite. When the cap is crossed,
`cost_producer_failure_retention_truncated` records the first eviction.
`CostProducerStatus.errors_truncated` and `retained_error_count` expose the
same state to in-process callers. `process_max_rss_bytes` is a peak,
process-wide counter rather than an allocation delta, and is `null` when
unavailable.

Explicit `distributed_plan_sync="epoch"` serializes every rank-local plan to a
temporary framed pickle spool before yielding the first batch. Pickles stream
directly to and from that file, and each serialized plan is limited to 16 MiB,
so neither a parallel payload `bytes` object nor an unbounded single frame can
defeat the heap bound. Only one deserialized plan is retained in Python memory
at a time; the temporary disk file still grows with the epoch and is deleted
when the iterator closes.
`cost_plan_epoch_retention_started`, periodic
`cost_plan_epoch_retention_growth`, and
`cost_plan_epoch_retention_finished` bracket that work and include rank,
retained-plan count, `retention_bounded=true`,
`retention_backend="pickle_framed_sqlite_index"`, `max_plan_frame_bytes`, and
peak RSS. Plans that
cannot be pickled fail through the normal rank-synchronized planning error
path. Use the default window mode for large plans when disk spooling and the
full-epoch startup latency are not intentional.

Dataset setup collectives use the same `collective_start`/`collective_done`/
`collective_error` schema as anytrain. The helper events are named
`anydataset.minimum_rank_length`, `anydataset.broadcast_rank_length`, and
`anydataset.synchronized_flag`; they include a stable `source`, operation id,
rank/world-size context, and `latency_ms`. This covers append-only length
reconciliation, live-source prefix broadcast, and cost-readiness agreement,
so a long setup wait is visible even when no planner window has yielded yet.
Single-rank and uninitialized-process-group calls use the same paired schema
with `distributed=false`, `world_size=1`, and `collective_op="local"`; this keeps
one-card probes comparable to multi-rank runs without pretending a local call
was a communication collective.

Use `anytrain/scripts/summarize_audit.py` on the shared directory to pair spans
and identify the longest foreground blocker. A missing terminal event is kept as
an open span, which is useful when a worker or rank exits during a stall. Task
specific fields such as token counts, decode mode, or sample metadata should be
added by the caller through `batch_report` or `audit_event`.

## Event Boundaries

- Source prepare events record cache hit/build state, source count, row count,
  converted/reused part counts, manifest path, cache directory, and worker
  settings.
- Filter events record cache miss reasons, resume coverage, throttled structured
  progress, per-worker performance summaries, predicate OOM batch splits,
  aggregate run summaries, and published generation paths.
- Materializer events record resume coverage, per-worker and aggregate
  performance summaries, staged status, provider OOM batch splits, publish
  timing, and final published store paths.
- Provider service events record server start, readiness, stop, forced
  termination, and startup failure.

`filter_predicate_oom_split` reports cumulative per-worker `oom_count` and
`predicate_calls`; `split_call_ratio` is `oom_count / predicate_calls` at the
time of that OOM.

`materializer_provider_oom_split` reports the same cumulative fields with
`provider_calls` replacing `predicate_calls`; recursive retry calls are counted
in the worker and run summaries rather than collapsed into the outer batch.

`filter_progress` is emitted at most once every 5 minutes when scan or writer
progress changes, and once at run exit. It records scan/writer counts and rates,
resume/target counts, writer pending depth, maximum pending depth, accumulated
writer backpressure, and elapsed time. This event is intentionally throttled
rather than emitted per batch.

`filter_performance_progress` and `materializer_performance_progress` are emitted
after the first completed batch and then at most once every 5 minutes. The
coordinator's `filter_progress` is emitted only when scan/writer callbacks cross
the same interval, plus the forced event at run exit. The primary worker prints
the same one-line snapshot to stdout, while every worker writes its structured
event. Snapshots include current
reader/provider/writer wait totals, wait fractions, the detected bottleneck,
throughput, and any performance warnings, so a long run can be diagnosed before
it finishes.

These are stage-boundary reports rather than independent timer heartbeats: a
stage that remains blocked emits no intermediate event until its next callback.

`filter_worker_summary` is emitted when a single-device scan or multi-device
worker exits normally or with an error. It records:

- requested batch size and reader worker/prefetch settings;
- processed, selected, and loader sample counts;
- loader batch-size min/mean/max and accumulated loader wait time;
- predicate setup time, call/sample counts, effective batch-size min/mean/max,
  and accumulated predicate time;
- final `oom_count`, `predicate_calls`, and `split_call_ratio`, including the
  zero-OOM case;
- multi-device output-queue blocked time, elapsed time, and sample throughput.

The worker event also records `predicate_service_samples_per_second`, computed
from accumulated predicate call time, and `wall_clock_samples_per_second`,
computed from the worker lifetime. These rates are intentionally separate.

`filter_run_summary` aggregates the worker counters and adds scan/writer counts
and rates, writer job latency, maximum pending depth, writer backpressure,
fragment/replay time, execution settings, final status, and total elapsed time.
Failed and interrupted runs emit the summary as a warning when the process can
exit through the normal Python cleanup path. Forced process termination cannot
guarantee a final event; the latest `filter_progress` remains the recovery
signal in that case.

`materializer_worker_summary` uses the same shared worker counter as filtering,
with `provider` replacing `predicate`. It records provider factory/load time,
reader batch wait, provider call/sample/batch counts, accumulated provider
service time, writer job latency, maximum pending depth, writer backpressure,
worker wall time, and both service-time and wall-clock throughput. A provider is
treated as an opaque boundary; the event does not inspect provider internals.
When the worker owns a local CUDA provider, it resets Torch's peak allocator
counters immediately before provider construction and also records:

- `torch_cuda_memory_allocated_bytes` and
  `torch_cuda_memory_reserved_bytes` at worker exit;
- `torch_cuda_peak_allocated_bytes` and
  `torch_cuda_peak_reserved_bytes` over the complete provider lifetime,
  including model load;
- `torch_cuda_memory_scope="provider_lifetime"` so consumers do not confuse
  these fields with process-total or device-total telemetry.

CPU workers and remote provider clients omit these fields instead of reporting
misleading zeroes.

For multi-device segment production, `fragment_samples` records each worker's
private durable-write threshold. Catalog publication has no second sample-count
threshold: every fragment completion attempts to advance the dense prefix.

`materializer_run_summary` aggregates completed worker summaries and adds the
resolved devices, resume/target/completed counts, execution settings, total
wall-clock elapsed time, and `wall_clock_samples_per_second`. Segment producers
use the same event with `operation="produce"` and include accumulated segment
commit time. Final store commits also add `commit_seconds` to
`materializer_committed`.

When `max_batch_memory` enables cost-aware planning, worker and run summaries
also record the opaque `cost_name`, budget, planned batch/sample counts,
sample-cost and aggregation-cost min/mean/max/sum, plus mean and maximum budget
utilization. AnyDataset owns this planner accounting but does not assign domain
meaning to the unit; a Qwen caller may call it prompt tokens, while an audio
tokenizer may use frames.

Materializers may also receive optional named `work_metrics`. Each callable
maps one materialized output sample to a finite non-negative number. Worker and
run summaries aggregate count/sum/min/mean/max and report provider-service and
wall-clock units/s under `work_units.<name>`. The hook supplies generic
accounting only: metric extraction and names such as `audio_seconds` or
`codec_token_equivalent` remain owned by the caller. `work_metric_seconds`
reports extractor overhead. Multi-device materializers require these callables
to be spawn-picklable, like their dataset and provider factories.

CUDA-backed run summaries add `torch_cuda_memory_worker_count` and `*_max` /
`*_sum` aggregates for each current and peak allocator byte counter. The
`torch_cuda_peak_*_max` fields are the largest observed per-worker peaks and are
the relevant per-device capacity signals. The sum of independent worker peaks
is a capacity upper bound; the workers need not reach those peaks
simultaneously. Exit-time current-allocation aggregates are diagnostic values,
not peak-capacity measurements.

For multi-worker setup, `provider_load_seconds` is the sum of worker setup time;
`provider_load_seconds_max` is the slowest worker and therefore the useful
critical-path value for concurrent checkpoint loading. Filters expose the
equivalent `predicate_setup_seconds` and `predicate_setup_seconds_max` fields.

For both filters and materializers, `*_service_samples_per_second` divides
samples by accumulated stage service time. With multiple workers this is a
per-worker service-efficiency denominator, not aggregate wall throughput.
`wall_clock_samples_per_second` divides current-run samples by coordinator or
worker wall time and is the field to use for end-to-end capacity planning.

The timings and allocator counters are deliberately coarse, low-overhead
runtime diagnostics. Torch CUDA allocator bytes do not include CUDA context,
driver, NCCL, non-Torch allocations, or other processes, so they must not be
compared directly with `nvidia-smi` process-total or device-total memory. An
external lifecycle-bounded collector remains necessary when that total is the
measurement target. The wall-clock counters are
intended to distinguish reader starvation, predicate cost, inter-process queue
blocking, and writer backpressure. Predicate-specific internal stages remain
the predicate owner's responsibility; AnyDataset does not hard-code an
NVIDIA-specific external collector.

Stdout progress remains a separate interactive surface. TTY sessions use tqdm;
non-interactive jobs print periodic one-line progress summaries so scheduler logs
show current throughput without opening the run log directory.

For resumed work, the primary count and percentage include previously completed
samples, while rate, ETA, and stage counters cover only work performed by the
current run. The display labels the historical `resumed` count and current-run
progress separately so cumulative coverage is not mistaken for throughput.
