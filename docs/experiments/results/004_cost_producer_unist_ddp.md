# Rank-Local Cost Producer on Cached UniST

## Scope and contract

This experiment validates the rank-local producer contract against a cached
UniST Parquet snapshot in a real two-rank Gloo job. The source contains the
published `all-fields-nonempty-v2` selection (19,286,004 accepted rows). The
offline adapter reads Parquet shards lazily; it is a bounded benchmark reader,
not a full 19M-row dataset implementation.

The producer owns one complete rank-local scope and advances it in canonical
ordered-index order. The DataLoader and bucket planner are reader-only: they
request durable costs and never invoke `cost_row`/`cost_fn` or start a producer.
The first ordered pass must preserve the rank-local scope. Once the producer is
strictly `COMPLETED`, costs must be randomly readable without recomputation.
If the producer is slower than the consumer, the run must report bounded waits,
the producer/consumer rate gap, and the dominant producer stage; it must not
silently shrink coverage or fall back to per-row demand production.

The runs below used two ranks on host 121 (`4x A100` host), Python 3.12, and
cached UniST Parquet data. The host uses Linux interface `lo`; setting
`GLOO_SOCKET_IFNAME=lo0` failed during initialization, while
`GLOO_SOCKET_IFNAME=lo` worked. Manifest placement also matters: an earlier
shared-NAS schema-init race is not interchangeable with the later local `/tmp`
sidecar runs. The storage topology (per-rank local sidecar versus a shared NAS
sidecar) must be recorded before extrapolating throughput numbers. The final
acceptance run used one host-local `/tmp` sidecar directory shared by both
ranks; manifest rows and result files remained rank-separated by identity. It
therefore does not claim the same rates for a per-rank disk or shared-NAS
sidecar.

## Evidence status

| Evidence class | Status | What it proves |
| --- | --- | --- |
| Rank-local semantics and strict completion | Established | Exact local scopes, no overlap/gap, durable `COMPLETED`, zero failures, and post-completion random reads on 4,096 and 100,032-row prefixes. |
| First-pass concurrent loader | Accepted for the producer-faster bucket gate | The final 4,096 and 100,032-row runs start from sample 0 while the producer runs. Any blocked demand is confined to pre-first-yield startup; post-first-yield foreground blocked demand is zero on both ranks. |
| Warm shuffle throughput and producer lookup A/B | Relative and absolute host-local gates accepted | Two repeated same-config baseline runs define a conservative per-mode absolute floor; the lookup A/B remains valid isolated evidence. These floors are topology-specific. |
| Real UniST length-bucket planner | Accepted on `121f738` | A 100,032-row two-rank run with pool size 2,048 and two prefetched pools completed strictly, had zero post-first-yield foreground blocks, and had random hit ratio 1.0. |

## First-pass cost-aware run (current benchmark)

`--cold-cost-aware` now means that the first and only cost-touching epoch in
the process is a real `shuffle=False` cost-aware full DataLoader. It is mutually
exclusive with the plain cold epoch and plan-only phases. Request telemetry is
collected at reader call time; the post-completion random probe is reported
separately as a correctness check.

Run: `unist-4096-first-pass-ed55087` (commit `ed55087`), two-rank Gloo,
prefix 4,096, batch size 16, planning window 256, distributed planning window
32, publish batch 256, no artificial producer or consumer delay.

| Rank | First-pass samples | First yield (s) | Elapsed (s) | Requests | Immediate hits | Waited misses | Hit ratio | Wait time (s) | Producer rows/s | Dominant stage | Completion |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 0 | 2,048 | 2.806 | 5.918 | 2,048 | 2,045 | 3 | 0.9985 | 1.684 | 392.1 | `cost_row` | `COMPLETED`, 2,048/2,048 |
| 1 | 2,048 | 2.806 | 5.918 | 2,048 | 2,042 | 6 | 0.9971 | 1.481 | 403.7 | `cost_row` | `COMPLETED`, 2,048/2,048 |

Both ranks matched their exact contiguous local scope (`matches_scope=true`),
had `failed=0` and `degraded=false`, and reached strict `COMPLETED`. The new
telemetry reports `first_wait_request=1` and
`first_immediate_hit_request=2` on both ranks: one wait completed before the
first yield, but the remaining 2/5 waits completed after it. Average producer rates are above the
consumer rate, yet publication bursts still let the reader catch up briefly.
First-step latency is allowed; later waits remain a performance warning and
keep the zero-wait performance gate false.

The producer stage totals identify `cost_row` as the dominant stage in this
first-pass run, not `cost_fn` or publication. The result therefore exposes a
real producer-side row-loading/lookup ceiling rather than demonstrating that
the producer stays ahead for every workload. The acceptance gate for strict
coverage is independent of the zero-wait performance gate.

### Cross-shard first pass

Run: `unist-100032-first-pass-ed55087`, the same two-rank Gloo setup with
prefix 100,032 and publish batch 2,048. The bounded offline adapter used a
temporary uint32 index containing the first 100,032 source positions; those
rows were checked for the required non-empty UniST fields. This is a real
cached-UniST cross-shard read, but it is not a substitute for publishing the
full selection index artifact.

| Rank | Local samples | First yield (s) | Elapsed (s) | Requests | Immediate hits | Waited misses | Pre/post-first-yield waits | Hit ratio | Wait time (s) | Producer rows/s | Dominant stage | Completion |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 0 | 50,016 | 3.563 | 130.578 | 50,016 | 49,995 | 21 | 1 / 20 | 0.9996 | 2.874 | 414.1 | `cost_row` | `COMPLETED` |
| 1 | 50,016 | 3.591 | 130.578 | 50,016 | 50,005 | 11 | 1 / 10 | 0.9998 | 2.912 | 564.1 | `cost_row` | `COMPLETED` |

The rank-local ordered stream crossed the first 100,000-row shard boundary,
matched the exact local scopes, and later random probes hit all 50,016 rows per
rank. The producer was faster on average than the 383.0 samples/s consumer,
but it did not maintain enough publication headroom to avoid all later
waits. This is a bounded-wait warning, not a coverage miss or silent fallback.

### Current-head regression run

Run: `unist-first-pass-7feab7a-20260906-205341` (commit `7feab7a`), using the
same 100,032-row, two-rank, local-`/tmp` sidecar setup after the reader retained
partial batch-lookup hits.

| Rank | Requests | Immediate hits | Pre/post-first-yield waits | Wait time (s) | Producer rows/s | Consumer samples/s | Random hit ratio | Completion |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 50,016 | 50,003 | 1 / 12 | 9.343 | 388.3 | 380.4 | 1.0 | strict `COMPLETED` |
| 1 | 50,016 | 50,009 | 1 / 6 | 7.153 | 472.2 | 380.4 | 1.0 | strict `COMPLETED` |

The first-pass wall time was 131.484 seconds. Warm plan-only and full-loader
phases had zero waits; the single shuffled/ordered ratios were 0.9895 and
0.9981 respectively. This confirms no functional, coverage, warm-read, or
end-to-end throughput regression, but it does not establish a real-data wait
reduction from retaining partial batch hits: this run had 18 total waits after first yield
versus 17 in each earlier batching-on run. `cost_row` remained dominant.

## Post-completion correctness evidence

The following measurements are historical pre-revision controls. They used the
old sequencing (plain cold ordered loader, then producer completion, then
cost-aware plan-only/warm phases), so they are **superseded for first-pass
performance acceptance**. They remain useful semantic and regression evidence.

| Run | Prefix / publish batch | Cold consumer (samples/s) | Producer rate (rank 0 / rank 1 rows/s) | Strict completion | Post-completion random hit ratio | Warm waits |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| `unist-4096-28f3fbb` | 4,096 / 256 | 1,109 | 145 / 144 | No at cold end | 1.0 | 0 |
| `unist-4096-batch2048-28f3fbb` | 4,096 / 2,048 | 1,156 | 158 / 154 | No at cold end | 1.0 | 0 |
| `unist-4096-delay100ms-7dba645` | 4,096 / 2,048 | 123 | 152 / 158 | Yes | 1.0 | 0 |
| `unist-4096-combinedlookup-cf9d93f` | 4,096 / 2,048 | 1,127 | 195 / 196 | No at cold end | 1.0 | 0 |
| `unist-4096-delay100ms-cf9d93f` | 4,096 / 2,048 | 125 | 216 / 206 | Yes | 1.0 | 0 |
| `unist-100032-cross-shard-fd341bd` | 100,032 / 4,096 | 933 | 177.6 / 178.2 | No at cold end | 1.0 | 0 |

For the 100,032-row cross-shard run, each rank emitted exactly 50,016 local
indexes, the ordered stream crossed the physical shard boundary without an
identity or ownership mismatch, both producers eventually reached strict
`COMPLETED`, and the whole local scope had a post-completion random hit ratio
of 1.0 with zero exceptions. Those `1.0` values are durable correctness-only
probes; they are not request-time first-pass hit ratios.

The old warm table reported plan-only and full-loader shuffled/ordered ratios
such as `0.843`-`1.053`. Those numbers were collected after the cold path and
are phase-order/cache-sensitive single trials. They are retained only as
diagnostics and are not an acceptance claim. A stable `>=0.95` warm claim
requires reverse-phase ordered/shuffled trials (at least three repetitions),
the same storage topology as production, and the producer-faster first-pass gate
to be evaluated on the same run family.

## Negative controls and batching status

The old throttled control (`unist-4096-cold-aware-throttled-75f188b`, 20 ms
before each cost callback) produced 8/14 bounded waits and still reached strict
`COMPLETED`; it verified the warning path but used the superseded sequencing.
The current first-pass harness is the authoritative path for future throttled
controls. A producer-faster run should have only the explicitly allowed startup
ramp-up waits; later waits must include producer rate and dominant-stage
warnings.

Reader-side bounded `wait_for()` batching and the producer's terminal-state
pre-read are covered by unit and integration tests. The real UniST terminal
lookup A/B below isolates the producer-side lookup stage at the 100,032-row
cross-shard scope. The real bucket run below exercises the same reader wait,
cancellation, and typed-error lifecycle with repeated warm phases.

### Producer terminal lookup A/B

These four runs use the same cached-UniST snapshot, two-rank Gloo setup, local
`/tmp` sidecars, and 100,032-row first-pass harness. `on` uses the built-in
bounded `_lookup_local_result_many()` path; `off` disables that optimization in
the benchmark process only. Reverse-order runs reduce phase-order bias.

| Run | Lookup mode | Rank 0 lookup calls / seconds | Rank 1 lookup calls / seconds | First-pass elapsed (s) | Consumer samples/s | Producer rows/s (r0 / r1) | Post-first-yield waits (r0 / r1) | Completion |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `unist-ab-on-ed55087-20260906-201342` | on | 196 / 0.225 | 196 / 0.165 | 131.4 | 381.5 | 388.5 / 475.4 | 9 / 8 | strict `COMPLETED` |
| `unist-ab-off-ed55087-20260906-202251` | off | 50,016 / 18.608 | 50,016 / 13.727 | 136.1 | 375.1 | 382.3 / 469.5 | 16 / 8 | strict `COMPLETED` |
| `unist-ab-off2-ed55087-20260906-202750` | off, reverse | 50,016 / 19.367 | 50,016 / 10.273 | 136.1 | 360.1 | 366.5 / 598.2 | 14 / 6 | strict `COMPLETED` |
| `unist-ab-on2-ed55087-20260906-203225` | on, reverse | 196 / 0.216 | 196 / 0.206 | 131.4 | 379.7 | 386.7 / 522.3 | 9 / 8 | strict `COMPLETED` |

The optimization removes almost all terminal lookup SQL work (`196` bounded
batches versus `50,016` point lookups per rank) and reduces the isolated lookup
stage to about 0.2 seconds. The two paired first-pass comparisons are about
3.5% faster end to end with batching enabled, but this is preliminary rather
than a stable throughput claim: `cost_row` remains dominant, producer rates
vary across reverse-phase trials, and every run still has waits after first yield.
All runs retained exact rank-local coverage, zero failures, and post-completion
random hit ratio 1.0.

### Real UniST length-bucket run

Run: `unist-bucket-100032-3416f12`, commit `3416f12`, two-rank Gloo on host
121, using a temporary Parquet view of the first 100,032 rows from the cached
UniST Arrow source and the published `all-fields-nonempty-v2` selection index.
The producer used `publish_batch_size=2,048`; the bucket planner used
`pool_size=2,048` and `prefetch_pools=2`; warm trials alternated shuffled-first
and ordered-first phases three times. Both rank processes used one host-local
`/tmp` manifest directory (not NAS); rank identity and result logs remained
separate within that sidecar.

| Rank | Bucket samples | First pass (s) | Requests / immediate hits / waited misses | Post-first-yield reader waits | Producer rows/s | Dominant stage | Completion | Random hit ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| 0 | 50,016 | 181.79 | 50,016 / 49,985 / 31 | 30 | 283.1 | `cost_row` | strict `COMPLETED` | 1.0 |
| 1 | 50,016 | 181.79 | 50,016 / 49,995 / 21 | 20 | 432.3 | `cost_row` | strict `COMPLETED` | 1.0 |

The bucket pass consumed the complete rank-local scope (bucket ordering is
intentionally not compared with canonical ordered scope), published all
50,016 costs per rank with zero failures and `degraded=false`, and the later
random probe hit every cost. The producer was faster than the measured
consumer on both ranks. This run originally treated 30 and 20 reader waits
completed after the first yield as DataLoader stalls. That interpretation is
superseded: the bucket executor starts future pool reads speculatively, so the
reader timestamp alone cannot establish whether the foreground planner later
blocked. The requests remain valid publication-cadence diagnostics, and
`cost_row` remains the dominant producer stage, but this historical run cannot
pass or fail the corrected loader-edge gate because it predates bucket demand
telemetry.

Warm bucket planning had zero cost waits in all six plan/full-loader phases.
Across the three reverse-order trials, shuffled/ordered plan-only ratios were
`0.971`, `0.977`, and `0.955`; full-loader ratios were `1.297`, `1.242`, and
`1.285`. Thus this run meets the configured `>=0.95` warm ratio gate. The
corrected first-pass producer-headroom requirement needs a new run.

### Foreground-gate correction

Run `unist-arrow-faster-4096-7091c1b` used the real Arrow snapshot, two-rank
Gloo, 4,096 rows, and a 50 ms consumer delay per batch. The measured consumer
rate was about 189 samples/s while producer rates were about 593--718 rows/s.
Despite that headroom, reader telemetry still reported misses for later
prefetched pools. Inspection showed that these waits ran in the bucket executor
while the foreground continued consuming already prepared records; the old
benchmark therefore rejected a producer-faster regime without evidence of a
DataLoader stall.

The benchmark now snapshots loader-local bucket status before iteration, after
the first returned batch, and at epoch end. For this report, the operational
boundary is the first batch returned by the loader: pre-first-yield foreground
blocks are allowed as first-step startup, while any producer-bound
`blocked_at_demand` after that yield fails the bucket gate. This is the
benchmark's explicit measurement convention, not a claim that a separate
human decision signed this exact counter boundary. CostReader events and
counters remain in the report as publication/prefetch diagnostics. Ready,
blocked, failed, and cancelled demand outcomes are mutually exclusive;
acceptance also requires no failed/cancelled demand and complete outcome
accounting. Non-bucket ordered cost-aware runs retain the reader-wait gate
because that path performs no executor read-ahead.

### Final producer-faster acceptance run

Run `unist-bucket-100032-121f738` used the cached UniST Arrow snapshot and the
published `all-fields-nonempty-v2` selection index on host 121. It used two-rank
Gloo over `lo`, a local `/tmp` manifest sidecar, batch size 16, pool size 2,048,
two prefetched pools, publish batch size 2,048, and a 50 ms consumer delay per
batch. The consumer therefore remained substantially slower than the producer,
which is the intended steady-state control.

| Rank | Local samples | First yield (s) | First pass (s) | Bucket demands | Pre-yield blocked | Post-yield blocked | Post-yield wait (s) | Producer rows/s | Consumer samples/s | Completion | Random hit ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 0 | 50,016 | 3.417 | 221.920 | 25 | 1 | 0 | 0.0 | 1,123.3 | 225.38 | strict `COMPLETED` | 1.0 |
| 1 | 50,016 | 3.371 | 221.920 | 25 | 1 | 0 | 0.0 | 1,252.5 | 225.38 | strict `COMPLETED` | 1.0 |

The first-pass elapsed value is the rank-synchronized wall-clock maximum,
not the sum of rank times. A bucket demand is one pool future
(`ceil(50,016 / 2,048) = 25` per rank); producer `rows/s` is published local
cost rows divided by producer elapsed time, while consumer `samples/s` is
local samples divided by the synchronized loader elapsed time.

Both ranks had zero failed or cancelled demands, complete demand-outcome
accounting, exact 50,016-row local scopes, and no coverage downgrade. Reader
waited misses still appear in the JSON as publication/prefetch diagnostics; they
do not contribute to the foreground gate when the demanded bucket future is
already ready. The aggregate report is
`/tmp/anydataset-cost-arrow-121f738/reports/unist-bucket-100032-121f738/aggregate.json`
on host 121.

The same run's single reverse-phase warm trial measured shuffled/ordered ratios of
`0.9572` for plan-only and `1.0759` for the full loader, both above the `0.95`
gate for that run. This is a within-run relative gate, not a general parity
claim or an n>=3 warm benchmark. A 4,096-row run with the same producer-faster
control also passed with zero post-first-yield foreground blocks on both ranks.
Together these runs close the producer-faster loader-edge acceptance for the
declared topology; an absolute throughput baseline remains a separate
follow-up because ratio-only comparisons cannot detect a regression shared by
both modes.

The final real-data run is a producer-faster positive control. Unit and
integration tests cover throttled/slow producer warnings, failed/cancelled
demands, empty/no-yield epochs, and incomplete demand accounting. The real
slow-producer negative control below additionally exercises the loader-local
gate on UniST data.

### Absolute warm-throughput baseline

Two repeated runs used the same host, snapshot, two-rank Gloo topology, local
sidecar placement, prefix, pool, prefetch, batch, and consumer delay as the
accepted producer-faster run. The values below are rank-synchronized
`samples/s` from the reverse-phase warm trial; each rank reports the same
synchronized phase rate.

| Run | Ordered plan-only | Shuffled plan-only | Ordered full-loader | Shuffled full-loader | Aggregate accepted |
| --- | ---: | ---: | ---: | ---: | --- |
| `unist-absolute-baseline-ea99d3e` | 5,649.575 | 5,426.926 | 1,107.452 | 1,284.434 | yes |
| `unist-absolute-baseline2-ea99d3e` | 5,636.661 | 5,410.163 | 1,169.400 | 1,285.444 | yes |

The recorded reference floor is `0.95 * min(repeats)` per mode:
`5,354.827` ordered plan-only, `5,139.655` shuffled plan-only, `1,052.079`
ordered full-loader, and `1,220.212` shuffled full-loader samples/s. Both
baseline runs exceed these floors by construction, and the accepted
`unist-bucket-100032-121f738` warm values also exceed them. This is now an
absolute same-host/config reference, not a cross-host or shared-NAS promise;
future runs should compare all four modes against these floors and refresh the
reference only with an explicitly versioned replacement experiment.

For comparison, the accepted `unist-bucket-100032-121f738` run measured
`5,881.715` ordered plan-only, `5,630.097` shuffled plan-only, `1,543.080`
ordered full-loader, and `1,660.162` shuffled full-loader samples/s, all above
the new floors.

### Real slow-producer negative control

Run `unist-slow-negative-ea99d3e` used the same cached UniST snapshot and two
rank Gloo setup on host 121, with prefix 4,096, pool size 256, two prefetched
pools, and `producer_cost_delay=20ms` before each cost callback. Both ranks
returned exit code 1 because the loader-edge gate observed five real
post-first-yield blocked demands: `21.668s` total on rank 0 and `21.414s` on
rank 1. The report classified the producer dominant stage as `cost_fn`, with
`failed=0`, `cancelled=0`, and complete demand outcome accounting. This verifies
that a producer slower than the DataLoader is visible as a typed acceptance
failure and warning rather than a silent pass or coverage downgrade.

The negative control's warm ratios (`0.9854` plan-only and `1.0010` full-loader)
are diagnostic only; the first-pass loader-edge failure is the intended result.
Its aggregate report is
`/tmp/anydataset-cost-arrow-ea99d3e-negative/reports/unist-slow-negative-ea99d3e/aggregate.json`
on host 121. The two accepted baseline reports are under
`/tmp/anydataset-cost-arrow-ea99d3e-baseline/reports/unist-absolute-baseline-ea99d3e/aggregate.json`
and
`/tmp/anydataset-cost-arrow-ea99d3e-baseline2/reports/unist-absolute-baseline2-ea99d3e/aggregate.json`.

## Conclusion

The implementation has evidence for the semantic contract: a producer can
advance an explicit rank-local whole-shard scope independently, the ordered
DataLoader path preserves ownership across a physical shard boundary, and a
strictly completed producer exposes 100% random-access coverage without
recomputing costs. Slow-producer behavior is observable through bounded waits,
rate-gap warnings, and stage attribution; there is no silent coverage
downgrade.

The asynchronous performance contract is accepted for the declared two-rank
host-121 `/tmp` sidecar topology. The final 4,096-row and 100,032-row runs
establish strict rank-local coverage, show `cost_row` as the dominant producer
stage, and report zero post-first-yield foreground bucket blocks while reader
speculative waits remain separately visible. Both runs reach strict
`COMPLETED` and random hit ratio 1.0. The warm ratio gate and the two-run
same-host absolute floor are now both recorded, and the lookup A/B establishes
a large isolated lookup-stage benefit. The absolute floor is intentionally
limited to this host/config/topology and must not be extrapolated to NAS or
other machines.
