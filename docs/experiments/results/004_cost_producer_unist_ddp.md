# Rank-Local Cost Producer on Cached UniST

## Scope

This experiment validates the rank-local producer contract against a cached
UniST Parquet snapshot in a real two-rank Gloo job. The source contains the
published `all-fields-nonempty-v2` selection (19,286,004 accepted rows); the
offline adapter reads Parquet shards lazily. The original smoke measured a
4,096-row prefix within the first 100,000-row shard; the cross-shard smoke
below measures a 100,032-row prefix, crossing into the next shard. The adapter
is intentionally a bounded benchmark reader, not a full 19M-row dataset
implementation.

The run used two ranks on host 121 (`4x A100` host, Python 3.12, Torch
2.5.1+cu124), with `batch_size=16`, planning window 256, distributed planning
window 32, and `HF_DATASETS_OFFLINE=1`. The initial adapter was at `28f3fbb`;
the identity-lineage fix is `7dba645`, and the combined rank-local terminal
lookup optimization is `cf9d93f`.

## Results

| Run | Publish batch | Consumer delay | Cold consumer | Producer rate (r0/r1) | Cold producer complete | Random hit ratio | Warm waits | Warm shuffled/ordered |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `unist-4096-28f3fbb` | 256 | 0 ms | 1109 samples/s | 145 / 144 rows/s | No | 1.0 | 0 | plan 1.179, full 0.942 |
| `unist-4096-batch2048-28f3fbb` | 2048 | 0 ms | 1156 samples/s | 158 / 154 rows/s | No | 1.0 | 0 | plan 1.043, full 1.030 |
| `unist-4096-delay100ms-7dba645` | 2048 | 100 ms/batch | 123 samples/s | 152 / 158 rows/s | Yes | 1.0 | 0 | plan 0.972, full 0.883 |
| `unist-4096-combinedlookup-cf9d93f` | 2048 | 0 ms | 1127 samples/s | 195 / 196 rows/s | No | 1.0 | 0 | plan 0.887, full 1.044 |
| `unist-4096-delay100ms-cf9d93f` | 2048 | 100 ms/batch | 125 samples/s | 216 / 206 rows/s | Yes | 1.0 | 0 | plan 0.916, full 1.053 |
| `unist-100032-cross-shard-fd341bd` | 4096 | 0 ms | 933 samples/s | 177.6 / 178.2 rows/s | No | 1.0 | 0 | plan 0.843, full 0.852 |

In the first five (4,096-row) runs:

- `shuffle=False` emitted exactly the expected rank-local scope (`2048/2048`
  samples per rank), with no ownership mismatch.
- Both producers reached `COMPLETED`, with `published=2048` and
  `failed=0` on each rank.
- The post-cold random probe read all local rows (`2048/2048`, hit ratio
  `1.0`) with zero exceptions.
- Ordered and shuffled warm loaders recorded zero cost-reader waits.

The cross-shard run has the same semantic outcomes at a larger scope:

- `shuffle=False` emitted exactly the expected 50,016-index scope on each rank;
  the ordered stream crossed the first shard boundary without an identity or
  ownership mismatch.
- Both rank-local producers eventually reached `COMPLETED`, with
  `published=50016` and `failed=0`.
- The random probe read all 50,016 local rows on each rank (`hit_ratio=1.0`,
  zero misses and exceptions), and the subsequent ordered and shuffled warm
  loaders recorded zero reader waits.
- The cold ordered consumer completed in 53.6 seconds at about 933 samples/s,
  while producers completed later in about 281 seconds at 177.6--178.2
  rows/s. The cold-end status was therefore `RUNNING` with a structured
  `producer rows/s is below cold consumer samples/s` warning; it was not a
  silent coverage downgrade. Stage attribution again identified `lookup` as
  dominant (about 153--155 seconds of cumulative rank-local stage time), not
  `cost_fn`.

The first two runs intentionally violate the producer-faster assumption. The
benchmark emitted a structured warning on both ranks with producer and
consumer rates; the dominant producer stage was `lookup` (shared SQLite
sidecar read path), rather than `cost_row` or `cost_fn`. Increasing the publish
batch from 256 to 2,048 improved the warm full-loader ratio and removed most
publication overhead, but did not remove the lookup bottleneck. The delayed
run satisfies the producer-faster assumption and emits no speed warning.

The combined lookup change in `cf9d93f` reads local cost and local failure
state under one SQLite handle lock. It raised producer throughput from roughly
154--158 to 195--196 rows/s with no consumer delay, and to 206--216 rows/s in
the delayed run. The delayed run again completed the whole local shard before
the cold consumer finished and emitted no speed warning.

## Cold cost-aware wait-path controls

The benchmark now has an opt-in `--cold-cost-aware` phase. It consumes the
ordered cost-aware plan while the producer is still allowed to run, and uses a
`plan_observer` on that same plan stream to verify the rank-local scope. The
following two-rank, 4,096-row controls use the same cached UniST snapshot:

| Run | Producer control | Cold cost-aware waits (r0/r1) | Wait seconds (r0/r1) | Producer at plan end | Result |
| --- | --- | ---: | ---: | --- | --- |
| `unist-4096-cold-aware-slow-49c0e15` | no artificial delay | 0 / 0 | 0 / 0 | `COMPLETED` | accepted |
| `unist-4096-cold-aware-throttled-75f188b` | 20 ms before each cost callback | 8 / 14 | 37.60 / 36.58 | `COMPLETED` | expected negative control |

In the fast control, producer throughput was 129--134 rows/s while the cold
consumer measured 88 samples/s, so the cost-aware plan had no reader waits and
the ordered scope matched exactly. The warm plan-only/full-loader ratios were
1.012/1.003.

In the throttled control, producer throughput fell to 27.1--27.3 rows/s,
below the cold consumer's 67.5 samples/s. The cold sequential path remained
reader-free and ended with producer `RUNNING`, emitting the expected
`producer rows/s is below cold consumer samples/s` warning with dominant stage
`cost_fn`. The concurrent cost-aware plan then reported bounded waits rather
than misses, completed all 2,048 local rows per rank, matched the scope, and
the producer later reached strict `COMPLETED`. This run is intentionally
marked acceptance-failed because the cold-end producer-faster gate is violated;
that failure is the negative-control signal, not a coverage downgrade.

## Conclusion

The semantic contract is validated on real cached UniST data under DDP:
producer execution is independent of the ordered DataLoader path, the first
ordered pass preserves rank-local ownership across a shard boundary, and a
completed producer yields 100% random-access coverage without recomputation.
When the producer is slower than the consumer, the system does not silently
degrade; it reports the rate gap and stage attribution while eventually
completing strict coverage.

The benchmark deliberately measures the cold sequential DataLoader and then
waits for strict producer completion before the random and warm planner
phases. Therefore the reported zero warm waits prove reusable post-cold
coverage, but do not by themselves measure a cost-aware planner blocking on a
slow producer during the first pass. The `--cold-cost-aware` controls above now
cover that wait path: a producer faster than the consumer showed zero waits,
while a throttled producer showed bounded waits plus the same stage-attributed
warning, without misses or silent sample loss.

The smoke does not establish that the producer is faster for this workload.
The measured shared-sidecar lookup rate is still the current performance
ceiling. The small 4,096-row warm plan-only samples fluctuate below the 0.95
comparison gate, while full-loader ratios are about 1.04--1.05 after the
lookup optimization; a larger prefix and repeated trials are required before
claiming a stable warm throughput ratio.
