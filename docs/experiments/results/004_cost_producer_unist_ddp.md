# Rank-Local Cost Producer on Cached UniST

## Scope

This experiment validates the rank-local producer contract against a cached
UniST Parquet snapshot in a real two-rank Gloo job. The source contains the
published `all-fields-nonempty-v2` selection (19,286,004 accepted rows); the
offline adapter reads the first 100,000-row Parquet shard and measures a
4,096-row prefix, so each rank owns 2,048 rows. The adapter is intentionally a
bounded smoke reader, not a full 19M-row dataset implementation.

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

In all five runs:

- `shuffle=False` emitted exactly the expected rank-local scope (`2048/2048`
  samples per rank), with no ownership mismatch.
- Both producers reached `COMPLETED`, with `published=2048` and
  `failed=0` on each rank.
- The post-cold random probe read all local rows (`2048/2048`, hit ratio
  `1.0`) with zero exceptions.
- Ordered and shuffled warm loaders recorded zero cost-reader waits.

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

## Conclusion

The semantic contract is validated on real cached UniST data under DDP:
producer execution is independent of the ordered DataLoader path, the first
ordered pass preserves rank-local ownership, and a completed cold pass yields
100% random-access coverage without recomputation. When the producer is slower
than the consumer, the system does not silently degrade; it reports the rate
gap and stage attribution while eventually completing strict coverage.

The smoke does not establish that the producer is faster for this workload.
The measured shared-sidecar lookup rate is still the current performance
ceiling. The small 4,096-row warm plan-only samples fluctuate below the 0.95
comparison gate, while full-loader ratios are about 1.04--1.05 after the
lookup optimization; a larger prefix and repeated trials are required before
claiming a stable warm throughput ratio.
