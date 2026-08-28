# Persistent Cost Sources

CostContext names one immutable cost universe. It should include a stable
dataset revision and an explicit cost-function version. CostManifest stores
rows by stable sample id, and ManifestCostSource exposes those rows to the
existing lazy LoadingPlan without changing batch-budget semantics.

Ranks write independent costs.rank-N.jsonl shards under one manifest
directory. A rank-local producer receives the planner's actual rank-local
index order, and only a bounded suffix after the current planning window is
submitted. The source still computes a miss synchronously and writes it before
returning, so a full queue or a stopped producer cannot change the planned
cost. This is important for shuffled datasets: prefetching index+1 from each
lookup would create overlapping windows and overproduce metadata. Changing the
context signature requires a new manifest namespace and is rejected when
opening an existing directory.

Metadata creation/validation and `put()` take an OS-level `flock` on
`.costs.lock`, so separate processes may safely use independent
`CostManifest` instances for the same directory and context. Initialization
holds the lock only for metadata; the merged index refresh happens outside it.
`lookup()` and `refresh()` intentionally do not take that process lock: shards
are append-only, and the reader leaves an incomplete EOF row at its byte cursor
to retry on the next refresh. This keeps concurrent readers from serializing
behind a producer while still making each append and its conflict check atomic.
Shard replacement, truncation, or compaction is outside this read-without-lock
contract and must be quiesced against readers. The manifest object itself is
not a process-shared handle; for a process-backed producer, construct the
manifest inside the worker (or pass only its path, context, and rank).

`ManifestCostSource` also coordinates misses across processes. It records a
short-lived ownership claim in `claims.jsonl` under the same `.costs.lock`, then
runs `cost_fn` after releasing the lock and publishes the cost with the claim's
random token. A foreground `cost_for()` waits for an active owner to publish
the requested sample; it does not silently skip a planner index. A crashed or
overdue owner can be replaced after `claim_timeout` seconds, and a late owner
cannot publish over the replacement because its token is no longer current.
`wait_timeout` bounds foreground waiting (`None` waits through the lease), and
`poll_interval` controls the lock-free polling interval. Prefetch submission
filters currently cached or actively claimed samples as a best-effort queue
optimization; the worker still claims atomically when it calls
`compute_if_missing(index, row)`.

When `rank` is omitted, the shard number is resolved once at construction: an
initialized `torch.distributed` process group is preferred, then `RANK`, and
finally `0` for single-process use. The resolved rank is stored on the
manifest, so workers using that manifest keep the main process's target shard;
distributed callers must still pass the resolved rank when a child reconstructs
a new manifest after changing its process environment.

`CostManifest.refresh()` keeps a byte cursor for each shard and streams only
the newly appended suffix. It parses newline-terminated rows and retries an
incomplete trailing row on the next refresh, so a growing manifest does not
require rescanning its historical rows. A replaced or truncated shard causes a
full index rebuild because previously observed rows may have disappeared.
