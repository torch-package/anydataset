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
