# Parallel store layout and ordered planning

`DatasetWriter.num_shards` controls writer process concurrency. For indexed
sources, writers claim disjoint contiguous logical blocks of
`max_shard_samples` rows from a shared counter. A faster writer can claim more
blocks; sample order and payload names depend on block identity, not on which
process finishes first. One reader DataLoader per writer remains alive across
its blocks. Reader prefetch is bounded; claims and sample indexes are not
expanded into a full-dataset task queue.

The setup process prepares the source and pins its current length. Each block
produces an immutable private part, with the original sample indexes and stable
sample IDs. Metadata capture and the final merge preserve the same row mapping.
The complete store is published atomically after all blocks pass coverage and
integrity checks. `DatasetWriter.write()` is still a complete-store operation;
this does not introduce live publication or resumable block claims.

`max_shard_samples` bounds allocation; `max_shard_bytes` may split payloads
earlier. Neither setting depends on a downstream `planning_window`. Fewer blocks
than writers means fewer active writer processes, and a slow final block can
still dominate completion time. Reducing the block size improves scheduling
granularity at the cost of more parts, metadata chunks, and locality boundaries.

Sources requiring native iterable sharding retain their existing modulo index
contract. Their final commit raw-repacks encoded payload bytes into canonical
sample order, without a second decode or repeated scans of the source. This
requires additional local payload I/O and temporary storage compared with
indexed block writing. `num_workers` controls readers within each writer;
changing reader concurrency does not determine the final physical layout.

## Why old strided layouts degrade

An older parallel writer could put samples `0, 2, 4, ...` in shard A and
`1, 3, 5, ...` in shard B. The manifests and metadata are correct, but the
canonical payload order is `A, B, A, B, ...`.

With `shuffle=False`, the reader emits consecutive same-payload groups, and
each group is an independent batching boundary. Such a layout yields singleton
groups, even with `ordered=False`, a large planning window, or a large cost
budget. `ordered` controls selection within each group; it cannot merge groups.
This affects deterministic loading and materialization, not just evaluation.

With `shuffle=True`, the sidecar can supply noncontiguous indexes from one
payload shard as a larger group. Batching still respects group boundaries;
shuffle does not automatically pack across different payload shards. The
synthetic strided example therefore avoids singleton collapse when shuffled,
but arbitrary layouts, selections, costs and rank clipping can still change
batch counts.

## Diagnose and repair existing stores

Sidecar creation logs sample count, number and mean length of consecutive
payload runs, singleton-run count and distinct payload keys. It warns when at
least 128 runs are overwhelmingly singletons (90% or more) and repeated payload
keys indicate interleaving. This uses the existing manifest traversal, with no
extra payload reads. It is a diagnostic, not an integrity failure.

Non-shuffled dataset planning logs one warning per iteration after 128
consecutive singleton source groups. Explicit single-sample batch/window
settings suppress it. The check observes only groups the consumer requests;
it neither scans the unseen tail nor changes the plan. Small groups caused by
selection or byte limits remain valid, and no universal warning threshold can
establish their workload-specific cost.

Repair a canonical store through the public maintenance facade:

```python
from anydataset.store import pack_store

pack_store("old-store", "packed-store", max_shard_samples=8192)
```

The destination must be a new or empty directory outside the source tree.
Packing validates payload integrity, copies encoded payload bytes in canonical
order, and preserves sample IDs, metadata, dataset identity and provenance.
The source is leased during packing and is never rewritten or removed;
existing readers remain valid. All selected views are repacked, with optional
`max_shard_bytes`, `permissions`, and `cache_permissions`. Packing reads and
writes the payload volume, so budget disk space and I/O accordingly.

Reproduce the local layout/planner benchmark with:

```bash
PYTHONPATH=src python scripts/benchmark_store_layout.py \
  --samples 4096 --block-samples 1024 --writers 2 --readers 0
```

The strided reference reproduces the old physical layout in one process; its
write timing is not a measurement of the previous parallel implementation.
The benchmark checks complete index coverage and canonical order for every
non-shuffled plan. It does not measure GPU throughput or shared filesystems.
