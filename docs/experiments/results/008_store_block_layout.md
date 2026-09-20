# Contiguous parallel store layout

Validated locally on 2026-09-21, macOS 26.6.2 arm64, Python 3.12.13.

## Contract and regression

Parallel indexed writes claim contiguous blocks of `max_shard_samples` rows.
The block index, rather than writer rank, identifies each private part. Reader
workers preserve the block's index order. An atomic counter bounds scheduling
state; allocation does not expand the full sample range. A fixed setup length
also pins an empty prefix even if the source grows before workers open it.
Worker failure prevents publication of the entire static store.

Native iterable sources retain their sharding contract and raw-repack at final
commit. `pack_store()` applies the same repair to an existing canonical store
in a new root, preserving IDs, metadata and encoded payload values. Source
readers remain valid. No manifest schema change or silent migration is needed.

The ordered trap is caused by `shuffle=False` splitting the logical sequence
at every payload-key transition. It also occurs with `ordered=False`. Shuffled
planning obtains larger noncontiguous same-shard groups from the sidecar; it
does not merge arbitrary physical groups into one batch.

## Local layout benchmark

```bash
PYTHONPATH=src python scripts/benchmark_store_layout.py \
  --samples 4096 --block-samples 1024 --writers 2 --readers 0
```

The benchmark generates integer text payloads, uses unit cost, a batch cap of
32, planning window 128, `ordered=True` and shuffle seed 7. Every plan verifies
exactly-once coverage and the non-shuffled plans verify canonical order.

| Layout | Non-shuffled batches | Shuffled batches |
| --- | ---: | ---: |
| Serial contiguous | 128 | 128 |
| Two writers claiming contiguous blocks | 128 | 128 |
| Legacy strided reference | 4096 | 128 |
| Repacked legacy store | 128 | 128 |

All contiguous and shuffled plans have 128 batches of 32; the non-shuffled
strided reference has 4096 single-sample batches. Both the sidecar layout
warning and planner singleton warning fire for the strided reference.

Final timing run, after the regression suite finished:

| Layout | Write/pack seconds | Non-shuffled planning ms | Shuffled planning ms |
| --- | ---: | ---: | ---: |
| Serial contiguous | 0.288 | 28.834 | 9.145 |
| Two block writers | 1.080 | 51.237 | 8.910 |
| Strided reference | 0.252 | 74.773 | 8.901 |
| Repacked reference | 0.334 | 28.072 | 8.938 |

For this measured small-text CPU workload, prefer `num_shards=1,
num_workers=0`: spawning writers costs more than the cheap serialization work.
Use parallel block writers when source extraction/encoding warrants it and
measure on that workload; the fix preserves planning quality, not a universal
write-speed improvement. The 1024-row blocks are an observed working size,
not a universally optimal allocation. Byte caps and variable costs can still
leave partially filled batches at block/shard boundaries.

The reference writer reproduces the old physical layout in a single process;
its write timing must not be compared as historical parallel-writer throughput.
This is a local CPU correctness/performance probe with cached small files, not
a GPU utilization, multilingual cost-distribution or shared-filesystem claim.

## Validation scope

Final full repository run: **2387 passed, 1 skipped, 345 subtests passed**
in 243.22 seconds. The working tree also contained separate OOM-handling work;
that work is excluded from this layout commit. Ruff and BasedPyright pass;
the unchanged exported-type ratchet passes at **3057/3347 known (91.34%),
38 ambiguous, 252 unknown**.

Regression tests cover multiple writer and reader workers, source-native
iterable repacking, fixed and UTF-8 pair-list metadata, stable sample IDs,
payload integrity, both ordering flags, empty and partial blocks, uneven
claim progress, growth after setup, worker failure, duplicate IDs across
blocks, early iterator close and warning suppression for singleton batches.
Raw repair leaves source file bytes unchanged and rejects occupied or nested
destinations. Existing cleanup tests now explicitly allocate multiple blocks
when asserting partial worker startup failure.

Runtime choices and the public repair API are documented in
[store block layout](../../store_block_layout.md). The writer remains a static
complete-store API; live publication and resumable block claims are not added.
