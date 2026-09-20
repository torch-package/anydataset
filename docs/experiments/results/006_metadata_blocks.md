# Metadata block foundation — local validation

Date: 2026-09-20. The first section records the metadata storage primitive;
the follow-up sections record static store integration and the final dynamic
materialization/cost-runtime migration. Earlier limitations below describe
those intermediate checkpoints; the final section is the current result.

## Implemented behavior

- One preallocated fixed-capacity metadata mmap per block; fixed-width numeric
  and boolean columns, fixed shapes, byte-per-row validity and aligned columns.
- A separate atomic commit record publishes only the committed prefix. Reads
  pin a snapshot and explicitly refresh. Seal retains allocated file size,
  including partially filled final blocks. Closing a writer does not commit.
- A single process owns the writer lease. After a publication failure the
  writer must reopen because the atomic rename may already have succeeded.
  Restart overwrites only unpublished slots.
- Derived blocks pin parent generations and committed prefixes. Persisted
  row maps compose selection/reorder across multiple ancestors; field bindings
  resolve once at open. Inherited fields cannot be overwritten by a child.
- Batched reads preserve duplicates/order and return independent arrays.
  Internal borrowed local slices prevent premature mmap close. Projection
  errors validate field selection before exporting any mapped buffers.
- `MapStyleABC.metadata` exposes the typed capability and fails explicitly
  when unavailable; it never falls back to sample decoding.

These are metadata-only commits. Atomic publication with payloads and a
dataset-wide block catalog must be implemented before this replaces the
existing store/materialization runtime. Parent retention is currently a
coordinator precondition, not an implemented GC system.

## Correctness and repository checks

`tests/test_metadata_block.py`: 20 passing tests covering explicit growth,
unchanged mapping identity, independent blocks, partial sealing, typed data,
null versus zero, read projection, row order/duplicates, private-copy lifetime,
read-only access, nullable append boundaries, multi-level inheritance,
parent generation mismatch, bad row maps, writer exclusion and failed writes.

Spawned-process tests verify existing readers see new rows only after refresh.
Hard-exit tests use `os._exit` both before and after publication, then reacquire
the writer lease and resume. Publication fault injection covers failure before
and after atomic rename. These test process-crash behavior on local storage,
not power-loss recovery or NFS coherence.

The related public API, canonical dataset, writer, store, ordered-index,
composition and view tests passed (315 existing tests, plus 73 subtests).
Two parallel-writer cases first hit sandbox-denied localhost socket binding;
both passed when rerun outside the sandbox. Metadata tests reopen their own
handles in spawned processes; live-handle pickle support is not claimed.

Compileall, repository Ruff lint, changed-file formatting and repository
BasedPyright analysis pass. Two unchanged files fail the existing repository
format check: `dataset/loading.py` and `tests/test_reader_session.py`.
The existing type-completeness ratchet also fails: its baseline allows 348
incomplete symbols, while both an isolated HEAD checkout and this working tree
have 354 (106 ambiguous, 248 unknown). This change introduces no incomplete
symbols and raises known symbols from 3341 to 3373. Neither baseline nor
unrelated source formatting was modified.

## Local metadata benchmark

Environment: local macOS 26.6.2 ARM64 CPU, Python 3.12.13, NumPy 2.4.6.
The sandbox denied Arrow CPU-cache/NEON `sysctl` probes; results therefore
describe this local execution environment, not unrestricted target hardware.
No GPU, network filesystem, payload decode or cost function is involved.

Reproduce in the project's Python environment:

```bash
PYTHONPATH=src python scripts/benchmark_metadata_block.py --samples 8192
PYTHONPATH=src python scripts/benchmark_metadata_block.py --samples 16384
```

Each dataset contains eight int64 fields and uses 512-row metadata commits.
Each measured pass reads one field at 2048 identical seeded random indexes.
Batch sizes are 1, 64 and 512; the Parquet comparison sorts/deduplicates each
batch and restores request order, matching the existing batched lookup
strategy. Every result is checked against input values. There is one initial
and one warm pass per mode, not a statistical distribution.

The existing sample-manifest implementation uses 4096-row groups and two
cached groups here. The 8192-row case fits that cache; 16384 rows exceeds it.
Files were just written and the OS cache was not evicted: initial passes mean
fresh readers, not cold disks. Opening time is excluded from the table below
and is separately reported by the script.

| Samples | Read batch | mmap initial / warm ms | Parquet initial / warm ms |
| ---: | ---: | ---: | ---: |
| 8192 | 1 | 9.867 / 9.765 | 29.916 / 4.258 |
| 8192 | 64 | 0.227 / 0.180 | 42.698 / 1.591 |
| 8192 | 512 | 0.047 / 0.037 | 24.561 / 1.468 |
| 16384 | 1 | 9.357 / 9.310 | 16368.307 / 16480.275 |
| 16384 | 64 | 0.186 / 0.164 | 2094.746 / 2109.638 |
| 16384 | 512 | 0.046 / 0.036 | 258.557 / 260.561 |

The metadata allocations are 524352 and 1048640 bytes respectively, including
the 64-byte header. Writing and publishing all metadata took 18.77 and 26.19
ms in these runs. Fresh mmap-reader opening varied from 0.137 to 5.646 ms;
this is relevant for repeated small-block opens and not amortized away in an
end-to-end claim.

The script also includes a buffered NumPy gather lower bound: explicitly load
the first column, then index it without the metadata API's bounds validation,
field selection or inheritance. Its warm 512-row batches took 0.014 and 0.017
ms. This is not an equivalent buffered backend and does not isolate mmap's
cost; it shows that Python/API overhead remains measurable.

For this tested local CPU configuration, prefer batched field projection with
512 requested rows when the consumer has such a window; it was the fastest
tested metadata API setting. Use smaller batches for latency-sensitive small
requests, and amortize block opens. An 8192-row block bounds these eight fields
to about 512 KiB, but these two sizes do not establish the optimal production
block capacity. Scalar API reads are not universally faster: cached Parquet
was faster in the cache-fitting scalar case. No GPU training speedup, universal
mmap superiority, NFS performance, or production block-size recommendation is
claimed. Real workloads and multi-worker retention tests remain in the
experiment TODO.

## Follow-up: static store integration and growing metadata catalogs

`DatasetWriter.write` now accepts `metadata_fields`, `metadata_fn` and
`metadata_block_samples`. The extraction callback runs once per sample in the
same payload-writing traversal. No second source traversal, payload re-read,
cost function or independent producer is involved. Metadata and payloads are
published together by replacing the complete staging directory after syncing
its files. Parallel capture is explicitly rejected before source construction.

The metadata catalog automatically claims a new block after sealing a full
block. Catalog publication pins independent block prefixes: a block can have
advanced physically without making extra rows visible to a catalog reader.
Readers group requested rows by block, preserve order/duplicates, and keep a
bounded mapping cache. Pickle/spawn transfer the catalog snapshot, and fork
reopens inherited handles without waiting on locks held by vanished threads.
`OrderedIndexView` projects metadata alongside sample indexes.

The extension has its own schema version 1; original stores continue to lack
the capability explicitly. A store binding checks dataset identity, count and
sample-manifest size/mtime; readers also check their pinned sample-manifest
fingerprint before first metadata open. Raw merge/pack and metadata patch
currently reject the new extension rather than discard or invalidate it.

`tests/test_metadata_store.py` adds 20 tests for catalog publication/refresh,
automatic claim, cache eviction, immutable serialized snapshots, single-pass
capture, payload-free reads, index projection, spawn/fork reopening, bounded
descriptors, failure cleanup, invalid values, empty datasets, missing metadata,
changed manifests, invalid catalog generations, parser protection, nullable
fixed-shape arrays and unsupported maintenance/parallel operations.

Combined verification: 362 tests and 73 subtests passed in the sandbox; two
localhost-binding parallel-writer tests passed on an unsandboxed rerun, for
364 passing tests in the selected suite. The deliberate multi-threaded fork
regression emits Python's expected deprecation warning; normal worker setup
remains governed by existing spawn/forkserver policy. Repository Ruff lint,
changed-file formatting, compileall and BasedPyright pass. The existing
type-completeness ratchet still reports 354 incomplete exported symbols,
equal to isolated HEAD; no new incomplete symbols remain.

Reproduce the actual store-path benchmark:

```bash
PYTHONPATH=src python scripts/benchmark_metadata_block.py --store --samples 8192 --reads 2048
```

Same local environment as above. Synthetic text length is `index % 97`; one
int64 length field is captured. Eight blocks of capacity 1024 exceed the
four-block cache, intentionally exercising cross-block reads and eviction.
Writing payloads, indexes and metadata, including file sync and publication,
took 0.505 seconds. Every read is checked against its expected length.

| Batch size | Store + metadata open ms | Initial 2048 reads ms | Warm 2048 reads ms |
| ---: | ---: | ---: | ---: |
| 1 | 1.027 | 98.290 | 104.270 |
| 64 | 0.974 | 27.117 | 17.467 |
| 512 | 0.738 | 2.215 | 2.202 |

For this tested local CPU workload, 512-row projected batches were the best
tested setting; prefer them when the planner already has a window of that
size. Cross-block scalar reads repeatedly reopen mappings and are much slower.
The 1024 capacity deliberately stresses eviction; this is not a recommended
production block size. The benchmark is one initial/warm pass with warm OS
cache and tiny text payloads, not audio throughput or NFS evidence.

Remaining boundary: only the full static store has joint metadata/payload
publication. The live catalog writer is metadata-only and lacks catalog-level
resume; it must not yet be used as a materializer transaction coordinator.
Dynamic payload/index/metadata commits, parallel merging, cross-block parent
inheritance/retention and old-store migration are still required.


## Final integration: dataset metadata replaces independent cost production

The complete implementation captures metadata during serial/parallel writing,
merges by manifest row ordinal, and jointly publishes payload/index/metadata
prefixes for growing materializations. Multiple commits share one mmap block;
recovery forks the authoritative snapshot, reuses full immutable blocks, and
copies the partial tail. Packing preserves both root and segment facts.
Derived tokenization retains source waveform/text facts and adds code facts;
exported inherited columns do not depend on the original source lifetime.

The independent producer, CLI, persistent cost manifests, polling sessions,
streaming cost backend and raw-row fallback have been removed. Planning now
accepts a downstream batched metadata formula. In-memory bounded windows,
concatenation, selections, audited subsets, speaker assignment and translation
wrappers have explicit metadata behavior. Segment metadata gathers borrow the
pooled store until arrays own their data, surviving subsequent pool eviction.

Validation on local macOS ARM64 / Python 3.12.13:

- Full regression: **2320 passed, 1 skipped, 345 subtests passed**. This run
  includes Gloo DDP and parallel writers with loopback access.
- Final boundary checks after adding translation forwarding and API-removal
  guards: **70 passed**. Six new two-rank Gloo cases exercise normal/bucket
  planning, formula mismatch, and rank-local metadata failures.
- Local hard-exit tests cover death after payload write, after metadata write,
  and after joint catalog publication. Snapshot pinning, immutable bytes,
  parallel capture/merge, descriptor bounds, and parent-independent exports
  are covered by the metadata suites.
- Permission/lease follow-up: **59 passed, 1 deselected** across metadata,
  recovery, materialization and permissions tests. Metadata writer leases now
  inherit explicit creation permissions (filtered by umask), allowing the
  configured shared writers to reopen locks. The excluded parallel capture
  case already passed in the full regression.
- Ruff and BasedPyright pass. Public type completeness is **2985/3283 known
  (90.92%), 298 incomplete**; the original ratchet remains unchanged. Explicit
  array aliases and annotations on touched APIs remove ambiguities.
- All changed Python files pass format checks. The unrelated pre-existing
  formatting difference in `tests/test_reader_session.py` remains untouched.

Final store benchmark (same command and workload as above, after regression
finished): write including payload/index/metadata durability **0.673 s**.

| Batch size | Open ms | Initial 2048 reads ms | Warm 2048 reads ms |
| ---: | ---: | ---: | ---: |
| 1 | 1.220 | 99.385 | 116.673 |
| 64 | 1.012 | 18.879 | 18.818 |
| 512 | 0.800 | 2.415 | 2.335 |

For this local CPU workload, use 512-row metadata batches when the planning
window permits; it is the fastest measured setting. Capacity 1024/cache 4
intentionally forces eviction across eight blocks and is not a universal
block-size recommendation. These are synthetic text/store reads with warm OS
cache, not GPU throughput or NFS durability evidence.

Remaining work is explicit in the TODOs: automatic old-generation reclamation,
additional source/preset projections, variable-length metadata, and real/shared
filesystem validation. Old generations are currently retained conservatively.
Existing stores require explicit metadata preparation; there is no payload
fallback or automatic interpretation of retired cost artifacts.

## Explicit live snapshots and asynchronous observation (2026-09-21)

Live materialization and decision readers now install publications only at
`refresh()` or explicit wait boundaries. Length, negative/scalar/batch indexes,
identities and metadata use the installed prefix. Out-of-range access raises
`IndexError`; it cannot start or wait for production. Existing metadata readers
remain pinned. Pickle/spawn preserves the saved prefix, including readers opened
before the first catalog existed. Projected selections follow the same contract.

Materialization and filtering retain independent bounded `start()` calls.
Cost formulas execute from immutable facts in the downstream planner; the
existing background planner supplies asynchronous planning without a separate
cost service. Committed intermediate results remain readable during production.

`MaterializationStatus` and `DecisionStatus` expose `writer_active`; decision
status also exposes `sealed`. The probe opens only existing lock files and
checks exclusive kernel occupancy with a non-blocking shared lock. It neither
creates artifacts nor takes a writer lease. Cached decision coverage still
rechecks lock occupancy. Tests cover active production, exception release,
process kill with a surviving lock file, shared readers and read-only lock files.
An idle incomplete catalog is resumable, not evidence of failure. Status is an
advisory observation; a producer handle remains the source of its process error.

Full integration regression after the snapshot/lock changes: **2330 passed,
1 skipped, 345 subtests passed**, including local Gloo and parallel providers.
Final focused regression: **137 passed** across decisions, projections,
incremental catalogs and lock observation. These checks cover zero-timeout wait
completion and generic unsegmented
sources that explicitly report `sealed=False`. Fixed segment snapshots retain
their existing complete-reader semantics even when their physical catalog is
not sealed.

Ruff, changed-file formatting and BasedPyright pass. Public type completeness
is **2989/3287 known (90.93%), 38 ambiguous and 260 unknown** with the existing
ratchet unchanged. Shared-filesystem lock and mmap guarantees still require the
separate target-environment validation already listed in the experiment TODO.
