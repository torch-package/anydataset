# Verified conclusions

- Parallel indexed writes now claim contiguous blocks. In the local 4096-row
  probe, non-shuffled planning produces 128 batches instead of the old
  strided layout's 4096; raw `pack_store()` repair also restores 128 batches.
  Shuffled plans produce 128 in all four measured layouts. See
  [store layout results](results/008_store_block_layout.md#L35).

- UTF-8/list metadata and independently published fields support translation
  hotword pairs without rewriting source payloads. Local tests cover snapshot
  publication, lineage checks, recovery and numeric-only planning isolation;
  [variable metadata results](results/007_variable_metadata.md#L37) document
  validation and the synthetic batched-read benchmark.

- Dataset metadata now supports joint growing materialization, snapshot recovery,
  inherited facts and downstream batched cost functions without an independent
  cost producer. Local correctness, DDP failure agreement and benchmark scope
  are recorded in [metadata integration](results/006_metadata_blocks.md#L191).
  Explicit live snapshots and kernel-lock status observation are verified in
  [asynchronous reader follow-up](results/006_metadata_blocks.md#L251).

- Historical, retired cost runtime: rank-local cost production met the producer-faster loader-edge gate on the
  declared host-121 topology: two ranks sharing a host-local sidecar, exact
  50,016-row local scopes, strict completion, and zero post-first-yield
  foreground bucket blocks. The warm relative and absolute gates and the slow
  producer negative control are recorded in the same result; these findings
  do not establish shared-NAS performance
  ([result, lines 240-347](results/004_cost_producer_unist_ddp.md#L240-L347)).
- Keep the one-request `ProviderServer` connection contract. Real LongCat
  requests showed a 0.135 ms connection/control upper bound, while most remote
  overhead came from batch serialization and transfer
  ([result, lines 16-29](results/001_runtime_followups.md#L16-L29)).
- Server-owned providers with forked materializer/filter readers work on the
  target Linux environment
  ([result, lines 31-36](results/001_runtime_followups.md#L31-L36)).
- Distributed dynamic batching already selects metadata-only final flushes when
  stable sample indexes are available; no anydataset integration change is required
  ([result, lines 38-44](results/001_runtime_followups.md#L38-L44)).
- Language branches materialize concurrently under independent producer locks.
  Two Qwen branches on separate RTX 4090 D devices achieved a 1.78x complete
  lifecycle speedup over their measured serial-time lower bound
  ([result, lines 78-83](results/002_parallel_machine_translation.md#L78-L83)).
- A separate process can consume committed translation fragments while both
  language producers are active, then reopen a sealed flat collection with
  qualified IDs and stable catalog order
  ([result, lines 85-105](results/002_parallel_machine_translation.md#L85-L105)).
- For the tested Qwen3-0.6B short-text workload on 24 GiB devices, batch 1024,
  16-row fragments, and one writer is the maximum-throughput setting verified
  without OOM splitting. Batch 512 retains 90.3% of that provider throughput and
  is the conservative variable-length starting point until token-cost batching
  bounds real corpus tails
  ([result, lines 107-128](results/002_parallel_machine_translation.md#L107-L128)).
- Historical result 003 measured a local SSD workload with 64 eight-sample
  fragments: merge fan-in 64 plus copy publication reduced repeated commit time
  by 24.0%-24.1%, while the then-used complete-file fingerprint raised repeated
  discovery from about 20 ms to 87 ms, so discovery plus commit improved by only
  4.9%-5.0%; cold finalize took 480 ms. This is a historical merge/publication
  result, not a current validation-cache or general cold-open/network-filesystem
  claim
  ([result, lines 61-74](results/003_reused_staging_publication.md#L61-L74)).
- Reused-staging progress now counts canonical work rather than merge passes:
  512 sample rows, 1,024 view rows, and 1,024 payload publications for the tested
  dataset, while intermediate merge runs retain an indeterminate total. A partial
  fragment range is repacked and retains the same selected-row count semantics
  ([result, lines 78-95](results/003_reused_staging_publication.md#L78-L95)).
- Fragment publication copied instead of hardlinking staging payloads under the
  historical complete-file fingerprint cache because link-count changes altered
  inode ctime. The current v3 fragment-local certificate is written inside each
  atomically published immutable fragment, so complete-fragment publication may
  safely hardlink payload tar/index files; partial ranges still repack. Missing,
  corrupt, or unsupported certificates trigger one full payload validation,
  while mutation audits remain explicit
  ([result, lines 43-51](results/003_reused_staging_publication.md#L43-L51)).
