# Verified conclusions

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
