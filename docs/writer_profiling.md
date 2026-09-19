# Synchronous writer profiling

`DatasetWriter(...).write(samples, profile=True)` (also with `dataset_factory=`)
logs one JSON `writer timing:` summary at INFO on `anydataset.store.writer`.
Configure Python logging in the application to see it. It is disabled by default;
the disabled path reads no diagnostic clock and retains no timing records, but
lightweight context checks still have overhead. No diagnostic files are written.

This first version requires `num_shards=1, num_workers=0`; requesting profiling
with parallel writing fails before source access or output I/O. It never presents
parent-only timing as a worker profile. `profile` is a call option, not serialized
writer state, store provenance, identity or a new physical format.

Each fixed-name span path reports `calls`, `errors`, `seconds`, `self_seconds`,
`first_seconds` and `max_seconds`. `seconds` includes child spans; `self_seconds`
subtracts direct children. Never sum inclusive ancestors and descendants.
Self time includes uninstrumented orchestration and instrumentation; it is not
pure CPU, disk, network wait or kernel syscall time. No row-level history is
retained. Names aggregate across views/shards, rather than growing per sample.

`write/records/source_next` measures upstream iteration, including decode or
normalization performed by the iterable. It ends before control reaches the
writer. Its call count includes the terminal StopIteration check (not an error).
`serialize` includes canonical payload preparation and serialization; `tar_append`
includes tar headers, copying and buffered file writes, not durable completion.
Manifest open/write/close, Parquet flush/close/rename, tar open/close, index
scan/publication, payload groups and final directory publication are separate
paths. Atomic JSON writes further expose flush+file-fsync, rename and directory
fsync. Existing durability/error behavior is unchanged, including platform
directory-fsync limitations. No fsync is removed or moved by profiling.

Summary logging is outside the measured write. On failure it reports
`status="error"` and the exception type, not a success; original exceptions
propagate and cleanup is still the existing writer's responsibility. A logging
handler failure cannot replace the original exception or turn a published store
into a failed return. Do not treat diagnostic logs as durable receipts. Nested
writer calls have independent collectors, including explicitly unprofiled calls.
`complete` requires every opened span to have closed before the summary; false
means the timing must not be treated as complete. `errors` counts exceptions
leaving each span, including ancestors of the same failure, not distinct failed
samples. The top `write` span ends after synchronous close, publication and
directory fsync return (or after their failure cleanup); it excludes summary
formatting/logging and entry validation. No timing spans cross threads or yields.

Compare on/off artifacts and wall time on the target filesystem before drawing
performance conclusions. Filesystem fingerprints in offset/group sidecars vary
between independent stores even without profiling; compare their semantic
contents separately from fingerprints, and compare all canonical payload and
manifest bytes directly. Index-scan-only microbenchmarks do not certify writer
throughput or end-to-end source supply.

Fresh uncompressed writer shards now use `payload_index/tar_headers`: after
successful close, seekable header parsing cross-checks the member records
already retained by TarFile, plus exact completed length and zero end padding.
Payload contents are not hashed by either this check or the previous streaming
scan. The optimization comes from seeking past payloads, not from eliminating
all read I/O. Existing maintenance rebuilds retain `tar_scan`. No close, flush,
fsync or publication ordering is relaxed, and no extra per-shard record list is
retained by the writer. The parser and output mapping still use O(members) memory.

`scripts/benchmark_writer_index.py --input-root STORE --output-root FRESH`
measures a public synchronous DatasetWriter rewrite from one fixed store.
`--reference-scan` is an upstream diagnostic-only scoped reference override,
not a production option. Alternate fresh outputs on the same revision and
compare the emitted artifact maps (only named filesystem fingerprint fields
excluded); hashing occurs after the measured writer. This does not measure
normalization, downloads, GPU utilization or complete producer supply.

The benchmark's optional `--observe-waits` is Linux-only. A bounded background
sampler reads the writer main thread's procfs wait channel, state and scheduler
counters every100ms, together with function-name/line-only Python stacks (no
locals or payloads). Before/after stack equality is a weak coherence flag, not
an atomic kernel snapshot. Sampling stops with the writer and its report is
emitted outside writer timing. Unsupported/missing procfs fails before writing;
runtime sampling failures and10000-record truncation are explicit in the report.
The maximum sample gap includes boundary gaps. GIL contention and scheduling can
hide entire native calls: counts are observations, never precise blocked-time
durations. A zero wchan can mean running or unavailable symbols. Process CPU
user/system deltas include sampler and library threads, not only the main thread.
Compare observation on/off with matching artifact hashes before using timings.

`scripts/experiment_scoped_yodas.py --observe-waits` reuses the same isolated
private sampler for source preparation/decoding diagnostics. Its snapshots cover
the whole scoped probe, not only writer work. It retains only its decoded audit;
the existing leased raw/Arrow scratch cleanup is unchanged. Repeated warm runs
cannot certify a cold first-example stall or eliminate shared-runtime latency.
