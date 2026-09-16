# Three-slot streaming and cost lookup result

Date: 2026-09-13

Status: local 4.0 branch validation (`codex/4.0-streaming-virtual-disk`).

## Method

`scripts/experiment_virtual_disk_emilia.py` reserves exactly three logical
slots of 1 GiB each: two rotating data slots and one fixed metadata/cost slot.
It streams five sequential 1 GiB chunks through the two data slots. Each chunk
contains eight Emilia-shaped `mp3`/`json` rows and a sparse padding file whose
apparent size fills the data-slot quota. Sparse padding validates byte
accounting and rotation without requiring 3 GiB of physical allocation; it is
not a network-download throughput result.

For each chunk the experiment acquires the active lease, parses every row with
the canonical Emilia parser, writes an integer cost keyed by the row's stable
ID, releases the reader, and rotates the ready prefetch slot. It then probes a
randomly spaced subset of IDs through the fixed metadata SQLite index.

## Result

```text
chunks=5
streamed_logical_bytes=5,368,709,120 (5 GiB)
reserved_logical_bytes=3,221,225,472 (3 GiB = 3 x 1 GiB slots)
rows=40
slot_bytes=1,073,741,824 (1 GiB)
metadata_bytes=1,073,741,824 (1 GiB)
slot_count=3
peak_data_payload_directories=2
total_slot_directories=3
metadata_slot_fixed=true
all_cost_probes_hit=true
cost_lookup_us_per_id=9 (warm durable backend SQLite reader)
```

The run completed in 0.012 seconds on the local development volume. The
metadata slot remained `slot-2` across all rotations, and every sampled
ID→cost lookup returned the value written during streaming iteration. This
establishes that 5 GiB can stream through a 3 x 1 GiB ring and validates the
three-slot lifecycle and O(1)-style ID lookup path; a real HF
Emilia run should replace the fixture producer with a shard downloader and
measure network/decode throughput separately.

## Cost-adapter acceptance benchmark

`scripts/benchmark_streaming_cost.py` compares the same fixed segment through
a plain list and a pinned `StreamingMapWindow`, then separately reports the
end-to-end producer/worker/window path. On the local Python 3.12 environment,
100,000 synthetic rows with a 2,048-row window produced:

```text
fixed map-style:       2.87M samples/s
fixed stream window:   2.45M samples/s
fixed stream/map:      0.85
full stream/map:       0.12  (includes append, eviction, and one cost worker)
durable publish:       0.44M samples/s (one 100k-row batch)
durable warm lookup:   1.66M samples/s
durable lookup/map:    0.56
```

The fixed-window ratio is the adapter overhead gate: the bounded pseudo-map
surface is within 15% of direct indexed access. The lower full-stream ratio is
not a map-access regression; it includes asynchronous cost production and
per-chunk lifecycle work that a real producer overlaps with network/download
I/O. The benchmark keeps these figures separate so a network or decoder
result cannot be mistaken for the cost lookup result.

The durable cost path now uses the independent internal `DurableCostBackend`: finite
coverage remains owned by `CostManifest`, while streaming reuses its identity,
append-only JSONL, SQLite index, batch publication, and sticky-failure logic
without declaring a `LocalShardScope`. `VirtualDisk.open_cost_backend()` stores
that backend under the non-rotating metadata directory. Its checksummed A/B
header pointer recovers a torn commit from the newest valid generation, and an
explicit compaction rewrites the recovery logs from SQLite without changing
stable-ID results. The backend quota is measured against the entire metadata
slot, including other JSON metadata, so a failed append is rolled back without
dropping an existing sticky failure. Backend reopen and quota tests verified
stable-ID lookup after closing/reopening the virtual disk.

## Verification

- `tests/test_virtual_disk.py`: seven tests passed, including active-reader
  lease exclusion, quota rejection, async prefetch, and metadata reopen.
- HF streaming tests cover explicit opt-in, type validation, modulo native
  sharding, and per-spec cache forwarding.
- Emilia tests cover the unchanged map-style default and `.streaming()` view.
- `tests/test_streaming_cost.py`: streaming adapter and durable-backend tests
  passed, including batched append, priority/aging, explicit streaming demand,
  window pinning, expiry, durable ID-keyed cost reuse, reload history and
  runtime telemetry, A/B pointer recovery, quota rollback, and compaction.
- `tests/test_virtual_disk.py`: metadata-slot backend reopen, stable-ID lookup,
  and metadata quota accounting passed.
- Full regression: `2306 passed, 1 skipped` (plus 342 subtests).
