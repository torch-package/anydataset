# Three-slot virtual disk

`anydataset.virtual_disk.VirtualDisk` is a small
storage primitive for training sets whose full payloads do not fit on the
local/NAS volume. It deliberately does not pretend to be a filesystem or a
dataset source: the caller owns the network downloader, preprocessing, and
training reader.

The directory contains three logical slots:

```text
virtual-disk/
  slot-0/data/       # one of active or prefetch
  slot-1/data/       # the other data role
  slot-2/data/       # fixed metadata and costs; never rotated
  state.json         # atomic role/chunk descriptor
  state.lock         # cross-process state lock
```

By default each logical quota is 100 GiB. Quotas are enforced when a staged
tree is committed; directories are not preallocated, so tests and development
machines do not need 300 GiB free. A deployment that needs physical disk
reservation can provision the volume or filesystem quota separately.

## Producer/consumer flow

```python
from anydataset.virtual_disk import VirtualDisk

disk = VirtualDisk("/local/anydataset-ring")
disk.stage_chunk("revision-0001", download_and_prepare)
disk.rotate()                         # publish the first active chunk

with disk.acquire_active() as chunk:  # shared lease for training I/O
    train_from_directory(chunk.path)

# This can run while the active chunk is being consumed:
future = disk.prefetch_async("revision-0002", download_and_prepare)
future.result()
disk.rotate()                         # retries if readers are still active
```

`stage_chunk()` takes an exclusive lease on the prefetch slot, clears that
stale slot, rejects symlinks, checks the byte quota, and publishes the complete
tree as `prefetch`. `rotate()` takes an exclusive lease on the old active slot,
so it cannot invalidate a reader. If readers are still active it raises
`VirtualDiskBusyError`; the training coordinator should retry after the current
batch/epoch closes its `ActiveChunk`. The old slot is marked stale and reused
by the next staging operation.

The third slot is stable across rotations and process restarts. Small JSON
values can be stored with `put_metadata()`/`get_metadata()`. Reusable integer
costs have a SQLite sidecar and are stored with `put_cost()`/`get_cost()`; this
keeps cost metadata independent of payload rotation and avoids recalculating
costs for a chunk that returns to the ring. State and metadata updates are
serialized with the same lock and use atomic replacement where applicable.
For a training loop that performs many ID lookups, use `open_cost_reader()`
once per process; its read-only SQLite handle stays warm and also offers
bounded `get_many()` batch lookups.

`open_cost_backend(identity, namespace=...)` is the streaming cost path. It
stores an ID-keyed append-only `costs.jsonl`/`failures.jsonl` pair and a
rebuildable SQLite index below the fixed metadata slot. The backend's quota is
the whole metadata directory, so JSON metadata and cost indexes cannot
silently overrun the third slot. Its `header.a.json`/`header.b.json` records
are checksummed and committed by an atomic `header.pointer`; a torn pointer is
recovered from the newest valid generation. `compact()` is explicit metadata
maintenance: it rewrites the logs from the derived index and resets cursors
only after the replacement logs are durable. A backend identity mismatch,
finite `scope_digest`, or provisional `pos:`/`index:` ID is rejected.

The generic finite `ManifestCostSource.cost_for(index, row)` remains a
read-only whole-shard lookup and ignores scheduling priority. Priority is a
streaming demand concern: `StreamingCostAdapter.get()`/`wait_for()` and
`StreamingMapWindow.get()` accept `priority`, and the adapter applies aging so
old rows are not starved while a stream advances.

The primitive is intentionally explicit about lifecycle boundaries. It does
not infer chunk order from a dataset sampler, start a downloader implicitly,
or silently evict an active reader. A source adapter can use
`status().active_path` as its `Source.STORE` path, while the orchestration layer
decides when a chunk is complete and when to rotate.

Multiple training ranks may construct `VirtualDisk` handles for the same ring
concurrently. Initialization waits up to 30 seconds for the short-lived state
lock by default. `status()` and both short state snapshots used by
`acquire_active()` use the same bounded default so concurrent training readers
do not race on `state.lock`; stage/rotate/metadata mutations and slot leases
remain fail-fast. Passing `lock_wait_timeout=` explicitly applies the caller's
bound to initialization and every runtime operation.
