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

The finite `ManifestCostSource.get(index)` remains a
read-only whole-shard lookup and ignores scheduling priority. Priority is a
streaming demand concern: `StreamingCostAdapter.get()`/`wait_for()` and
`StreamingMapWindow.get()` accept `priority`, and the adapter applies aging so
old rows are not starved while a stream advances.

The primitive is intentionally explicit about lifecycle boundaries. It does
not infer chunk order from a dataset sampler, start a downloader implicitly,
or silently evict an active reader. A source adapter can use
`status().active_path` as its `Source.STORE` path, while the orchestration layer
decides when a chunk is complete and when to rotate.

## Explicit bounded reconstruction

`reconstruct()` is an offline operation for a fresh, unused replacement ring.
The caller supplies one chunk producer, its saved logical generation, a
lowercase SHA-256 identity and a validator. The validator runs before
publication; the payload quota is measured again after it returns. Regular
files and directories are fsynced, and any fsync error prevents the atomic
state update. A failed attempt keeps its payload for inspection and does not
publish an active chunk, so retry with a fresh ring.

This primitive treats the identity as opaque. The caller owns checkpoint,
recipe, feed and cursor validation and must stop or fence previous owners before
reconstruction. The replacement ring's leases do not fence another node or
establish a distributed owner. Filesystem and power-loss guarantees still
require testing on the deployment filesystem; this API does not atomically
couple model-checkpoint saving with ring rotation.

## Leased physical-source preparation

Use `staging()` when a producer also needs disposable raw-source and Arrow
caches. It is the same exclusive prefetch lease/state path used by
`stage_chunk()`, not a second ring or GC manager:

```python
from anydataset.presets import YODAS

with disk.staging("archive-000") as stage:
    source = stage.prepare(YODAS(
        archive="aa000/00000000",
        revision="52c5a1b9730a136bfd7c4513d4962c70d4e50530",
    ))
    # Consume canonical rows and write independent output below stage.path.
    # A workspace importer must join native member keys to its frozen metadata
    # and supply stable IDs to DatasetWriter; positional fallback IDs are not OK.
    produce_output(source, stage.path)
    stage.check_capacity()  # optional checkpoint during a long producer
disk.rotate()
```

`stage.prepare()` accepts a fresh map-style `AnyDataset`. It holds the
`dataset.prepared(cache_dir, max_bytes=...)` context until staging exits. Raw
input and Arrow/extraction caches stay in `stage.path/.sources/<spec-id>`.
Sources close in reverse order; then aggregate output **plus scratch** is
measured, scratch is removed, and only the remaining output is published under
the still-held lease. `peak_observed_bytes` is the maximum at those checkpoints,
**not** a continuously sampled or physical-allocation peak. Current accounting
uses apparent file sizes, like the rest of VirtualDisk.

Preparation, quota, body and close failures never publish ready state. A caught
preparation/quota error still poisons that scope. Close failures retain scratch
for the next leased retry instead of deleting files beneath a possibly open
reader. SIGKILL recovery uses the existing staging-state/prefetch-lease rule;
opening another disk handle cannot reclaim a live producer. Active-reader
protection is unchanged. Scoped datasets/rows cannot pickle, reopen after close,
or be used from a forked process; a forked context cannot abort its parent's
stage. Neither dataset handles, raw Arrow objects nor staged paths may escape
the producer lifetime. Producers remain responsible for durable output writes.

The source must opt into `ScopedDatasetSource.prepare_scoped`. Initial HF
support is deliberately narrow: the packaged `webdataset` builder over an
explicit nonempty file list, with exact-commit `hf://datasets/...@<sha>/...`
URLs or existing absolute local files. Glob patterns, arbitrary Hub builders,
other splits, `streaming=True`, `storage_options` and `download_config` overrides
are rejected before download. Ordinary unscoped preparation remains unchanged.

`Source.HF` optionally accepts `decode_audio=False` for top-level typed Audio
columns, using the HF feature schema rather than field-name guessing. The
default stays `True`. YODAS explicitly owns this option so its parser receives
embedded bytes before a decoder is constructed. It validates RIFF/PCM bounds;
only structurally proven empty PCM raises `anydataset.presets.yodas.EmptyAudio`
with archive/key/SHA-256/format evidence. This is not automatic filtering:
ordinary canonical reads still raise, and the producer must explicitly audit
the exception before excluding that member. Unknown formats/errors, truncated
data and path-only encoded members never become empty-member evidence.
Validated nonempty classic16-bit PCM is decoded
directly on little-endian hosts with exact float32 scaling; other formats and
hosts still use TorchCodec. Sample/canonical contracts are unchanged.

HF Hub files are read through `HfFileSystem`'s bounded HTTP byte reader into
scratch (1 MiB copy buffer), without the persistent Hub/XET download path.
Only local staged filenames go to the HF Arrow builder, with explicit local
Arrow/extraction cache directories. A source-owned row facade restores original
`__url__` metadata **after** building and drops Arrow references on close.
Archive URLs, parse functions and Spec identities are unchanged; operational
scratch paths do not become physical dataset identity. This is not HF dataset
streaming. Source cache routing does not mutate global environment variables;
ordinary Python/codec runtime initialization and diagnostic logs are separate
from the dataset payload-cache ownership contract.

Before downloading, declared compressed bytes must fit the remaining logical
budget. Copy size must match; available Hub LFS SHA-256 is verified. Download
logs include Spec, file index, bytes and digest. Cleanup logs include stage path
and observed bytes. There is **no persistent cross-slot raw cache**: revisiting
an archive redownloads it. This is an explicit disk/transfer tradeoff, not a
warm-download cache claim. Reuse the same prepared reader within one scope;
do not prepare the same Spec twice in that scope.

These controls close ownership and unbounded cross-archive cache accumulation,
not write-time disk reservation. Compressed size does not bound decompression;
one backend operation can exceed the logical budget before the next checkpoint.
Production deployment still needs measured headroom or an OS/filesystem quota
for a strict physical limit. No new workspace cache manager is required.

CPU/network canary (fresh output root; audit only, not a training store):

```bash
python scripts/experiment_scoped_yodas.py --root /scratch/fresh-yodas-probe \
  --archive aa000/00000000 \
  --revision 52c5a1b9730a136bfd7c4513d4962c70d4e50530 --rounds 2
```

Multiple training ranks may construct `VirtualDisk` handles for the same ring
concurrently. Initialization waits up to 30 seconds for the short-lived state
lock by default. `status()` and both short state snapshots used by
`acquire_active()` use the same bounded default so concurrent training readers
do not race on `state.lock`; stage/rotate/metadata mutations and slot leases
remain fail-fast. Passing `lock_wait_timeout=` explicitly applies the caller's
bound to initialization and every runtime operation.
