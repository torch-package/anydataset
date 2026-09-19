# Reusable reader sessions

`anydataset.dataset.reader_session.ReaderSession` is an opt-in CPU reader pool
for successive leased map-style resources. It reuses spawn processes, **not**
open datasets. Existing `LoadingPlan` batch/cost planning is unchanged and the
ordinary `build()` path remains the default.

```python
from functools import partial
from anydataset import AnyDataset
from anydataset.dataset.loading import LoadingPlan
from anydataset.dataset.reader_session import ReaderSession

with ReaderSession(workers=2, prefetch=2, timeout=60) as session:
    # Acquire the external storage lease before opening these resources.
    dataset = AnyDataset.from_store(store_path)
    loader = (
        LoadingPlan.create(dataset, preset="cost_aware")
        .costs(cost_reader, max_batch_memory=3_840_000)
        .batching(cost_aggregation="padded_max", max_batch_samples=16)
        .runtime(num_workers=0, collate_fn=collate, pin_memory=True)
        .build(session=session, reader_factory=partial(AnyDataset.from_store, store_path))
    )
    try:
        for batch in loader:
            train_and_acknowledge(batch)
    finally:
        loader.close()  # Stops planning, drains prefetch, confirms all readers closed.
        dataset.close()
        cost_reader.close()
    # Only after successful close may the caller release its storage lease.
    # Acquire another resource and build another loader using the SAME session.
```

`reader_factory` must be a pickleable top-level callable describing the same
resource/order as the planner dataset. It must reopen a CPU reader with `len`,
`__getitem__` and `close`; native `__getitems__` is preferred when implemented.
Do not capture an open dataset, mmap, generator, or storage lease. Worker row
counts are checked against the planner; callers still own full identity/lease
validation. Only one iterator may be attached at a time; the session is
single-caller, not thread-safe.

`workers` and `prefetch` belong to the session; LoadingPlan runtime `num_workers`
must be zero, and only `num_workers`, `collate_fn`, `generator`, `pin_memory` and
`audit_name` are accepted. Unsupported DataLoader kwargs fail before spawn,
rather than being silently ignored. `build(session=..., reader_factory=...)`
returns `ReaderLoader`, an iterable, **not** a PyTorch DataLoader subclass.
It exposes `set_epoch`, `generator`, `audit_name`, and mandatory `close`.

The first iteration lazily spawns workers and attaches readers. Each generation
reseeds Python/NumPy/Torch per worker. Native batch reads and collation run in
workers with one Torch CPU thread. At most `workers * prefetch` batches are
submitted/retained by the pool, plus whatever the consumer retains; responses
are delivered in planner order even if completion is out of order. Planning is
not scanned to completion before the first batch. Tensor transfer uses Torch
CPU shared-memory reduction over multiprocessing connections, with one bounded
transport thread per worker; no full waveform pickle-copy fallback is used.

Natural exhaustion does **not** detach: trainers can prefetch their final batch
before acknowledging it. Explicit iterator/loader `close()` cancels remaining
metadata iteration, drains submitted reads, and waits for every generation's
reader-close acknowledgement. Processes survive successful detach. Session
`close()` also terminates/reaps the processes. A request failure poisons the
session and terminates all its workers; no retry, sample skipping, or transparent
replacement worker is introduced. Failure to confirm termination continues to
raise even on repeated close; callers must retain their storage lease.

## Limits and measurement

- This is not a PyTorch worker-info context: callbacks using `get_worker_info`
  for sharding/initialization are unsupported. The batch sampler owns indexing.
  DDP/fencing integration has not been validated; no distributed correctness claim.
- CUDA pinning reuses Torch's pinning traversal in the consuming thread. It is
  not a background pin-memory thread. Custom batch objects still need their own
  `pin_memory()` method, just as for a DataLoader. CUDA tensors are not supported
  worker outputs; GPU throughput and pinning overhead need target-device tests.
- Factories, storage opening, IPC, drains and first-spawn/import latency remain
  real costs. Reuse only removes repeated process startup at subsequent chunks.
- Existing planner audit is retained. `reader_request_start/done` records
  command, generation, worker PID and transport duration; `worker_init` records
  each process initialization. These are not the ordinary DataLoader
  iterator/batch-fetch events. Transport duration excludes time queued behind
  a previous request; it is not end-to-end data wait or pure disk latency.
- CPU tests cover cost/padding-plan parity, bounded prefetch, PID reuse, native
  batch reads, explicit file close, early stop, open/read/close/timeout/worker
  death failures and failed termination confirmation. The AnyCodec consumer
  also tests real canonical-store rolling and exact CPU checkpoint recovery.
  No GPU throughput, shared-NFS crash safety or long-run validation is claimed.

Local final targeted regression (session, existing LoadingPlan and AnyCodec
session/resume/lease-failure tests): 34 passed, 253 deselected. The preceding
complete related upstream/downstream suite passed 84 tests with 2 CUDA skips;
the last metadata-cancellation strengthening is covered by the targeted rerun.
Lint/type checks pass. Target-device benchmarks remain a promotion gate.
