# Process-isolated cost planning

## Contract

All explicit-cost `LoadingPlan` loaders (metadata cost functions or application-owned indexed costs) perform sorting, candidate selection and batch packing
in a required CPU subprocess. There is no in-process planning switch or error
fallback. Unit-cost fixed batching remains local because it performs no
duration-dependent cost search.

The owning rank still refreshes the dataset, establishes index-group ownership,
performs DDP agreement/tail policy, and calls `plan_observer` for accepted
plans. That observer intentionally runs in the training rank; its PID is not
a way to identify where candidate selection ran.

Only bounded `(index, cost)` metadata crosses a private inherited socket.
Neither dataset/model objects, waveform payloads, mmap readers nor
process groups are pickled. A parent-side transport thread services metadata
reads; this is not a CPU sorting thread. Optional length-bucket joins keep their
existing bounded read-ahead thread, but their sorting has a separate CPU child.
Ordinary cost packing needs one child, bucket+packing needs two.

Custom sampler/index iterators must be CPU metadata-only and must not perform
collectives during iteration in the transport thread. Dataset refresh,
rank ownership setup and AnyDataset's planner collectives stay rank-owned.

The worker is exec'd by filename using the current Python interpreter, without
importing the training entry point, AnyDataset package, Torch or CUDA.
This runtime currently targets POSIX (Linux/macOS). It does not fork a Python
worker from the live training state. DataLoader waveform worker context remains
independent; use spawn/forkserver when other parent threads are already live.

## First batch and lifetime

- Construction checks metadata lengths but never iterates the full cost source.
- The first plan requires one `planning_window` (one record for singleton
  batches), or the necessary bounded bucket pool(s), not a full dataset sort.
- Two result queue slots overlap planning with training. Socket/worker buffers
  and an in-flight plan add a bounded transient; total metadata retention is
  proportional to the planning/bucket windows, not dataset size.
- A fast producer may already have read a subsequent window when the caller
  observes the first batch. It must not *wait* for that future window before
  delivering the first result. A blocked-future-window test covers this.
- Preserve sliding-window membership and original tie/fallback rules; this is
  not disjoint-window re-batching.
- A sampler reuses its child across clean epochs and locality groups. Close
  the iterator on early exit and `loader.close()` when retiring the loader.
  A cancelled/failed stream terminates and reaps its child; it never resumes
  a partially consumed worker stream.
- Built-in readers receive a cancellation event. Custom readers retain their
  timeout protocol and must implement bounded reads. Arbitrary Python callbacks
  cannot be forcibly interrupted in the transport thread; keep metadata reads and cost functions bounded. Loader teardown explicitly errors if such a
  reader does not exit within the deadline.
- Normal producer completion, process crash, malformed costs, dropped-oversize
  warnings, and reader errors propagate to the parent. DDP error agreement
  remains on the rank's planner group.
- Existing explicit `distributed_plan_sync="epoch"` still requests a complete
  epoch snapshot. Use the default `"window"` for low-latency live feeds; the
  model orchestrator must supply its separate planner group.

The dataset owns immutable metadata. The parent-side transport reads one
bounded column batch and evaluates the downstream `cost_fn` before sending
integers to the CPU planner. No independent cost producer or persistent cost
cache is involved. Missing facts fail explicitly without payload access.
See [metadata and cost functions](dataset_metadata_cost.md).

## Timing boundaries

First-batch latency includes cold worker exec and initial cost-window reads.
Warm-epoch timing reuses the process; it must be reported separately. Existing
bucket `sort` elapsed time now includes RPC/startup as well as sorting.
Background reader waits are no longer credited as synchronous candidate work;
the time blocked waiting for a plan is still part of DataLoader demand latency.
Queue readiness is not proof of GPU saturation or zero data wait.

Length-bucket demand/status counters now describe the metadata transport
consumer. Its blocked pool can overlap earlier ready plans; this is not a
training-loop stall. Audit events mark that scope as background. Only the
owning rank's DataLoader/plan demand wall time measures actual training wait.

Run `PYTHONPATH=src python scripts/benchmark_batch_planner.py` in the project
Python environment for a payload-free production-path probe. Import/setup time
before loader construction is excluded. The benchmark checks full coverage and
reports first-batch reads, cold/warm latency and samples/s. It does not measure
audio hours, effective codec tokens, GPU utilization or MFU; those belong to a
matched-data downstream training run.

`--consumer-ms` adds explicitly synthetic consumer pacing, and `--cost-read-ms`
injects a delay per metadata point read as a slow-source negative control.
Post-first demand is the wall time inside foreground `next()` calls, including
IPC and parent bookkeeping, not selector CPU time or a count of queue misses.
Elapsed time includes consumer sleeps. Ordered plan SHA, complete unique index
coverage, valid/padded cost totals and cost-read counts keep comparisons honest.
Both delay arguments must be finite and nonnegative. Setup imports remain out
of scope, and a delayed metadata source can still stall when prefetch runs out.

The selector visits larger-cost candidates first. The largest at-most-cap
records ending at a position provide an upper bound for every earlier range.
Once that bound is strictly below an existing padding-valid winner, searching
earlier positions cannot change the result. Equal-cost bounds are not pruned:
padding, arrival and position tie breaks remain identical. No pruning is done
without a threshold-valid winner, so the fallback policy is unchanged. This
reduces work on heterogeneous windows without changing the window, batch cap,
budget, selected indexes or order; it is not a better worst-case complexity
claim for equal-cost or fallback-heavy inputs.

## Local acceptance (2026-09-16)

macOS 26.6.2 arm64, Python 3.12.13, 8,192 rows, padded-max budget 10,688,
cap 64, window 512, ratio 0.2. A read-only comparison against
`7f33a8b:src/anydataset/dataset/batching.py` used costs
`random.Random(i).randint(1, 167)` and verified the exact ordered index tuple
of all 290 batches (690,073 effective cost units) in every cell:

| Implementation | First batch | Complete pass |
| --- | ---: | ---: |
| Original in-process | 2.286 ms | 526.579 ms |
| Optimized pure selector, test-only | 1.669 ms | 314.690 ms |
| Required process, cold | 34.843 ms | 333.326 ms |
| Same process, warm | 1.876 ms | 299.593 ms |

The selector removes repeated integer validation from padding comparisons;
record/config bounds remain at ingress. This single CPU trial is diagnostic,
not a training throughput claim. Exec has a real cold cost (~33 ms here), so
creating a fresh loader/process per batch is inappropriate.

The committed production benchmark uses a different deterministic cost pattern
(`1 + i * 73 % 167`, 276 batches): cold first batch 28.053 ms, warm first
batches 2.776/2.410 ms; passes 312.117/286.205/287.252 ms. Cost reads at the
first observed yield were 512/1,024/1,024, all bounded; constructor reads were
zero.

Planner/public-API/manifest/store focused tests: 413 passed. Two-rank Gloo tests: 34 passed using
`GLOO_SOCKET_IFNAME=lo0` outside the filesystem/network sandbox. The initial
sandbox attempt failed in Gloo loopback initialization, before any planner code.
Target-GPU training throughput and remaining I/O overhead require downstream
validation; this document does not claim a solved GPU idle-wave problem.
