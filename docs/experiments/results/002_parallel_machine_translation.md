# Parallel machine translation results

Date: 2026-08-10

## Environment

- Host: Fudan `145`, two NVIDIA GeForce RTX 4090 D devices, `cuda:0` and
  `cuda:5`, both starting at 15 MiB used.
- Runtime: shared `py312-cu129`, Torch 2.9.0+cu129, Transformers 4.57.3.
- AnyDataset: implementation `50e1a7f`, benchmark and token profiler through
  `17fb3b9` on `main`.
- Backend: `Qwen/Qwen3-0.6B` at revision
  `c1899de289a04d12100db370d81485cdf75e47ca`, bfloat16, deterministic decode,
  `max_new_tokens=32`, local shared cache only.
- Input: deterministic in-memory Chinese/English pairs. Each source row is
  projected into `zh-en` and `en-zh`; this isolates translation, fragment I/O,
  and reading from Hugging Face source preparation.

The first batch-32 run had a cold shared-file load. Later loads were warm but
still varied from 11.7 to 15.0 seconds. End-to-end rates from these short runs
therefore measure the complete process lifecycle but are not directly
comparable as steady-state model rates.

Token counts come from the actual materialized translations re-encoded by the
pinned Qwen tokenizer. Prompt counts reconstruct the same chat template and
provider batch boundaries; both unpadded and physically padded prompt totals
are retained in each raw report. Generated-text tokens exclude the prompt and
special tokens removed from the stored translation.

## Results

All runs used 16-row fragments. Provider output throughput excludes model load;
controller output throughput includes spawn, model load, generation, fragment
commits, and teardown. Ranges list `en-zh` and `zh-en` branch values.

| Batch | Rows / branch | Writers | Generated tokens | Output tokens/s / GPU | Aggregate provider output tokens/s | Controller output tokens/s | Torch peak / GPU |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 128 | 1 | 2,302 | 284-322 | 606 | 48.1 | 1.46 GiB |
| 64 | 128 | 1 | 2,395 | 580-622 | 1,202 | 104.6 | 1.79 GiB |
| 128 | 128 | 1 | 2,304 | 795-806 | 1,601 | 118.9 | 2.49 GiB |
| 256 | 256 | 1 | 4,867 | 1,473-1,590 | 3,063 | 204.9 | 3.83 GiB |
| 256 | 256 | 2 | 4,867 | 1,449-1,454 | 2,903 | 234.1 | 3.83 GiB |
| 512 | 512 | 1 | 9,376 | 1,880-2,146 | 4,026 | 347.0 | 6.55 GiB |
| 1024 | 1024 | 1 | 18,978 | 2,099-2,360 | 4,459 | 547.1 | 12.20 GiB |

Batch 1024 is the highest provider output-token throughput point tested. Its
branches stored 8,556 and 10,422 generated tokens, or 8.36 and 10.18 tokens per
row. Together they processed 128,596 unpadded prompt tokens (139,264 after batch
padding) and 18,978 generated-text tokens. It completed both provider calls at
their requested effective batch of 1024 with no OOM or split. Dividing padded
prompt plus generated tokens by controller time gives 4,561 token-equivalents/s,
but this diagnostic must not be treated as equivalent to autoregressive output
tokens/s.

Provider output throughput increased 31.4% from batch 256 to 512, then only
10.8% from batch 512 to 1024. The latter step doubled the row count while total
device memory rose from 8,909 to 15,695 MiB per GPU and the peak Torch allocation
rose from 6.55 to 12.20 GiB. Batch 1024 therefore has ample measured headroom on
an otherwise idle 24 GiB device, but the marginal throughput gain is already
flattening.

Device utilization reached 100% at batch 1024; lifecycle means are intentionally
low because model loading and post-generation writes dominate these bounded
runs.

The one-writer batch-256 run reported 0.70-0.81 seconds of writer backpressure.
Two writers reduced that counter to 0.47-0.62 seconds, but removing provider
load from branch wall time left 3.50-3.69 seconds with one writer and 3.52-3.58
seconds with two. The difference is not material, so the extra writer is not a
supported throughput improvement. At batch 512, commit time was 4.29-4.51
seconds and writer backpressure was 1.76-1.82 seconds. At batch 1024 these grew
to 10.58-10.66 and 4.42-4.55 seconds, respectively, while model generation took
only 4.08-4.42 seconds. Larger model batches can still improve provider
throughput, but storage publication now dominates the post-load branch time.

## Concurrency

On the cold batch-32 run, branch lifetimes were 42.62 and 42.79 seconds while
the complete two-branch controller took 47.90 seconds. Serial execution would
have taken at least their 85.41-second sum, so observed lifecycle speedup was
1.78x despite about five seconds of parent spawn and teardown overhead. Both
providers loaded for about 38.2 seconds concurrently and neither branch
reported queue blocking or an OOM.

The third process opened both branch live views before production. It read all
rows while the producers were active, verified non-empty generated text and
target language metadata, and ended with both views sealed. With one writer,
the catalogs contained exactly eight 16-sample entries per branch for 128-row
runs and sixteen entries per branch for the 256-row run. With two writers,
out-of-order writer completions safely coalesced dense advances into 12 and 14
entries; both still covered all 256 rows.

At batch 256 the live reader saw its first row at 19.68-19.78 seconds and
finished both 256-row branches at 21.41-21.65 seconds. Committed-row median
latency was 1.13-1.17 ms and p95 was about 80 ms, including waits at fragment
boundaries. The sealed flat collection then opened in 0.15 seconds, contained
all 512 qualified rows in catalog order, and scanned 13,287 stored source plus
generated-text tokens in 0.47 seconds (about 28,228 text tokens/s).

At batch 1024, the live reader saw its first rows at 20.63-20.99 seconds and
read all 1,024 rows per branch while production was active. Median committed-row
latency was 1.63-1.65 ms and p95 was 130 ms. The reader observed complete
coverage before the producer sealed the branches, so its per-branch `sealed`
snapshot remained false; the subsequent fixed collection opened sealed in 0.82
seconds, contained all 2,048 rows, and scanned them in 3.11 seconds.

## Recommendation

For this exact short-text workload and an otherwise idle 24 GiB device, use
`batch_size=1024`, `fragment_samples=16`, `write_workers=1`, and a large
`max_new_samples` bound when maximum model-service throughput is the priority.
This is the highest measured generated-text token throughput point, completed
without OOM splitting, and retained about 8.7 GiB between the measured device
peak and physical capacity.

Use batch 512 as the conservative starting point for variable-length real
corpora until token-cost batching is in place. It gives 90.3% of the batch-1024
provider throughput with substantially lower transient memory and smaller
publication bursts. The observed output is only about 8-10 tokens per row, so a
fixed row count is not a sufficient production safety limit for WMT19-length
tails. Enforce the provider's token-based `max_batch_memory` ceiling and treat
row batch size only as a secondary cap.

A fragment cannot become visible until the provider call containing it returns.
`fragment_samples=16` bounds durable publication and live-read increments, but
it does not split a model batch. Real WMT19 text lengths and larger generation
limits need their own cost-aware batch ceiling before adopting these exact
numbers as a workspace default.

## Artifacts

Reports and materialized outputs are retained under:

```text
/mnt/pami202/zhuyin/debug/anydataset-machine-translation-20260810-7496dda/
/mnt/pami202/zhuyin/debug/anydataset-machine-translation-20260810-7496dda-b64/
/mnt/pami202/zhuyin/debug/anydataset-machine-translation-20260810-7496dda-b128/
/mnt/pami202/zhuyin/debug/anydataset-machine-translation-20260810-7496dda-b256/
/mnt/pami202/zhuyin/debug/anydataset-machine-translation-20260810-7496dda-b256-w2/
/mnt/pami202/zhuyin/debug/anydataset-machine-translation-20260810-17fb3b9-b512/
/mnt/pami202/zhuyin/debug/anydataset-machine-translation-20260810-17fb3b9-b1024/
```

The remote focused suite passed before the benchmark: 18 tests covering machine
translation, translation providers, and performance telemetry.
