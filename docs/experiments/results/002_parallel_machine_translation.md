# Parallel machine translation results

Date: 2026-08-10

## Environment

- Host: Fudan `145`, two NVIDIA GeForce RTX 4090 D devices, `cuda:0` and
  `cuda:5`, both starting at 15 MiB used.
- Runtime: shared `py312-cu129`, Torch 2.9.0+cu129, Transformers 4.57.3.
- AnyDataset: implementation `50e1a7f`, benchmark `7496dda`, token profiler
  `854778d` on `main`.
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

Batch 256 is the highest provider output-token throughput point tested. Its
branches stored 2,296 and 2,571 generated tokens, or 8.97 and 10.04 tokens per
row. Together they processed 31,972 unpadded prompt tokens (34,304 after batch
padding) and 4,867 generated-text tokens. Dividing padded prompt plus generated
tokens by controller time gives 1,649 token-equivalents/s, but this diagnostic
must not be treated as equivalent to autoregressive output tokens/s.

Device utilization peaked at 80-87%; lifecycle means are intentionally low
because model loading dominates these bounded runs. Batch 256 reached about
5,015 MiB of total device memory and 3.83 GiB in the Torch allocator.

The one-writer batch-256 run reported 0.70-0.81 seconds of writer backpressure.
Two writers reduced that counter to 0.47-0.62 seconds, but removing provider
load from branch wall time left 3.50-3.69 seconds with one writer and 3.52-3.58
seconds with two. The difference is not material, so the extra writer is not a
supported throughput improvement.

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

## Recommendation

For this model and 24 GiB device class, start production with `batch_size=256`,
`fragment_samples=16`, `write_workers=1`, and a large `max_new_samples` bound so
one model load is amortized over substantial work. This setting delivered the
highest measured generated-text token throughput, not merely the highest row
rate. Batch 128 is the lower-memory alternative when a smaller provider call
and lower transient memory are more important than maximum service throughput.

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
```

The remote focused suite passed before the benchmark: 18 tests covering machine
translation, translation providers, and performance telemetry.
