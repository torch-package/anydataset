# Reused staging publication results

Date: 2026-08-13

## Environment

- Local MacBook Air, Apple M5 (10 cores), 24 GiB memory, macOS 26.6.1.
- Repository and temporary benchmark outputs were on the local data volume.
- Python 3.12.13, PyArrow 24.0.0, and Torch 2.12.0.
- Dataset shape: 512 samples in 64 immutable fragments, eight samples per
  fragment, two payload views per sample, and about 4 KiB per view.

This is a local small-fragment benchmark. It does not establish throughput for
network filesystems, object stores, spinning disks, or production-size payloads.

## Method

The benchmark creates one staging tree, finalizes it once, then reopens and
finalizes the same compatible tree twice into new output roots. Discovery and
commit are timed separately. The pre-change result was captured before changing
the merge and validation paths; optimized runs use the same parameters:

```bash
PYTHONPATH=src /Users/zhuyin/miniconda3/envs/py312/bin/python -c \
  'import json; from scripts.benchmark_hot_paths import bench_reused_staging_commit; print(json.dumps(bench_reused_staging_commit(samples=512, fragment_samples=8, payload_bytes=4096, reopens=2), ensure_ascii=True, sort_keys=True))'
```

The implementation changes the default manifest merge fan-in from 32 to 64,
scans only the shards present in each input store, and caches successful fragment
validation behind a durable fingerprint of the complete immutable file set. A
cache hit still checks device, inode, size, mtime, and ctime for every file.
Missing, changed, or corrupt cache data falls back to full validation.

Fragment publication copies payload shards and indexes instead of hardlinking
them. Creating a hardlink changes the source inode ctime and therefore invalidates
the staging fingerprint as a side effect of publication; copying keeps the
immutable staging tree unchanged across reopens. A range commit that selects only
part of a fragment repacks that fragment so the published shard cannot retain
payloads outside the final manifest.

## Measurements

The pre-change repeated runs remain the comparison baseline. Earlier optimized
captures used hardlink publication and are superseded: they measured an
implementation that could invalidate its own staging fingerprint and did not
enforce full-integrity output for a range ending inside a fragment. They are not
evidence for the final implementation.

| Capture | Run | Discovery | Commit | Discovery + commit | Commit change | End-to-end change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Final | cold | 0.110883 s | 0.369111 s | 0.479994 s | n/a | n/a |
| Before | reuse 1 | 0.019512 s | 0.358595 s | 0.378107 s | baseline | baseline |
| Final | reuse 1 | 0.087085 s | 0.272230 s | 0.359315 s | 24.1% faster | 5.0% faster |
| Before | reuse 2 | 0.019758 s | 0.357170 s | 0.376928 s | baseline | baseline |
| Final | reuse 2 | 0.087093 s | 0.271312 s | 0.358405 s | 24.0% faster | 4.9% faster |

The final repeated commit path is about 24% faster, but the complete reopen path
improves by only about 5%. The stricter full-file stat fingerprint raises repeated
discovery from about 20 ms to 87 ms, roughly 4.4x, and consumes most of the commit
saving. Cold discovery is 111 ms and the full cold finalize is 480 ms, so this is
not a cold-open optimization. The discovery regression is accepted here to keep
the cache tied to the complete immutable file set rather than silently reuse
changed or corrupt staging data.

## Progress and integrity

For every optimized finalize, structured progress reports exactly:

- `scan=64` and `validate=64`, one event per fragment;
- `merge-samples=512`, one unit per canonical sample row;
- `merge-views=1024`, one unit per canonical view row;
- `publish-payloads=1024`, one unit per published payload.

Intermediate merge runs use an indeterminate total because their work depends
on the number of merge levels. The terminal dashboard accepts that stage without
inventing a final total, while non-interactive callers receive the same named
progress events. Partial-range repacking preserves the same canonical count
semantics: only selected final sample rows, view rows, and payload publications
advance those stages.

Tests cover cache reuse after default copy publication, changed files, changed
fragment metadata, corrupt cache records, bounded merge fan-in, stage counts,
partial-range full-integrity output, and terminal dashboard handling of
indeterminate stages.

## Recommendation

Keep the default fan-in at 64 for the tested local-SSD workload with tens of
small fragments. It reduced repeated commit time without increasing asymptotic
memory or open-file growth, and 64 inputs remain a bounded descriptor set. Do
not copy that setting into a network-filesystem tuning claim without a benchmark
on that storage tier.

Treat the improvement as a merge/publication result: repeated commit is
24.0%-24.1% faster, while measured end-to-end reopen/finalize improvement is only
4.9%-5.0%. Correctness takes priority over retaining hardlink publication or the
invalidated earlier benchmark. Further end-to-end work would need to reduce the
cost of the complete stat fingerprint without weakening mutation and corruption
detection; this result does not justify skipping those checks.

## Verification

- Focused store-writer suite: 60 tests and 27 subtests passed.
- Ruff passed for the changed source and tests.
- BasedPyright completed with zero errors, warnings, or notes.
