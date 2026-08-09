# Parallel machine translation validation

Date: 2026-08-10

## Goal

Validate that two language branches can materialize concurrently on separate
GPUs while a third process reads every committed fragment through live branch
views. Measure model, writer, controller, reader, and CUDA boundaries separately.

## Plan

- Run pinned Qwen3-0.6B Chinese-to-English and English-to-Chinese branches on
  two idle RTX 4090 D devices on Fudan `145`.
- Sweep provider batch sizes 32, 64, 128, and 256 with 16-sample fragments.
- Compare one and two writer threads at batch 256.
- Start an independent CPU reader process before production, read both branch
  views concurrently, validate generated language metadata, and reopen the
  final flat collection.

## Acceptance

- Both branches complete without sharing a producer lock or serializing model
  execution.
- The live reader observes committed prefixes before producer exit and reads
  every expected sample without an identity or schema error.
- Fixed collection order, sample IDs, and final counts are stable.
- The result records a throughput-oriented parameter recommendation and its
  first-fragment latency and memory tradeoff.
