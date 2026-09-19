# Pending Validation

## Segment pack staging on NFS

- Validate process-kill recovery, checkpoint visibility and destination locking
  on the production NFS mount after deploying resumable segment packing. Local
  macOS tests cover hard process exit and publication interruptions; they do
  not establish NFS crash-durability or throughput. Keep the source snapshot
  fixed and verify completed groups are reused without payload writes.

## Store-backed packed-budget process crash

- Reproduce the reported 2026-09-19 hard crash using its exact checkout,
  command, and skip/stack evidence. The currently available downstream tests
  pass after explicitly producing costs, both with and without planner lock
  cancellation; the native crash remains unconfirmed.
- See [planner shutdown validation](../planner_shutdown.md) for the verified
  close fix and the completed comparison.

## Versioned physical Parquet shards for distributed reads

- **Status:** design and benchmark pending.
- **Constraint:** preserve dense global modulo `sample_index` semantics within the
  physical dataset and stable `sample_id` lineage across one-to-one stages;
  filter, resume, and ordering behavior must remain unchanged.
- **Candidate design:** introduce a schema-versioned physical Parquet shard layout
  with an explicit global-index mapping, so ranks can decode disjoint row groups
  instead of redundantly decoding the same row group.
- **Design requirements:** define the index mapping, schema version, and an
  explicit migration path; do not add silent compatibility for an incompatible
  physical format.
- **Ready gate:** run a representative multi-rank benchmark that measures row-group
  decode count, I/O, CPU cost, and end-to-end throughput, and confirms repeated
  row-group decoding is a material bottleneck before implementing the redesign.
- **Acceptance:** reduce aggregate decode work or improve end-to-end throughput
  while preserving exact sample ownership and the existing filter/resume/index
  semantics.

## Arrow-backed canonical payload shards

- **Status:** benchmark and format design pending; do not implement yet.
- **Current contract:** canonical sample/view manifests are Parquet and
  heterogeneous payloads are tar shards. Online filter decision fragments may
  use Arrow IPC, but they are control-plane records rather than sample payloads.
- **Candidate design:** evaluate a versioned Arrow IPC payload layout for
  waveform, token, and structured tensor views without changing stable
  `sample_id` lineage or dense store-local `sample_index` semantics.
- **Ready gate:** benchmark representative Common Voice and two-waveform S2ST/TTS
  stores for scalar random access, reordered `__getitems__`, sequential scan,
  multi-rank reads, open-file pressure, storage size, write/finalize cost, and
  memory use. Compare against the existing Parquet-manifest/tar-payload store
  with offset sidecars.
- **Acceptance:** adopt Arrow payloads only if the benchmark shows a material
  end-to-end benefit without weakening payload type coverage, integrity checks,
  resumable publication, or explicit schema migration. Otherwise retain tar.
