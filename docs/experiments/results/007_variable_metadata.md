# Variable metadata and post-hoc field publication

Date: 2026-09-21. Local macOS arm64, Python 3.12.13.

## Implemented contract

`Field` accepts UTF-8 leaves and variable list dimensions (`None`). A translation
hotword-pair list is `dtype="utf8", shape=(None, 2)`; a variable list of integer
IDs uses `shape=(None,)`. Fixed numeric arrays retain the existing direct mmap
layout. Returned variable batches are owned object arrays of immutable nested
tuples/strings; Python objects are never persisted as pickle or pointer arrays.
Empty lists and missing rows are distinct. Nullability applies to whole rows.

Variable blocks/catalogs use explicit schema version 2; fixed numeric version 1
files remain unchanged. Each row slot contains a chunk/row reference. One
immutable Arrow IPC chunk per write holds all that write's variable columns,
with list/string offsets and value/UTF-8 buffers. Byte allocations never resize
existing mappings. Durable chunks precede publication of the committed row
prefix. Recovery can abandon private chunks and fork a pinned catalog without
changing bytes visible to previous readers.

`MetadataBinding` publishes additional fields independently of source payloads.
It requires explicit input/metadata revisions and stable source sample IDs;
`produce` and background `start` process bounded windows. Readers join inherited
and new fields over the published prefix, with fixed `open` or explicit-refresh
`open_live`. Extensions stack without rewriting source files. Identity/order
changes and field overwrites fail explicitly. State reports committed count,
sealed state and actual writer-lock occupancy.

Opening/resuming an extension validates the published sample-ID prefix in
512-row batches. This is bounded-memory but linear-time work, not a constant-
time open claim. The source must remain available for delegated payload reads.
An explicit standalone materialization can export inherited facts independently.
Changing source contents under stable IDs or changing a vocabulary/matcher needs
new version identities; IDs alone are not payload-content fingerprints.

## Validation

- Metadata integration initially passed **90 tests**, including parallel
  capture, manifest-ordinal merge, parent inheritance, immutable snapshots,
  dtype/shape errors and payload preservation.
- The full repository run had **2350 passed, 1 skipped, 345 subtests passed**;
  its sole failure was the explicit public-API allowlist missing the three new
  metadata facade types. The allowlist was updated and the focused API/new
  metadata/cost suite then passed **52 tests**.
- Final metadata/store/public-API regression: **128 passed**. This includes
  small numeric dtypes, overflow/type rejection, and all existing metadata tests.
- Follow-up tests cover hard process exit before publication, source-free status
  after the writer dies, resume from the durable prefix, joint payload/metadata
  segment publication, explicit version rejection, nullable validity, and
  repeated extraction callbacks reusing mutable lists.
- Numeric-only metadata gathers and cost formulas are tested with Arrow mmap
  opening replaced by a failing stub. They do not decode unrelated hotword data.
  Cost formulas can still explicitly access a variable field through their
  mapping; repeated access is cached within the batch.
- Ruff, BasedPyright and the unchanged type-completeness ratchet pass. At final
  measurement: **3040/3345 known (90.88%), 38 ambiguous, 267 unknown**.

## Reproducible local benchmark

```bash
PYTHONPATH=src python scripts/benchmark_metadata_block.py \
  --variable --samples 8192 --reads 2048 --batch-sizes 1 64 512
```

Synthetic rows contain one int64 value and zero to four Chinese/English hotword
pairs. Block capacity is 1024; publication batches contain 512 rows. All random
read results are checked against generated inputs. Files are freshly written,
OS cache is warm, and no payload I/O or model inference is timed.

Write including metadata durability: **0.245 s**, total storage **606,560 bytes**.

| Requested field | Read batch | First pass ms | Warm pass ms |
| --- | ---: | ---: | ---: |
| Numeric length | 1 | 158.282 | 97.315 |
| Numeric length | 64 | 18.995 | 18.901 |
| Numeric length | 512 | 2.537 | 2.348 |
| Hotword pairs | 1 | 263.870 | 261.942 |
| Hotword pairs | 64 | 57.575 | 57.089 |
| Hotword pairs | 512 | 14.697 | 14.795 |

For this measured local CPU workload, use 512-row gathers when practical and
request only the columns needed. Variable decoding has allocation/UTF-8 costs;
scalar access remains indexed but pays more per call. These results do not
establish production multilingual distributions, network-filesystem durability,
large-scale extension-open latency or training throughput. Those remain in the
experiment TODO. Old generations and unreferenced chunks remain conservatively
retained; garbage collection is not part of this change.
