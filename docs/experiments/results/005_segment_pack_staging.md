# Segment pack staging recovery (2026-09-19)

Implemented automatic recovery for `pack_materialization_segments()` with the
same immutable source/base snapshot, output, policy and explicit permissions.
The request selects a deterministic staging directory; durable group receipts
allow payload work to be skipped after validation. The published catalog and
incremental `pack-state.json` formats are unchanged. The separate staging and
receipt schema is version 1.

## Correctness checks

- Recover after exceptions and a child process calling `os._exit(73)`, retaining
  the inode of a completed group's Parquet manifest.
- Check both `reuse` and `repack`, sample IDs, text payload contents, copied base
  prefixes and interrupted prefix copies.
- Rebuild a group whose output exists but whose checkpoint was not written;
  remove only that group's abandoned temporary directory.
- Recover after header interruption, after all groups but before final catalog
  write, and immediately before root publication.
- Reject malformed headers/receipts and missing or modified checkpointed files.
- Preserve other staging when source catalog, policy or permissions change;
  never adopt a legacy random `.tmp` root.
- Serialize different sources targeting the same output. Source producer locks
  remain released during ordinary payload work, as covered by existing tests.

Tests run against an archive of `f8bd7bc` with only the new pack implementation
and pack tests overlaid, so unrelated working-tree changes cannot mask failures:

Result: **107 passed, 36 subtests passed**. Ruff and the focused pack type check
passed on that clean tree; the development working tree's complete basedpyright
run also reported zero errors and warnings.

```sh
PYTHONPATH=src python -X faulthandler -m pytest \
  tests/test_materialization_pack.py tests/test_atomic.py \
  tests/test_store_maintenance.py tests/test_write_permissions_io.py -q
python -m basedpyright --pythonpath "$(python -c 'import sys; print(sys.executable)')"
```

## Local CPU / filesystem measurement

Platform: macOS 26.6.2, arm64, Python 3.12.13, local temporary filesystem,
single packing process. Input: 256 immutable one-row text segment stores,
4,096 bytes per sample, `payload_mode="repack"`, default shard limits. No GPU
or NFS was used. Each timing below is one observation, not a statistical claim.

The control replaced `_checkpoint_segment(output, entry, write)` with
`write(output / entry.store_path)`, preserving the same payload merge and
publication path while omitting checkpoint scans/fsync/receipts. Recovery
timing starts after all group receipts exist and final catalog publication was
interrupted; a patched `commit_store_slices` raises if any payload rewrite is
attempted. All recovery runs completed without invoking that function.

| group_size | Control, seconds | Checkpointed, seconds | Completed-group restart, seconds |
| --- | ---: | ---: | ---: |
| 8 | 0.405 | 0.417 | 0.089 |
| 16 | 0.341 | 0.369 | 0.077 |
| 32 | 0.308 | 0.321 | 0.074 |

For this tiny-segment local workload, `group_size=32` was the fastest tested
option (about 797 samples/s with checkpointing). It is the recommendation for
this measured case. It is not a recommendation to increase production group
sizes blindly: larger source segments change fan-in, memory and restart cost.
Keep the default 8 until representative target-filesystem measurements justify
another value. The observed checkpoint cost was about 3–8%; restarting from
completed groups took about one quarter of a fresh pack, including source
metadata validation and publication.

The measurement used `_write_store` from `tests/test_materialization_pack.py`
to build one-row stores with stable sample IDs and `"text" * 1024` payloads,
then `write_catalog(..., sealed=True)`. For each group size, it packed fresh
output paths once with the control, once with checkpoints, and once with
`write_catalog` raising `InterruptedError`; the interrupted path was rerun
with payload commits prohibited. Set `ANYDATASET_HOME` to a disposable writable
directory when reproducing outside pytest.

An initial `group_size=128` control failed with duplicate payload key
`000000000000.txt` in the existing multi-level merge. It failed before enabling
checkpointing. The subsequent fix and validation are recorded below.

## Follow-up: duplicate payload keys in multi-level repack

Intermediate merges apply sample-index offsets while retaining input tar
members and their original local keys. Their output slices carry zero offsets.
The final repack previously used nonzero offsets as its condition for key
canonicalization, so it incorrectly retained colliding local keys after a
multi-level merge. Repacked keys now always use the final output sample index,
retaining the original encoding suffix. Reuse mode continues to namespace
shards without renaming their contents.

Before the fix, both the forced two-level merge (5 sources, fan-in 2) and the
production fan-in case (256 sources, group size 128, fan-in 64) failed with the
same duplicate key. After the fix, their payloads and stable sample IDs read
back correctly. The 128-sample output manifests, including keys, also match a
single-pass merge of the same input. Existing incremental fragment, store
writer, canonical store, maintenance and online materialization tests cover
the shared repack path.

The six relevant test modules passed on a clean `f8bd7bc` archive with only
the pack/checkpoint changes, commit key fix and pack tests overlaid:
**205 tests and 67 subtests passed**. Four worker/provider tests required
loopback access and passed outside the restricted sandbox. Ruff, formatting,
the focused commit type check and `git diff --check` also passed.

A repeat of the same local measurement with the fix completed at group size
128 for both control and checkpointed packing, as well as restart without
payload writes:

| group_size | Control, seconds | Checkpointed, seconds | Completed-group restart, seconds |
| --- | ---: | ---: | ---: |
| 8 | 0.478 | 0.480 | 0.114 |
| 32 | 0.389 | 0.403 | 0.093 |
| 128 | 0.536 | 0.543 | 0.079 |

Group size 32 remains the fastest tested fresh-pack setting for this tiny
local workload. Group size 128 is now correct but adds intermediate merge
work; its smaller number of completed groups reduces restart overhead. These
single-run timings do not establish NFS performance.

## Limits

No production NFS test or remote deployment was performed. Verify NFS locking,
visibility, durability and throughput on the target mount before relying on
these local timings. Receipts validate file metadata, not full byte checksums;
the existing immutable segment contract still applies. If the catalog grows
between runs, a different staging identity is selected. Old UUID staging with
no checkpoint header is intentionally not recovered by this change.
