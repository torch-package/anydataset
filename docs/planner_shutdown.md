# Planner shutdown and store lock cancellation

> Historical record: cost producer/manifest/reader APIs described below have
> been removed. See [dataset metadata and cost functions](dataset_metadata_cost.md)
> for the current contract and migration.

## Root fix: suspended manifest iterators (2026-09-19)

`SampleManifestSequence.__iter__` held its reentrant lock across `yield`.
`iter_sequential_payload_groups` retained that iterator while yielding index
groups through `StoreDataset._shuffle` to the batch sampler. The rank thread
could then wait for a planner response while the transport thread waited for
the sample lock to resolve costs. Closing on timeout could cancel the read
after `7395c1b`, but ordinary iteration could still deadlock on that revision.

The iterator must materialize each bounded row-group tuple under the lock and
yield its entries after releasing the lock. `StoreViews.for_ref` has the same
ownership issue and now resolves its view tuple under the lock before yielding
outside it. Neither change depends on exhausting or closing downstream
generators to make another reader progress.

These fixes were present in the development working tree but omitted from
`7395c1b`. They are published in the follow-up with regressions covering a
suspended sample iterator, sequential payload groups, view iteration, and an
actual store-backed planner reading a fully produced cost manifest.

On the clean `d069645` baseline, the three suspended-iterator subtests failed
and the store-backed planner timed out. With the root fix applied, all 126
store/planner tests and 7 subtests passed, including both multi-worker store
tests with loopback access. Ruff and the manifest index type check passed.

## Verified fix (2026-09-19)

Closing a partially consumed planner iterator could leave its transport thread
inside `CostReader.wait_for()` resolving a sample ID. The store reader, sample
manifest index, or Parquet handle cache lock could be held by the closing
thread. The reader had not yet reached its cancellation check, so `close()`
waited out the planner timeout and raised `batch planner cost reader did not
stop`.

The planner now scopes metadata reads with its cancellation event. Store lock
acquisition inside that scope polls the event every 50 ms and unwinds on
cancellation. Reads outside that scope retain ordinary blocking lock semantics.
The transport still owns source cleanup, and shutdown still joins the transport
before declaring success. It never abandons a live reader or interrupts a native
Arrow/SQLite call while it owns a handle. Arbitrary user callbacks and native
calls already in progress must still finish; this is cooperative cancellation
of lock acquisition, not general thread termination.

`test_close_cancels_store_sample_id_lock_wait` covers all three locks, both
iterator and direct planner close, source cleanup, thread termination, and
planner restart. The sample-index case reproduced the reported exception
before the fix. The tests keep the contended lock held until close returns.

Validation with Python 3.12:

```sh
PYTHONPATH=src python -X faulthandler -m pytest \
  tests/test_planner_process.py tests/test_cost_store_regressions.py \
  tests/test_store_dataset.py tests/test_cost_batching.py tests/test_cost_manifest.py
python -m basedpyright --pythonpath "$(python -c 'import sys; print(sys.executable)')"
```

Result: 494 tests and 4 subtests passed; basedpyright reported no errors or
warnings. Two store worker tests required loopback socket access and passed
when rerun outside the restricted sandbox. Ruff and formatting checks passed
for the changed Python files. These counts describe the development working
tree, which also contained pre-existing changes. Before publication, the
cancellation-only patch was separately applied to the latest `origin/main`;
all 23 planner tests and Ruff passed there. Existing manifest iterator lock
fixes and other working-tree changes are outside this commit.

## Packed-budget hard crash: unconfirmed

The available speech-to-speech checkout's
`tests/test_store_backed_datamodule_contracts.py` still waited in
`warm_cost_manifest` without an external producer. A faulthandler dump showed
only the main thread waiting for costs; it had not entered the planner.

A temporary pytest fixture ran the existing `_produce` test helper before
`CostAwareLoader.warm_cost_manifest`, using the loader's actual cost callbacks,
scope, and manifest. All 8 tests, including the store-backed packed-token budget
test, passed. Repeating with the planner cancellation scope disabled also
passed all 8 tests. This does **not** establish that the reported native crash
was fixed or that planner cancellation caused it. The reported September 19
skip evidence and exact failing checkout/command are still needed to reproduce
that failure. No downstream test skips were removed.
