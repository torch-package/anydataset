# Store item metadata patches

`anydataset.store.patch_item_metadata()` updates only canonical item metadata in
an existing ready store. It does not interpret metadata keys, decode payloads,
change item refs, or rewrite view manifests.

Each `ItemMetadataPatch` binds values to a stable `sample_id`, its dense
`sample_index`, and one `(Role, Modality)` item ref. Patches must follow sample
manifest order. Missing keys are merged, equal values are skipped, and existing
conflicts fail by default. Callers may explicitly choose `on_mismatch="skip"`
or `on_mismatch="overwrite"`.

The complete stream is written and validated as a temporary Parquet manifest.
Sample count, identity, item refs, and recursive JSON values are checked before
one atomic replacement. Any input, validation, or conflict error leaves the
original sample manifest unchanged. `MetadataPatchSummary` reports patch-level
`updated`, `skipped`, and `mismatched` counts and has a JSON-compatible
`to_dict()` representation.

Pass `permissions=WritePermissions(file=0o640, directory=0o750)` to supply the
requested modes when creating the temporary manifest, replacement manifest,
and metadata-patch lock. Effective modes remain subject to the process `umask`,
default ACLs, and filesystem semantics; `None` uses each operation's default
requested mode. The owner `rw` (`0o600`) file and owner `rwx` (`0o700`)
directory requirements apply to requested values only. The operation does not
chmod the existing store root or unrelated files. The same `permissions=`
contract is available on `migrate_store()` and
`rebuild_store_payload_indexes()` for the artifacts those maintenance
operations create. These three read-backed maintenance functions also accept
`cache_permissions=` to opt into a persistent store-validation marker. Their
ordinary metadata reads use the default bytes mode and do not create a
retained-file lease/lock; explicit path extraction remains a separate reader
choice. The setting does not select modes for existing input or output artifacts.

An already-open `StoreDataset` remains pinned to the sample-manifest snapshot
it opened. After an atomic metadata patch, cached row groups continue to read
that same snapshot and never mix old and new rows. If its pinned Parquet handle
has already been evicted, a later uncached access fails explicitly and requires
the caller to reopen the store. A newly opened reader observes the patched
manifest.

Dataset-specific alignment remains outside this primitive. For example, a
duration rebase must validate the source store identity and match rows by
`sample_id`; a speaker-grid migration must derive the expected language from
its versioned grid manifest before constructing patches.
