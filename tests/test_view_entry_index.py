from __future__ import annotations

import multiprocessing
import os
import pickle
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import pytest
import torch

from anydataset.store import DatasetWriter
from anydataset.store.manifest import index as indexes
from anydataset.store.manifest.index import ViewEntryIndex
from anydataset.store.manifest.io import (
    ManifestParquetCache,
    ManifestRowGroupCache,
    view_manifest_writer,
    write_view_manifest,
)
from anydataset.store.manifest.schema import ViewManifestEntry
from anydataset.store.paths import view_manifest_parquet_path
from anydataset.store.reader import read_store_dataset
from anydataset.types import AudioItem, AudioView, Modality, Role


VIEW = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM)


def _entry(index: int) -> ViewManifestEntry:
    return ViewManifestEntry(*VIEW, index, "payload.tar", f"{index}.pt")


@pytest.fixture
def manifest_cache():
    cache = ManifestParquetCache()
    try:
        yield cache
    finally:
        cache.close()


def _index(root, cache, *, groups=((1, 3, 5),), capacity=2, decoded_capacity=8):
    writer = view_manifest_writer(root, VIEW)
    for group in groups:
        for value in group:
            writer.write(_entry(value))
        writer._flush()
    writer.close()
    return ViewEntryIndex.load(
        root,
        VIEW,
        sample_count=12,
        manifest_cache=cache,
        row_group_cache=ManifestRowGroupCache(max_groups=decoded_capacity),
        max_cached_groups=capacity,
    )


def test_repeated_sparse_lookup_validates_once(tmp_path, manifest_cache):
    index = _index(tmp_path, manifest_cache)
    with mock.patch.object(
        indexes, "validate_entry_ref", wraps=indexes.validate_entry_ref
    ) as validate:
        for _ in range(3):
            for position in range(12):
                expected = _entry(position) if position in (1, 3, 5) else None
                assert index[position] == expected
        assert index[-7] == _entry(5)
        assert index[-1] is None
        assert validate.call_count == 3
    for position in (-13, 12):
        with pytest.raises(IndexError):
            index[position]


def test_cache_hits_keep_reader_fingerprint_checks(tmp_path, manifest_cache):
    index = _index(tmp_path, manifest_cache)
    with mock.patch.object(
        indexes,
        "read_view_manifest_row_group",
        wraps=indexes.read_view_manifest_row_group,
    ) as read:
        for _ in range(10):
            assert index[3] == _entry(3)
        assert read.call_count == 10


def test_concurrent_readers_validate_once(tmp_path, manifest_cache):
    index = _index(tmp_path, manifest_cache)
    positions = [1, 3, 5] * 20
    with mock.patch.object(
        indexes, "validate_entry_ref", wraps=indexes.validate_entry_ref
    ) as validate:
        with ThreadPoolExecutor(max_workers=4) as executor:
            assert list(executor.map(index.__getitem__, positions)) == [
                _entry(position) for position in positions
            ]
        assert validate.call_count == 3


def test_validated_group_cache_is_bounded_lru(tmp_path, manifest_cache):
    index = _index(tmp_path, manifest_cache, groups=((1, 2), (4, 5), (7, 8)))
    with mock.patch.object(
        indexes, "validate_entry_ref", wraps=indexes.validate_entry_ref
    ) as validate:
        for position in (1, 4, 1, 7):
            assert index[position] == _entry(position)
        assert list(index._validated_groups) == [0, 2]
        assert validate.call_count == 6
        assert index[1] == _entry(1)
        assert validate.call_count == 6
        assert index[4] == _entry(4)
        assert validate.call_count == 8
        assert list(index._validated_groups) == [0, 1]


def test_redecoded_equal_rows_are_revalidated(tmp_path, manifest_cache):
    index = _index(
        tmp_path, manifest_cache, groups=((1, 2), (4, 5)), decoded_capacity=1
    )
    with mock.patch.object(
        indexes, "validate_entry_ref", wraps=indexes.validate_entry_ref
    ) as validate:
        assert index[1] == _entry(1)
        old_rows = index._validated_groups[0]
        assert index[4] == _entry(4)
        assert index[1] == _entry(1)
        assert index._validated_groups[0] == old_rows
        assert index._validated_groups[0] is not old_rows
        assert validate.call_count == 6


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ((_entry(1), _entry(1), _entry(5)), "Duplicate view entry"),
        ((_entry(3), _entry(1), _entry(5)), "ordered by sample_index"),
        ((_entry(-1), _entry(3), _entry(5)), "outside dataset"),
        ((_entry(1), _entry(3), _entry(12)), "outside dataset"),
        ((_entry(1), _entry(3)), "changed while reading"),
        (
            (_entry(1), replace(_entry(3), view=AudioView.FILE), _entry(5)),
            "ref must match its path",
        ),
    ],
)
def test_changed_manifest_invalid_rows_are_not_cached(
    tmp_path, manifest_cache, rows, message
):
    index = _index(tmp_path, manifest_cache)
    assert index[1] == _entry(1)
    validated = index._validated_groups[0]
    write_view_manifest(tmp_path, VIEW, rows)
    for _ in range(2):
        with pytest.raises(ValueError, match=message):
            index[1]
        assert index._validated_groups[0] is validated


def test_atomic_replacement_same_layout_revalidates(tmp_path, manifest_cache):
    index = _index(tmp_path, manifest_cache)
    assert index[1] == _entry(1)
    changed = replace(_entry(1), key="new.pt")
    write_view_manifest(tmp_path, VIEW, (changed, _entry(3), _entry(5)))
    with mock.patch.object(
        indexes, "validate_entry_ref", wraps=indexes.validate_entry_ref
    ) as validate:
        assert index[1] == changed
        assert index[1] == changed
        assert validate.call_count == 3


def test_in_place_fingerprint_change_revalidates(tmp_path, manifest_cache):
    index = _index(tmp_path, manifest_cache)
    assert index[1] == _entry(1)
    path = view_manifest_parquet_path(tmp_path, VIEW)
    before = path.stat()
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
    with mock.patch.object(
        indexes, "validate_entry_ref", wraps=indexes.validate_entry_ref
    ) as validate:
        assert index[1] == _entry(1)
        assert validate.call_count == 3


@pytest.mark.parametrize("remove", (False, True))
def test_missing_or_corrupt_manifest_does_not_use_validated_cache(
    tmp_path, manifest_cache, remove
):
    index = _index(tmp_path, manifest_cache)
    assert index[1] == _entry(1)
    path = view_manifest_parquet_path(tmp_path, VIEW)
    if remove:
        path.unlink()
        with pytest.raises(FileNotFoundError):
            index[1]
    else:
        path.write_bytes(b"invalid parquet")
        with pytest.raises(Exception, match="Parquet|parquet|smaller"):
            index[1]


@pytest.mark.parametrize("sample_indexes", ((1, 3, 5), (1, 2, 5), (1,)))
def test_explicit_index_path_validates_alignment(
    tmp_path, manifest_cache, sample_indexes
):
    loaded = _index(tmp_path, manifest_cache)
    index = ViewEntryIndex(
        tmp_path,
        VIEW,
        sample_count=12,
        row_groups=(3,),
        sample_indexes=sample_indexes,
        manifest_cache=manifest_cache,
        row_group_cache=loaded._row_group_cache,
    )
    if sample_indexes != (1, 3, 5):
        with pytest.raises(ValueError, match="index changed while reading"):
            index[1]
        assert not index._validated_groups
    else:
        assert index[0] is None
        assert index[5] == _entry(5)
        assert index[1] == _entry(1)


@pytest.mark.parametrize("groups", (((1, 3), (3, 5)), ((1, 5), (3, 7))))
def test_cross_group_integrity_still_checked(tmp_path, manifest_cache, groups):
    index = _index(tmp_path, manifest_cache, groups=groups)
    with pytest.raises(ValueError, match="Duplicate|ordered"):
        index.validate_entries()


def test_coverage_check_after_cache_hits(tmp_path, manifest_cache):
    index = _index(tmp_path, manifest_cache)
    assert index[1] == _entry(1)
    index.validate_coverage((1, 3, 5))
    with pytest.raises(ValueError):
        index.validate_coverage((1, 2, 3, 5))


def _spawn_check(index: ViewEntryIndex) -> None:
    try:
        assert not index._validated_groups
        with mock.patch.object(
            indexes, "validate_entry_ref", wraps=indexes.validate_entry_ref
        ) as validate:
            assert index[1] == _entry(1)
            assert index[3] == _entry(3)
            assert validate.call_count == 3
    finally:
        index._manifest_cache.close()


def test_pickle_and_spawn_drop_validated_cache(tmp_path: Path, manifest_cache):
    index = _index(tmp_path, manifest_cache)
    assert index[1] == _entry(1)
    assert "_validated_groups" not in index.__getstate__()
    restored = pickle.loads(pickle.dumps(index))
    _spawn_check(restored)
    process = multiprocessing.get_context("spawn").Process(
        target=_spawn_check, args=(index,)
    )
    process.start()
    try:
        process.join(30)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(10)
        process.close()


def test_empty_view(tmp_path, manifest_cache):
    index = _index(tmp_path, manifest_cache, groups=())
    # Empty Parquet groups have no usable statistics: preserve the existing
    # fail-closed lookup contract rather than changing it in this optimization.
    with pytest.raises(ValueError, match="no usable row-group"):
        index[0]
    index.validate_entries()
    index.validate_coverage(())


def test_public_reader_close_still_rejects_cached_access(tmp_path):
    DatasetWriter(tmp_path, dataset_id="cache-close").write(
        [
            {
                (Role.DEFAULT, Modality.AUDIO): AudioItem(
                    views={AudioView.WAVEFORM: (torch.ones(1, 400), 16000)}
                )
            }
        ]
    )
    dataset = read_store_dataset(tmp_path)
    try:
        dataset[0]
        index = dataset.views[VIEW].entries_by_index
        assert index._validated_groups
    finally:
        dataset.close()
    assert not dataset._manifest_cache._files
    with pytest.raises(RuntimeError, match="closed"):
        dataset[0]
