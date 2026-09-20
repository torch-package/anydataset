from __future__ import annotations

import json
import multiprocessing as mp
import os
import pickle
import threading

import numpy as np
import pytest

from anydataset import AnyDataset
from anydataset.dataset.index_view import OrderedIndexView
from anydataset.dataset.metadata import Column, Field
from anydataset.store import DatasetWriter, patch_item_metadata
from anydataset.store._metadata import MetadataCatalog, MetadataCatalogWriter
from anydataset.store.part.commit import commit_store_roots
from anydataset.store.reader import read_store_dataset
from anydataset.types.item import Modality, Role, TextItem, TextView


LENGTH = (Role.DEFAULT, Modality.TEXT, TextView.TEXT, "num_chars")
FIELDS = (Field(LENGTH, unit="characters"),)


def _samples(count=9):
    for index in range(count):
        yield {
            (Role.DEFAULT, Modality.TEXT): TextItem(views={TextView.TEXT: "x" * index})
        }


def _extract(sample):
    return {LENGTH: len(sample[Role.DEFAULT, Modality.TEXT].text())}


def _write(root, count=9, extract=_extract):
    return DatasetWriter(root).write(
        _samples(count),
        metadata_fields=FIELDS,
        metadata_fn=extract,
        metadata_block_samples=4,
    )


def _read_spawned(metadata, connection):
    try:
        connection.send(metadata.read_many([8, 0, 4, 8])[LENGTH].values.tolist())
    finally:
        metadata.close()
        connection.close()


def test_catalog_auto_claim_snapshot_refresh_and_eviction(tmp_path):
    writer = MetadataCatalogWriter(tmp_path / "metadata", FIELDS, capacity=4)
    reader = MetadataCatalog(tmp_path / "metadata", max_open_blocks=1)
    try:
        writer.write({LENGTH: Column(np.arange(3, dtype=np.int64))})
        assert len(reader) == reader.refresh() == 0
        assert writer.commit() == 3
        assert reader.refresh() == 3
        frozen = pickle.loads(pickle.dumps(reader))
        writer.write({LENGTH: Column(np.arange(3, 11, dtype=np.int64))})
        # Block files advanced; catalog is the independent publication boundary.
        snapshot = MetadataCatalog(tmp_path / "metadata")
        try:
            assert len(snapshot) == 3
            assert snapshot[-1][LENGTH] == 2
        finally:
            snapshot.close()
        assert writer.commit() == 11
        assert len(reader) == 3
        assert reader.refresh() == 11
        assert reader.read_many([10, 0, 4, 10, 1])[LENGTH].values.tolist() == [
            10,
            0,
            4,
            10,
            1,
        ]
        assert len(reader._cache) == 1
        assert len(frozen) == 3 and frozen[2][LENGTH] == 2
        frozen.close()
        writer.seal()
        reader.refresh()
        assert reader.sealed
        assert len(list((tmp_path / "metadata").glob("*/metadata.bin"))) == 3
    finally:
        reader.close()
        writer.close()


def test_store_single_pass_and_metadata_only_reads(tmp_path, monkeypatch):
    root = tmp_path / "store"
    calls = []

    def extract(sample):
        result = _extract(sample)
        calls.append(result[LENGTH])
        return result

    _write(root, extract=extract)
    assert calls == list(range(9))
    dataset = AnyDataset.from_store(root)
    try:
        metadata = dataset.metadata
        assert len(metadata) == len(dataset) == 9
        assert dataset[6][Role.DEFAULT, Modality.TEXT].text() == "xxxxxx"

        def forbidden(*args, **kwargs):
            raise AssertionError(
                "metadata must not read payloads or sample manifest rows"
            )

        with monkeypatch.context() as patch:
            patch.setattr("anydataset.store.reader._sample_for_entry", forbidden)
            patch.setattr(
                "anydataset.store.manifest.index.SampleManifestSequence.__getitem__",
                forbidden,
            )
            assert metadata.read_many([8, 0, 4, 8])[LENGTH].values.tolist() == [
                8,
                0,
                4,
                8,
            ]
            assert metadata.read_many([])[LENGTH].values.shape == (0,)
            projected = OrderedIndexView(dataset, [8, 2, 5])
            assert projected.metadata.read_many([2, 0, 1])[LENGTH].values.tolist() == [
                5,
                8,
                2,
            ]
    finally:
        dataset.close()
    with pytest.raises(RuntimeError, match="closed"):
        metadata[0]


def test_store_metadata_survives_pickle_and_spawn(tmp_path):
    root = _write(tmp_path / "store")
    with read_store_dataset(root) as original:
        assert original.metadata[0][LENGTH] == 0
        state = pickle.dumps(original)
        with pickle.loads(state) as restored:
            assert restored.metadata[8][LENGTH] == 8
        assert original.metadata[8][LENGTH] == 8
        ctx = mp.get_context("spawn")
        left, right = ctx.Pipe()
        process = ctx.Process(target=_read_spawned, args=(original.metadata, right))
        process.start()
        try:
            assert left.poll(30)
            assert left.recv() == [8, 0, 4, 8]
        finally:
            process.join(10)
            if process.is_alive():
                process.kill()
                process.join()
            left.close()
            right.close()
        assert process.exitcode == 0


def test_extraction_failure_never_publishes_partial_store(tmp_path):
    root = tmp_path / "store"

    def fail(sample):
        row = _extract(sample)
        if row[LENGTH] == 5:
            raise RuntimeError("bad metadata")
        return row

    with pytest.raises(RuntimeError, match="bad metadata"):
        _write(root, extract=fail)
    assert not root.exists()
    assert not list(tmp_path.glob(".store.*.tmp"))
    _write(root)
    with read_store_dataset(root) as reader:
        assert len(reader.metadata) == 9


@pytest.mark.parametrize(
    "bad", [{}, {LENGTH: None}, {LENGTH: 1.5}, {LENGTH: np.array([3])}]
)
def test_invalid_metadata_is_not_published(tmp_path, bad):
    with pytest.raises(ValueError):
        _write(tmp_path / "store", extract=lambda _: bad)
    assert not (tmp_path / "store").exists()


def test_empty_store_has_explicit_empty_metadata_schema(tmp_path):
    root = _write(tmp_path / "empty", count=0)
    with read_store_dataset(root) as reader:
        assert reader.metadata.fields == FIELDS
        assert len(reader.metadata) == 0
        assert reader.metadata.read_many([])[LENGTH].values.shape == (0,)
        with pytest.raises(IndexError):
            reader.metadata[0]


def test_old_store_has_no_implicit_metadata_or_payload_scan(tmp_path):
    root = DatasetWriter(tmp_path / "old").write(_samples(2))
    with read_store_dataset(root) as reader:
        with pytest.raises(NotImplementedError, match="no mmap metadata"):
            reader.metadata


def test_missing_catalog_or_replaced_manifest_fails_explicitly(tmp_path):
    root = _write(tmp_path / "store")
    binding_path = root / "metadata" / "store.json"
    binding = json.loads(binding_path.read_text())
    binding["samples_size"] += 1
    binding_path.write_text(json.dumps(binding))
    with read_store_dataset(root) as reader:
        with pytest.raises(ValueError, match="sample manifest"):
            reader.metadata


def test_transformed_dataset_cannot_reuse_stale_metadata(tmp_path):
    root = _write(tmp_path / "store")
    with AnyDataset.from_store(root) as dataset:
        dataset.parse_fn = lambda row: row
        with pytest.raises(NotImplementedError, match="projection"):
            dataset.metadata


def test_parallel_capture_requires_serializable_factory_before_opening_source(tmp_path):
    def fail():
        raise AssertionError("source must not be opened")

    with pytest.raises((TypeError, ValueError), match="pickl|serializ|spawn"):
        DatasetWriter(tmp_path / "store", num_workers=1).write(
            dataset_factory=fail,
            metadata_fields=FIELDS,
            metadata_fn=_extract,
        )
    assert not (tmp_path / "store").exists()


def test_patch_and_raw_merge_cannot_silently_discard_metadata(tmp_path):
    root = _write(tmp_path / "store")
    with pytest.raises(NotImplementedError, match="immutable mmap"):
        patch_item_metadata(root, [])
    commit_store_roots(tmp_path / "packed", (root,), dataset_id="packed")
    with read_store_dataset(tmp_path / "packed") as packed:
        assert packed.metadata.read_many([8, 1, 8])[LENGTH].values.tolist() == [8, 1, 8]
    with read_store_dataset(root) as reader:
        assert reader.metadata[8][LENGTH] == 8


def test_catalog_generation_and_block_prefix_are_validated(tmp_path):
    root = tmp_path / "metadata"
    writer = MetadataCatalogWriter(root, FIELDS, capacity=4)
    writer.write({LENGTH: Column(np.arange(3, dtype=np.int64))})
    writer.commit()
    reader = MetadataCatalog(root)
    try:
        path = root / "catalog.json"
        value = json.loads(path.read_text())
        value["blocks"][0]["generation"] = "wrong"
        path.write_text(json.dumps(value))
        with pytest.raises(ValueError, match="prefix changed"):
            reader.refresh()
        broken = MetadataCatalog(root)
        try:
            with pytest.raises(ValueError, match="snapshot is unavailable"):
                broken[0]
        finally:
            broken.close()
    finally:
        reader.close()
        writer.close()


def test_catalog_reopens_after_fork_with_a_previously_held_block_lock(tmp_path):
    if "fork" not in mp.get_all_start_methods():
        pytest.skip("fork is not available")
    root = _write(tmp_path / "store")
    with read_store_dataset(root) as store:
        metadata = store.metadata
        metadata[0]
        entered, release = threading.Event(), threading.Event()

        def hold():
            with metadata._cache[0]._lock:
                entered.set()
                release.wait(30)

        thread = threading.Thread(target=hold)
        thread.start()
        assert entered.wait(10)
        ctx = mp.get_context("fork")
        left, right = ctx.Pipe()
        process = ctx.Process(target=_read_spawned, args=(metadata, right))
        try:
            process.start()
            assert left.poll(15)
            assert left.recv() == [8, 0, 4, 8]
        finally:
            release.set()
            thread.join(5)
            process.join(5)
            if process.is_alive():
                process.kill()
                process.join()
            left.close()
            right.close()
        assert process.exitcode == 0


def test_catalog_reads_do_not_leak_file_descriptors(tmp_path):
    if not os.path.isdir("/dev/fd"):
        pytest.skip("descriptor inventory unavailable")
    root = _write(tmp_path / "store", count=33)
    reader = MetadataCatalog(root / "metadata", max_open_blocks=2)
    try:
        reader.read_many(list(range(33)))
        baseline = len(os.listdir("/dev/fd"))
        for _ in range(30):
            reader.read_many([32, 0, 20, 8, 1])
        assert len(os.listdir("/dev/fd")) <= baseline
        assert len(reader._cache) <= 2
    finally:
        reader.close()


def test_field_projection_can_read_no_columns(tmp_path):
    root = _write(tmp_path / "store")
    with read_store_dataset(root) as store:
        assert dict(store.metadata.read_many([0, 8], fields=[])) == {}


def test_store_changed_before_first_metadata_open_is_rejected(tmp_path):
    root = _write(tmp_path / "store")
    with read_store_dataset(root) as store:
        path = root / "samples.parquet"
        replacement = root / "replacement.parquet"
        replacement.write_bytes(path.read_bytes())
        os.utime(replacement, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns))
        replacement.replace(path)
        with pytest.raises(ValueError, match="snapshot changed"):
            store.metadata


def test_store_capture_supports_nullable_fixed_shape_values(tmp_path):
    field = Field(LENGTH, shape=(2,), nullable=True)

    def extract(sample):
        length = _extract(sample)[LENGTH]
        return {
            LENGTH: None
            if length == 0
            else np.array([length, length + 1], dtype=np.int64)
        }

    root = DatasetWriter(tmp_path / "store").write(
        _samples(6),
        metadata_fields=[field],
        metadata_fn=extract,
        metadata_block_samples=2,
    )
    with read_store_dataset(root) as store:
        columns = store.metadata.read_many([5, 0, 2])[LENGTH]
        assert columns.values.tolist() == [[5, 6], [0, 0], [2, 3]]
        assert columns.valid.tolist() == [True, False, True]
