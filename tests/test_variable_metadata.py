from __future__ import annotations

import pickle
from functools import partial

import numpy as np
import pytest

from anydataset.dataset.metadata import Column, Field, Metadata, concatenate
from anydataset.store import DatasetWriter, MetadataBinding
from anydataset.store._metadata import (
    MetadataBlock,
    MetadataBlockWriter,
    MetadataCatalog,
    MetadataCatalogWriter,
)
from anydataset.store._metadata_capture import columns
from anydataset.store.reader import read_store_dataset
from anydataset.types.item import Modality, Role, TextItem, TextView

PAIRS = (Role.DEFAULT, Modality.TEXT, TextView.TEXT, "hotword_pairs")
IDS = (Role.DEFAULT, Modality.TEXT, TextView.TEXT, "hotword_ids")
NAME = (Role.DEFAULT, Modality.TEXT, TextView.TEXT, "name")
LENGTH = (Role.DEFAULT, Modality.TEXT, TextView.TEXT, "length")
FIELDS = (
    Field(PAIRS, dtype="utf8", shape=(None, 2), nullable=True),
    Field(IDS, shape=(None,)),
    Field(NAME, dtype="utf8"),
    Field(LENGTH),
)
ROWS = (
    {
        PAIRS: (("机器学习", "machine learning"), ("网络", "network")),
        IDS: (0, 1),
        NAME: "你好🙂",
        LENGTH: 2,
    },
    {PAIRS: (), IDS: (), NAME: "", LENGTH: 0},
    {PAIRS: None, IDS: (3,), NAME: "a" * 200_000, LENGTH: 1},
    {PAIRS: (("a", ""),), IDS: (2, 4, 8), NAME: "ok", LENGTH: 3},
)


def test_variable_block_random_access_publication_pickle_and_resume(tmp_path):
    writer = MetadataBlockWriter.claim(tmp_path / "block", FIELDS, capacity=8)
    reader = MetadataBlock(tmp_path / "block")
    try:
        original_size = (tmp_path / "block/metadata.bin").stat().st_size
        writer.write(columns(FIELDS, ROWS[:2]))
        assert len(reader) == reader.refresh() == 0
        writer.commit()
        reader.refresh()
        pinned = MetadataBlock(tmp_path / "block")
        writer.write(columns(FIELDS, ROWS[2:3]))
        writer.close()  # Abandon an unpublished suffix and its immutable chunk.
        writer = MetadataBlockWriter.resume(tmp_path / "block")
        writer.write(columns(FIELDS, ROWS[3:]))
        writer.commit()
        assert len(reader) == 2
        reader.refresh()
        assert reader.read_many([2, 0, 2, 1])[PAIRS].values.tolist() == [
            ROWS[3][PAIRS],
            ROWS[0][PAIRS],
            ROWS[3][PAIRS],
            (),
        ]
        assert pinned[0][NAME] == ROWS[0][NAME]
        assert len(pinned) == 2
        assert reader[-1][IDS] == (2, 4, 8)
        assert (tmp_path / "block/metadata.bin").stat().st_size == original_size
        pinned.close()
    finally:
        writer.close()
        reader.close()


def test_variable_catalog_fork_and_composition(tmp_path):
    writer = MetadataCatalogWriter(tmp_path / "meta", FIELDS, capacity=3)
    writer.write(columns(FIELDS, ROWS))
    writer.commit()
    source = MetadataCatalog(tmp_path / "meta", max_open_blocks=1)
    fork = MetadataCatalogWriter.fork(tmp_path / "fork", source)
    try:
        fork.write(columns(FIELDS, ROWS))
        fork.seal()
        with_catalog = MetadataCatalog(tmp_path / "fork")
        try:
            assert with_catalog[6][PAIRS] is None
            assert with_catalog[6][NAME] == ROWS[2][NAME]
            composed = concatenate((source.select([3, 0]), with_catalog.select([6, 5])))
            assert composed.read_many([3, 1, 0, 2])[PAIRS].values.tolist() == [
                (),
                ROWS[0][PAIRS],
                ROWS[3][PAIRS],
                None,
            ]
        finally:
            with_catalog.close()
    finally:
        fork.close()
        source.close()
        writer.close()


@pytest.mark.parametrize("value", [(("x",),), ((1, "y"),), "bad", (("x", None),)])
def test_variable_field_rejects_wrong_pair_shape_or_type(value):
    with pytest.raises(ValueError):
        columns((FIELDS[0],), ({PAIRS: value},))


def test_owned_variable_columns_freeze_input_lists():
    values = FIELDS[0].empty(1)
    pair = [["x", "y"]]
    values[0] = pair
    metadata = Metadata.from_columns((FIELDS[0],), {PAIRS: Column(values)})
    pair[0][0] = "changed"
    assert metadata[0][PAIRS] == (("x", "y"),)


def _samples():
    return [
        {(Role.DEFAULT, Modality.TEXT): TextItem(views={TextView.TEXT: str(i)})}
        for i in range(4)
    ]


def _facts(sample):
    return ROWS[int(sample[Role.DEFAULT, Modality.TEXT].text())]


def _length(sample):
    return {LENGTH: len(sample[Role.DEFAULT, Modality.TEXT].text())}


def _hotwords(sample):
    return {PAIRS: ROWS[int(sample[Role.DEFAULT, Modality.TEXT].text())][PAIRS]}


def test_store_and_extension_publish_without_rewriting_payloads(tmp_path):
    source_path = DatasetWriter(tmp_path / "source").write(
        _samples(), metadata_fields=(Field(LENGTH),), metadata_fn=_length
    )
    payloads = {
        str(path): path.read_bytes()
        for path in source_path.rglob("*")
        if path.is_file()
    }
    binding = MetadataBinding(
        tmp_path / "extra",
        partial(read_store_dataset, source_path),
        "translation-v1",
        "hotwords-v1",
        (FIELDS[0],),
        _hotwords,
        block_samples=3,
    )
    live = binding.open_live()
    try:
        assert len(live) == len(live.metadata) == 0
        assert binding.status().completed_samples == 0
        assert not (tmp_path / "extra").exists()
        first = binding.produce(max_new_samples=2, commit_samples=1)
        assert first.completed_samples == 2 and not first.sealed
        assert len(live) == 0
        live.refresh()
        old = live.metadata
        assert len(live) == len(old) == 2
        assert old[0][PAIRS] == ROWS[0][PAIRS]
        assert old[0][LENGTH] == 1
        saved = pickle.dumps(live)
        with binding.open() as fixed:
            binding.produce(commit_samples=1)
            assert len(fixed) == 2
            assert len(live) == 2
            with pytest.raises(IndexError):
                live[2]
            live.refresh()
            assert len(live) == 4 and live.sealed
            assert live.metadata[2][PAIRS] is None
            assert len(old) == 2 and old[0][PAIRS] == ROWS[0][PAIRS]
        with pickle.loads(saved) as restored:
            assert len(restored) == 2
            restored.refresh()
            assert len(restored) == 4
        assert binding.status().sealed and not binding.status().writer_active
        assert payloads == {
            str(path): path.read_bytes()
            for path in source_path.rglob("*")
            if path.is_file()
        }
    finally:
        live.close()


def test_variable_store_capture_round_trip(tmp_path):
    path = DatasetWriter(tmp_path / "source").write(
        _samples(), metadata_fields=FIELDS, metadata_fn=_facts, metadata_block_samples=3
    )
    with read_store_dataset(path) as reader:
        for i, row in enumerate(ROWS):
            assert reader.metadata[i] == row


def test_extension_can_start_independently(tmp_path):
    path = DatasetWriter(tmp_path / "source").write(_samples())
    binding = MetadataBinding(
        tmp_path / "extra",
        partial(read_store_dataset, path),
        "translation-v1",
        "hotwords-v1",
        (FIELDS[0],),
        _hotwords,
    )
    with binding.start(commit_samples=2) as handle:
        status = handle.wait(timeout=20)
    assert status.completed_samples == 4 and status.sealed
    with binding.open() as reader:
        assert reader.metadata[0][PAIRS] == ROWS[0][PAIRS]


def test_extension_failure_preserves_prefix_and_can_resume(tmp_path, monkeypatch):
    import anydataset.store.metadata_binding as module

    path = DatasetWriter(tmp_path / "source").write(_samples())
    binding = MetadataBinding(
        tmp_path / "extra",
        partial(read_store_dataset, path),
        "translation-v1",
        "hotwords-v1",
        (FIELDS[0],),
        _hotwords,
    )
    real = module.write_json
    publications = 0

    def fail_after_first(path, value):
        nonlocal publications
        if path.name == "extension.json":
            publications += 1
            if publications == 2:
                raise OSError("interrupted publication")
        real(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(module, "write_json", fail_after_first)
        with pytest.raises(OSError, match="interrupted"):
            binding.produce(commit_samples=1)
    assert binding.status().completed_samples == 1
    assert not binding.status().writer_active
    with binding.open() as frozen:
        binding.produce(commit_samples=1)
        assert len(frozen) == 1
        assert frozen.metadata[0][PAIRS] == ROWS[0][PAIRS]
    assert binding.status().completed_samples == 4


def test_extension_rejects_reordered_source_and_changed_contract(tmp_path):
    from dataclasses import replace
    from anydataset.dataset.index_view import OrderedIndexView

    path = DatasetWriter(tmp_path / "source").write(_samples())
    binding = MetadataBinding(
        tmp_path / "extra",
        partial(read_store_dataset, path),
        "translation-v1",
        "hotwords-v1",
        (FIELDS[0],),
        _hotwords,
    )
    binding.produce(max_new_samples=2)
    reordered = replace(
        binding,
        dataset_factory=lambda: OrderedIndexView(
            read_store_dataset(path), [1, 0, 2, 3]
        ),
    )
    with pytest.raises(ValueError, match="ID/order"):
        reordered.open()
    with pytest.raises(ValueError, match="ID/order"):
        reordered.produce()
    with pytest.raises(ValueError, match="identity/schema"):
        replace(binding, metadata_id="different-v2").status()


def test_extensions_stack_and_reject_overwrite(tmp_path):
    path = DatasetWriter(tmp_path / "source").write(_samples())
    first = MetadataBinding(
        tmp_path / "first",
        partial(read_store_dataset, path),
        "source-v1",
        "hotwords-v1",
        (FIELDS[0],),
        _hotwords,
    )
    first.produce()
    second = MetadataBinding(
        tmp_path / "second",
        first.open,
        "first-v1",
        "length-v1",
        (Field(LENGTH),),
        _length,
    )
    second.produce()
    with second.open() as view:
        assert view.metadata[0] == {LENGTH: 1, PAIRS: ROWS[0][PAIRS]}
    bad = MetadataBinding(
        tmp_path / "bad", first.open, "first-v1", "duplicate", (FIELDS[0],), _hotwords
    )
    with pytest.raises(ValueError, match="overwrite"):
        bad.produce()


def test_capture_freezes_reused_hotword_lists(tmp_path):
    words = [["source", "target"]]

    def extract(sample):
        words[0][0] = sample[Role.DEFAULT, Modality.TEXT].text()
        return {PAIRS: words}

    path = DatasetWriter(tmp_path / "source").write(
        _samples(), metadata_fields=(FIELDS[0],), metadata_fn=extract
    )
    with read_store_dataset(path) as reader:
        assert reader.metadata.read_many(range(4))[PAIRS].values.tolist() == [
            ((str(i), "target"),) for i in range(4)
        ]


def test_variable_parent_block_inheritance(tmp_path):
    writer = MetadataBlockWriter.claim(tmp_path / "parent", (FIELDS[0],), capacity=4)
    writer.write(columns((FIELDS[0],), [{PAIRS: row[PAIRS]} for row in ROWS]))
    writer.seal()
    parent = MetadataBlock(tmp_path / "parent")
    child_writer = MetadataBlockWriter.claim(
        tmp_path / "child", (Field(LENGTH),), capacity=2, parent=parent
    )
    try:
        child_writer.write(
            {LENGTH: Column(np.array([8, 9], dtype=np.int64))}, parent_indexes=[3, 0]
        )
        child_writer.seal()
        with MetadataBlock(tmp_path / "child") as child:
            assert child[0][PAIRS] == ROWS[3][PAIRS]
            assert child[1][LENGTH] == 9
    finally:
        child_writer.close()
        parent.close()
        writer.close()


def test_parallel_variable_capture_and_payload_free_merge(tmp_path, monkeypatch):
    from anydataset.store.part.commit import commit_store_roots

    path = DatasetWriter(tmp_path / "parallel", num_shards=2, num_workers=1).write(
        dataset_factory=_samples,
        metadata_fields=FIELDS,
        metadata_fn=_facts,
        metadata_block_samples=3,
    )
    # Merge's metadata path works from manifest ordinals and column buffers.
    commit_store_roots(tmp_path / "packed", (path,), dataset_id="packed")
    with read_store_dataset(tmp_path / "packed") as reader:
        assert reader.metadata.read_many([3, 0, 2])[PAIRS].values.tolist() == [
            ROWS[3][PAIRS],
            ROWS[0][PAIRS],
            None,
        ]


def test_variable_numeric_reads_do_not_open_string_chunks(tmp_path, monkeypatch):
    import anydataset.store._metadata as module

    writer = MetadataCatalogWriter(tmp_path / "meta", FIELDS, capacity=4)
    writer.write(columns(FIELDS, ROWS))
    writer.seal()
    reader = MetadataCatalog(tmp_path / "meta")
    try:

        def forbidden(*args, **kwargs):
            raise AssertionError("numeric gather opened a variable chunk")

        monkeypatch.setattr(module.pa, "memory_map", forbidden)
        assert reader.read_many([3, 0], fields=(LENGTH,))[LENGTH].values.tolist() == [
            3,
            2,
        ]
    finally:
        reader.close()
        writer.close()


def test_cost_formula_ignores_unused_variable_columns(tmp_path, monkeypatch):
    import anydataset.store._metadata as module
    from anydataset.dataset._costs import MetadataCosts

    path = DatasetWriter(tmp_path / "source").write(
        _samples(), metadata_fields=FIELDS, metadata_fn=_facts
    )
    with read_store_dataset(path) as reader:
        with monkeypatch.context() as patch:
            patch.setattr(
                module.pa,
                "memory_map",
                lambda *a, **kw: pytest.fail("cost decoded strings"),
            )
            costs = MetadataCosts(reader, lambda data: data[LENGTH].values + 1)
            assert costs.wait_for([0, 1, 3]) == {0: 3, 1: 1, 3: 4}
        costs = MetadataCosts(
            reader, lambda data: [len(value) + 1 for value in data[IDS].values]
        )
        assert costs.wait_for([0, 1, 3]) == {0: 3, 1: 1, 3: 4}


def test_nullable_variable_columns_require_explicit_validity(tmp_path):
    values = FIELDS[0].empty(1)
    values[0] = None
    with pytest.raises(ValueError, match="validity"):
        Metadata.from_columns((FIELDS[0],), {PAIRS: Column(values)})
    with MetadataBlockWriter.claim(
        tmp_path / "block", (FIELDS[0],), capacity=1
    ) as writer:
        with pytest.raises(ValueError, match="validity"):
            writer.write({PAIRS: Column(values)})


def test_variable_metadata_joint_segment_publication(tmp_path):
    from anydataset.store.part.writer import DatasetFragmentWriter
    from anydataset.store.materialize.segments import SegmentPublisher, SegmentDataset
    from anydataset.types.item import TextReq

    root, fragments = tmp_path / "output", tmp_path / "fragments"
    schema = {
        (Role.DEFAULT, Modality.TEXT): TextReq(
            views=frozenset({TextView.TEXT}), meta=frozenset()
        )
    }
    publisher = SegmentPublisher(
        root,
        fragments,
        dataset_id="data",
        split=None,
        provenance={},
        schema=schema,
        max_shard_samples=None,
        max_shard_bytes=None,
        completed=(),
        metadata_fields=FIELDS,
        metadata_block_samples=3,
    )
    live = SegmentDataset(
        root=root,
        dataset_id="data",
        split=None,
        provenance={},
        schema=schema,
        follow=True,
    )
    try:
        for start in (0, 2):
            DatasetFragmentWriter(
                fragments / str(start),
                dataset_id="data",
                fragment_id=str(start),
                metadata_fields=FIELDS,
                metadata_fn=_facts,
                metadata_block_samples=3,
            ).write((i, _samples()[i]) for i in range(start, start + 2))
            publisher.record(range(start, start + 2))
            publisher.publish()
            assert len(live) == start
            live.refresh()
            assert len(live) == len(live.metadata) == start + 2
            assert live.metadata[start][PAIRS] == ROWS[start][PAIRS]
        publisher.seal()
        live.refresh()
        assert live.sealed
        assert live.metadata[3][NAME] == "ok"
    finally:
        live.close()
        publisher.close()


def _crash_extension(binding):
    import os
    import anydataset.store.metadata_binding as module

    original = module.write_json
    calls = 0

    def publish(path, value):
        nonlocal calls
        if path.name == "extension.json":
            calls += 1
            if calls == 2:
                os._exit(79)
        original(path, value)

    module.write_json = publish
    binding.produce(commit_samples=1)


def test_variable_extension_hard_exit_keeps_durable_prefix(tmp_path):
    import multiprocessing

    path = DatasetWriter(tmp_path / "source").write(_samples())
    binding = MetadataBinding(
        tmp_path / "extra",
        partial(read_store_dataset, path),
        "source-v1",
        "hotwords-v1",
        (FIELDS[0],),
        _hotwords,
    )
    process = multiprocessing.get_context("spawn").Process(
        target=_crash_extension, args=(binding,)
    )
    process.start()
    try:
        process.join(15)
        assert process.exitcode == 79
        status = binding.status()
        assert status.completed_samples == 1 and not status.writer_active
        binding.produce(commit_samples=2)
        with binding.open() as reader:
            assert reader.metadata[3][PAIRS] == ROWS[3][PAIRS]
            assert len(reader) == 4
    finally:
        if process.is_alive():
            process.kill()
            process.join(10)


def test_variable_catalog_rejects_disguised_v1_schema(tmp_path):
    import json

    writer = MetadataCatalogWriter(tmp_path / "meta", (FIELDS[0],), capacity=4)
    writer.close()
    path = tmp_path / "meta/catalog.json"
    data = json.loads(path.read_text())
    assert data["version"] == 2
    data["version"] = 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="schema version 2"):
        MetadataCatalog(tmp_path / "meta")


@pytest.mark.parametrize(
    "dtype,values",
    [
        ("int8", (-128, 127)),
        ("uint8", (0, 255)),
        ("float32", (0.1, 1.5)),
        ("bool", (True, False)),
    ],
)
def test_variable_small_numeric_dtypes_round_trip(tmp_path, dtype, values):
    fields = (Field(IDS, dtype=dtype, shape=(None,)),)
    with MetadataBlockWriter.claim(tmp_path / "block", fields, capacity=1) as writer:
        writer.write(columns(fields, ({IDS: values},)))
        writer.seal()
    with MetadataBlock(tmp_path / "block") as reader:
        expected = tuple(np.asarray(values, dtype=dtype).tolist())
        assert reader[0][IDS] == expected


@pytest.mark.parametrize(
    "dtype,value",
    [("int8", 128), ("uint8", -1), ("bool", 1), ("int64", 1.5), ("float32", 1e100)],
)
def test_variable_numeric_values_cannot_overflow_or_change_type(dtype, value):
    with pytest.raises(ValueError):
        columns((Field(IDS, dtype=dtype, shape=(None,)),), ({IDS: (value,)},))
