from __future__ import annotations

import os
import pickle

import numpy as np
import pytest

from anydataset.dataset.abc import MapStyleABC
from anydataset.dataset.metadata import Column, Field
from anydataset.store._metadata import MetadataCatalog, MetadataCatalogWriter
from anydataset.store.materialize import segments as segment_module
from anydataset.store.materialize.segments import SegmentDataset, SegmentPublisher
from anydataset.store.part.commit import commit_store_fragments
from anydataset.store.part.writer import DatasetFragmentWriter
from anydataset.store.reader import read_store_dataset
from anydataset.types.item import Modality, Role, TextItem, TextReq, TextView

KEY = (Role.DEFAULT, Modality.TEXT, TextView.TEXT, "num_chars")
FIELDS = (Field(KEY),)
SCHEMA = {
    (Role.DEFAULT, Modality.TEXT): TextReq(
        views=frozenset({TextView.TEXT}), meta=frozenset()
    )
}


def facts(sample):
    return {KEY: len(sample[Role.DEFAULT, Modality.TEXT].text())}


def fragment(root, indexes):
    records = [
        (i, {(Role.DEFAULT, Modality.TEXT): TextItem(views={TextView.TEXT: "x" * i})})
        for i in indexes
    ]
    name = "-".join(map(str, indexes))
    DatasetFragmentWriter(
        root / name,
        dataset_id="data",
        fragment_id=name,
        metadata_fields=FIELDS,
        metadata_fn=facts,
        metadata_block_samples=4,
    ).write(records)
    return root / name


def publisher(root, fragments):
    return SegmentPublisher(
        root,
        fragments,
        dataset_id="data",
        split=None,
        provenance={},
        schema=SCHEMA,
        max_shard_samples=None,
        max_shard_bytes=None,
        completed=(),
        metadata_fields=FIELDS,
        metadata_block_samples=4,
    )


def dataset(root, follow=True):
    return SegmentDataset(
        root=root,
        dataset_id="data",
        split=None,
        provenance={},
        schema=SCHEMA,
        follow=follow,
    )


def test_sparse_fragment_merge_projects_manifest_ordinals(tmp_path):
    fragments = tmp_path / "fragments"
    fragment(fragments, [0, 2, 4, 6])
    fragment(fragments, [1, 3, 5, 7])
    commit_store_fragments(
        tmp_path / "merged",
        fragments,
        dataset_id="data",
        sample_start=2,
        expected_sample_count=5,
    )
    with read_store_dataset(tmp_path / "merged") as reader:
        assert reader.metadata.read_many([4, 0, 2, 4])[KEY].values.tolist() == [
            6,
            2,
            4,
            6,
        ]
        assert reader[0][Role.DEFAULT, Modality.TEXT].text() == "xx"


def test_joint_growth_uses_blocks_across_commits_and_pins_readers(tmp_path):
    root, fragments = tmp_path / "output", tmp_path / "fragments"
    writer = publisher(root, fragments)
    live = dataset(root)
    try:
        empty = live.metadata
        for indexes in ([0, 1], [2], [3, 4, 5]):
            fragment(fragments, indexes)
            writer.record(indexes)
            writer.publish()
            live.refresh()
            assert len(live) == len(live.metadata) == indexes[-1] + 1
            if indexes[-1] == 1:
                pinned = live.metadata
                fixed = dataset(root, follow=False)
        assert len(empty) == 0
        assert len(pinned) == pinned.refresh() == 2
        assert pinned[1][KEY] == 1
        with pickle.loads(pickle.dumps(fixed)) as restored:
            assert len(restored) == len(restored.metadata) == 2
        fixed.close()
        current = live.metadata
        assert current.read_many([5, 0, 4, 2])[KEY].values.tolist() == [5, 0, 4, 2]
        assert len(list(current.root.glob("*/metadata.bin"))) == 2
        writer.seal()
        live.refresh()
        assert live.catalog_sealed and live.metadata.sealed
    finally:
        live.close()
        writer.close()


def test_recovery_ignores_unpublished_metadata_suffix(tmp_path, monkeypatch):
    root, fragments = tmp_path / "output", tmp_path / "fragments"
    writer = publisher(root, fragments)
    fragment(fragments, [0, 1, 2, 3, 4])
    writer.record([0, 1, 2, 3, 4])
    writer.publish()
    fixed = dataset(root, follow=False)
    old = fixed.metadata
    old_root = old.root
    full_inode = (old_root / "00000000" / "metadata.bin").stat().st_ino
    original_write = segment_module.write_catalog

    def fail_publish(*args, **kwargs):
        raise OSError("publication interrupted")

    fragment(fragments, [5, 6])
    with monkeypatch.context() as patch:
        patch.setattr(segment_module, "write_catalog", fail_publish)
        writer.record([5, 6])
        with pytest.raises(OSError, match="interrupted"):
            writer.publish()
        with pytest.raises(OSError, match="interrupted"):
            writer.close()
    assert segment_module.write_catalog is original_write
    with dataset(root) as reader:
        assert len(reader) == len(reader.metadata) == 5
    writer = publisher(root, fragments)
    try:
        writer.record([5, 6])
        writer.publish()
        writer.seal()
        with dataset(root) as reader:
            assert reader.metadata.read_many(range(7))[KEY].values.tolist() == list(
                range(7)
            )
            assert reader.metadata.root != old_root
            assert (
                reader.metadata.root / "00000000" / "metadata.bin"
            ).stat().st_ino == full_inode
        assert old.read_many([4, 0])[KEY].values.tolist() == [4, 0]
    finally:
        writer.close()
        fixed.close()


def test_catalog_fork_copies_only_tail_and_never_rewinds_bytes(tmp_path):
    writer = MetadataCatalogWriter(tmp_path / "original", FIELDS, capacity=4)
    writer.write({KEY: Column(np.arange(5, dtype=np.int64))})
    writer.commit()
    snapshot = writer.snapshot()
    source = MetadataCatalog(snapshot.parent, snapshot=snapshot.name)
    writer.write({KEY: Column(np.array([100, 101], dtype=np.int64))})
    writer.commit()
    writer.close()
    resumed = MetadataCatalogWriter.fork(tmp_path / "resumed", source)
    try:
        resumed.write({KEY: Column(np.array([5, 6], dtype=np.int64))})
        resumed.seal()
        reader = MetadataCatalog(tmp_path / "resumed")
        try:
            assert reader.read_many(range(7))[KEY].values.tolist() == list(range(7))
            assert source.read_many(range(5))[KEY].values.tolist() == list(range(5))
            assert (
                os.stat(reader.root / "00000000" / "metadata.bin").st_ino
                == os.stat(source.root / "00000000" / "metadata.bin").st_ino
            )
        finally:
            reader.close()
    finally:
        resumed.close()
        source.close()


def _parallel_samples():
    return [
        {(Role.DEFAULT, Modality.TEXT): TextItem(views={TextView.TEXT: "x" * i})}
        for i in range(9)
    ]


def test_parallel_writer_captures_and_merges_metadata(tmp_path):
    from anydataset.store import DatasetWriter

    root = DatasetWriter(tmp_path / "parallel", num_shards=2, num_workers=1).write(
        dataset_factory=_parallel_samples,
        metadata_fields=FIELDS,
        metadata_fn=facts,
        metadata_block_samples=4,
    )
    with read_store_dataset(root) as reader:
        assert reader.metadata.read_many([8, 0, 5, 1])[KEY].values.tolist() == [
            8,
            0,
            5,
            1,
        ]


def test_pack_retains_root_snapshot_and_segment_metadata(tmp_path):
    from anydataset.store.materialize.pack import pack_materialization_segments
    from anydataset.permissions import WritePermissions

    root, fragments = tmp_path / "output", tmp_path / "fragments"
    writer = publisher(root, fragments)
    try:
        for indexes in ([0, 1], [2, 3, 4]):
            fragment(fragments, indexes)
            writer.record(indexes)
            writer.publish()
        writer.seal()
    finally:
        writer.close()
    packed = pack_materialization_segments(
        root,
        tmp_path / "packed",
        group_size=2,
        payload_mode="reuse",
        permissions=WritePermissions(file=0o600, directory=0o700),
    )
    with dataset(packed) as reader:
        assert reader.metadata.read_many([4, 0, 3])[KEY].values.tolist() == [4, 0, 3]
        path = next((packed / "segments").iterdir())
        with read_store_dataset(path) as segment:
            assert segment.metadata.read_many(range(5))[KEY].values.tolist() == list(
                range(5)
            )


def _source_facts(sample):
    from anydataset.types.item import AudioView

    waveform, _rate = sample[Role.DEFAULT, Modality.AUDIO].views[AudioView.WAVEFORM]
    return {
        **facts(sample),
        (
            Role.DEFAULT,
            Modality.AUDIO,
            AudioView.WAVEFORM,
            "num_samples",
        ): waveform.shape[-1],
    }


def _code_facts(sample):
    from anydataset.types.item import AudioView

    codes = sample[Role.DEFAULT, Modality.AUDIO].views[AudioView.LONGCAT][
        "semantic_codes"
    ]
    return {
        (Role.DEFAULT, Modality.AUDIO, AudioView.LONGCAT, "num_codes"): codes.shape[-1]
    }


class _Tokenizer:
    from anydataset.types.item import AudioView

    output = AudioView.LONGCAT

    def __call__(self, views):
        import torch
        from anydataset.types.item import AudioView

        waveform, _rate = views[AudioView.WAVEFORM]
        return {"semantic_codes": waveform.to(torch.int64)}


def _tokenizer_factory(_device):
    return _Tokenizer()


def _selected_source(root):
    from anydataset.dataset.index_view import OrderedIndexView

    return OrderedIndexView(read_store_dataset(root), [4, 1, 5])


def test_public_binding_inherits_reordered_facts_and_adds_output_facts(tmp_path):
    from functools import partial
    import shutil
    import torch
    from anydataset.store import (
        DatasetWriter,
        MaterializedViewAccess,
        MaterializedViewBinding,
        ViewMaterializationOptions,
    )
    from anydataset.types.item import AudioItem, AudioReq, AudioView

    wave = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM, "num_samples")
    codes = (Role.DEFAULT, Modality.AUDIO, AudioView.LONGCAT, "num_codes")
    source = tmp_path / "source"
    DatasetWriter(source).write(
        [
            {
                (Role.DEFAULT, Modality.TEXT): TextItem(views={TextView.TEXT: "x" * i}),
                (Role.DEFAULT, Modality.AUDIO): AudioItem(
                    views={
                        AudioView.WAVEFORM: (
                            torch.arange(i + 1, dtype=torch.float32)[None],
                            16000,
                        )
                    }
                ),
            }
            for i in range(6)
        ],
        metadata_fields=(*FIELDS, Field(wave)),
        metadata_fn=_source_facts,
        metadata_block_samples=4,
    )
    binding = MaterializedViewBinding(
        tmp_path / "derived",
        access=MaterializedViewAccess.WRITE,
        dataset_factory=partial(_selected_source, source),
        provider_factory=_tokenizer_factory,
        provider_id="tokenizer-v1",
        input_id="selection-v1",
        output=AudioView.LONGCAT,
        schema={
            (Role.DEFAULT, Modality.AUDIO): AudioReq(
                views=frozenset({AudioView.LONGCAT}), meta=frozenset()
            )
        },
    )
    options = ViewMaterializationOptions(
        num_workers=0,
        write_workers=0,
        fragment_samples=1,
        metadata_fields=(Field(codes),),
        metadata_fn=_code_facts,
        metadata_block_samples=2,
    )
    binding.produce(options, max_new_samples=2)
    binding.produce(options)
    from dataclasses import replace

    reader = replace(
        binding, access=MaterializedViewAccess.READ, provider_factory=None
    ).open()
    try:
        columns = reader.metadata.read_many([2, 0, 1])
        assert columns[KEY].values.tolist() == [5, 4, 1]
        assert columns[wave].values.tolist() == [6, 5, 2]
        assert columns[codes].values.tolist() == [6, 5, 2]
        # Materialized exports own their inherited numeric facts.
        shutil.rmtree(source)
        assert reader.metadata[1][wave] == 2
    finally:
        reader.close()


def _crash_publisher(root, fragments, phase):
    import os
    from anydataset.store.materialize import segments

    if phase == "payload":
        original = segments.commit_store_fragments

        def crash(*args, **kwargs):
            original(*args, **kwargs)
            os._exit(78)

        segments.commit_store_fragments = crash
    elif phase == "metadata":
        original = MetadataCatalogWriter.snapshot

        def crash(self):
            original(self)
            os._exit(78)

        MetadataCatalogWriter.snapshot = crash
    else:
        original = segments.write_catalog

        def crash(*args, **kwargs):
            original(*args, **kwargs)
            os._exit(78)

        segments.write_catalog = crash
    writer = publisher(root, fragments)
    writer.record([5, 6])
    writer.publish()
    os._exit(79)


@pytest.mark.parametrize("phase", ["payload", "metadata", "publication"])
def test_process_death_at_joint_commit_boundaries(tmp_path, phase):
    import multiprocessing as mp

    root, fragments = tmp_path / "output", tmp_path / "fragments"
    writer = publisher(root, fragments)
    fragment(fragments, [0, 1, 2, 3, 4])
    writer.record(range(5))
    writer.publish()
    writer.close()
    fixed = dataset(root, follow=False)
    pinned = fixed.metadata
    fragment(fragments, [5, 6])
    process = mp.get_context("spawn").Process(
        target=_crash_publisher, args=(root, fragments, phase)
    )
    process.start()
    process.join(20)
    try:
        assert not process.is_alive()
        assert process.exitcode == 78
        with dataset(root) as reader:
            visible = 7 if phase == "publication" else 5
            assert len(reader) == len(reader.metadata) == visible
        assert pinned.read_many(range(5))[KEY].values.tolist() == list(range(5))
        writer = publisher(root, fragments)
        try:
            writer.record([5, 6])
            writer.publish()
            writer.seal()
        finally:
            writer.close()
        with dataset(root) as reader:
            assert reader.metadata.read_many(range(7))[KEY].values.tolist() == list(
                range(7)
            )
    finally:
        if process.is_alive():
            process.kill()
            process.join()
        fixed.close()


def test_selection_metadata_maps_without_reading_payloads(tmp_path, monkeypatch):
    from anydataset.dataset.universe import DatasetUniverse
    from anydataset.dataset.view import SelectionView, DecisionSet
    from anydataset.store import DatasetWriter

    root = DatasetWriter(tmp_path / "source").write(
        _parallel_samples(), metadata_fields=FIELDS, metadata_fn=facts
    )
    with read_store_dataset(root) as reader:
        universe = DatasetUniverse(reader)
        selected = SelectionView(
            universe,
            (DecisionSet(universe, tuple(i % 2 == 1 for i in range(9))).select(True),),
        )
        monkeypatch.setattr(
            type(reader), "__getitem__", lambda *_args: pytest.fail("payload accessed")
        )
        assert selected.metadata.read_many([3, 0, 2, 3])[KEY].values.tolist() == [
            7,
            1,
            5,
            7,
        ]


def test_segment_metadata_survives_pool_eviction(tmp_path):
    from anydataset.dataset import SegmentedDataset

    root, fragments = tmp_path / "output", tmp_path / "fragments"
    writer = publisher(root, fragments)
    try:
        for index in range(12):
            fragment(fragments, [index])
            writer.record([index])
            writer.publish()
        writer.seal()
    finally:
        writer.close()
    with dataset(root, follow=False) as reader:
        combined = SegmentedDataset(reader.segments, sealed=True)
        facts = combined.metadata
        assert facts.read_many([11, 0, 8, 0])[KEY].values.tolist() == [11, 0, 8, 0]
        retained = facts.read_many([0])[KEY].values
        for index in range(12):
            assert facts[index][KEY] == index
        assert retained.tolist() == [0]
        assert facts[0][KEY] == 0
    with pytest.raises(RuntimeError, match="closed"):
        facts[0]


@pytest.mark.parametrize("initial", [0, 2])
def test_live_snapshot_bounds_metadata_and_pickle_require_refresh(tmp_path, initial):
    root, fragments = tmp_path / "output", tmp_path / "fragments"
    writer = publisher(root, fragments)
    if initial:
        fragment(fragments, range(initial))
        writer.record(range(initial))
        writer.publish()
    live = dataset(root)
    try:
        old_metadata = live.metadata
        saved = pickle.dumps(live)
        fragment(fragments, range(initial, initial + 2))
        writer.record(range(initial, initial + 2))
        writer.publish()
        writer.seal()
        assert len(live) == len(live.metadata) == initial
        assert not live.sealed
        assert not live.catalog_sealed
        for read in (live.__getitem__, live.sample_id, live.global_index):
            with pytest.raises(IndexError):
                read(initial)
        for read_many in (live.__getitems__, live.sample_ids):
            with pytest.raises(IndexError):
                read_many([initial])
        if initial:
            assert live[-1][Role.DEFAULT, Modality.TEXT].text() == "x" * (initial - 1)
        else:
            with pytest.raises(IndexError):
                live[-1]
        with pickle.loads(saved) as restored:
            assert len(restored) == len(restored.metadata) == initial
            assert not restored.sealed
            restored.refresh()
            assert len(restored) == initial + 2
            assert restored.sealed
        growth = live.refresh()
        assert growth is not None
        assert len(live) == len(live.metadata) == initial + 2
        assert live.metadata[initial + 1][KEY] == initial + 1
        assert live.sealed and live.catalog_sealed
        assert live.refresh() is None
        assert len(old_metadata) == initial
    finally:
        live.close()
        writer.close()


def test_backfill_covers_prefix_then_resume_captures_tail(tmp_path):
    from anydataset.dataset.abc import MapStyleABC
    from anydataset.store.materialize.segments import (
        backfill_catalog_metadata,
        open_segmented_dataset,
    )

    class _Source(MapStyleABC):
        sealed = True

        def __len__(self) -> int:
            return 8

        def __getitem__(self, index: int):
            return {
                (Role.DEFAULT, Modality.TEXT): TextItem(
                    views={TextView.TEXT: "x" * index}
                )
            }

        def sample_id(self, index: int) -> str:
            return f"row-{index}"

    root, fragments = tmp_path / "output", tmp_path / "fragments"

    def plain_fragment(indexes):
        records = [
            (i, {(Role.DEFAULT, Modality.TEXT): TextItem(views={TextView.TEXT: "x" * i})})
            for i in indexes
        ]
        name = "-".join(map(str, indexes))
        DatasetFragmentWriter(
            fragments / name,
            dataset_id="data",
            fragment_id=name,
        ).write(records)

    # Prefix committed by a pre-metadata producer: catalog without capture.
    plain = SegmentPublisher(
        root,
        fragments,
        dataset_id="data",
        split=None,
        provenance={},
        schema=SCHEMA,
        max_shard_samples=None,
        max_shard_bytes=None,
        completed=(),
        metadata_fields=None,
    )
    try:
        plain_fragment([0, 1, 2, 3, 4])
        plain.record([0, 1, 2, 3, 4])
        plain.publish()
    finally:
        plain.close()
    catalog = segment_module.load_catalog(root, dataset_id="data", split=None, provenance={})
    assert catalog.metadata_path is None
    assert catalog.sample_count == 5

    # Resuming the declared schema without backfill fails loudly.
    with pytest.raises(ValueError, match="metadata capture configuration changed"):
        SegmentPublisher(
            root,
            fragments,
            dataset_id="data",
            split=None,
            provenance={},
            schema=SCHEMA,
            max_shard_samples=None,
            max_shard_bytes=None,
            completed=(),
            metadata_fields=FIELDS,
            metadata_block_samples=4,
        )

    # Backfill re-reads the committed payloads and publishes the prefix catalog.
    captured = backfill_catalog_metadata(
        root=root,
        dataset=_Source(),
        dataset_id="data",
        split=None,
        provenance={},
        fields=FIELDS,
        metadata_fn=facts,
        block_samples=4,
    )
    assert captured == 5
    assert (
        backfill_catalog_metadata(
            root=root,
            dataset=_Source(),
            dataset_id="data",
            split=None,
            provenance={},
            fields=FIELDS,
            metadata_fn=facts,
            block_samples=4,
        )
        == 0
    )

    # The resumed producer extends live capture from the watermark.
    resumed = SegmentPublisher(
        root,
        fragments,
        dataset_id="data",
        split=None,
        provenance={},
        schema=SCHEMA,
        max_shard_samples=None,
        max_shard_bytes=None,
        completed=(),
        metadata_fields=FIELDS,
        metadata_block_samples=4,
    )
    try:
        fragment(fragments, [5, 6, 7])
        resumed.record([5, 6, 7])
        resumed.publish()
        resumed.seal()
    finally:
        resumed.close()

    reader = open_segmented_dataset(
        root,
        dataset_id="data",
        split=None,
        provenance={},
        schema=SCHEMA,
    )
    try:
        assert len(reader) == 8
        assert reader.metadata.read_many(range(8))[KEY].values.tolist() == list(range(8))
    finally:
        reader.close()




class _BackfillSource(MapStyleABC):
    """Module-level so worker spawn can pickle the factory by reference."""

    sealed = True

    def __len__(self) -> int:
        return 8

    def __getitem__(self, index: int):
        return {
            (Role.DEFAULT, Modality.TEXT): TextItem(
                views={TextView.TEXT: "x" * index}
            )
        }

    def sample_id(self, index: int) -> str:
        return f"row-{index}"


class _BackfillProvider:
    """Materializer view transform: one text view in, extended text out."""

    output = TextView.SPEAKERS

    def __init__(self, device: str = "") -> None:
        self.device = device

    def __call__(self, views):
        return {TextView.SPEAKERS: views[TextView.TEXT] + "!"}

    def close(self) -> None:
        return None


def _backfill_factory():
    return _BackfillSource()


def _backfill_provider_factory(device: str):
    return _BackfillProvider(device=device)


_BACKFILL_OUT_VIEW = TextView.SPEAKERS


def _backfill_facts(sample):
    return {
        KEY: len(sample[(Role.DEFAULT, Modality.TEXT)].views[_BACKFILL_OUT_VIEW])
    }


def test_backfill_resumes_partial_catalog_after_input_growth(tmp_path):
    from anydataset.store.materialize.segments import (
        backfill_catalog_metadata,
        open_segmented_dataset,
    )

    def plain_fragment(indexes):
        records = [
            (i, {(Role.DEFAULT, Modality.TEXT): TextItem(views={TextView.TEXT: "x" * i})})
            for i in indexes
        ]
        name = "-".join(map(str, indexes))
        DatasetFragmentWriter(
            fragments / name,
            dataset_id="data",
            fragment_id=name,
        ).write(records)

    def run_backfill():
        return backfill_catalog_metadata(
            root=root,
            dataset=_BackfillSource(),
            dataset_id="data",
            split=None,
            provenance={},
            fields=FIELDS,
            metadata_fn=facts,
            block_samples=4,
            publish_interval=3,
        )

    root, fragments = tmp_path / "output", tmp_path / "fragments"
    plain = SegmentPublisher(
        root,
        fragments,
        dataset_id="data",
        split=None,
        provenance={},
        schema=SCHEMA,
        max_shard_samples=None,
        max_shard_bytes=None,
        completed=(),
        metadata_fields=None,
    )
    try:
        plain_fragment([0, 1, 2, 3, 4])
        plain.record([0, 1, 2, 3, 4])
        plain.publish()
    finally:
        plain.close()

    # First backfill covers the committed watermark and publishes snapshots
    # every publish_interval rows.
    assert run_backfill() == 5

    # The metadata-native producer appends three rows onto the backfilled
    # catalog: the publisher forks the published snapshot and live capture
    # covers only the growth (a rerun of the backfill is then a no-op).
    grown = SegmentPublisher(
        root,
        fragments,
        dataset_id="data",
        split=None,
        provenance={},
        schema=SCHEMA,
        max_shard_samples=None,
        max_shard_bytes=None,
        completed=(),
        metadata_fields=FIELDS,
        metadata_block_samples=4,
    )
    try:
        fragment(fragments, [5, 6, 7])
        grown.record([5, 6, 7])
        grown.publish()
    finally:
        grown.close()
    assert run_backfill() == 0

    reader = open_segmented_dataset(
        root,
        dataset_id="data",
        split=None,
        provenance={},
        schema=SCHEMA,
    )
    try:
        assert len(reader) == 8
        assert reader.metadata.read_many(range(8))[KEY].values.tolist() == list(range(8))
    finally:
        reader.close()
