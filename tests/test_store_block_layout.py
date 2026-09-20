from __future__ import annotations

import logging
from functools import partial
from itertools import islice
from multiprocessing import get_context

import numpy as np
import pytest
from torch.utils.data import IterableDataset

from anydataset.dataset import MapStyleABC
from anydataset.dataset.metadata import Field
from anydataset.store import DatasetWriter, pack_store
from anydataset.store.part.commit import commit_store_parts
from anydataset.store.part.dispatch import _BlockSampler
from anydataset.store.part.writer import DatasetPartWriter
from anydataset.store.payload.integrity import validate_store_payloads
from anydataset.store.reader import read_store_dataset
from anydataset.types.item import Modality, Role, TextItem, TextView

REF = (Role.DEFAULT, Modality.TEXT)
VALUE = (*REF, TextView.TEXT, "index")
PAIRS = (*REF, TextView.TEXT, "pairs")
FIELDS = (Field(VALUE), Field(PAIRS, dtype="utf8", shape=(None, 2)))


def sample(index):
    return {REF: TextItem(views={TextView.TEXT: str(index)})}


class Rows(MapStyleABC):
    def __init__(self, count=259):
        self.count = count

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if not 0 <= index < self.count:
            raise IndexError(index)
        return sample(index)

    def sample_id(self, index):
        return f"original:{index}"


class Stream(IterableDataset):
    # Even a sized IterableDataset must keep its native shard path.
    def __init__(self, count=259):
        self.count = count

    def __len__(self):
        return self.count

    def __iter__(self):
        yield from (sample(i) for i in range(self.count))

    def iter_shard(self, num_shards, shard_id, *, allow_scan_fallback=False):
        for i in range(shard_id, self.count, num_shards):
            yield i, sample(i)

    def sample_id(self, index):
        return f"original:{index}"


class FailingRows(Rows):
    def __getitem__(self, index):
        if index == 65:
            raise RuntimeError("failed inside claimed block")
        return super().__getitem__(index)


def facts(row):
    index = int(row[REF].text())
    return {VALUE: index, PAIRS: [(str(index), f"译文{index}")]}


def unit_cost(columns):
    return np.ones_like(columns[VALUE].values)


def plans(dataset, *, shuffle=False, ordered=False, batch_size=8, cost=False):
    plan = dataset.loading().batching(
        batch_size=batch_size,
        max_batch_samples=batch_size,
        planning_window=32,
        shuffle=shuffle,
        ordered=ordered,
        seed=7,
    )
    if cost:
        plan = plan.costs(unit_cost, max_batch_memory=batch_size)
    loader = plan.build()
    try:
        return list(loader.batch_sampler)
    finally:
        loader.batch_sampler.close()


@pytest.mark.parametrize("factory,workers", [(Rows, 0), (Rows, 2), (Stream, 2)])
def test_parallel_layout_preserves_order_payload_ids_metadata(
    tmp_path, factory, workers
):
    root = DatasetWriter(
        tmp_path / "store", num_shards=3, num_workers=workers, max_shard_samples=64
    ).write(dataset_factory=factory, metadata_fields=FIELDS, metadata_fn=facts)
    validate_store_payloads((root,))
    with read_store_dataset(root) as dataset:
        assert len(dataset) == 259
        assert dataset.sample_ids(range(259)) == tuple(
            f"original:{i}" for i in range(259)
        )
        assert [dataset[i][REF].text() for i in range(259)] == list(
            map(str, range(259))
        )
        indexes = [258, 0, 64, 127, 200]
        values = dataset.metadata.read_many(indexes)
        assert values[VALUE].values.tolist() == indexes
        assert values[PAIRS].values.tolist() == [
            ((str(i), f"译文{i}"),) for i in indexes
        ]
        for shuffle in (False, True):
            for ordered in (False, True):
                batches = plans(dataset, shuffle=shuffle, ordered=ordered, cost=True)
                assert len(batches) == 33
                assert sorted(i for batch in batches for i in batch) == list(range(259))
                if not shuffle and ordered:
                    assert [i for batch in batches for i in batch] == list(range(259))


def legacy_store(tmp_path, count=256):
    for rank in range(2):
        DatasetPartWriter(
            tmp_path / "parts" / f"part-{rank}",
            dataset_id="legacy",
            shard_id=rank,
            num_shards=2,
            max_shard_samples=64,
            metadata_fields=FIELDS,
            metadata_fn=facts,
        ).write((i, f"original:{i}", sample(i)) for i in range(rank, count, 2))
    return commit_store_parts(
        tmp_path / "legacy", tmp_path / "parts", dataset_id="legacy"
    )


def test_legacy_trap_warning_and_raw_pack_repair(tmp_path, caplog, monkeypatch):
    caplog.set_level(logging.INFO)
    source = legacy_store(tmp_path)
    assert "mean_run_samples=1.00" in caplog.text
    assert "Interleaved payload layout" in caplog.text
    with read_store_dataset(source) as old:
        assert len(plans(old, shuffle=True)) == 32
        for ordered in (False, True):
            caplog.clear()
            assert len(plans(old, ordered=ordered)) == 256
            assert caplog.text.count("128 consecutive singleton groups") == 1
        caplog.clear()
        assert len(plans(old, batch_size=1)) == 256
        assert "singleton groups" not in caplog.text
        before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
        with monkeypatch.context() as patch:
            patch.setattr(
                type(old), "__getitem__", lambda *_: pytest.fail("pack decoded payload")
            )
            packed = pack_store(source, tmp_path / "packed", max_shard_samples=64)
        assert before == {p: p.read_bytes() for p in before}
        assert old[0][REF].text() == "0"
        with read_store_dataset(packed) as new:
            for shuffle in (False, True):
                batches = plans(new, shuffle=shuffle, ordered=True, cost=True)
                assert len(batches) == 32
            assert new.sample_ids(range(256)) == old.sample_ids(range(256))
            assert new.metadata.read_many(range(256))[VALUE].values.tolist() == list(
                range(256)
            )
            assert new.metadata.read_many([255])[PAIRS].values.tolist() == [
                (("255", "译文255"),)
            ]
            assert [new[i][REF].text() for i in range(256)] == list(
                map(str, range(256))
            )
        validate_store_payloads((packed,))


@pytest.mark.parametrize("count", [0, 1, 5])
def test_empty_and_partial_blocks_with_more_workers_than_blocks(tmp_path, count):
    root = DatasetWriter(tmp_path / "store", num_shards=3, max_shard_samples=4).write(
        dataset_factory=partial(Rows, count), metadata_fields=FIELDS, metadata_fn=facts
    )
    with read_store_dataset(root) as dataset:
        assert len(dataset) == count
        assert [dataset[i][REF].text() for i in range(count)] == list(
            map(str, range(count))
        )


def test_block_failure_keeps_output_unpublished(tmp_path):
    output = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="failed inside claimed block"):
        DatasetWriter(output, num_shards=3, max_shard_samples=64).write(
            dataset_factory=FailingRows
        )
    assert not (output / ".ready").exists()
    assert not list(output.iterdir())
    assert not list(tmp_path.glob(".failed-parts-*"))


def growing_rows(marker, initial):
    if marker.exists():
        return Rows(initial + 5)
    marker.touch()
    return Rows(initial)


@pytest.mark.parametrize("initial", [0, 5])
def test_parallel_writer_pins_even_an_empty_setup_prefix(tmp_path, initial):
    root = DatasetWriter(tmp_path / "store", num_shards=2, max_shard_samples=4).write(
        dataset_factory=partial(growing_rows, tmp_path / "opened", initial)
    )
    with read_store_dataset(root) as dataset:
        assert len(dataset) == initial
        assert [dataset[i][REF].text() for i in range(initial)] == list(
            map(str, range(initial))
        )


def test_claims_are_bounded_disjoint_and_allow_uneven_worker_progress():
    claim = get_context("spawn").Value("q", 0)
    first = iter(_BlockSampler(23, 4, claim))
    second = iter(_BlockSampler(23, 4, claim))
    a = list(islice(first, 4))
    b = list(islice(second, 8))
    assert a == list(range(4))
    assert b == list(range(4, 12))
    a.extend(first)
    b.extend(second)
    assert sorted(a + b) == list(range(23))
    assert claim.value == 23


def test_diagnostic_does_not_scan_ahead_and_closes_source(monkeypatch):
    closed = []

    def groups():
        try:
            yield range(1)
            pytest.fail("unrequested group was scanned")
        finally:
            closed.append(True)

    source = groups()
    dataset = Rows(259)
    monkeypatch.setattr(dataset, "_shuffle", lambda **_: source)
    loader = dataset.loading().batching(batch_size=8, shuffle=False).build()
    iterator = loader.batch_sampler._dataset_index_groups()
    try:
        assert list(next(iterator)) == [0]
    finally:
        iterator.close()
        loader.batch_sampler.close()
    assert closed == [True]


def test_pack_requires_new_output_and_preserves_source_on_error(tmp_path):
    source = DatasetWriter(tmp_path / "source").write([sample(0)])
    for output in (source, source / "nested"):
        with pytest.raises(ValueError):
            pack_store(source, output)
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    marker = occupied / "keep"
    marker.write_text("keep")
    with pytest.raises(ValueError, match="must be empty"):
        pack_store(source, occupied)
    assert marker.read_text() == "keep"
