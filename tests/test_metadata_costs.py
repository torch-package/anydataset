from __future__ import annotations

import numpy as np
import pytest

from anydataset.dataset.batching import LengthBucketOrder
from anydataset.dataset.metadata import Field
from anydataset.store import DatasetWriter
from anydataset.store.reader import read_store_dataset
from anydataset.types.item import Modality, Role, TextItem, TextView

KEY = (Role.DEFAULT, Modality.TEXT, TextView.TEXT, "num_chars")


def _sample_facts(sample):
    return {KEY: len(sample[Role.DEFAULT, Modality.TEXT].text())}


def _cost_fn(columns):
    return columns[KEY].values + 1


def _store(tmp_path, *, capture=True):
    kwargs = (
        dict(metadata_fields=(Field(KEY),), metadata_fn=_sample_facts)
        if capture
        else {}
    )
    root = DatasetWriter(tmp_path / "store").write(
        [
            {(Role.DEFAULT, Modality.TEXT): TextItem(views={TextView.TEXT: "x" * i})}
            for i in range(20)
        ],
        **kwargs,
    )
    return read_store_dataset(root)


@pytest.mark.parametrize("bucket", [False, True])
def test_planning_evaluates_batched_metadata_without_sample_access(
    tmp_path, monkeypatch, bucket
):
    dataset = _store(tmp_path)
    calls = []

    def cost_fn(columns):
        calls.append(len(columns[KEY].values))
        return _cost_fn(columns)

    monkeypatch.setattr(
        type(dataset), "__getitem__", lambda *_args: pytest.fail("planner read payload")
    )
    options = dict(planning_window=4, shuffle=False, ordered=True)
    if bucket:
        options["length_bucket"] = LengthBucketOrder(pool_size=8)
    loader = (
        dataset.loading("cost_aware")
        .costs(cost_fn, max_batch_memory=40)
        .batching(**options)
        .build()
    )
    try:
        batches = list(loader.batch_sampler)
        assert sorted(index for batch in batches for index in batch) == list(range(20))
        assert all(sum(index + 1 for index in batch) <= 40 for batch in batches)
        assert calls and max(calls) <= (8 if bucket else 4)
        assert not list(tmp_path.rglob("*.sqlite3"))
    finally:
        dataset.close()


def test_cost_fn_change_reuses_facts_without_writing_artifacts(tmp_path):
    dataset = _store(tmp_path)
    before = {
        path: (path.stat().st_size, path.stat().st_mtime_ns)
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    try:
        original = (
            dataset.loading()
            .costs(_cost_fn, max_batch_memory=40)
            .batching(shuffle=False)
            .build()
        )
        doubled = (
            dataset.loading()
            .costs(lambda columns: _cost_fn(columns) * 2, max_batch_memory=40)
            .batching(shuffle=False)
            .build()
        )
        first, second = list(original.batch_sampler), list(doubled.batch_sampler)
        assert first != second
        assert before == {
            path: (path.stat().st_size, path.stat().st_mtime_ns)
            for path in tmp_path.rglob("*")
            if path.is_file()
        }
    finally:
        dataset.close()


def test_missing_metadata_fails_without_cost_row_or_payload_fallback(
    tmp_path, monkeypatch
):
    dataset = _store(tmp_path, capture=False)
    monkeypatch.setattr(
        type(dataset), "__getitem__", lambda *_args: pytest.fail("payload fallback")
    )
    monkeypatch.setattr(
        type(dataset),
        "cost_row",
        lambda *_args: pytest.fail("legacy cost-row fallback"),
        raising=False,
    )
    loader = dataset.loading().costs(_cost_fn, max_batch_memory=10).build()
    try:
        with pytest.raises(NotImplementedError, match="metadata"):
            list(loader.batch_sampler)
    finally:
        dataset.close()


@pytest.mark.parametrize(
    "cost_fn",
    [
        lambda columns: np.zeros(len(columns[KEY].values), dtype=np.int64),
        lambda columns: np.ones((len(columns[KEY].values), 1), dtype=np.int64),
        lambda columns: np.ones(len(columns[KEY].values), dtype=np.float64),
    ],
)
def test_cost_fn_validates_integer_row_alignment(tmp_path, cost_fn):
    dataset = _store(tmp_path)
    try:
        loader = dataset.loading().costs(cost_fn, max_batch_memory=10).build()
        with pytest.raises(ValueError, match="cost_fn"):
            list(loader.batch_sampler)
    finally:
        dataset.close()
