from concurrent.futures import CancelledError
from threading import Event

import numpy as np
import pytest
from torch.utils.data import Subset

from anydataset.dataset import DatasetSegment, NamespacedConcatDataset, SegmentedDataset
from anydataset.dataset.abc import MapStyleABC
from anydataset.dataset.audit import AuditedMapDataset
from anydataset.dataset._costs import MetadataCosts
from anydataset.dataset.metadata import Column, Field, Metadata, concatenate
from anydataset.types import Modality, Role, TextView

KEY = (Role.DEFAULT, Modality.TEXT, TextView.TEXT, "num_chars")


class Window(MapStyleABC):
    def __init__(self, values):
        self.facts = Metadata.from_columns(
            (Field(KEY),), {KEY: Column(np.asarray(values, dtype=np.int64))}
        )

    @property
    def metadata(self):
        return self.facts

    def __len__(self):
        return len(self.facts)

    def __getitem__(self, index):
        raise AssertionError("metadata/planning must not read payload")

    def sample_id(self, index):
        return f"row-{index}"


def test_columns_own_inputs_and_gathers_with_nullable_vectors():
    field = Field(KEY, shape=(2,), nullable=True)
    values = np.array([[1, 2], [3, 4]], dtype=np.int64)
    valid = np.array([True, False])
    metadata = Metadata.from_columns((field,), {KEY: Column(values, valid)})
    values[:] = 99
    valid[:] = False
    column = metadata.read_many([1, 0, 0])[KEY]
    assert column.values.tolist() == [[3, 4], [1, 2], [1, 2]]
    assert column.valid.tolist() == [False, True, True]
    assert not column.values.flags.writeable and not column.valid.flags.writeable
    column.values.flags.writeable = True
    column.values[:] = 0
    assert metadata[0][KEY].tolist() == [1, 2]
    assert metadata[1][KEY] is None
    assert metadata.select(range(1, -1, -1))[1][KEY].tolist() == [1, 2]
    with pytest.raises(TypeError, match="booleans"):
        metadata.read_many([True])
    with pytest.raises(KeyError):
        metadata.read_many([], fields=[(*KEY[:3], "missing")])


@pytest.mark.parametrize(
    "fields, columns",
    [
        ((), {}),
        ((Field(KEY), Field(KEY)), {KEY: Column(np.array([1]))}),
        ((Field(KEY),), {KEY: Column(np.array([1.5]))}),
        ((Field(KEY, shape=(2,)),), {KEY: Column(np.array([1, 2]))}),
        ((Field(KEY),), {KEY: Column(np.array([1]), np.array([False]))}),
    ],
)
def test_columns_reject_invalid_schema(fields, columns):
    with pytest.raises(ValueError):
        Metadata.from_columns(fields, columns)


def test_concat_batches_each_part_and_preserves_order_duplicates_and_nulls():
    calls = []

    class Tracked(Metadata):
        @property
        def fields(self):
            return (Field(KEY, nullable=True),)

        def __len__(self):
            return 2

        def read_many(self, indexes, *, fields=None):
            calls.append(tuple(indexes))
            return {KEY: Column(np.asarray(indexes, dtype=np.int64))}

    joined = concatenate((Tracked(), Tracked()))
    result = joined.read_many([3, 0, -1, 1])[KEY]
    assert result.values.tolist() == [1, 0, 1, 1]
    assert result.valid.tolist() == [True] * 4
    assert calls == [(0, 1), (1, 1)]
    assert len(joined.read_many([])[KEY].values) == 0
    with pytest.raises(ValueError, match="identical"):
        concatenate((Tracked(), Window([1]).metadata))


@pytest.mark.parametrize("segmented", [False, True])
def test_dataset_composition_and_audited_subset_project_metadata(segmented):
    first, second = Window([2, 3]), Window([5, 7])
    dataset = (
        SegmentedDataset(
            (DatasetSegment("a", 0, 2, first), DatasetSegment("b", 2, 2, second)),
            sealed=True,
        )
        if segmented
        else NamespacedConcatDataset((("a", first), ("b", second)))
    )
    audited = AuditedMapDataset(
        Subset(Subset(dataset, [3, 0, 2]), [2, 0, 2]), name="facts"
    )
    assert audited.metadata.read_many([1, 0, 2])[KEY].values.tolist() == [7, 5, 5]


def test_streaming_caller_can_release_each_bounded_window_after_planning():
    stream = iter(range(1, 13))
    counts = []
    for _ in range(3):
        dataset = Window([next(stream) for _ in range(4)])
        before = dataset.metadata.read_many(range(4))[KEY].values
        loader = (
            dataset.loading()
            .costs(lambda columns: columns[KEY].values, max_batch_memory=24)
            .batching(shuffle=False, planning_window=4)
            .build()
        )
        batches = list(loader.batch_sampler)
        assert sorted(i for batch in batches for i in batch) == list(range(4))
        assert all(sum(before[batch]) <= 24 for batch in batches)
        counts.append(sum(len(batch) for batch in batches))
        loader.batch_sampler.close()
    assert counts == [4, 4, 4]


def test_metadata_cost_cancellation_before_and_after_callback():
    cancel = Event()
    dataset = Window([2, 3])

    def cost_fn(columns):
        cancel.set()
        return columns[KEY].values

    costs = MetadataCosts(dataset, cost_fn)
    with pytest.raises(CancelledError):
        costs._wait_for_cancelable([0, 1], cancel_event=cancel)
    dataset.facts = None
    with pytest.raises(CancelledError):
        costs._wait_for_cancelable([0], cancel_event=cancel)


def test_qualified_translation_dataset_retains_metadata():
    from anydataset._translation.dataset import QualifiedDataset

    source = Window([4, 8])
    qualified = QualifiedDataset(source, branch_id="translated")
    assert qualified.metadata.read_many([1, 0])[KEY].values.tolist() == [8, 4]
    assert qualified.sample_id(0) == "translated:row-0"
    qualified.close()
    with pytest.raises(RuntimeError, match="closed"):
        _ = qualified.metadata
