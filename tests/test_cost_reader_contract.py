"""The loading boundary cannot execute callbacks or consume a cost stream."""

from __future__ import annotations

import pytest

from anydataset import CostSource, CostSpec
from anydataset.dataset import LoadingPlan, MapStyleABC
from anydataset.dataset.batching import _BatchSampler
from anydataset.store.binding import ViewMaterializationOptions
from anydataset.store.materialize.materializer import ViewMaterializer


class MetadataOnlyDataset(MapStyleABC):
    def __len__(self):
        return 2

    def __getitem__(self, index):
        raise AssertionError("cost planning must not read payloads")

    def cost_row(self, index):
        raise AssertionError("cost planning must not read source rows")


def forbidden_callback(row):
    raise AssertionError("training must not compute costs")


class CostForOnly:
    def cost_for(self, index, row):
        raise AssertionError("training must not invoke cost_for")


class ForbiddenIterable:
    def __iter__(self):
        raise AssertionError("training must not consume a cost iterator")


@pytest.mark.parametrize(
    "value",
    [
        forbidden_callback,
        CostSpec.from_row(forbidden_callback),
        CostSpec.from_sample(forbidden_callback),
        [1, 2],
        (1, 2),
        iter((1, 2)),
        ForbiddenIterable(),
        {0: 1, 1: 2},
        CostForOnly(),
        1,
        True,
        "cost",
    ],
)
@pytest.mark.parametrize(
    "entrance", ["builder", "constructor", "sampler", "options", "materializer"]
)
def test_rejects_legacy_cost_inputs_before_reading(value, entrance):
    dataset = MetadataOnlyDataset()
    with pytest.raises(TypeError, match="read-only CostSource"):
        if entrance == "builder":
            dataset.loading("cost_aware").costs(value, max_batch_memory=3)
        elif entrance == "constructor":
            LoadingPlan(dataset, "cost_aware", cost_source=value)
        elif entrance == "sampler":
            _BatchSampler(
                dataset,
                costs=value,
                max_batch_memory=3,
                sampler=None,
                shuffle=False,
                seed=0,
                epoch=0,
            )
        elif entrance == "options":
            ViewMaterializationOptions(costs=value, max_batch_memory=3)
        else:
            ViewMaterializer("unused", costs=value, max_batch_memory=3)


def test_reader_protocol_and_planner_never_read_rows():
    class Reader:
        def __init__(self):
            self.reads = []

        def get(self, index, *, timeout=None):
            self.reads.append(index)
            return (1, 2)[index]

    reader = Reader()
    assert isinstance(reader, CostSource)
    loader = (
        MetadataOnlyDataset()
        .loading("cost_aware")
        .costs(reader, max_batch_memory=3)
        .batching(ordered=True)
        .build()
    )
    try:
        assert reader.reads == []
        for _ in range(2):
            assert list(loader.batch_sampler) == [[0, 1]]
        assert reader.reads == [0, 1, 0, 1]
    finally:
        loader.close()


def test_producer_specs_and_old_handle_are_not_callable_adapters():
    from anydataset.dataset.cost import producer_process

    assert not callable(CostSpec.from_row(forbidden_callback))
    assert not callable(CostSpec.from_sample(forbidden_callback))
    assert not hasattr(producer_process, "_SubprocessCostProducer")
    assert not hasattr(producer_process, "_subprocess_producer_entry")
