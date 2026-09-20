from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, cast

import pytest

from anydataset.dataset import DatasetSegment
from anydataset.dataset._segment import dataset_segments
from anydataset.dataset._shuffle import shuffle_prefix
from anydataset.dataset.abc import MapStyleABC
from anydataset.store.materialize import segments as segment_module
from anydataset.store.materialize.segments import (
    FixedSegmentDataset,
    LiveSegmentDataset,
    SegmentCatalog,
    SegmentEntry,
    open_live_segmented_dataset,
    open_segmented_dataset,
    write_catalog,
)
from anydataset.types import AudioReq, AudioView, Modality, Role, Sample, Schema


_SCHEMA = cast(
    Schema,
    {
        (Role.DEFAULT, Modality.AUDIO): AudioReq(
            views=frozenset({AudioView.LONGCAT}),
            meta=frozenset(),
        )
    },
)
_PROVENANCE = {"input_id": "source-v1"}


class _ClosableSegmentStore(MapStyleABC):
    def __init__(self, sample_id: str) -> None:
        self._sample_id = sample_id
        self.close_calls = 0
        self.identity_batches: list[tuple[int, ...]] = []

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> Sample:
        if index not in (0, -1):
            raise IndexError(index)
        return cast(Sample, {})

    def sample_id(self, index: int) -> str:
        if index not in (0, -1):
            raise IndexError(index)
        return self._sample_id

    def sample_ids(self, indexes) -> tuple[str, ...]:
        positions = tuple(indexes)
        self.identity_batches.append(positions)
        return tuple(self.sample_id(index) for index in positions)

    def cost_row(self, index: int) -> str:
        return self.sample_id(index)

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        del shuffle, seed, epoch
        if num_replicas != 1 or rank != 0:
            raise AssertionError("segment source must request one complete plan")
        yield (0,)

    def close(self) -> None:
        self.close_calls += 1
        if self.close_calls > 1:
            raise AssertionError("segment store must be closed exactly once")


class _UndercoveredSegmentDataset(MapStyleABC):
    def __init__(self) -> None:
        store = _ClosableSegmentStore("fixed-0")
        self._segments = (DatasetSegment("fixed-0", 0, 1, store),)

    @property
    def segments(self) -> tuple[DatasetSegment, ...]:
        return self._segments

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> Sample:
        if index not in (0, 1, -1, -2):
            raise IndexError(index)
        return cast(Sample, {})


def test_segmented_readers_do_not_eagerly_open_large_catalogs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    root = tmp_path / "output"
    _write_catalog(root, 1200)

    def fail_open(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError("catalog open must not open a physical segment store")

    monkeypatch.setattr(segment_module, "_validate_segment_store", fail_open)
    fixed = open_segmented_dataset(
        root,
        dataset_id="train",
        split="train",
        provenance=_PROVENANCE,
        schema=_SCHEMA,
    )
    live = open_live_segmented_dataset(
        root,
        dataset_id="train",
        split="train",
        provenance=_PROVENANCE,
        schema=_SCHEMA,
    )
    try:
        assert isinstance(fixed, FixedSegmentDataset)
        assert isinstance(live, LiveSegmentDataset)
        assert len(fixed) == 1200
        assert len(live) == 1200
        assert len(live.segments) == 1200
    finally:
        fixed.close()
        live.close()


def test_live_segment_refresh_caches_unchanged_catalog_parse(
    tmp_path: Path,
    monkeypatch,
) -> None:
    root = tmp_path / "output"
    _write_catalog(root, 1200)
    reads = 0
    original_read_json = segment_module.read_json

    def counted_read_json(path: Path) -> Any:
        nonlocal reads
        reads += 1
        return original_read_json(path)

    monkeypatch.setattr(segment_module, "read_json", counted_read_json)
    live = open_live_segmented_dataset(
        root,
        dataset_id="train",
        split="train",
        provenance=_PROVENANCE,
        schema=_SCHEMA,
    )
    try:
        assert reads == 1
        for _ in range(5):
            assert len(live) == 1200
            assert live.catalog_sealed is False
        assert reads == 1

        _write_catalog(root, 1201)
        assert len(live) == 1200
        live.refresh()
        assert len(live) == 1201
        assert reads == 2
    finally:
        live.close()


def test_live_segment_refresh_rejects_catalog_shrink(tmp_path: Path) -> None:
    root = tmp_path / "output"
    _write_catalog(root, 2)
    live = open_live_segmented_dataset(
        root,
        dataset_id="train",
        split="train",
        provenance=_PROVENANCE,
        schema=_SCHEMA,
    )
    try:
        _write_catalog(root, 1)
        with pytest.raises(ValueError, match="catalog prefix changed"):
            live.refresh()
    finally:
        live.close()


def test_live_segment_refresh_rejects_catalog_prefix_replacement(
    tmp_path: Path,
) -> None:
    root = tmp_path / "output"
    _write_catalog(root, 2)
    live = open_live_segmented_dataset(
        root,
        dataset_id="train",
        split="train",
        provenance=_PROVENANCE,
        schema=_SCHEMA,
    )
    try:
        write_catalog(
            root,
            SegmentCatalog(
                dataset_id="train",
                split="train",
                provenance=_PROVENANCE,
                entries=(
                    SegmentEntry(
                        revision=0,
                        start=0,
                        sample_count=1,
                        store_path="segments/replaced",
                    ),
                    SegmentEntry(
                        revision=1,
                        start=1,
                        sample_count=1,
                        store_path="segments/00000001-000000000001-000000000002",
                    ),
                ),
            ),
        )
        with pytest.raises(ValueError, match="catalog prefix changed"):
            live.refresh()
    finally:
        live.close()


def test_segment_store_pool_bounds_resources_and_reuses_committed_prefix(
    tmp_path: Path,
    monkeypatch,
) -> None:
    root = tmp_path / "output"
    _write_catalog(root, 12)
    opened: list[_ClosableSegmentStore] = []

    def open_store(path: Path, **kwargs: Any) -> Any:
        del kwargs
        store = _ClosableSegmentStore(path.name)
        opened.append(store)
        return store

    catalog_reads = 0
    original_load_catalog = segment_module.load_catalog

    def counted_catalog(*args: Any, **kwargs: Any) -> Any:
        nonlocal catalog_reads
        catalog_reads += 1
        return original_load_catalog(*args, **kwargs)

    monkeypatch.setattr(segment_module, "_validate_segment_store", open_store)
    monkeypatch.setattr(segment_module, "load_catalog", counted_catalog)
    live = open_live_segmented_dataset(
        root,
        dataset_id="train",
        split="train",
        provenance=_PROVENANCE,
        schema=_SCHEMA,
    )
    try:
        assert catalog_reads == 1
        catalog_reads = 0
        assert live.sample_ids((11, 0, 11, 1)) == (
            "00000011-000000000011-000000000012",
            "00000000-000000000000-000000000001",
            "00000011-000000000011-000000000012",
            "00000001-000000000001-000000000002",
        )
        assert catalog_reads == 0
        assert [store.identity_batches for store in opened] == [
            [(0, 0)],
            [(0,)],
            [(0,)],
        ]
        for index in range(12):
            assert live.sample_id(index)
        assert len(opened) == 13
        assert sum(store.close_calls == 0 for store in opened) == 8

        catalog_reads = 0
        assert live[0] == {}
        assert live.sample_id(1)
        assert catalog_reads == 0
    finally:
        live.close()

    assert all(store.close_calls == 1 for store in opened)


def test_live_segment_shuffle_delegates_and_caps_prefix(
    tmp_path: Path,
    monkeypatch,
) -> None:
    root = tmp_path / "output"
    _write_catalog(root, 3)
    opened: list[_ClosableSegmentStore] = []

    def open_store(path: Path, **kwargs: Any) -> Any:
        del kwargs
        store = _ClosableSegmentStore(path.name)
        opened.append(store)
        return store

    monkeypatch.setattr(segment_module, "_validate_segment_store", open_store)
    live = open_live_segmented_dataset(
        root,
        dataset_id="train",
        split="train",
        provenance=_PROVENANCE,
        schema=_SCHEMA,
    )
    try:
        with shuffle_prefix(2):
            groups = tuple(
                tuple(group)
                for group in live._shuffle(
                    shuffle=False,
                    seed=0,
                    epoch=0,
                    num_replicas=1,
                    rank=0,
                )
            )
        assert groups == ((0,), (1,))
        assert len(opened) == 2
    finally:
        live.close()


def test_live_segment_shuffle_broadcasts_setup_prefix(
    tmp_path: Path,
    monkeypatch,
) -> None:
    root = tmp_path / "output"
    _write_catalog(root, 3)
    opened: list[_ClosableSegmentStore] = []
    broadcasts: list[int] = []

    def open_store(path: Path, **kwargs: Any) -> Any:
        del kwargs
        store = _ClosableSegmentStore(path.name)
        opened.append(store)
        return store

    def broadcast(length: int) -> int:
        broadcasts.append(length)
        return 2

    monkeypatch.setattr(segment_module, "_validate_segment_store", open_store)
    monkeypatch.setattr(segment_module, "broadcast_rank_length", broadcast)
    live = open_live_segmented_dataset(
        root,
        dataset_id="train",
        split="train",
        provenance=_PROVENANCE,
        schema=_SCHEMA,
    )
    try:
        setup_prefix = live._planning_length()
        assert setup_prefix == 2
        with shuffle_prefix(setup_prefix):
            groups = tuple(
                tuple(group)
                for group in live._shuffle(
                    shuffle=False,
                    seed=0,
                    epoch=0,
                    num_replicas=1,
                    rank=0,
                )
            )
        assert groups == ((0,), (1,))
        assert broadcasts == [3]
        assert len(opened) == 2
    finally:
        live.close()


def test_live_segment_shuffle_waits_for_setup_prefix_when_reader_lags(
    tmp_path: Path,
    monkeypatch,
) -> None:
    root = tmp_path / "output"
    _write_catalog(root, 2)
    opened: list[_ClosableSegmentStore] = []

    def open_store(path: Path, **kwargs: Any) -> Any:
        del kwargs
        store = _ClosableSegmentStore(path.name)
        opened.append(store)
        return store

    monkeypatch.setattr(segment_module, "_validate_segment_store", open_store)
    live = open_live_segmented_dataset(
        root,
        dataset_id="train",
        split="train",
        provenance=_PROVENANCE,
        schema=_SCHEMA,
        poll_interval=0.001,
    )
    waits: list[int] = []
    original_wait = live._wait_for

    def wait(target: int) -> None:
        waits.append(target)
        _write_catalog(root, 3)
        original_wait(target)

    live._wait_for = wait
    try:
        with shuffle_prefix(3):
            with pytest.warns(RuntimeWarning, match="not committed yet"):
                groups = tuple(
                    tuple(group)
                    for group in live._shuffle(
                        shuffle=False,
                        seed=0,
                        epoch=0,
                        num_replicas=1,
                        rank=0,
                    )
                )
        assert groups == ((0,), (1,), (2,))
        assert waits == [3]
    finally:
        live.close()


def test_dataset_segments_observes_live_growth_without_mixing_snapshots(
    tmp_path: Path,
    monkeypatch,
) -> None:
    root = tmp_path / "output"
    _write_catalog(root, 1)
    live = open_live_segmented_dataset(
        root,
        dataset_id="train",
        split="train",
        provenance=_PROVENANCE,
        schema=_SCHEMA,
    )
    original_load_catalog = segment_module.load_catalog
    catalog_reads = 0

    def grow_after_catalog_read(*args: Any, **kwargs: Any) -> Any:
        nonlocal catalog_reads
        catalog = original_load_catalog(*args, **kwargs)
        catalog_reads += 1
        if catalog_reads == 1:
            _write_catalog(root, 2)
        return catalog

    monkeypatch.setattr(segment_module, "load_catalog", grow_after_catalog_read)
    try:
        assert len(dataset_segments(live, fallback_segment_id="fallback")) == 1
        assert catalog_reads == 0
        live.refresh()
        assert len(live) == 1
        assert catalog_reads == 1
        live.refresh()
        segments = dataset_segments(live, fallback_segment_id="fallback")
        assert [segment.segment_id for segment in segments] == [
            "materialized-0",
            "materialized-1",
        ]
        assert catalog_reads == 2
        assert len(live) == 2
    finally:
        live.close()


def test_dataset_segments_keeps_fixed_coverage_strict() -> None:
    with pytest.raises(
        ValueError,
        match="segments do not cover the complete logical dataset",
    ):
        dataset_segments(
            _UndercoveredSegmentDataset(),
            fallback_segment_id="fallback",
        )


def _write_catalog(root: Path, count: int) -> None:
    entries = tuple(
        SegmentEntry(
            revision=index,
            start=index,
            sample_count=1,
            store_path=f"segments/{index:08d}-{index:012d}-{index + 1:012d}",
        )
        for index in range(count)
    )
    write_catalog(
        root,
        SegmentCatalog(
            dataset_id="train",
            split="train",
            provenance=_PROVENANCE,
            entries=entries,
        ),
    )
