from __future__ import annotations

import json
import multiprocessing
import os
import pickle
import unittest
from array import array
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, cast
from unittest import mock

from torch.utils.data import IterableDataset

from anydataset._runtime.parallel import (
    CostAwareSampleIndexDataset,
    DeviceWorker,
    GlobalIndexSampler,
    MapStyleSampleIndexDataset,
    RuntimeSampleIndexDataset,
    SelectedIndexSampler,
    SourceIndexSampler,
    cuda_worker_visibility,
    cost_aware_sample_index_loader,
    isolated_worker_device,
    iter_shard,
    map_style_sample_index_loader,
    multiprocessing_context,
    _cap_selected_indexes,
    restore_environment,
    sample_index_loader,
    set_isolated_worker_environment,
    set_single_worker_environment,
    validate_process_parent,
    worker_configs,
)
from anydataset._runtime.sharding import (
    runtime_rank,
    validate_distributed_shard_override,
)
from anydataset._runtime.resume import CompactIndexes, missing_indexes
from anydataset.dataset import CostBatching, IterableAnyDataset
from anydataset import Source, Spec
from anydataset.dataset._shuffle import planned_shuffle_length


class ParallelRuntimeTest(unittest.TestCase):
    def test_cost_loader_rejects_oversized_drop_mode(self):
        with self.assertRaisesRegex(ValueError, "drop_oversized=False"):
            cost_aware_sample_index_loader(
                _DatasetFactory(1),
                costs=None,
                max_batch_memory=1,
                max_batch_samples=1,
                cost_batching=CostBatching(drop_oversized=True),
                num_workers=0,
            )

    def test_multiprocessing_context_rejects_fork_with_multiple_threads(self):
        with mock.patch(
            "anydataset._runtime.parallel.threading.active_count", return_value=2
        ):
            with self.assertRaisesRegex(RuntimeError, "fork is not allowed"):
                multiprocessing_context("fork")

    def test_multiprocessing_context_allows_fork_with_one_thread(self):
        with mock.patch(
            "anydataset._runtime.parallel.threading.active_count", return_value=1
        ):
            context = multiprocessing_context("fork")
        self.assertEqual(context.get_start_method(), "fork")

    def test_multiprocessing_context_rejects_fork_with_cost_producer(self):
        with (
            mock.patch(
                "anydataset.dataset.audit.active_cost_producer_thread",
                return_value=True,
            ),
            mock.patch(
                "anydataset._runtime.parallel.threading.active_count",
                return_value=1,
            ),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "forked worker processes.*active CostProducer.*spawn",
            ):
                multiprocessing_context("fork")

    def test_iter_shard_accepts_dense_global_indexes(self):
        rows = ((1, "one"), (3, "three"))

        self.assertEqual(list(iter_shard(_ShardedDataset(rows), 2, 1)), list(rows))

    def test_runtime_sample_index_dataset_rejects_legacy_iterable_shard(self):
        dataset = _LegacyIterableDataset(
            spec=Spec(source=Source.HF, path="/tmp/missing"),
        )
        dataset._dataset = [{"value": index} for index in range(4)]
        with mock.patch.dict(
            os.environ,
            {"ANYDATASET_SHARD_COUNT": "2", "ANYDATASET_SHARD_INDEX": "1"},
            clear=False,
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "requires a source-native.*contract",
            ):
                list(RuntimeSampleIndexDataset(lambda: dataset))

    def test_iter_shard_rejects_legacy_iterable_scan_by_default(self):
        dataset = _LegacyIterableDataset(
            spec=Spec(source=Source.HF, path="/tmp/missing"),
        )
        dataset._dataset = [{"value": index} for index in range(4)]

        with self.assertRaisesRegex(
            RuntimeError,
            "requires a source-native.*contract",
        ):
            list(iter_shard(dataset, 2, 1))

        self.assertEqual(
            list(iter_shard(dataset, 1, 0)),
            [
                (0, {"value": 0}),
                (1, {"value": 1}),
                (2, {"value": 2}),
                (3, {"value": 3}),
            ],
        )

    def test_strict_iterable_shard_does_not_probe_length(self):
        dataset = _LengthProbeIterableDataset()

        self.assertEqual(
            list(iter_shard(dataset, 2, 1, allow_scan_fallback=False)),
            [(1, "one")],
        )

    def test_iter_shard_native_map_defers_length_probe_until_exhaustion(self):
        dataset = _LengthProbeMapShardedDataset()

        rows = iter(iter_shard(dataset, 2, 1))

        self.assertEqual(next(rows), (1, "one"))
        with self.assertRaisesRegex(AssertionError, "must defer length"):
            next(rows)

    def test_iter_shard_rejects_malformed_global_indexes(self):
        cases = (
            (None, TypeError, "return an iterable"),
            (([1, "one"],), TypeError, "tuples"),
            (((True, "one"),), TypeError, "integers"),
            (((3, "three"),), ValueError, "expected 1, got 3"),
            (
                ((1, "one"), (1, "duplicate")),
                ValueError,
                "expected 3, got 1",
            ),
        )

        for rows, error, message in cases:
            with self.subTest(rows=rows):
                with self.assertRaisesRegex(error, message):
                    list(iter_shard(_ShardedDataset(rows), 2, 1))

    def test_iter_shard_validates_known_map_style_tail(self):
        with self.assertRaisesRegex(ValueError, "stopped before index 3"):
            list(iter_shard(_SizedShardedDataset(((1, "one"),)), 2, 1))
        with self.assertRaisesRegex(ValueError, "extra index 5"):
            list(
                iter_shard(
                    _SizedShardedDataset(((1, "one"), (3, "three"), (5, "five"))),
                    2,
                    1,
                )
            )

    def test_global_index_sampler_shards_by_rank(self):
        sampler = GlobalIndexSampler(sample_count=8, num_shards=3, shard_id=1)

        self.assertEqual(list(sampler), [1, 4, 7])
        self.assertEqual(len(sampler), 3)

    def test_selected_index_sampler_shards_missing_indexes_by_rank(self):
        sampler = SelectedIndexSampler((2, 5, 9, 12), num_shards=2, shard_id=1)

        self.assertEqual(list(sampler), [5, 12])
        self.assertEqual(len(sampler), 2)

    def test_selected_index_sampler_identity_covers_large_sequence_contents(self):
        first = SelectedIndexSampler(
            tuple(range(5_000)),
            num_shards=2,
            shard_id=0,
        )
        second = SelectedIndexSampler(
            (*range(4_999), 6_000),
            num_shards=2,
            shard_id=1,
        )

        self.assertNotEqual(first.planner_identity(), second.planner_identity())

    def test_selected_index_sampler_identity_is_rank_invariant(self):
        first_rank = SelectedIndexSampler((1, 3, 8), num_shards=2, shard_id=0)
        second_rank = SelectedIndexSampler((1, 3, 8), num_shards=2, shard_id=1)
        other_topology = SelectedIndexSampler((1, 3, 8), num_shards=3, shard_id=0)

        self.assertEqual(first_rank.planner_identity(), second_rank.planner_identity())
        self.assertNotEqual(
            first_rank.planner_identity(), other_topology.planner_identity()
        )

    def test_selected_index_sampler_snapshots_mutable_indexes(self):
        indexes = [1, 3, 8]
        sampler = SelectedIndexSampler(indexes, num_shards=1, shard_id=0)
        identity = sampler.planner_identity()

        indexes[1] = 4

        self.assertEqual(list(sampler), [1, 3, 8])
        self.assertEqual(sampler.planner_identity(), identity)

    def test_compact_indexes_snapshot_constructor_array(self):
        indexes = array("q", (1, 3, 8))
        compact = CompactIndexes(10, indexes)
        sampler = SelectedIndexSampler(compact, num_shards=1, shard_id=0)
        identity = sampler.planner_identity()

        indexes[1] = 4

        self.assertEqual(list(sampler), [1, 3, 8])
        self.assertEqual(sampler.planner_identity(), identity)

    def test_selected_index_sampler_identity_covers_compact_contents(self):
        first = CompactIndexes(10, array("q", (1, 3, 8)))
        second = CompactIndexes(10, array("q", (1, 4, 8)))

        self.assertNotEqual(
            SelectedIndexSampler(first, 1, 0).planner_identity(),
            SelectedIndexSampler(second, 1, 0).planner_identity(),
        )

    def test_selected_index_sampler_identity_covers_complement_contents(self):
        first = missing_indexes(frozenset({1, 3}), 10)
        second = missing_indexes(frozenset({1, 4}), 10)

        self.assertNotEqual(
            SelectedIndexSampler(first, 1, 0).planner_identity(),
            SelectedIndexSampler(second, 1, 0).planner_identity(),
        )

    def test_selected_index_sampler_identity_covers_selected_view_contents(self):
        first = _cap_selected_indexes((0, 2, 4, 8), 6, changed=True)
        second = _cap_selected_indexes((0, 3, 4, 8), 6, changed=True)

        self.assertNotEqual(
            SelectedIndexSampler(first, 1, 0).planner_identity(),
            SelectedIndexSampler(second, 1, 0).planner_identity(),
        )

    def test_selected_index_sampler_hashes_during_validation_scan(self):
        class CountingIndexes:
            def __init__(self, count: int) -> None:
                self.size = count
                self.reads = 0

            def __len__(self) -> int:
                return self.size

            def __getitem__(self, index: int) -> int:
                if index < 0:
                    index += self.size
                if index < 0 or index >= self.size:
                    raise IndexError(index)
                self.reads += 1
                return index

        indexes = CountingIndexes(5_000)
        sampler = SelectedIndexSampler(
            cast(Sequence[int], indexes),
            num_shards=1,
            shard_id=0,
        )

        self.assertEqual(indexes.reads, 5_000)
        sampler.planner_identity()
        self.assertEqual(indexes.reads, 5_000)

        view_indexes = CountingIndexes(5_000)
        view = _cap_selected_indexes(
            cast(Sequence[int], view_indexes),
            2_500,
            changed=True,
        )
        reads_after_cap = view_indexes.reads
        SelectedIndexSampler(view, num_shards=1, shard_id=0).planner_identity()
        self.assertEqual(view_indexes.reads, reads_after_cap)

    def test_selected_index_sampler_accepts_compact_range(self):
        sampler = SelectedIndexSampler(
            range(20_000_000),
            num_shards=4,
            shard_id=3,
        )

        self.assertEqual(len(sampler), 5_000_000)
        self.assertEqual(next(iter(sampler)), 3)

    def test_selected_index_sampler_does_not_scan_lazy_complement(self):
        indexes = missing_indexes(frozenset({1, 4}), 20_000_000)

        with mock.patch.object(
            type(indexes),
            "__iter__",
            side_effect=AssertionError("lazy complement was scanned"),
        ):
            sampler = SelectedIndexSampler(indexes, num_shards=2, shard_id=0)
            first = next(iter(sampler))

        self.assertEqual(len(sampler), 9_999_999)
        self.assertEqual(first, 0)

    def test_cap_selected_indexes_keeps_large_range_compact(self):
        indexes = _cap_selected_indexes(
            range(2_000_000),
            1_000_000,
            changed=True,
        )

        self.assertIsInstance(indexes, range)
        self.assertEqual(len(indexes), 1_000_000)
        self.assertEqual(indexes[-1], 999_999)

    def test_cap_selected_indexes_does_not_iterate_lazy_complement(self):
        indexes = missing_indexes(frozenset({1, 4}), 2_000_000)

        with mock.patch.object(
            type(indexes),
            "__iter__",
            side_effect=AssertionError("lazy complement was expanded"),
        ):
            capped = _cap_selected_indexes(indexes, 1_000_000, changed=True)
            sampler = SelectedIndexSampler(capped, num_shards=1, shard_id=0)
            first = next(iter(sampler))

        self.assertEqual(len(capped), 999_998)
        self.assertEqual(first, 0)
        self.assertEqual(capped[-1], 999_999)

    def test_selected_index_sampler_rejects_descending_range(self):
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            SelectedIndexSampler(range(4, -1, -1), num_shards=1, shard_id=0)

    def test_selected_index_sampler_rejects_non_integer_indexes(self):
        with self.assertRaisesRegex(ValueError, "must be integers"):
            SelectedIndexSampler((1, "2"), num_shards=1, shard_id=0)

    def test_source_index_sampler_filters_then_shards_source_order(self):
        dataset = _SourceShuffledDataset(6)
        sampler = SourceIndexSampler(
            dataset,
            (0, 2, 3, 5),
            sample_count=6,
            num_shards=2,
            shard_id=1,
            seed=7,
        )

        self.assertEqual(list(sampler), [3, 2])
        self.assertEqual(dataset.shuffle_calls, [(True, 7, 0, 1, 0)])

    def test_source_index_sampler_identity_is_rank_invariant(self):
        dataset = _SourceShuffledDataset(6)
        first_rank = SourceIndexSampler(
            dataset,
            range(6),
            sample_count=6,
            num_shards=2,
            shard_id=0,
            seed=7,
        )
        second_rank = SourceIndexSampler(
            dataset,
            range(6),
            sample_count=6,
            num_shards=2,
            shard_id=1,
            seed=7,
        )
        other_topology = SourceIndexSampler(
            dataset,
            range(6),
            sample_count=6,
            num_shards=3,
            shard_id=0,
            seed=7,
        )

        self.assertEqual(first_rank.planner_identity(), second_rank.planner_identity())
        self.assertNotEqual(
            first_rank.planner_identity(), other_topology.planner_identity()
        )

    def test_source_index_sampler_bounds_large_custom_group_intersection(self):
        count = 1_000_000
        reads = 0

        class CountingGroup(Sequence[int]):
            def __len__(self) -> int:
                return count

            def __getitem__(self, index: int | slice) -> int | Sequence[int]:
                nonlocal reads
                if isinstance(index, slice):
                    start, stop, step = index.indices(len(self))
                    return tuple(
                        self[position] for position in range(start, stop, step)
                    )
                if index < 0:
                    index += len(self)
                if index < 0 or index >= len(self):
                    raise IndexError(index)
                reads += 1
                return index

        class Dataset(_TrackedDataset):
            def _shuffle(self, **_options) -> Iterator[Sequence[int]]:
                yield CountingGroup()

        sampler = SourceIndexSampler(
            Dataset(count),
            range(count),
            sample_count=count,
            num_shards=1,
            shard_id=0,
        )

        first = next(sampler.index_groups())

        self.assertEqual(first, tuple(range(4096)))
        self.assertEqual(reads, 4096)

    def test_source_index_sampler_does_not_eagerly_allocate_large_selection(self):
        # A lazy range can be much larger than the source prefix currently
        # requested.  Taking its first group must not allocate a bitmap for
        # every selected position up front.
        count = 10**12

        class Dataset(_TrackedDataset):
            def _shuffle(self, **_options) -> Iterator[Sequence[int]]:
                yield (0,)

        sampler = SourceIndexSampler(
            Dataset(count),
            range(count),
            sample_count=count,
            num_shards=1,
            shard_id=0,
        )

        self.assertEqual(next(sampler.index_groups()), (0,))

    def test_source_index_sampler_requires_complete_selected_coverage(self):
        dataset = _IncompleteSourceShuffledDataset(6)

        with self.assertRaisesRegex(RuntimeError, "did not cover every selected"):
            list(
                SourceIndexSampler(
                    dataset,
                    (0, 5),
                    sample_count=6,
                    num_shards=1,
                    shard_id=0,
                )
            )

    def test_source_index_sampler_preserves_groups_for_cost_batches(self):
        dataset = _CostSourceShuffledDataset(6)

        loader = cost_aware_sample_index_loader(
            _DatasetFactory(6),
            costs=None,
            max_batch_memory=10,
            max_batch_samples=10,
            dataset=dataset,
            sample_count=6,
            shuffle=True,
            seed=7,
            num_workers=0,
        )

        rows = [[index for index, _value in batch] for batch in loader]

        self.assertEqual(rows, [[5, 1, 3], [0, 4, 2]])

    def test_cost_loader_sampler_epoch_updates_planner_epoch(self):
        dataset = _CostSourceShuffledDataset(6)
        loader = cost_aware_sample_index_loader(
            _DatasetFactory(6),
            costs=None,
            max_batch_memory=10,
            max_batch_samples=10,
            dataset=dataset,
            sample_count=6,
            shuffle=True,
            seed=7,
            num_workers=0,
        )

        batch_sampler = cast(Any, loader.batch_sampler)
        sampler = batch_sampler.sampler
        assert isinstance(sampler, SourceIndexSampler)
        before = json.loads(sampler.planner_identity())
        sampler.set_epoch(5)
        after = json.loads(sampler.planner_identity())

        assert batch_sampler.epoch == 5
        assert batch_sampler.sampler_identity is None
        assert before["epoch"] == 0
        assert after["epoch"] == 5
        rows = [[index for index, _value in batch] for batch in loader]
        assert rows == [[5, 1, 3], [0, 4, 2]]
        assert dataset.shuffle_calls[-1][2] == 5

    def test_source_index_sampler_caps_prefix_during_source_planning(self):
        dataset = _PrefixPlanningDataset(6)

        sampler = SourceIndexSampler(
            dataset,
            range(4),
            sample_count=4,
            num_shards=1,
            shard_id=0,
        )

        self.assertEqual(list(sampler), [0, 1, 2, 3])
        self.assertEqual(dataset.planned_lengths, [4])

    def test_source_index_sampler_rejects_duplicate_selected_indexes(self):
        with self.assertRaisesRegex(ValueError, "duplicate selected index"):
            list(
                SourceIndexSampler(
                    _DuplicateSourceShuffledDataset(4),
                    range(4),
                    sample_count=4,
                    num_shards=1,
                    shard_id=0,
                )
            )

    def test_source_index_sampler_rejects_indexes_beyond_parent_prefix(self):
        with self.assertRaisesRegex(ValueError, "outside sample_count"):
            list(
                SourceIndexSampler(
                    _AheadSourceShuffledDataset(6),
                    range(4),
                    sample_count=4,
                    num_shards=1,
                    shard_id=0,
                )
            )

    def test_sample_index_dataset_drops_cached_dataset_when_pickled(self):
        dataset = _UnpicklableDataset(3)
        wrapper = MapStyleSampleIndexDataset(_DatasetFactory(3), dataset=dataset)

        restored = pickle.loads(pickle.dumps(wrapper))

        self.assertEqual(restored[2], (2, 2))

    def test_sample_index_dataset_pickle_keeps_parent_prefix_cap(self):
        wrapper = MapStyleSampleIndexDataset(
            _DatasetFactory(6),
            dataset=_TrackedDataset(6),
            sample_count=4,
        )

        restored = pickle.loads(pickle.dumps(wrapper))

        self.assertEqual(len(restored), 4)

    def test_cost_index_dataset_pickle_keeps_parent_prefix_cap(self):
        wrapper = CostAwareSampleIndexDataset(
            _DatasetFactory(6),
            dataset=_CostSourceShuffledDataset(6),
            sample_count=4,
        )

        restored = pickle.loads(pickle.dumps(wrapper))

        self.assertEqual(len(restored), 4)

    def test_pickled_index_datasets_wait_for_parent_prefix_before_reading(self):
        wrappers = (MapStyleSampleIndexDataset, CostAwareSampleIndexDataset)

        for wrapper_type in wrappers:
            with self.subTest(wrapper_type=wrapper_type.__name__):
                restored = pickle.loads(
                    pickle.dumps(
                        wrapper_type(
                            _LaggingDatasetFactory(visible=2, planned_count=4),
                            sample_count=4,
                        )
                    )
                )

                self.assertEqual(restored[3], (3, 3))
                self.assertEqual(restored.dataset.wait_calls, [4])

    def test_map_style_loader_uses_rank_sampler_not_worker_shard(self):
        with mock.patch.dict("os.environ", {"WORLD_SIZE": "2", "RANK": "1"}):
            loader = map_style_sample_index_loader(
                _DatasetFactory(6),
                sample_count=6,
                batch_size=2,
                num_workers=0,
            )

            rows = [row for batch in loader for row in batch]

        self.assertEqual(rows, [(1, 1), (3, 3), (5, 5)])

    def test_map_style_loader_defers_explicit_count_source_open(self):
        factory = mock.Mock(return_value=_TrackedDataset(3))

        loader = map_style_sample_index_loader(
            factory,
            sample_count=3,
            shuffle=False,
            batch_size=2,
            num_workers=0,
        )

        factory.assert_not_called()
        rows = [row for batch in loader for row in batch]

        self.assertEqual(rows, [(0, 0), (1, 1), (2, 2)])
        factory.assert_called_once_with()

    def test_sample_index_loader_defers_explicit_iterable_source_open(self):
        factory = mock.Mock(return_value=list(range(3)))

        loader = sample_index_loader(
            factory,
            use_map_style_loader=False,
            batch_size=2,
            num_workers=0,
        )

        factory.assert_not_called()
        rows = [row for batch in loader for row in batch]

        self.assertEqual(rows, [(0, 0), (1, 1), (2, 2)])
        factory.assert_called_once_with()

    def test_map_style_loader_reads_selected_indexes_only(self):
        dataset = _TrackedDataset(6)

        loader = map_style_sample_index_loader(
            _DatasetFactory(6),
            sample_count=6,
            sample_indexes=(2, 5),
            batch_size=2,
            num_workers=0,
            dataset=dataset,
        )

        rows = [row for batch in loader for row in batch]

        self.assertEqual(rows, [(2, 2), (5, 5)])
        self.assertEqual(dataset.calls, [2, 5])

    def test_map_style_loader_caps_newer_source_to_parent_prefix(self):
        dataset = _SourceShuffledDataset(6)

        loader = map_style_sample_index_loader(
            _DatasetFactory(6),
            sample_count=4,
            shuffle=True,
            seed=7,
            batch_size=2,
            num_workers=0,
            dataset=dataset,
        )

        rows = [row for batch in loader for row in batch]

        self.assertEqual(rows, [(1, 1), (3, 3), (0, 0), (2, 2)])

    def test_map_style_loader_keeps_explicit_cap_across_local_lengths(self):
        rows_by_length: list[list[tuple[int, int]]] = []
        for local_length in (8, 10):
            dataset = _LaggingCostDataset(local_length, planned_count=10)
            loader = map_style_sample_index_loader(
                _DatasetFactory(10),
                sample_count=8,
                batch_size=4,
                num_workers=0,
                dataset=dataset,
            )
            rows_by_length.append([row for batch in loader for row in batch])
            self.assertEqual(dataset.wait_calls, [])

        self.assertEqual(rows_by_length, [list(enumerate(range(8)))] * 2)

    def test_map_style_loader_waits_for_explicit_cap_beyond_planned_prefix(self):
        dataset = _LaggingCostDataset(8, planned_count=10)

        loader = map_style_sample_index_loader(
            _DatasetFactory(12),
            sample_count=12,
            batch_size=4,
            num_workers=0,
            dataset=dataset,
        )

        rows = [row for batch in loader for row in batch]

        self.assertEqual(rows, list(enumerate(range(12))))
        self.assertEqual(dataset.wait_calls, [12])

    def test_map_style_loader_waits_for_broadcast_prefix_without_shuffle(self):
        dataset = _LaggingCostDataset(2, planned_count=4)

        loader = map_style_sample_index_loader(
            _DatasetFactory(4),
            sample_count=None,
            shuffle=False,
            batch_size=2,
            num_workers=0,
            dataset=dataset,
        )

        rows = [row for batch in loader for row in batch]

        self.assertEqual(rows, [(0, 0), (1, 1), (2, 2), (3, 3)])
        self.assertEqual(dataset.wait_calls, [4])

    def test_map_style_loader_rejects_fixed_source_shorter_than_sample_count_on_read(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "shorter than the setup sample_count"):
            loader = map_style_sample_index_loader(
                _DatasetFactory(6),
                sample_count=7,
                batch_size=2,
                num_workers=0,
            )
            list(loader)

    def test_map_style_loader_rejects_sealed_wrapper_source_shorter_than_sample_count(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "shorter than the setup sample_count"):
            map_style_sample_index_loader(
                _DatasetFactory(6),
                sample_count=7,
                batch_size=2,
                num_workers=0,
                dataset=_SealedDataset(6),
            )

    def test_cost_loader_caps_newer_source_to_parent_prefix(self):
        dataset = _CostSourceShuffledDataset(6)

        loader = cost_aware_sample_index_loader(
            _DatasetFactory(6),
            costs=None,
            max_batch_memory=2,
            max_batch_samples=2,
            dataset=dataset,
            sample_count=4,
            shuffle=True,
            seed=7,
            num_workers=0,
        )

        rows = [row for batch in loader for row in batch]

        self.assertEqual(sorted(index for index, _value in rows), [0, 1, 2, 3])

    def test_cost_loader_declares_rank_invariant_selected_sampler_identity(self):
        with (
            mock.patch(
                "anydataset._runtime.parallel.runtime_shard",
                return_value=mock.Mock(rank_count=2, rank_index=1),
            ),
            mock.patch("anydataset._runtime.parallel._DataLoader") as dataloader,
        ):
            cost_aware_sample_index_loader(
                _DatasetFactory(6),
                costs=None,
                max_batch_memory=2,
                max_batch_samples=2,
                dataset=_CostSourceShuffledDataset(6),
                sample_count=6,
                sample_indexes=(0, 2, 5),
                num_workers=0,
            )

        sampler = dataloader.call_args.kwargs["sampler"]
        assert isinstance(sampler, SelectedIndexSampler)
        fields = json.loads(sampler.planner_identity())
        self.assertEqual(
            fields,
            {
                "indexes": {
                    "kind": "sequence_digest",
                    "length": 3,
                    "sha256": (
                        "ceda0a499ef7038fdc2097fbe73ebe297fd260abe8cdcc9c7"
                        "8ded28f52125720"
                    ),
                },
                "num_shards": 2,
                "sampler": "SelectedIndexSampler",
                "schema_version": 1,
            },
        )
        self.assertNotIn("shard_id", fields)
        self.assertNotIn("sampler_identity", dataloader.call_args.kwargs)

    def test_cost_loader_declares_source_shuffle_sampler_identity(self):
        with mock.patch("anydataset._runtime.parallel._DataLoader") as dataloader:
            cost_aware_sample_index_loader(
                _DatasetFactory(6),
                costs=None,
                max_batch_memory=2,
                max_batch_samples=2,
                dataset=_CostSourceShuffledDataset(6),
                sample_count=6,
                shuffle=True,
                seed=7,
                num_workers=0,
            )

        sampler = dataloader.call_args.kwargs["sampler"]
        assert isinstance(sampler, SourceIndexSampler)
        fields = json.loads(sampler.planner_identity())
        self.assertEqual(fields["sampler"], "SourceIndexSampler")
        self.assertEqual(fields["sample_count"], 6)
        self.assertEqual(fields["seed"], 7)
        self.assertEqual(fields["epoch"], 0)
        self.assertEqual(
            fields["indexes"],
            {"kind": "range", "start": 0, "stop": 6, "step": 1},
        )
        self.assertNotIn("shard_id", fields)
        self.assertNotIn("sampler_identity", dataloader.call_args.kwargs)

    def test_cost_loader_defers_explicit_count_source_open(self):
        factory = mock.Mock(return_value=_CostSourceShuffledDataset(3))

        loader = cost_aware_sample_index_loader(
            factory,
            costs=None,
            max_batch_memory=2,
            max_batch_samples=2,
            sample_count=3,
            shuffle=False,
            num_workers=0,
        )

        factory.assert_not_called()
        rows = [row for batch in loader for row in batch]

        self.assertEqual(rows, [(0, 0), (1, 1), (2, 2)])
        factory.assert_called_once_with()

    def test_cost_loader_waits_for_broadcast_prefix_when_source_lags(self):
        dataset = _LaggingCostDataset(2, planned_count=4)

        loader = cost_aware_sample_index_loader(
            _DatasetFactory(4),
            costs=None,
            max_batch_memory=2,
            max_batch_samples=2,
            dataset=dataset,
            sample_count=None,
            shuffle=True,
            num_workers=0,
        )

        rows = [row for batch in loader for row in batch]

        self.assertEqual(sorted(index for index, _value in rows), [0, 1, 2, 3])
        self.assertEqual(dataset.wait_calls, [4])

    def test_map_style_loader_delegates_one_batch_read(self):
        dataset = _BatchTrackedDataset(6)

        loader = map_style_sample_index_loader(
            _DatasetFactory(6),
            sample_count=6,
            sample_indexes=(2, 5),
            batch_size=2,
            num_workers=0,
            dataset=dataset,
        )

        rows = [row for batch in loader for row in batch]

        self.assertEqual(rows, [(2, 2), (5, 5)])
        self.assertEqual(dataset.batch_calls, [(2, 5)])
        self.assertEqual(dataset.calls, [])

    def test_single_worker_environment_does_not_bind_free_port(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch(
                "anydataset._runtime.parallel.free_port",
                side_effect=AssertionError("free_port must not be called"),
            ):
                previous = set_single_worker_environment(
                    "cpu",
                    device_env="ANYDATASET_TEST_DEVICE",
                )
            try:
                self.assertEqual(os.environ["MASTER_PORT"], "0")
                self.assertEqual(os.environ["WORLD_SIZE"], "1")
                self.assertEqual(os.environ["ANYDATASET_TEST_DEVICE"], "cpu")
            finally:
                restore_environment(previous)

    def test_worker_configs_honors_environment_port_without_binding(self):
        with mock.patch.dict(
            os.environ,
            {"MASTER_ADDR": "localhost", "MASTER_PORT": "45678"},
            clear=True,
        ):
            with mock.patch(
                "anydataset._runtime.parallel.free_port",
                side_effect=AssertionError("free_port must not be called"),
            ):
                workers = worker_configs(("cpu:0", "cpu:1"))

        self.assertEqual(
            tuple((worker.master_addr, worker.master_port) for worker in workers),
            (("localhost", "45678"), ("localhost", "45678")),
        )

    def test_isolated_worker_hides_dataset_shards_from_model_runtime(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            previous = set_isolated_worker_environment(
                DeviceWorker(
                    device="cuda:0",
                    rank=2,
                    world_size=4,
                    master_addr="127.0.0.1",
                    master_port="12345",
                ),
                device_env="ANYDATASET_TEST_DEVICE",
            )
            try:
                self.assertEqual(os.environ["RANK"], "0")
                self.assertEqual(os.environ["LOCAL_RANK"], "0")
                self.assertEqual(os.environ["WORLD_SIZE"], "1")
                self.assertEqual(os.environ["LOCAL_WORLD_SIZE"], "1")
                self.assertEqual(os.environ["MASTER_PORT"], "0")
                self.assertEqual(runtime_rank(), (4, 2))
            finally:
                restore_environment(previous)

            self.assertNotIn("ANYDATASET_SHARD_COUNT", os.environ)
            self.assertNotIn("ANYDATASET_SHARD_INDEX", os.environ)

    def test_runtime_rank_accepts_matching_ddp_shard_override(self):
        with (
            mock.patch.dict(
                os.environ,
                {"ANYDATASET_SHARD_COUNT": "4", "ANYDATASET_SHARD_INDEX": "2"},
                clear=True,
            ),
            mock.patch(
                "anydataset._runtime.sharding.dist.is_available", return_value=True
            ),
            mock.patch(
                "anydataset._runtime.sharding.dist.is_initialized", return_value=True
            ),
            mock.patch(
                "anydataset._runtime.sharding.dist.get_world_size", return_value=4
            ),
            mock.patch("anydataset._runtime.sharding.dist.get_rank", return_value=2),
        ):
            self.assertEqual(runtime_rank(), (4, 2))

    def test_runtime_rank_uses_ddp_topology_before_synchronized_validation(self):
        with (
            mock.patch.dict(
                os.environ,
                {"ANYDATASET_SHARD_COUNT": "4", "ANYDATASET_SHARD_INDEX": "1"},
                clear=True,
            ),
            mock.patch(
                "anydataset._runtime.sharding.dist.is_available", return_value=True
            ),
            mock.patch(
                "anydataset._runtime.sharding.dist.is_initialized", return_value=True
            ),
            mock.patch(
                "anydataset._runtime.sharding.dist.get_world_size", return_value=4
            ),
            mock.patch("anydataset._runtime.sharding.dist.get_rank", return_value=2),
        ):
            self.assertEqual(runtime_rank(), (4, 2))
            with self.assertRaisesRegex(
                RuntimeError, "conflicts with the initialized DDP"
            ):
                validate_distributed_shard_override()

    def test_runtime_rank_keeps_private_shard_for_isolated_process_group(self):
        with (
            mock.patch.dict(
                os.environ,
                {"ANYDATASET_SHARD_COUNT": "4", "ANYDATASET_SHARD_INDEX": "2"},
                clear=True,
            ),
            mock.patch(
                "anydataset._runtime.sharding.dist.is_available", return_value=True
            ),
            mock.patch(
                "anydataset._runtime.sharding.dist.is_initialized", return_value=True
            ),
            mock.patch(
                "anydataset._runtime.sharding.dist.get_world_size", return_value=1
            ),
            mock.patch("anydataset._runtime.sharding.dist.get_rank", return_value=0),
        ):
            self.assertEqual(runtime_rank(), (4, 2))

    def test_cuda_worker_visibility_maps_numeric_and_uuid_tokens(self):
        visibility = "6, GPU-aaaaaaaa, MIG-bbbbbbbb"
        with mock.patch.dict(
            os.environ,
            {"CUDA_VISIBLE_DEVICES": visibility},
            clear=True,
        ):
            self.assertEqual(isolated_worker_device("cuda:1", "spawn"), "cuda:0")
            with cuda_worker_visibility("cuda:1"):
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "GPU-aaaaaaaa")
            with cuda_worker_visibility("cuda:2"):
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "MIG-bbbbbbbb")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], visibility)

    def test_cuda_worker_visibility_maps_unrestricted_ordinal(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(isolated_worker_device("cuda:3", "spawn"), "cuda:0")
            with cuda_worker_visibility("cuda:3"):
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "3")
            self.assertNotIn("CUDA_VISIBLE_DEVICES", os.environ)

    def test_spawned_worker_inherits_isolated_cuda_visibility(self):
        context = multiprocessing.get_context("spawn")
        output = context.Queue()
        process = context.Process(target=_report_cuda_visibility, args=(output,))

        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "6,7"}):
            with cuda_worker_visibility("cuda:1"):
                process.start()
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "6,7")

        process.join(timeout=10.0)
        if process.is_alive():
            process.terminate()
            process.join()
        self.assertEqual(process.exitcode, 0)
        self.assertEqual(output.get(timeout=1.0), "7")
        output.close()

    def test_cuda_worker_visibility_restores_environment_after_failure(self):
        with mock.patch.dict(
            os.environ,
            {"CUDA_VISIBLE_DEVICES": "6,7"},
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "start failed"):
                with cuda_worker_visibility("cuda:1"):
                    self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "7")
                    raise RuntimeError("start failed")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "6,7")

    def test_cuda_worker_isolation_rejects_invalid_visibility(self):
        cases = (
            ("6", "cuda:1", "not exposed"),
            ("6,,7", "cuda:0", "empty device token"),
        )
        for visibility, device, message in cases:
            with self.subTest(visibility=visibility, device=device):
                with mock.patch.dict(
                    os.environ,
                    {"CUDA_VISIBLE_DEVICES": visibility},
                    clear=True,
                ):
                    with self.assertRaisesRegex(ValueError, message):
                        isolated_worker_device(device, "spawn")

    def test_cuda_worker_isolation_requires_spawn(self):
        for start_method in ("fork", "forkserver"):
            with self.subTest(start_method=start_method):
                with self.assertRaisesRegex(ValueError, "requires.*spawn"):
                    isolated_worker_device("cuda:0", start_method)
        self.assertEqual(isolated_worker_device("cpu", "fork"), "cpu")

    def test_process_parent_rejects_daemonic_process(self):
        process = mock.Mock()
        process.daemon = True
        process.name = "daemon-parent"

        with mock.patch(
            "anydataset._runtime.parallel.multiprocessing.current_process",
            return_value=process,
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "cannot start child processes.*application main process",
            ):
                validate_process_parent(context="materialization")

    def test_process_parent_accepts_non_daemonic_process(self):
        process = mock.Mock()
        process.daemon = False

        with mock.patch(
            "anydataset._runtime.parallel.multiprocessing.current_process",
            return_value=process,
        ):
            validate_process_parent(context="materialization")


@dataclass(frozen=True)
class _DatasetFactory:
    count: int

    def __call__(self):
        return list(range(self.count))


class _UnpicklableDataset:
    def __init__(self, count: int) -> None:
        self.count = count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> int:
        return index

    def __getstate__(self):
        raise TypeError("dataset instance must not be pickled")


class _TrackedDataset:
    def __init__(self, count: int) -> None:
        self.count = count
        self.calls: list[int] = []

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> int:
        self.calls.append(index)
        return index


class _SealedDataset(_TrackedDataset):
    sealed = True

    def wait_until(self, count: int) -> None:
        raise AssertionError(f"sealed dataset must not wait for {count}")


class _BatchTrackedDataset(_TrackedDataset):
    def __init__(self, count: int) -> None:
        super().__init__(count)
        self.batch_calls: list[tuple[int, ...]] = []

    def __getitems__(self, indexes: Sequence[int]) -> list[int]:
        positions = tuple(indexes)
        self.batch_calls.append(positions)
        return list(positions)


class _SourceShuffledDataset(_TrackedDataset):
    def __init__(self, count: int) -> None:
        super().__init__(count)
        self.shuffle_calls: list[tuple[bool, int, int, int, int]] = []

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        self.shuffle_calls.append((shuffle, seed, epoch, num_replicas, rank))
        length = planned_shuffle_length(len(self))
        yield tuple(index for index in (5, 1, 3) if index < length)
        yield tuple(index for index in (0, 4, 2) if index < length)


class _IncompleteSourceShuffledDataset(_SourceShuffledDataset):
    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        del shuffle, seed, epoch, num_replicas, rank
        planned_shuffle_length(len(self))
        yield (0, 1)


class _CostSourceShuffledDataset(_SourceShuffledDataset):
    def cost_row(self, index: int) -> int:
        del index
        return 1

    def refresh(self):
        return None


class _LaggingCostDataset(_CostSourceShuffledDataset):
    def __init__(self, count: int, *, planned_count: int) -> None:
        super().__init__(count)
        self.planned_count = planned_count
        self.wait_calls: list[int] = []

    def _planning_length(self) -> int:
        return self.planned_count

    def wait_until(self, count: int) -> None:
        self.wait_calls.append(count)
        self.count = count


@dataclass(frozen=True)
class _LaggingDatasetFactory:
    visible: int
    planned_count: int

    def __call__(self) -> _LaggingCostDataset:
        return _LaggingCostDataset(self.visible, planned_count=self.planned_count)


class _PrefixPlanningDataset(_CostSourceShuffledDataset):
    def __init__(self, count: int) -> None:
        super().__init__(count)
        self.planned_lengths: list[int] = []

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        del shuffle, seed, epoch, num_replicas, rank
        length = planned_shuffle_length(len(self))
        self.planned_lengths.append(length)
        yield range(length)


class _DuplicateSourceShuffledDataset(_PrefixPlanningDataset):
    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        del shuffle, seed, epoch, num_replicas, rank
        planned_shuffle_length(len(self))
        yield (0, 0, 1, 2, 3)


class _AheadSourceShuffledDataset(_SourceShuffledDataset):
    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        del shuffle, seed, epoch, num_replicas, rank
        yield (0, 1, 2, 3, 4, 5)


class _LegacyIterableDataset(IterableAnyDataset):
    def iter_shard(self, num_shards: int, shard_id: int):
        del num_shards, shard_id
        for index, row in enumerate(self.dataset):
            yield index, self.parse_fn(row)


class _LengthProbeIterableDataset(IterableDataset):
    def __iter__(self):
        raise AssertionError("strict iterable sharding must use native rows")

    def __len__(self):
        raise AssertionError("strict iterable sharding must not probe length")

    def __getitem__(self, index):
        raise AssertionError(f"strict iterable sharding loaded index {index}")

    def iter_shard(
        self,
        num_shards: int,
        shard_id: int,
        *,
        allow_scan_fallback: bool = True,
    ):
        assert not allow_scan_fallback
        return ((shard_id, "one"),)


class _LengthProbeMapShardedDataset:
    def __len__(self):
        raise AssertionError("native map shard must defer length")

    def __getitem__(self, index):
        raise AssertionError(f"native map shard unexpectedly loaded index {index}")

    def iter_shard(self, num_shards, shard_id):
        del num_shards
        return ((shard_id, "one"),)


@dataclass(frozen=True)
class _ShardedDataset:
    rows: object

    def iter_shard(self, num_shards: int, shard_id: int):
        del num_shards, shard_id
        return self.rows


@dataclass(frozen=True)
class _SizedShardedDataset(_ShardedDataset):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int):
        raise AssertionError(f"native shard unexpectedly loaded index {index}")


def _report_cuda_visibility(output):
    output.put(os.environ.get("CUDA_VISIBLE_DEVICES"))


if __name__ == "__main__":
    unittest.main()
