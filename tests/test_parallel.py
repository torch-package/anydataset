from __future__ import annotations

import os
import pickle
import multiprocessing
import unittest
from collections.abc import Sequence
from dataclasses import dataclass
from unittest import mock

from anydataset._runtime.parallel import (
    DeviceWorker,
    GlobalIndexSampler,
    MapStyleSampleIndexDataset,
    SelectedIndexSampler,
    cuda_worker_visibility,
    isolated_worker_device,
    iter_shard,
    map_style_sample_index_loader,
    restore_environment,
    set_isolated_worker_environment,
    set_single_worker_environment,
    validate_process_parent,
)
from anydataset._runtime.sharding import runtime_rank
from anydataset._runtime.resume import missing_indexes


class ParallelRuntimeTest(unittest.TestCase):
    def test_iter_shard_accepts_dense_global_indexes(self):
        rows = ((1, "one"), (3, "three"))

        self.assertEqual(list(iter_shard(_ShardedDataset(rows), 2, 1)), list(rows))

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
                    _SizedShardedDataset(
                        ((1, "one"), (3, "three"), (5, "five"))
                    ),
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

    def test_selected_index_sampler_rejects_descending_range(self):
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            SelectedIndexSampler(range(4, -1, -1), num_shards=1, shard_id=0)

    def test_selected_index_sampler_rejects_non_integer_indexes(self):
        with self.assertRaisesRegex(ValueError, "must be integers"):
            SelectedIndexSampler((1, "2"), num_shards=1, shard_id=0)

    def test_sample_index_dataset_drops_cached_dataset_when_pickled(self):
        dataset = _UnpicklableDataset(3)
        wrapper = MapStyleSampleIndexDataset(_DatasetFactory(3), dataset=dataset)

        restored = pickle.loads(pickle.dumps(wrapper))

        self.assertEqual(restored[2], (2, 2))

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


class _BatchTrackedDataset(_TrackedDataset):
    def __init__(self, count: int) -> None:
        super().__init__(count)
        self.batch_calls: list[tuple[int, ...]] = []

    def __getitems__(self, indexes: Sequence[int]) -> list[int]:
        positions = tuple(indexes)
        self.batch_calls.append(positions)
        return list(positions)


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
