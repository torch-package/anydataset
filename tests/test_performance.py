from __future__ import annotations

import unittest
from unittest import mock

from anydataset._runtime.device_memory import TorchCudaMemoryTracker
from anydataset._runtime.performance import (
    PipelineWorkerStats,
    aggregate_worker_summaries,
)


class TorchCudaMemoryTrackerTest(unittest.TestCase):
    def test_cuda_tracker_resets_and_reports_torch_allocator_bytes(self):
        tracker = TorchCudaMemoryTracker("cuda:2")

        with (
            mock.patch(
                "anydataset._runtime.device_memory.torch.cuda.is_available",
                return_value=True,
            ),
            mock.patch(
                "anydataset._runtime.device_memory.torch.cuda.reset_peak_memory_stats"
            ) as reset,
            mock.patch(
                "anydataset._runtime.device_memory.torch.cuda.memory_allocated",
                return_value=10,
            ),
            mock.patch(
                "anydataset._runtime.device_memory.torch.cuda.memory_reserved",
                return_value=20,
            ),
            mock.patch(
                "anydataset._runtime.device_memory.torch.cuda.max_memory_allocated",
                return_value=30,
            ),
            mock.patch(
                "anydataset._runtime.device_memory.torch.cuda.max_memory_reserved",
                return_value=40,
            ),
        ):
            tracker.start()
            fields = tracker.fields()

        reset.assert_called_once_with(2)
        self.assertEqual(
            fields,
            {
                "torch_cuda_memory_scope": "provider_lifetime",
                "torch_cuda_memory_allocated_bytes": 10,
                "torch_cuda_memory_reserved_bytes": 20,
                "torch_cuda_peak_allocated_bytes": 30,
                "torch_cuda_peak_reserved_bytes": 40,
            },
        )

    def test_cpu_tracker_omits_cuda_fields(self):
        tracker = TorchCudaMemoryTracker("cpu")

        tracker.start()

        self.assertEqual(tracker.fields(), {})

    def test_non_torch_device_name_omits_cuda_fields(self):
        tracker = TorchCudaMemoryTracker("custom-accelerator:0")

        with mock.patch(
            "anydataset._runtime.device_memory.torch.device"
        ) as resolve_device:
            tracker.start()

        resolve_device.assert_not_called()
        self.assertEqual(tracker.fields(), {})


class PipelineWorkerStatsMemoryTest(unittest.TestCase):
    def test_worker_fields_include_tracked_memory(self):
        tracker = mock.Mock(spec=TorchCudaMemoryTracker)
        tracker.fields.return_value = {
            "torch_cuda_memory_scope": "provider_lifetime",
            "torch_cuda_peak_allocated_bytes": 30,
        }
        stats = PipelineWorkerStats(
            worker=0,
            operation="provider",
            operation_name="Provider",
            requested_batch_size=4,
            num_workers=0,
            prefetch_factor=None,
            device="cuda:0",
        )
        stats.device_memory = tracker

        fields = stats.fields(status="complete")

        self.assertEqual(fields["torch_cuda_peak_allocated_bytes"], 30)
        tracker.fields.assert_called_once_with()

    def test_run_summary_aggregates_per_worker_cuda_peaks(self):
        summaries = (
            {
                "torch_cuda_memory_scope": "provider_lifetime",
                "torch_cuda_memory_allocated_bytes": 10,
                "torch_cuda_memory_reserved_bytes": 20,
                "torch_cuda_peak_allocated_bytes": 30,
                "torch_cuda_peak_reserved_bytes": 40,
            },
            {
                "torch_cuda_memory_scope": "provider_lifetime",
                "torch_cuda_memory_allocated_bytes": 11,
                "torch_cuda_memory_reserved_bytes": 21,
                "torch_cuda_peak_allocated_bytes": 31,
                "torch_cuda_peak_reserved_bytes": 41,
            },
            {},
        )

        fields = aggregate_worker_summaries(summaries, operation="provider")

        self.assertEqual(fields["torch_cuda_memory_worker_count"], 2)
        self.assertEqual(fields["torch_cuda_memory_allocated_bytes_sum"], 21)
        self.assertEqual(fields["torch_cuda_memory_allocated_bytes_max"], 11)
        self.assertEqual(fields["torch_cuda_peak_allocated_bytes_sum"], 61)
        self.assertEqual(fields["torch_cuda_peak_allocated_bytes_max"], 31)
        self.assertEqual(fields["torch_cuda_peak_reserved_bytes_sum"], 81)
        self.assertEqual(fields["torch_cuda_peak_reserved_bytes_max"], 41)


if __name__ == "__main__":
    unittest.main()
