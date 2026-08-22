from __future__ import annotations

import unittest
from unittest import mock

import anydataset.filter.runtime.writer as filter_writer
from anydataset._runtime.device_memory import TorchCudaMemoryTracker
from anydataset._runtime.performance import (
    BatchCostStats,
    PeriodicPerformanceReporter,
    PipelineWorkerStats,
    aggregate_worker_summaries,
    wait_warnings,
)


class PeriodicPerformanceReporterTest(unittest.TestCase):
    def test_reports_immediately_then_respects_interval(self):
        reporter = PeriodicPerformanceReporter(
            "materializer",
            "materializer_performance_progress",
            interval_seconds=10.0,
        )
        fields = {
            "elapsed_seconds": 2.0,
            "processed_samples": 4,
            "wall_clock_samples_per_second": 2.0,
        }
        with (
            mock.patch(
                "anydataset._runtime.performance.time.perf_counter",
                side_effect=(0.0, 5.0, 11.0),
            ),
            mock.patch("anydataset._runtime.performance.write_info") as write_info,
            mock.patch(
                "anydataset._runtime.performance.write_progress_message"
            ) as write_progress,
        ):
            self.assertTrue(reporter.maybe_report(lambda: fields))
            self.assertFalse(reporter.maybe_report(lambda: fields))
            self.assertTrue(reporter.maybe_report(lambda: fields))

        self.assertEqual(write_info.call_count, 2)
        self.assertEqual(write_progress.call_count, 2)
        self.assertEqual(
            write_info.call_args.kwargs["fields"]["report_kind"],
            "progress",
        )

    def test_default_interval_waits_300_seconds(self):
        reporter = PeriodicPerformanceReporter(
            "materializer",
            "materializer_performance_progress",
        )
        fields = {
            "elapsed_seconds": 2.0,
            "processed_samples": 4,
            "wall_clock_samples_per_second": 2.0,
        }
        with (
            mock.patch(
                "anydataset._runtime.performance.time.perf_counter",
                side_effect=(0.0, 299.9, 300.0),
            ),
            mock.patch("anydataset._runtime.performance.write_info") as write_info,
            mock.patch(
                "anydataset._runtime.performance.write_progress_message"
            ) as write_progress,
        ):
            self.assertTrue(reporter.maybe_report(lambda: fields))
            self.assertFalse(reporter.maybe_report(lambda: fields))
            self.assertTrue(reporter.maybe_report(lambda: fields))

        self.assertEqual(write_info.call_count, 2)
        self.assertEqual(write_progress.call_count, 2)

    def test_deduplicates_performance_warnings(self):
        reporter = PeriodicPerformanceReporter(
            "materializer",
            "materializer_performance_progress",
            interval_seconds=10.0,
        )
        fields = {
            "elapsed_seconds": 2.0,
            "processed_samples": 4,
            "wall_clock_samples_per_second": 2.0,
        }
        warning = {
            "code": "reader_wait_dominant",
            "message": "reader is slow",
        }
        with (
            mock.patch(
                "anydataset._runtime.performance.time.perf_counter",
                side_effect=(0.0, 11.0),
            ),
            mock.patch(
                "anydataset._runtime.performance.wait_warnings",
                return_value=(warning,),
            ),
            mock.patch("anydataset._runtime.performance.write_info"),
            mock.patch("anydataset._runtime.performance.write_progress_message"),
            mock.patch(
                "anydataset._runtime.performance.write_warning"
            ) as write_warning,
        ):
            self.assertTrue(reporter.maybe_report(lambda: fields))
            self.assertTrue(reporter.maybe_report(lambda: fields))

        self.assertEqual(write_warning.call_count, 1)


class FilterRunStatsProgressTest(unittest.TestCase):
    def test_coordinator_reports_on_interval_or_force(self):
        with (
            mock.patch(
                "anydataset.filter.runtime.writer.time.perf_counter",
                side_effect=(1.0, 300.0, 301.0),
            ),
            mock.patch("anydataset.filter.runtime.writer.write_info") as write_info,
            mock.patch(
                "anydataset.filter.runtime.writer.write_progress_message"
            ) as write_progress,
        ):
            stats = filter_writer._FilterRunStats(
                expected_samples=10,
                resumed_samples=0,
                started_at=0.0,
            )
            stats.record_scan(1)
            self.assertEqual(write_info.call_count, 0)

            stats.record_scan(1)
            self.assertEqual(write_info.call_count, 1)

            stats.progress(force=True)

        self.assertEqual(write_info.call_count, 2)
        self.assertEqual(write_progress.call_count, 2)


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


class PipelineWorkerStatsStageTest(unittest.TestCase):
    def test_worker_and_run_fields_include_identity_and_postprocess_stages(self):
        first = PipelineWorkerStats(
            worker=0,
            operation="provider",
            operation_name="Provider",
            requested_batch_size=4,
            num_workers=0,
            prefetch_factor=None,
        )
        first.record_identity(4, 2.0)
        first.record_postprocess(4, 4.0)
        second = PipelineWorkerStats(
            worker=1,
            operation="provider",
            operation_name="Provider",
            requested_batch_size=2,
            num_workers=0,
            prefetch_factor=None,
        )
        second.record_identity(2, 1.0)
        second.record_postprocess(2, 2.0)

        worker = first.fields(status="complete")
        self.assertNotIn("samples_per_second", worker)
        self.assertIn("wall_clock_samples_per_second", worker)
        self.assertEqual(worker["identity_batches"], 1)
        self.assertEqual(worker["identity_samples"], 4)
        self.assertEqual(worker["identity_seconds"], 2.0)
        self.assertEqual(worker["identity_service_samples_per_second"], 2.0)
        self.assertEqual(worker["postprocess_seconds"], 4.0)

        run = aggregate_worker_summaries(
            (worker, second.fields(status="complete")),
            operation="provider",
        )
        self.assertEqual(run["identity_batches"], 2)
        self.assertEqual(run["identity_samples"], 6)
        self.assertEqual(run["identity_seconds"], 3.0)
        self.assertEqual(run["identity_service_samples_per_second"], 2.0)
        self.assertEqual(run["postprocess_samples"], 6)
        self.assertEqual(run["postprocess_seconds"], 6.0)

    def test_run_fields_split_reader_provider_and_writer_wait(self):
        fields = aggregate_worker_summaries(
            (
                {
                    "reader_wait_seconds": 6.0,
                    "provider_seconds": 3.0,
                    "provider_wait_seconds": 3.0,
                    "writer_wait_seconds": 1.0,
                    "worker_elapsed_seconds": 10.0,
                },
            ),
            operation="provider",
        )

        self.assertEqual(fields["reader_wait_seconds"], 6.0)
        self.assertEqual(fields["provider_wait_seconds"], 3.0)
        self.assertEqual(fields["writer_wait_seconds"], 1.0)
        self.assertEqual(fields["reader_wait_fraction"], 0.6)
        self.assertEqual(fields["provider_wait_fraction"], 0.3)
        self.assertEqual(fields["writer_wait_fraction"], 0.1)
        self.assertEqual(fields["wait_bottleneck"], "reader")
        self.assertEqual(
            wait_warnings(fields),
            (
                {
                    "code": "reader_wait_dominant",
                    "stage": "reader",
                    "fraction": 0.6,
                    "threshold": 0.5,
                    "message": (
                        "reader is the dominant wait stage; inspect source I/O, "
                        "DataLoader workers, and prefetch settings."
                    ),
                },
            ),
        )

    def test_short_observation_does_not_warn(self):
        self.assertEqual(
            wait_warnings(
                {
                    "worker_elapsed_seconds_sum": 0.5,
                    "reader_wait_fraction": 0.9,
                }
            ),
            (),
        )


class PipelineWorkerStatsCostTest(unittest.TestCase):
    def test_worker_fields_include_cost_aware_plan_statistics(self):
        stats = PipelineWorkerStats(
            worker=0,
            operation="provider",
            operation_name="Provider",
            requested_batch_size=4,
            num_workers=0,
            prefetch_factor=None,
            batch_cost=BatchCostStats("input_tokens", 10),
        )

        stats.record_plan((0, 1), (4, 5), 9, 10)
        stats.record_plan((2,), (3,), 3, 10)
        fields = stats.fields(status="complete")

        self.assertEqual(fields["cost_name"], "input_tokens")
        self.assertEqual(fields["planned_batches"], 2)
        self.assertEqual(fields["planned_samples"], 3)
        self.assertEqual(fields["sample_cost_sum"], 12)
        self.assertEqual(fields["sample_cost_mean"], 4.0)
        self.assertEqual(fields["batch_cost_mean"], 6.0)
        self.assertEqual(fields["batch_budget_utilization_mean"], 0.6)
        self.assertEqual(fields["batch_budget_utilization_max"], 0.9)

    def test_run_summary_aggregates_cost_aware_plan_statistics(self):
        summaries = (
            {
                "cost_name": "input_tokens",
                "max_batch_memory": 10,
                "planned_batches": 2,
                "planned_samples": 3,
                "sample_cost_sum": 12,
                "sample_cost_min": 3,
                "sample_cost_max": 5,
                "batch_cost_sum": 12,
                "batch_cost_min": 3,
                "batch_cost_max": 9,
            },
            {
                "cost_name": "input_tokens",
                "max_batch_memory": 10,
                "planned_batches": 1,
                "planned_samples": 2,
                "sample_cost_sum": 10,
                "sample_cost_min": 4,
                "sample_cost_max": 6,
                "batch_cost_sum": 10,
                "batch_cost_min": 10,
                "batch_cost_max": 10,
            },
        )

        fields = aggregate_worker_summaries(summaries, operation="provider")

        self.assertEqual(fields["planned_batches"], 3)
        self.assertEqual(fields["planned_samples"], 5)
        self.assertEqual(fields["sample_cost_sum"], 22)
        self.assertEqual(fields["sample_cost_min"], 3)
        self.assertEqual(fields["sample_cost_mean"], 4.4)
        self.assertEqual(fields["sample_cost_max"], 6)
        self.assertEqual(fields["batch_cost_mean"], 22 / 3)
        self.assertEqual(fields["batch_budget_utilization_mean"], 22 / 30)
        self.assertEqual(fields["batch_budget_utilization_max"], 1.0)


class PipelineWorkerStatsWorkTest(unittest.TestCase):
    def test_worker_fields_include_named_work_units(self):
        stats = PipelineWorkerStats(
            worker=0,
            operation="provider",
            operation_name="Provider",
            requested_batch_size=2,
            num_workers=0,
            prefetch_factor=None,
            work_metrics={"audio_seconds": lambda output: output["seconds"]},
        )
        stats.record_operation(2, 2.0)

        stats.record_outputs(({"seconds": 3.0}, {"seconds": 5.0}))
        fields = stats.fields(status="complete")

        work = fields["work_units"]["audio_seconds"]
        self.assertEqual(work["count"], 2)
        self.assertEqual(work["sum"], 8.0)
        self.assertEqual(work["min"], 3.0)
        self.assertEqual(work["mean"], 4.0)
        self.assertEqual(work["max"], 5.0)
        self.assertEqual(work["provider_units_per_second"], 4.0)
        self.assertGreater(work["wall_clock_units_per_second"], 0.0)

    def test_run_summary_aggregates_named_work_units(self):
        summaries = (
            {
                "provider_seconds": 2.0,
                "worker_elapsed_seconds": 4.0,
                "work_units": {
                    "audio_seconds": {
                        "count": 2,
                        "sum": 8.0,
                        "min": 3.0,
                        "max": 5.0,
                    }
                },
            },
            {
                "provider_seconds": 1.0,
                "worker_elapsed_seconds": 3.0,
                "work_units": {
                    "audio_seconds": {
                        "count": 1,
                        "sum": 4.0,
                        "min": 4.0,
                        "max": 4.0,
                    }
                },
            },
        )

        fields = aggregate_worker_summaries(summaries, operation="provider")

        work = fields["work_units"]["audio_seconds"]
        self.assertEqual(work["count"], 3)
        self.assertEqual(work["sum"], 12.0)
        self.assertEqual(work["min"], 3.0)
        self.assertEqual(work["mean"], 4.0)
        self.assertEqual(work["max"], 5.0)
        self.assertEqual(work["provider_units_per_second"], 4.0)
        self.assertEqual(work["wall_clock_units_per_second"], 3.0)


if __name__ == "__main__":
    unittest.main()
