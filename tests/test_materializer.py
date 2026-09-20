from cost_helpers import CostValues
import io
import json
import multiprocessing
import os
import pickle
import stat
import tempfile
import unittest
from collections.abc import Sequence
from collections import deque
from contextlib import redirect_stdout
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from unittest import mock

import torch
import anydataset.store.materialize.fragments as materialize_fragments

from anydataset import AnyDataset, Source, Spec
from anydataset.dataset import CostBatching
from anydataset.dataset.collate import FieldGroup, FieldRef
from anydataset.provider_service import ProviderServer, RemoteProviderFactory
from anydataset.runtime import Runtime
from anydataset.store import MaterializationStatus
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioReq,
    AudioView,
    FileBytes,
    ImageItem,
    ImageView,
    Lang,
    Modality,
    Role,
    TextItem,
    TextMeta,
    TextReq,
    TextView,
)
from anydataset.store import DatasetWriter
from anydataset.permissions import WritePermissions
from anydataset.store.jsonio import read_json, write_json
from anydataset.store.manifest.io import read_samples_manifest, read_view_manifest
from anydataset.store.materialize.identity import callable_id
from anydataset.store.materialize.materializer import (
    ModalityMaterializer,
    SampleMaterializer,
    ViewMaterializer,
    _WorkerDatasetFactory,
    _include_catalog_prefix,
    _missing_sample_batches,
    _parallel_fragment_samples,
    _wait_for_materialization_prefix,
)
from anydataset.store.materialize.resume import prepare_materializer_resume_dir
from anydataset.store.paths import view_dir
from anydataset.store.reader import read_store_dataset
from anydataset._runtime.parallel import iter_shard
from anydataset._runtime.performance import PipelineWorkerStats
from anydataset._runtime.resume import CompactIndexes, missing_indexes, resume_dir


class ViewMaterializerTest(unittest.TestCase):
    def test_catalog_prefix_merge_keeps_fixed_prefix_virtual(self):
        expected = 10_000_000
        committed = 8_000_000
        completed = CompactIndexes.with_prefix(
            expected,
            prefix_stop=5_000_000,
            suffix=(5_000_002, 9_000_000),
        )

        merged = _include_catalog_prefix(
            completed,
            committed=committed,
            expected=expected,
        )

        self.assertEqual(merged.expected, expected)
        self.assertEqual(merged.prefix_stop, committed)
        self.assertEqual(len(merged), committed + 1)
        # The only explicit entry is the completed sample beyond the catalog
        # watermark; the committed prefix must not be expanded into an array.
        self.assertEqual(merged._indexes.tolist(), [9_000_000])
        self.assertEqual(merged[committed - 1], committed - 1)
        self.assertEqual(merged[committed], 9_000_000)

    def test_materializer_rejects_oversized_drop_mode(self):
        with self.assertRaisesRegex(ValueError, "drop_oversized=False"):
            ViewMaterializer(
                "unused",
                costs=CostValues((1,)),
                max_batch_memory=1,
                cost_batching=CostBatching(drop_oversized=True),
            )

    def test_materializer_keeps_reader_lazy(self):
        class _NoIterationSequence(Sequence[int]):
            def __len__(self) -> int:
                return 1

            def __getitem__(self, index: int) -> int:
                if index != 0:
                    raise IndexError(index)
                return 1

            def __iter__(self):
                raise AssertionError("materializer must not snapshot costs")

        costs = CostValues(_NoIterationSequence())
        materializer = ViewMaterializer(
            "unused",
            costs=costs,
            max_batch_memory=1,
        )

        self.assertIs(materializer.costs, costs)

    def test_parallel_workers_keep_configured_fragment_size(self):
        self.assertEqual(_parallel_fragment_samples(1024, 1), 1024)
        self.assertEqual(_parallel_fragment_samples(1024, 8), 1024)

    def test_worker_setup_waits_for_parent_live_prefix(self):
        source = _GrowingPrefixDataset(visible=2)
        dataset = _PrefixWrapper(source)

        _wait_for_materialization_prefix(dataset, 4)

        self.assertEqual(source.waits, [4])
        self.assertEqual(len(dataset), 4)

    def test_worker_setup_rejects_short_fixed_source(self):
        with self.assertRaisesRegex(RuntimeError, "shorter than the parent prefix"):
            _wait_for_materialization_prefix(_PrefixDataset(2), 4)

    def test_dataloader_worker_setup_waits_for_parent_live_prefix(self):
        materializer = ViewMaterializer(
            "unused",
            num_workers=1,
            shuffle=False,
        )

        loader = materializer._loader(
            dataset_factory=_GrowingPrefixDatasetFactory(visible=2),
            dataset=_PrefixDataset(visible=4),
            sample_count=4,
            use_map_style_loader=True,
            sample_indexes=range(4),
        )
        rows = [row for batch in loader for row in batch]

        self.assertEqual(rows, [(0, 0), (1, 1), (2, 2), (3, 3)])

    def test_dataloader_worker_setup_factory_is_picklable(self):
        factory = _WorkerDatasetFactory(
            _GrowingPrefixDatasetFactory(visible=2),
            4,
        )

        restored = pickle.loads(pickle.dumps(factory))
        dataset = restored()

        self.assertEqual(len(dataset), 4)
        self.assertEqual(dataset.waits, [4])

    def test_direct_map_style_batches_delegate_batch_reads(self):
        dataset = mock.Mock()
        dataset.__getitems__ = mock.Mock(
            side_effect=lambda indexes: tuple(f"sample-{index}" for index in indexes)
        )

        batches = tuple(
            _missing_sample_batches(
                dataset,
                (1, 3, 4),
                batch_size=2,
                use_map_style_loader=True,
            )
        )

        self.assertEqual(
            batches,
            (
                ((1, "sample-1"), (3, "sample-3")),
                ((4, "sample-4"),),
            ),
        )
        self.assertEqual(
            [call.args[0] for call in dataset.__getitems__.call_args_list],
            [(1, 3), (4,)],
        )

    def test_changed_prefix_batches_keep_lazy_complement_indexes(self):
        class PlanningDataset:
            def __len__(self) -> int:
                return 2_000_000

            def _planning_length(self) -> int:
                return 1_000_000

            def __getitems__(self, indexes):
                return tuple(indexes)

        indexes = missing_indexes(frozenset({1, 4}), 2_000_000)
        batches = _missing_sample_batches(
            PlanningDataset(),
            indexes,
            sample_count=2_000_000,
            batch_size=2,
            use_map_style_loader=True,
        )
        with (
            mock.patch.object(
                type(indexes),
                "__iter__",
                side_effect=AssertionError("lazy complement was expanded"),
            ),
            mock.patch(
                "anydataset.store.materialize.materializer.resolve_setup_sample_count",
                return_value=1_000_000,
            ),
        ):
            first = next(batches)

        self.assertEqual(first, ((0, 0), (2, 2)))

    def test_materializer_permissions_respect_umask(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output = root / "target"
            staging = root / "staging"
            permissions = WritePermissions(file=0o640, directory=0o750)
            umask = 0o077
            sample = _audio_sample(torch.tensor([[1.0]]))
            previous_umask = os.umask(umask)
            try:
                ViewMaterializer(
                    output,
                    split="train",
                    staging_dir=staging,
                    fragment_samples=1,
                    write_workers=1,
                    permissions=permissions,
                ).write(
                    dataset_factory=_DatasetFactory((sample,)),
                    provider_factory=_ProviderFactory(),
                    devices="cpu",
                )
            finally:
                os.umask(previous_umask)

            for path in output.rglob("*"):
                requested = permissions.directory if path.is_dir() else permissions.file
                self.assertEqual(
                    stat.S_IMODE(path.stat().st_mode), requested & ~umask, path
                )
            self.assertEqual(
                stat.S_IMODE(output.stat().st_mode),
                permissions.directory & ~umask,
            )
            self.assertFalse(staging.exists())
            lock = root / ".target.materialize.lock"
            self.assertEqual(
                stat.S_IMODE(lock.stat().st_mode), permissions.file & ~umask
            )

    def test_materializer_resume_rejects_changed_permissions(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output = root / "target"
            staging = root / "staging"
            samples = tuple(
                _audio_sample(torch.tensor([[float(index)]])) for index in range(2)
            )
            first = WritePermissions(file=0o640, directory=0o750)
            second = WritePermissions(file=0o660, directory=0o770)
            umask = 0o027
            previous_umask = os.umask(umask)
            try:
                status = ViewMaterializer(
                    output,
                    split="train",
                    staging_dir=staging,
                    fragment_samples=1,
                    write_workers=0,
                    permissions=first,
                ).write(
                    dataset_factory=_DatasetFactory(samples),
                    provider_factory=_ProviderFactory(),
                    devices="cpu",
                    max_new_samples=1,
                    finalize=False,
                )
                self.assertEqual(status.completed_samples, 1)

                with self.assertRaisesRegex(ValueError, "permissions do not match"):
                    ViewMaterializer(
                        output,
                        split="train",
                        staging_dir=staging,
                        fragment_samples=1,
                        write_workers=0,
                        permissions=second,
                    ).write(
                        dataset_factory=_DatasetFactory(samples),
                        provider_factory=_ProviderFactory(),
                        devices="cpu",
                        max_new_samples=1,
                        finalize=False,
                    )
            finally:
                os.umask(previous_umask)

            self.assertEqual(
                stat.S_IMODE(staging.stat().st_mode), first.directory & ~umask
            )
            self.assertEqual(
                stat.S_IMODE((staging / "resume.json").stat().st_mode),
                first.file & ~umask,
            )

    def test_materializer_resumes_with_minimum_owner_permissions(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output = root / "target"
            staging = root / "staging"
            samples = tuple(
                _audio_sample(torch.tensor([[float(index)]])) for index in range(2)
            )
            permissions = WritePermissions(file=0o600, directory=0o700)
            umask = 0o077
            previous_umask = os.umask(umask)
            try:
                materializer = ViewMaterializer(
                    output,
                    split="train",
                    staging_dir=staging,
                    fragment_samples=1,
                    write_workers=0,
                    permissions=permissions,
                )

                first = materializer.write(
                    dataset_factory=_DatasetFactory(samples),
                    provider_factory=_ProviderFactory(),
                    devices="cpu",
                    max_new_samples=1,
                    finalize=False,
                )
                second = materializer.write(
                    dataset_factory=_DatasetFactory(samples),
                    provider_factory=_ProviderFactory(),
                    devices="cpu",
                    max_new_samples=1,
                    finalize=False,
                )
            finally:
                os.umask(previous_umask)

            self.assertEqual(first.completed_samples, 1)
            self.assertEqual(second.completed_samples, 2)
            self.assertEqual(stat.S_IMODE(staging.stat().st_mode), 0o700)
            self.assertEqual(
                stat.S_IMODE((root / ".target.materialize.lock").stat().st_mode),
                0o600,
            )

    def test_materializer_resume_validates_fragment_physical_length(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output = root / "target"
            staging = root / "staging"
            samples = tuple(
                _audio_sample(torch.tensor([[float(index)]])) for index in range(2)
            )
            materializer = ViewMaterializer(
                output,
                split="train",
                staging_dir=staging,
                fragment_samples=1,
                write_workers=0,
            )
            materializer.write(
                dataset_factory=_DatasetFactory(samples),
                provider_factory=_ProviderFactory(),
                devices="cpu",
                max_new_samples=1,
                finalize=False,
            )
            fragment = next(
                path
                for path in staging.iterdir()
                if path.is_dir() and (path / "fragment.json").is_file()
            )
            fragment_metadata = dict(read_json(fragment / "fragment.json"))
            fragment_metadata["sample_count"] = 2
            fragment_metadata["sample_indexes"] = [0, 1]
            write_json(fragment / "fragment.json", fragment_metadata)
            store_metadata = dict(read_json(fragment / "dataset.json"))
            store_metadata["sample_count"] = 2
            write_json(fragment / "dataset.json", store_metadata)

            with self.assertRaisesRegex(ValueError, "sample manifest row count"):
                materializer.write(
                    dataset_factory=_DatasetFactory(samples),
                    provider_factory=_ProviderFactory(),
                    devices="cpu",
                    max_new_samples=1,
                    finalize=False,
                )

    def test_materialization_status_has_stable_json_representation(self):
        status = MaterializationStatus(
            output_dir=Path("target"),
            expected_samples=7,
            completed_samples=3,
        )

        self.assertEqual(
            status.to_dict(),
            {
                "output_dir": "target",
                "expected_samples": 7,
                "completed_samples": 3,
                "pending_samples": 4,
                "sealed": False,
                "writer_active": False,
            },
        )

    def test_default_fragment_is_bounded_independently_of_shard_size(self):
        materializer = ViewMaterializer(
            Path("target"),
            max_shard_samples=12_345,
            batch_size=8,
        )

        self.assertEqual(materializer.fragment_samples, 1024)
        self.assertFalse(materializer.shuffle)
        self.assertEqual(materializer.seed, 0)

    def test_direct_batches_use_source_shuffle_and_keep_batch_indexes_sorted(self):
        dataset = _SourceShuffledAudioDataset(6)

        batches = tuple(
            _missing_sample_batches(
                dataset,
                (0, 2, 3, 5),
                batch_size=2,
                use_map_style_loader=True,
                shuffle=True,
                seed=7,
            )
        )

        self.assertEqual(
            [[index for index, _sample in batch] for batch in batches],
            [[3, 5], [0, 2]],
        )
        self.assertEqual(dataset.shuffle_calls, [(True, 7, 0, 1, 0)])

    def test_fragment_writer_skips_previously_completed_indexes(self):
        sample = _audio_sample(torch.tensor([[1.0]]))
        strategy = mock.Mock()
        strategy.uses_batch_provider.return_value = False
        strategy.materialize_sample.side_effect = lambda value, _provider: value

        with tempfile.TemporaryDirectory() as tmpdir:
            fragments_dir = Path(tmpdir) / "fragments"
            fragments_dir.mkdir()
            writer = materialize_fragments.FragmentBatchWriter(
                strategy=strategy,
                config=materialize_fragments.FragmentBatchConfig(
                    dataset_id="toy-audio",
                    split="train",
                    provenance={},
                    max_shard_samples=10,
                    max_shard_bytes=None,
                    fragment_samples=1,
                    write_workers=0,
                    write_prefetch=None,
                    writer_start_method="spawn",
                ),
                fragments_dir=fragments_dir,
                completed=frozenset({0}),
                provider=mock.Mock(),
            )
            with mock.patch.object(
                materialize_fragments,
                "write_fragment",
                wraps=materialize_fragments.write_fragment,
            ) as write_fragment:
                writer.write((((0, sample),),))

        strategy.materialize_sample.assert_not_called()
        write_fragment.assert_not_called()

    def test_fragment_writer_accepts_interleaved_batches(self):
        sample = _audio_sample(torch.tensor([[1.0]]))
        strategy = mock.Mock()
        strategy.uses_batch_provider.return_value = False
        strategy.materialize_sample.side_effect = lambda value, _provider: value
        identity = mock.Mock()
        identity.sample_ids.side_effect = lambda indexes: tuple(
            f"source-{index}" for index in indexes
        )
        stats = PipelineWorkerStats(
            worker=0,
            operation="provider",
            operation_name="Provider",
            requested_batch_size=2,
            num_workers=0,
            prefetch_factor=None,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            fragments_dir = Path(tmpdir) / "fragments"
            fragments_dir.mkdir()
            writer = materialize_fragments.FragmentBatchWriter(
                strategy=strategy,
                config=materialize_fragments.FragmentBatchConfig(
                    dataset_id="toy-audio",
                    split="train",
                    provenance={},
                    max_shard_samples=10,
                    max_shard_bytes=None,
                    fragment_samples=2,
                    write_workers=0,
                    write_prefetch=None,
                    writer_start_method="spawn",
                ),
                fragments_dir=fragments_dir,
                completed=frozenset(),
                provider=mock.Mock(),
                sample_identity=identity,
                performance=stats,
            )

            writer.write(
                (
                    ((0, sample), (2, sample)),
                    ((1, sample), (3, sample)),
                )
            )

        self.assertEqual(strategy.materialize_sample.call_count, 4)
        self.assertEqual(identity.sample_ids.call_count, 2)
        identity.sample_id.assert_not_called()
        self.assertEqual(stats.identity.calls, 2)
        self.assertEqual(stats.identity.samples, 4)
        self.assertEqual(stats.postprocess.calls, 2)
        self.assertEqual(stats.postprocess.samples, 4)

    def test_fragment_writer_rejects_repeated_indexes_across_batches(self):
        sample = _audio_sample(torch.tensor([[1.0]]))
        strategy = mock.Mock()
        strategy.uses_batch_provider.return_value = False
        strategy.materialize_sample.side_effect = lambda value, _provider: value

        with tempfile.TemporaryDirectory() as tmpdir:
            fragments_dir = Path(tmpdir) / "fragments"
            fragments_dir.mkdir()
            writer = materialize_fragments.FragmentBatchWriter(
                strategy=strategy,
                config=materialize_fragments.FragmentBatchConfig(
                    dataset_id="toy-audio",
                    split="train",
                    provenance={},
                    max_shard_samples=10,
                    max_shard_bytes=None,
                    fragment_samples=2,
                    write_workers=0,
                    write_prefetch=None,
                    writer_start_method="spawn",
                ),
                fragments_dir=fragments_dir,
                completed=frozenset(),
                provider=mock.Mock(),
            )

            with self.assertRaisesRegex(ValueError, "unique within a run"):
                writer.write(
                    (
                        ((0, sample), (2, sample)),
                        ((2, sample),),
                    )
                )

        self.assertEqual(strategy.materialize_sample.call_count, 2)

    def test_fragment_writer_rejects_descending_indexes(self):
        sample = _audio_sample(torch.tensor([[1.0]]))
        strategy = mock.Mock()
        strategy.uses_batch_provider.return_value = False

        with tempfile.TemporaryDirectory() as tmpdir:
            fragments_dir = Path(tmpdir) / "fragments"
            fragments_dir.mkdir()
            writer = materialize_fragments.FragmentBatchWriter(
                strategy=strategy,
                config=materialize_fragments.FragmentBatchConfig(
                    dataset_id="toy-audio",
                    split="train",
                    provenance={},
                    max_shard_samples=10,
                    max_shard_bytes=None,
                    fragment_samples=2,
                    write_workers=0,
                    write_prefetch=None,
                    writer_start_method="spawn",
                ),
                fragments_dir=fragments_dir,
                completed=frozenset(),
                provider=mock.Mock(),
            )

            with self.assertRaisesRegex(ValueError, "within each batch"):
                writer.write((((1, sample), (0, sample)),))

        strategy.materialize_sample.assert_not_called()

    def test_fragment_output_sink_deduplicates_and_sorts_write_jobs(self):
        sample = _audio_sample(torch.tensor([[1.0]]))

        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch.object(
                materialize_fragments,
                "write_fragment",
            ) as write_fragment:
                sink = materialize_fragments.FragmentOutputSink(
                    config=materialize_fragments.FragmentBatchConfig(
                        dataset_id="toy-audio",
                        split="train",
                        provenance={},
                        max_shard_samples=10,
                        max_shard_bytes=None,
                        fragment_samples=2,
                        write_workers=0,
                        write_prefetch=None,
                        writer_start_method="spawn",
                    ),
                    fragments_dir=Path(tmpdir) / "fragments",
                    completed=frozenset({0}),
                    expected=4,
                )
                with sink:
                    sink.submit(
                        (
                            (3, sample),
                            (1, sample),
                            (3, sample),
                            (0, sample),
                        )
                    )
                    sink.flush()
                    sink.submit(((2, sample), (1, sample)))

        jobs = tuple(call.args[0] for call in write_fragment.call_args_list)
        self.assertEqual([job.indexes for job in jobs], [(1, 3), (2,)])
        self.assertEqual(
            [tuple(index for index, _sample in job.samples) for job in jobs],
            [(1, 3), (2,)],
        )

    def test_fragment_output_sink_resolves_only_new_identity_indexes_in_batch(self):
        sample = _audio_sample(torch.tensor([[1.0]]))
        identity = mock.Mock()
        identity.sample_ids.side_effect = lambda indexes: tuple(
            f"source-{index}" for index in indexes
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch.object(
                materialize_fragments,
                "write_fragment",
            ) as write_fragment:
                sink = materialize_fragments.FragmentOutputSink(
                    config=materialize_fragments.FragmentBatchConfig(
                        dataset_id="toy-audio",
                        split="train",
                        provenance={},
                        max_shard_samples=10,
                        max_shard_bytes=None,
                        fragment_samples=2,
                        write_workers=0,
                        write_prefetch=None,
                        writer_start_method="spawn",
                    ),
                    fragments_dir=Path(tmpdir) / "fragments",
                    completed=frozenset({0}),
                    expected=4,
                    sample_identity=identity,
                )
                with sink:
                    sink.submit(((3, sample), (1, sample), (3, sample), (0, sample)))

        identity.sample_ids.assert_called_once_with((3, 1))
        identity.sample_id.assert_not_called()
        job = write_fragment.call_args.args[0]
        self.assertEqual(
            job.samples,
            ((1, "source-1", sample), (3, "source-3", sample)),
        )

    def test_fragment_output_sink_rejects_out_of_range_indexes(self):
        sample = _audio_sample(torch.tensor([[1.0]]))

        with tempfile.TemporaryDirectory() as tmpdir:
            sink = materialize_fragments.FragmentOutputSink(
                config=materialize_fragments.FragmentBatchConfig(
                    dataset_id="toy-audio",
                    split="train",
                    provenance={},
                    max_shard_samples=10,
                    max_shard_bytes=None,
                    fragment_samples=2,
                    write_workers=0,
                    write_prefetch=None,
                    writer_start_method="spawn",
                ),
                fragments_dir=Path(tmpdir) / "fragments",
                completed=frozenset(),
                expected=1,
            )
            with sink:
                with self.assertRaisesRegex(ValueError, "outside dataset: 1"):
                    sink.submit(((1, sample),))

    def test_fragment_output_sink_drains_large_submission_without_front_deletes(self):
        sample = _audio_sample(torch.tensor([[1.0]]))

        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch.object(
                materialize_fragments,
                "write_fragment",
            ) as write_fragment:
                sink = materialize_fragments.FragmentOutputSink(
                    config=materialize_fragments.FragmentBatchConfig(
                        dataset_id="toy-audio",
                        split="train",
                        provenance={},
                        max_shard_samples=10,
                        max_shard_bytes=None,
                        fragment_samples=2,
                        write_workers=0,
                        write_prefetch=None,
                        writer_start_method="spawn",
                    ),
                    fragments_dir=Path(tmpdir) / "fragments",
                    completed=frozenset(),
                )
                self.assertIsInstance(sink._pending_outputs, deque)
                with sink:
                    sink.submit(tuple((index, sample) for index in range(5)))

        jobs = tuple(call.args[0] for call in write_fragment.call_args_list)
        self.assertEqual([job.indexes for job in jobs], [(0, 1), (2, 3), (4,)])

    def test_callable_id_ignores_function_memory_address(self):
        first = partial(_factory_identity_target, 1, option="value")
        second = partial(_factory_identity_target, 1, option="value")

        self.assertEqual(callable_id(first), callable_id(second))
        self.assertNotIn("0x", repr(callable_id(first)))

    def test_resume_metadata_ignores_execution_config(self):
        target = Path("target")
        dataset_factory = _UnpicklableDatasetFactory(4)
        provider_factory = _ProviderFactory()
        dataset = dataset_factory()
        first = ViewMaterializer(
            target,
            batch_size=2,
            fragment_samples=2,
            num_workers=0,
            prefetch_factor=None,
            write_workers=1,
            write_prefetch=None,
            runtime=Runtime(process_start_method="spawn"),
        )
        second = ViewMaterializer(
            target,
            batch_size=8,
            fragment_samples=8,
            num_workers=4,
            prefetch_factor=2,
            write_workers=3,
            write_prefetch=6,
            runtime=Runtime(process_start_method="fork"),
        )

        self.assertEqual(
            first._resume_metadata(
                dataset,
                dataset_factory=dataset_factory,
                provider_factory=provider_factory,
                expected=4,
                use_map_style_loader=True,
            ),
            second._resume_metadata(
                dataset,
                dataset_factory=dataset_factory,
                provider_factory=provider_factory,
                expected=4,
                use_map_style_loader=True,
            ),
        )

    def test_resume_reuses_fragments_when_factory_execution_state_changes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target"
            first_calls = root / "first.calls"
            resumed_calls = root / "resumed.calls"
            samples = tuple(
                _audio_sample(torch.tensor([[float(index)]])) for index in range(4)
            )
            materializer = ViewMaterializer(
                target,
                split="train",
                batch_size=2,
                fragment_samples=2,
                input_id="source-v1",
                provider_id="codec-v1",
            )

            with self.assertRaisesRegex(RuntimeError, "stop after first batch"):
                materializer.write(
                    dataset_factory=_ExecutionDatasetFactory(
                        samples,
                        root / "cache-a",
                    ),
                    provider_factory=_FailOnceBatchProviderFactory(first_calls),
                    devices="cpu",
                )

            materializer.write(
                dataset_factory=_ExecutionDatasetFactory(
                    samples,
                    root / "cache-b",
                ),
                provider_factory=_FailOnceBatchProviderFactory(resumed_calls),
                devices="cpu",
            )

            self.assertEqual(
                first_calls.read_text(encoding="utf-8").splitlines(),
                ["0,1", "2,3"],
            )
            self.assertEqual(
                resumed_calls.read_text(encoding="utf-8").splitlines(),
                ["2,3"],
            )
            self.assertEqual(len(read_store_dataset(target)), 4)
            self.assertEqual(list(root.glob(".target.resume.stale-*")), [])

    def test_resume_metadata_includes_byte_shard_limit(self):
        dataset_factory = _UnpicklableDatasetFactory(1)
        provider_factory = _ProviderFactory()
        dataset = dataset_factory()

        unlimited = ViewMaterializer("target")._resume_metadata(
            dataset,
            dataset_factory=dataset_factory,
            provider_factory=provider_factory,
            expected=1,
            use_map_style_loader=True,
        )
        bounded = ViewMaterializer(
            "target",
            max_shard_bytes=10_240,
        )._resume_metadata(
            dataset,
            dataset_factory=dataset_factory,
            provider_factory=provider_factory,
            expected=1,
            use_map_style_loader=True,
        )

        self.assertNotEqual(unlimited, bounded)
        self.assertEqual(
            bounded["materializer"]["max_shard_bytes"],
            10_240,
        )

    def test_materializer_uses_output_dir_name_as_dataset_id(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "longcat-delta"
            sample = _audio_sample(torch.tensor([[1.0, 2.0]]))

            ViewMaterializer(target, split="train").write(
                dataset_factory=_DatasetFactory((sample,)),
                provider_factory=_ProviderFactory(offset=10),
                devices="cpu",
            )

            self.assertEqual(
                read_json(target / "dataset.json")["dataset_id"],
                "longcat-delta",
            )

    def test_materializer_rejects_legacy_anydataset_store_input(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source"
            target = root / "target"
            DatasetWriter(source, dataset_id="toy-audio", split="train").write(
                [_audio_sample(torch.tensor([[1.0]]))]
            )
            manifest = read_json(source / "dataset.json")
            manifest["schema_version"] = 2
            del manifest["provenance"]
            write_json(source / "dataset.json", manifest)

            with self.assertRaisesRegex(ValueError, "schema_version 2 is legacy"):
                ViewMaterializer(target, split="train").write(
                    dataset_factory=_StoreDatasetFactory(source, root),
                    provider_factory=_ProviderFactory(),
                    devices="cpu",
                )

    def test_materializer_rejects_direct_legacy_store_dataset_input(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source"
            target = root / "target"
            DatasetWriter(source, dataset_id="toy-audio", split="train").write(
                [_audio_sample(torch.tensor([[1.0]]))]
            )
            manifest = read_json(source / "dataset.json")
            manifest["schema_version"] = 2
            del manifest["provenance"]
            write_json(source / "dataset.json", manifest)

            with self.assertRaisesRegex(ValueError, "schema_version 2 is legacy"):
                ViewMaterializer(target, split="train").write(
                    dataset_factory=_DirectStoreDatasetFactory(source),
                    provider_factory=_ProviderFactory(),
                    devices="cpu",
                )

    def test_materializer_parallel_write_preserves_sample_indexes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "longcat-delta"
            samples = tuple(_text_sample(f"text-{index}") for index in range(2))

            ViewMaterializer(
                target,
                split="train",
            ).write(
                dataset_factory=_DatasetFactory(samples),
                provider_factory=_ParallelTextProviderFactory(),
                devices=("cpu:0", "cpu:1"),
            )

            stored = read_store_dataset(target)
            self.assertEqual(stored.manifest.dataset_id, "longcat-delta")
            self.assertEqual(
                [sample.sample_index for sample in stored.samples],
                [0, 1],
            )

    def test_materializer_cleans_workers_after_partial_start(self):
        context = mock.Mock()
        first = mock.Mock()
        first.is_alive.return_value = True
        second = mock.Mock()
        visibility: list[str | None] = []

        def first_start() -> None:
            visibility.append(os.environ.get("CUDA_VISIBLE_DEVICES"))

        def second_start() -> None:
            visibility.append(os.environ.get("CUDA_VISIBLE_DEVICES"))
            raise RuntimeError("start failed")

        first.start.side_effect = first_start
        second.start.side_effect = second_start
        context.Process.side_effect = (first, second)
        materializer = ViewMaterializer("output")

        with (
            mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "6,7"}),
            mock.patch(
                "anydataset.store.materialize.materializer.multiprocessing_context",
                return_value=context,
            ),
            mock.patch(
                "anydataset.store.materialize.materializer.free_port",
                return_value="1234",
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "start failed"):
                materializer._run_parallel_parts(
                    dataset_factory=_DatasetFactory(()),
                    provider_factory=_ProviderFactory(),
                    devices=("cuda:0", "cuda:1"),
                    logs_dir=Path("logs"),
                    worker_logs_dir=Path("worker-logs"),
                    fragments_dir=Path("fragments"),
                    expected=1,
                    use_map_style_loader=True,
                    completed_count=0,
                    missing_indexes=range(1),
                )
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "6,7")

        first.terminate.assert_called_once_with()
        first.join.assert_called_once_with()
        second.join.assert_not_called()
        self.assertEqual(visibility, ["6", "7"])
        configs = [call.kwargs["args"][0] for call in context.Process.call_args_list]
        self.assertEqual(
            [config.completed_indexes for config in configs],
            [(), ()],
        )
        self.assertEqual([config.device for config in configs], ["cuda:0", "cuda:1"])
        self.assertEqual(
            [config.worker_device for config in configs],
            ["cuda:0", "cuda:0"],
        )

    def test_materializer_rejects_daemonic_parent_for_nested_workers(self):
        process = mock.Mock()
        process.daemon = True
        process.name = "daemon-parent"
        dataset_factory = mock.Mock()
        provider_factory = mock.Mock()

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cases = (
                (ViewMaterializer(root / "readers", num_workers=1), "cpu"),
                (
                    ViewMaterializer(root / "devices"),
                    ("cpu:0", "cpu:1"),
                ),
            )
            with mock.patch(
                "anydataset._runtime.parallel.multiprocessing.current_process",
                return_value=process,
            ):
                for materializer, devices in cases:
                    with self.subTest(output_dir=materializer.output_dir):
                        with self.assertRaisesRegex(
                            RuntimeError,
                            "cannot start child processes.*application main process",
                        ):
                            materializer.write(
                                dataset_factory=dataset_factory,
                                provider_factory=provider_factory,
                                devices=devices,
                            )

        dataset_factory.assert_not_called()
        provider_factory.assert_not_called()

    def test_materializer_allows_daemonic_parent_without_child_processes(self):
        process = mock.Mock()
        process.daemon = True
        process.name = "daemon-parent"

        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "target"
            with mock.patch(
                "anydataset._runtime.parallel.multiprocessing.current_process",
                return_value=process,
            ):
                ViewMaterializer(target, num_workers=0).write(
                    dataset_factory=_DatasetFactory(
                        (_audio_sample(torch.tensor([[1.0]])),)
                    ),
                    provider_factory=_ProviderFactory(),
                    devices="cpu",
                )

            self.assertEqual(len(read_store_dataset(target)), 1)

    def test_materializer_writes_only_provider_output_by_default(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source"
            target = root / "target"
            waveform = torch.tensor([[1.0, 2.0, 3.0]])
            dataset = _source_dataset(source, root, [_audio_sample(waveform)])

            ViewMaterializer(target, split="train").write(
                dataset_factory=_DatasetFactory(dataset),
                provider_factory=_ProviderFactory(offset=10),
                devices="cpu",
            )

            stored = read_store_dataset(target)
            sample = _read_sample(target, root)

            self.assertEqual(
                set(stored.views),
                {(Role.DEFAULT, Modality.AUDIO, AudioView.LONGCAT)},
            )
            self.assertFalse(
                view_dir(
                    target,
                    (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM),
                ).exists()
            )
            self.assertEqual(
                set(sample[Role.DEFAULT, Modality.AUDIO].views), {AudioView.LONGCAT}
            )
            self.assertTrue(
                torch.equal(
                    sample[Role.DEFAULT, Modality.AUDIO].views[AudioView.LONGCAT][
                        "semantic_codes"
                    ],
                    torch.tensor([[11, 12, 13]]),
                )
            )

    def test_materializer_uses_batch_provider_when_batch_size_is_set(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source"
            target = root / "target"
            dataset = _source_dataset(
                source,
                root,
                [
                    _audio_sample(torch.tensor([[1.0, 2.0, 3.0]])),
                    _audio_sample(torch.tensor([[4.0]])),
                ],
            )
            provider = _BatchProvider()

            ViewMaterializer(target, batch_size=2).write(
                dataset_factory=_DatasetFactory(dataset),
                provider_factory=_StaticProviderFactory(provider),
                devices="cpu",
            )

            stored = read_store_dataset(target)
            self.assertEqual(provider.batch_shapes, [(2, 1, 3)])
            self.assertEqual(provider.single_calls, 0)
            self.assertTrue(
                torch.equal(
                    stored[0][Role.DEFAULT, Modality.AUDIO].views[AudioView.LONGCAT][
                        "semantic_codes"
                    ],
                    torch.tensor([[1, 2, 3]]),
                )
            )
            self.assertTrue(
                torch.equal(
                    stored[1][Role.DEFAULT, Modality.AUDIO].views[AudioView.LONGCAT][
                        "semantic_codes"
                    ],
                    torch.tensor([[4]]),
                )
            )

    def test_materializer_uses_remote_provider_with_spawn_loader(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target"
            samples = (
                _text_sample("hello"),
                _text_sample("world"),
            )
            address = (
                Path("/tmp") / f"anydataset-provider-{os.getpid()}-{id(self)}.sock"
            )
            server = ProviderServer(
                address=address,
                provider_factory=_TextBatchProviderFactory(prefix="remote"),
                device="cpu",
            )

            with server:
                ViewMaterializer(
                    target,
                    batch_size=2,
                    num_workers=1,
                    runtime=Runtime(
                        server_start_method="spawn",
                    ),
                ).write(
                    dataset_factory=_DatasetFactory(samples),
                    provider_factory=RemoteProviderFactory(
                        TextView.TEXT,
                        {"cpu": address},
                    ),
                    devices="cpu",
                )

            stored = read_store_dataset(target)
            self.assertEqual(
                stored[0][Role.DEFAULT, Modality.TEXT].views[TextView.TEXT],
                "remote:hello",
            )
            self.assertEqual(
                stored[1][Role.DEFAULT, Modality.TEXT].views[TextView.TEXT],
                "remote:world",
            )

    def test_materializer_uses_scalar_remote_provider_with_canonical_item(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target"
            address = (
                Path("/tmp") / f"anydataset-provider-{os.getpid()}-{id(self)}.sock"
            )
            server = ProviderServer(
                address=address,
                provider_factory=_TextProviderFactory(prefix="remote"),
                device="cpu",
            )

            with server:
                ViewMaterializer(target).write(
                    dataset_factory=_DatasetFactory((_text_sample("hello"),)),
                    provider_factory=RemoteProviderFactory(
                        TextView.TEXT,
                        {"cpu": address},
                    ),
                    devices="cpu",
                )

            stored = read_store_dataset(target)
            self.assertEqual(
                stored[0][Role.DEFAULT, Modality.TEXT].views[TextView.TEXT],
                "remote:hello",
            )

    def test_materializer_collates_multiple_roles_for_one_batch_provider_call(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source"
            target = root / "target"
            dataset = _source_dataset(
                source,
                root,
                [
                    _role_audio_sample(
                        source_waveform=torch.tensor([[1.0, 2.0, 3.0]]),
                        target_waveform=torch.tensor([[4.0]]),
                    ),
                    _role_audio_sample(
                        source_waveform=torch.tensor([[5.0]]),
                        target_waveform=torch.tensor([[6.0, 7.0]]),
                    ),
                ],
            )
            provider = _MultiRoleBatchProvider()

            ViewMaterializer(target, batch_size=2).write(
                dataset_factory=_DatasetFactory(dataset),
                provider_factory=_StaticProviderFactory(provider),
                devices="cpu",
            )

            stored = read_store_dataset(target)
            self.assertEqual(
                provider.batch_refs,
                [
                    (
                        (Role.SOURCE, Modality.AUDIO),
                        (Role.TARGET, Modality.AUDIO),
                    )
                ],
            )
            self.assertTrue(
                torch.equal(
                    stored[0][Role.SOURCE, Modality.AUDIO].views[AudioView.LONGCAT][
                        "semantic_codes"
                    ],
                    torch.tensor([[1, 2, 3]]),
                )
            )
            self.assertTrue(
                torch.equal(
                    stored[0][Role.TARGET, Modality.AUDIO].views[AudioView.LONGCAT][
                        "semantic_codes"
                    ],
                    torch.tensor([[4]]),
                )
            )
            self.assertTrue(
                torch.equal(
                    stored[1][Role.SOURCE, Modality.AUDIO].views[AudioView.LONGCAT][
                        "semantic_codes"
                    ],
                    torch.tensor([[5]]),
                )
            )
            self.assertTrue(
                torch.equal(
                    stored[1][Role.TARGET, Modality.AUDIO].views[AudioView.LONGCAT][
                        "semantic_codes"
                    ],
                    torch.tensor([[6, 7]]),
                )
            )

    def test_materializer_rejects_wrong_batch_provider_output_count(self):
        provider = _BadBatchProvider()

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            with self.assertRaisesRegex(ValueError, "1 outputs for 2 samples"):
                ViewMaterializer(root / "target", batch_size=2).write(
                    dataset_factory=_DatasetFactory(
                        (
                            _audio_sample(torch.tensor([[1.0]])),
                            _audio_sample(torch.tensor([[2.0]])),
                        )
                    ),
                    provider_factory=_StaticProviderFactory(provider),
                    devices="cpu",
                )

    def test_materializer_rejects_string_batch_provider_outputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            with self.assertRaisesRegex(TypeError, "non-string sequence"):
                ViewMaterializer(root / "target", batch_size=2).write(
                    dataset_factory=_DatasetFactory(
                        (
                            _audio_sample(torch.tensor([[1.0]])),
                            _audio_sample(torch.tensor([[2.0]])),
                        )
                    ),
                    provider_factory=_StaticProviderFactory(_StringBatchProvider()),
                    devices="cpu",
                )

    def test_materializer_rejects_plain_string_batch_reference_keys(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            with self.assertRaisesRegex(TypeError, "reference keys"):
                ViewMaterializer(root / "target", batch_size=2).write(
                    dataset_factory=_DatasetFactory(
                        (
                            _audio_sample(torch.tensor([[1.0]])),
                            _audio_sample(torch.tensor([[2.0]])),
                        )
                    ),
                    provider_factory=_StaticProviderFactory(_StringRefBatchProvider()),
                    devices="cpu",
                )

    def test_materializer_starts_cuda_memory_tracking_before_provider_load(self):
        order: list[str] = []
        provider = _Provider()

        def provider_factory(_device: str):
            order.append("provider")
            return provider

        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "target"
            with (
                mock.patch(
                    "anydataset.store.materialize.materializer.set_torch_device"
                ),
                mock.patch(
                    "anydataset.store.materialize.materializer."
                    "PipelineWorkerStats.start_device_memory",
                    autospec=True,
                    side_effect=lambda _stats: order.append("memory"),
                ),
            ):
                ViewMaterializer(
                    target,
                    input_id="source-v1",
                    provider_id="provider-v1",
                ).write(
                    dataset_factory=_DatasetFactory(
                        (_audio_sample(torch.tensor([[1.0]])),)
                    ),
                    provider_factory=provider_factory,
                    devices="cuda:0",
                )

        self.assertEqual(order[:2], ["memory", "provider"])

    def test_materializer_splits_oom_batch_and_recaptures_padding(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            home = root / "home"
            source = root / "source"
            target = root / "target"
            dataset = _source_dataset(
                source,
                root,
                [
                    _audio_sample(torch.tensor([[1.0, 2.0, 3.0, 4.0]])),
                    _audio_sample(torch.tensor([[5.0, 6.0, 7.0]])),
                    _audio_sample(torch.tensor([[8.0, 9.0]])),
                    _audio_sample(torch.tensor([[10.0]])),
                ],
            )
            provider = _SplitOnOomBatchProvider()
            stdout = io.StringIO()

            with (
                mock.patch.dict(os.environ, {"ANYDATASET_HOME": str(home)}),
                redirect_stdout(stdout),
            ):
                ViewMaterializer(target, batch_size=4).write(
                    dataset_factory=_DatasetFactory(dataset),
                    provider_factory=_StaticProviderFactory(provider),
                    devices="cpu",
                )
                events = _events(home)

            stored = read_store_dataset(target)
            codes = [
                stored[index][Role.DEFAULT, Modality.AUDIO].views[AudioView.LONGCAT][
                    "semantic_codes"
                ]
                for index in range(4)
            ]

        self.assertEqual(
            provider.batch_shapes,
            [
                (4, 1, 4),
                (2, 1, 4),
                (1, 1, 4),
                (1, 1, 3),
                (2, 1, 2),
                (1, 1, 2),
                (1, 1, 1),
            ],
        )
        self.assertTrue(torch.equal(codes[0], torch.tensor([[1, 2, 3, 4]])))
        self.assertTrue(torch.equal(codes[1], torch.tensor([[5, 6, 7]])))
        self.assertTrue(torch.equal(codes[2], torch.tensor([[8, 9]])))
        self.assertTrue(torch.equal(codes[3], torch.tensor([[10]])))
        self.assertIn(
            "materialize views: provider OOM: worker=0 "
            "provider=_SplitOnOomBatchProvider batch_size=4; "
            "retrying as 2+2 after cache cleanup; "
            "oom_count=1 provider_calls=1 split/call=1.000000",
            stdout.getvalue(),
        )
        oom_events = [
            entry
            for entry in events
            if entry["event"] == "materializer_provider_oom_split"
        ]
        self.assertEqual(len(oom_events), 3)
        self.assertEqual(
            oom_events[0]["fields"]["provider"],
            "_SplitOnOomBatchProvider",
        )
        self.assertEqual(oom_events[0]["fields"]["batch_size"], 4)
        self.assertEqual(oom_events[0]["fields"]["oom_count"], 1)
        self.assertEqual(oom_events[0]["fields"]["provider_calls"], 1)
        self.assertEqual(oom_events[0]["fields"]["split_call_ratio"], 1.0)
        self.assertEqual(oom_events[-1]["fields"]["oom_count"], 3)
        self.assertEqual(oom_events[-1]["fields"]["provider_calls"], 5)
        self.assertAlmostEqual(
            oom_events[-1]["fields"]["split_call_ratio"],
            3 / 5,
        )
        worker_summary = [
            entry["fields"]
            for entry in events
            if entry["event"] == "materializer_worker_summary"
        ][0]
        self.assertEqual(worker_summary["provider_calls"], 7)
        self.assertEqual(worker_summary["provider_samples"], 12)
        self.assertEqual(worker_summary["provider_batch_size_min"], 1)
        self.assertEqual(worker_summary["provider_batch_size_max"], 4)
        self.assertEqual(worker_summary["oom_count"], 3)
        self.assertAlmostEqual(worker_summary["split_call_ratio"], 3 / 7)
        run_summary = [
            entry["fields"]
            for entry in events
            if entry["event"] == "materializer_run_summary"
        ][-1]
        self.assertEqual(run_summary["provider_calls"], 7)
        self.assertEqual(run_summary["provider_samples"], 12)
        self.assertEqual(run_summary["oom_count"], 3)
        self.assertAlmostEqual(run_summary["split_call_ratio"], 3 / 7)
        committed_event = [
            entry for entry in events if entry["event"] == "materializer_committed"
        ][0]
        self.assertEqual(committed_event["fields"]["expected"], 4)
        self.assertEqual(committed_event["fields"]["path"], str(target))

    def test_materializer_clears_cuda_cache_before_splitting_oom_batch(self):
        provider = _SplitOnOomBatchProvider()

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source"
            target = root / "target"
            dataset = _source_dataset(
                source,
                root,
                [
                    _audio_sample(torch.tensor([[1.0]])),
                    _audio_sample(torch.tensor([[2.0]])),
                ],
            )

            with mock.patch("anydataset._runtime.oom.clear_cuda_cache") as clear:
                ViewMaterializer(target, batch_size=2).write(
                    dataset_factory=_DatasetFactory(dataset),
                    provider_factory=_StaticProviderFactory(provider),
                    devices="cpu",
                )

        clear.assert_called_once_with()

    def test_materializer_does_not_split_non_oom_batch_errors(self):
        provider = _NonOomBatchProvider()

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            with self.assertRaisesRegex(RuntimeError, "bad batch"):
                ViewMaterializer(root / "target", batch_size=2).write(
                    dataset_factory=_DatasetFactory(
                        (
                            _audio_sample(torch.tensor([[1.0]])),
                            _audio_sample(torch.tensor([[2.0]])),
                        )
                    ),
                    provider_factory=_StaticProviderFactory(provider),
                    devices="cpu",
                )

        self.assertEqual(provider.batch_shapes, [(2, 1, 1)])

    def test_materializer_processes_multiple_roles(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source"
            target = root / "target"
            dataset = _source_dataset(
                source,
                root,
                [
                    {
                        (Role.SOURCE, Modality.AUDIO): AudioItem(
                            views={AudioView.WAVEFORM: (torch.tensor([[1.0, 2.0]]), 4)}
                        ),
                        (Role.TARGET, Modality.AUDIO): AudioItem(
                            views={AudioView.WAVEFORM: (torch.tensor([[3.0, 4.0]]), 4)}
                        ),
                    }
                ],
            )

            ViewMaterializer(target, split="train").write(
                dataset_factory=_DatasetFactory(dataset),
                provider_factory=_ProviderFactory(offset=10),
                devices="cpu",
            )

            stored = read_store_dataset(target)
            sample = _read_sample(target, root)

            self.assertEqual(
                set(stored.views),
                {
                    (Role.SOURCE, Modality.AUDIO, AudioView.LONGCAT),
                    (Role.TARGET, Modality.AUDIO, AudioView.LONGCAT),
                },
            )
            self.assertTrue(
                torch.equal(
                    sample[Role.SOURCE, Modality.AUDIO].views[AudioView.LONGCAT][
                        "semantic_codes"
                    ],
                    torch.tensor([[11, 12]]),
                )
            )
            self.assertTrue(
                torch.equal(
                    sample[Role.TARGET, Modality.AUDIO].views[AudioView.LONGCAT][
                        "semantic_codes"
                    ],
                    torch.tensor([[13, 14]]),
                )
            )

    def test_materializer_skips_items_from_other_modalities(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source"
            target = root / "target"
            dataset = _source_dataset(
                source,
                root,
                [
                    {
                        (Role.DEFAULT, Modality.AUDIO): AudioItem(
                            views={AudioView.WAVEFORM: (torch.tensor([[1.0, 2.0]]), 4)}
                        ),
                        (Role.DEFAULT, Modality.TEXT): TextItem(
                            views={TextView.TEXT: "hello"},
                            meta={TextMeta.LANG: Lang.EN},
                        ),
                    }
                ],
            )

            ViewMaterializer(target, split="train").write(
                dataset_factory=_DatasetFactory(dataset),
                provider_factory=_ProviderFactory(offset=10),
                devices="cpu",
            )

            stored = read_store_dataset(target)
            sample = _read_sample(target, root)

            self.assertEqual(
                set(stored.views),
                {(Role.DEFAULT, Modality.AUDIO, AudioView.LONGCAT)},
            )
            self.assertEqual(set(sample), {(Role.DEFAULT, Modality.AUDIO)})
            self.assertTrue(
                torch.equal(
                    sample[Role.DEFAULT, Modality.AUDIO].views[AudioView.LONGCAT][
                        "semantic_codes"
                    ],
                    torch.tensor([[11, 12]]),
                )
            )

    def test_materializer_keep_schema_copies_selected_item_fields(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source"
            target = root / "target"
            dataset = _source_dataset(
                source,
                root,
                [
                    {
                        (Role.DEFAULT, Modality.AUDIO): AudioItem(
                            views={
                                AudioView.WAVEFORM: (
                                    torch.tensor([[1.0, 2.0]]),
                                    4,
                                )
                            }
                        ),
                        (Role.DEFAULT, Modality.TEXT): TextItem(
                            views={TextView.TEXT: "hello"},
                            meta={TextMeta.LANG: Lang.EN},
                        ),
                    }
                ],
            )

            ViewMaterializer(
                target,
                split="train",
                keep_schema={
                    (Role.DEFAULT, Modality.TEXT): TextReq(
                        views=frozenset({TextView.TEXT}),
                        meta=frozenset({TextMeta.LANG}),
                    )
                },
            ).write(
                dataset_factory=_DatasetFactory(dataset),
                provider_factory=_ProviderFactory(offset=10),
                devices="cpu",
            )

            stored = read_store_dataset(target)
            sample = _read_sample(target, root)

            self.assertEqual(
                set(stored.views),
                {
                    (Role.DEFAULT, Modality.AUDIO, AudioView.LONGCAT),
                    (Role.DEFAULT, Modality.TEXT, TextView.TEXT),
                },
            )
            self.assertEqual(
                set(sample[Role.DEFAULT, Modality.AUDIO].views),
                {AudioView.LONGCAT},
            )
            self.assertEqual(
                sample[Role.DEFAULT, Modality.TEXT].views[TextView.TEXT],
                "hello",
            )
            self.assertEqual(
                sample[Role.DEFAULT, Modality.TEXT].meta[TextMeta.LANG],
                Lang.EN,
            )

    def test_materializer_writes_semantic_ids_to_store_provenance(self):
        sample = _audio_sample(torch.tensor([[1.0, 2.0]]))
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "target"
            ViewMaterializer(
                target,
                input_id="input-v2",
                provider_id="provider-v3",
            ).write(
                dataset_factory=_DatasetFactory((sample,)),
                provider_factory=_ProviderFactory(offset=10),
                devices="cpu",
            )

            manifest = read_store_dataset(target).manifest

        self.assertEqual(
            manifest.provenance,
            {"input_id": "input-v2", "provider_id": "provider-v3"},
        )

    def test_materializer_keep_schema_merges_same_item_fields(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source"
            target = root / "target"
            waveform = torch.tensor([[1.0, 2.0]])
            dataset = _source_dataset(source, root, [_audio_sample(waveform)])

            ViewMaterializer(
                target,
                split="train",
                keep_schema={
                    (Role.DEFAULT, Modality.AUDIO): AudioReq(
                        views=frozenset({AudioView.WAVEFORM})
                    )
                },
            ).write(
                dataset_factory=_DatasetFactory(dataset),
                provider_factory=_ProviderFactory(offset=10),
                devices="cpu",
            )

            sample = _read_sample(target, root)
            audio = sample[Role.DEFAULT, Modality.AUDIO]

            self.assertEqual(
                set(audio.views),
                {AudioView.WAVEFORM, AudioView.LONGCAT},
            )
            self.assertTrue(torch.equal(audio.views[AudioView.WAVEFORM][0], waveform))
            self.assertTrue(
                torch.equal(
                    audio.views[AudioView.LONGCAT]["semantic_codes"],
                    torch.tensor([[11, 12]]),
                )
            )

    def test_materializer_keep_schema_rejects_output_view_conflict(self):
        sample = {
            (Role.DEFAULT, Modality.AUDIO): AudioItem(
                views={
                    AudioView.WAVEFORM: (torch.tensor([[1.0]]), 4),
                    AudioView.LONGCAT: {"semantic_codes": torch.tensor([[0]])},
                }
            )
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "view conflict"):
                ViewMaterializer(
                    Path(tmpdir) / "target",
                    keep_schema={
                        (Role.DEFAULT, Modality.AUDIO): AudioReq(
                            views=frozenset({AudioView.LONGCAT})
                        )
                    },
                ).write(
                    dataset_factory=_DatasetFactory((sample,)),
                    provider_factory=_ProviderFactory(offset=10),
                    devices="cpu",
                )

    def test_materializer_parallel_keep_schema_copies_selected_fields(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source"
            target = root / "target"
            samples = tuple(
                {
                    (Role.DEFAULT, Modality.AUDIO): AudioItem(
                        views={
                            AudioView.WAVEFORM: (
                                torch.tensor([[float(index)]]),
                                4,
                            )
                        }
                    ),
                    (Role.DEFAULT, Modality.TEXT): TextItem(
                        views={TextView.TEXT: f"text-{index}"},
                        meta={TextMeta.LANG: Lang.EN},
                    ),
                }
                for index in range(2)
            )
            DatasetWriter(source, dataset_id="toy-mixed", split="train").write(samples)

            ViewMaterializer(
                target,
                keep_schema={
                    (Role.DEFAULT, Modality.TEXT): TextReq(
                        views=frozenset({TextView.TEXT}),
                        meta=frozenset({TextMeta.LANG}),
                    )
                },
            ).write(
                dataset_factory=_StoreDatasetFactory(source, root),
                provider_factory=_ParallelProviderFactory(),
                devices=("cpu:0", "cpu:1"),
            )

            stored = read_store_dataset(target)

            self.assertEqual(len(stored), 2)
            for index in range(2):
                sample = stored[index]
                self.assertEqual(
                    sample[Role.DEFAULT, Modality.TEXT].views[TextView.TEXT],
                    f"text-{index}",
                )
                self.assertEqual(
                    sample[Role.DEFAULT, Modality.TEXT].meta[TextMeta.LANG],
                    Lang.EN,
                )

    def test_modality_materializer_adds_missing_modality_with_empty_meta(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source"
            target = root / "target"
            DatasetWriter(source, dataset_id="toy-text", split="train").write(
                [
                    {
                        (Role.DEFAULT, Modality.TEXT): TextItem(
                            views={TextView.TEXT: "hello"},
                            meta={TextMeta.LANG: Lang.EN},
                        )
                    }
                ]
            )

            ModalityMaterializer(
                target,
                split="train",
                keep_schema={
                    (Role.DEFAULT, Modality.TEXT): TextReq(
                        views=frozenset({TextView.TEXT}),
                        meta=frozenset({TextMeta.LANG}),
                    )
                },
            ).write(
                dataset_factory=_StoreDatasetFactory(source, root),
                provider_factory=_TTSProviderFactory(),
                devices="cpu",
            )
            stored = read_store_dataset(target)
            delta = _read_sample(target, root)

            self.assertEqual(
                set(stored.views),
                {
                    (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM),
                    (Role.DEFAULT, Modality.TEXT, TextView.TEXT),
                },
            )
            self.assertEqual(
                set(delta),
                {
                    (Role.DEFAULT, Modality.AUDIO),
                    (Role.DEFAULT, Modality.TEXT),
                },
            )
            waveform, sample_rate = delta[Role.DEFAULT, Modality.AUDIO].views[
                AudioView.WAVEFORM
            ]
            self.assertTrue(torch.equal(waveform, torch.tensor([[5.0]])))
            self.assertEqual(sample_rate, 16000)
            self.assertEqual(delta[Role.DEFAULT, Modality.AUDIO].meta, {})
            self.assertEqual(
                delta[Role.DEFAULT, Modality.TEXT].meta[TextMeta.LANG],
                Lang.EN,
            )

    def test_modality_materializer_collates_multiple_roles_for_one_batch_provider_call(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source"
            target = root / "target"
            DatasetWriter(source, dataset_id="toy-text", split="train").write(
                [
                    _role_text_sample(source_text="hello", target_text="hi"),
                    _role_text_sample(source_text="world", target_text="ok"),
                ]
            )
            provider = _MultiRoleTTSProvider()

            ModalityMaterializer(target, split="train", batch_size=2).write(
                dataset_factory=_StoreDatasetFactory(source, root),
                provider_factory=_StaticProviderFactory(provider),
                devices="cpu",
            )

            stored = read_store_dataset(target)
            self.assertEqual(
                provider.batch_refs,
                [
                    (
                        (Role.SOURCE, Modality.TEXT),
                        (Role.TARGET, Modality.TEXT),
                    )
                ],
            )
            source_waveform, _ = stored[0][Role.SOURCE, Modality.AUDIO].views[
                AudioView.WAVEFORM
            ]
            target_waveform, _ = stored[0][Role.TARGET, Modality.AUDIO].views[
                AudioView.WAVEFORM
            ]
            self.assertTrue(torch.equal(source_waveform, torch.tensor([[5.0]])))
            self.assertTrue(torch.equal(target_waveform, torch.tensor([[2.0]])))

    def test_modality_materializer_limits_roles(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target"
            samples = (_role_text_sample(source_text="hello", target_text="hi"),)

            ModalityMaterializer(
                target,
                split="train",
                roles={Role.TARGET},
            ).write(
                dataset_factory=_DatasetFactory(samples),
                provider_factory=_TTSProviderFactory(),
                devices="cpu",
            )

            stored = read_store_dataset(target)
            self.assertEqual(
                set(stored[0]),
                {(Role.TARGET, Modality.AUDIO)},
            )

    def test_modality_materializer_limits_batch_roles(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target"
            samples = (
                _role_text_sample(source_text="hello", target_text="hi"),
                _role_text_sample(source_text="world", target_text="ok"),
            )
            provider = _MultiRoleTTSProvider()

            ModalityMaterializer(
                target,
                split="train",
                batch_size=2,
                roles={Role.TARGET},
            ).write(
                dataset_factory=_DatasetFactory(samples),
                provider_factory=_StaticProviderFactory(provider),
                devices="cpu",
            )

            self.assertEqual(
                provider.batch_refs,
                [((Role.TARGET, Modality.TEXT),)],
            )
            stored = read_store_dataset(target)
            self.assertEqual(
                set(stored[0]),
                {(Role.TARGET, Modality.AUDIO)},
            )

    def test_modality_materializer_uses_batch_only_provider_at_batch_size_one(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "qwen-delta"
            sample = {
                (Role.DEFAULT, Modality.TEXT): TextItem(
                    views={TextView.TEXT: "hello", TextView.SPEAKERS: "Vivian"},
                )
            }

            ModalityMaterializer(target, split="train", batch_size=1).write(
                dataset_factory=_DatasetFactory((sample,)),
                provider_factory=_StaticProviderFactory(_BatchOnlyTTSProvider()),
                devices="cpu",
            )

            stored = read_store_dataset(target)
            output = stored[0][Role.DEFAULT, Modality.AUDIO]
            waveform, sample_rate = output.views[AudioView.WAVEFORM]
            self.assertTrue(torch.equal(waveform, torch.tensor([[1.0, 2.0]])))
            self.assertEqual(sample_rate, 16000)
            self.assertEqual(output.meta[AudioMeta.SPEAKER_ID], "Vivian")

    def test_modality_materializer_passes_reference_role_output(self):
        sample = {
            (Role.SOURCE, Modality.TEXT): TextItem(views={TextView.TEXT: "source"}),
            (Role.SOURCE, Modality.AUDIO): AudioItem(
                views={AudioView.WAVEFORM: (torch.tensor([[1.0, 2.0]]), 16000)}
            ),
            (Role.TARGET, Modality.TEXT): TextItem(views={TextView.TEXT: "target"}),
        }
        provider = _ReferenceTTSProvider(reference_role=Role.SOURCE)
        with tempfile.TemporaryDirectory() as tmpdir:
            ModalityMaterializer(Path(tmpdir) / "target").write(
                dataset_factory=_DatasetFactory((sample,)),
                provider_factory=_StaticProviderFactory(provider),
                devices="cpu",
            )

        self.assertEqual(provider.calls, [("target", 3.0)])

    def test_modality_materializer_requires_reference_output_first(self):
        sample = {
            (Role.SOURCE, Modality.TEXT): TextItem(views={TextView.TEXT: "source"}),
            (Role.TARGET, Modality.TEXT): TextItem(views={TextView.TEXT: "target"}),
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "Reference role"):
                ModalityMaterializer(Path(tmpdir) / "target").write(
                    dataset_factory=_DatasetFactory((sample,)),
                    provider_factory=_StaticProviderFactory(
                        _ReferenceTTSProvider(reference_role=Role.SOURCE)
                    ),
                    devices="cpu",
                )

    def test_modality_materializer_reports_modality_batch_reference_errors(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source"
            DatasetWriter(source, dataset_id="toy-text", split="train").write(
                [
                    _role_text_sample(source_text="hello", target_text="hi"),
                    _role_text_sample(source_text="world", target_text="ok"),
                ]
            )

            with self.assertRaisesRegex(ValueError, "Batch modality provider"):
                ModalityMaterializer(
                    root / "target",
                    split="train",
                    batch_size=2,
                ).write(
                    dataset_factory=_StoreDatasetFactory(source, root),
                    provider_factory=_StaticProviderFactory(_BadMultiRoleTTSProvider()),
                    devices="cpu",
                )

    def test_modality_materializer_can_add_text_from_audio(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source"
            target = root / "target"
            DatasetWriter(source, dataset_id="toy-audio", split="train").write(
                [_audio_sample(torch.tensor([[1.0, 2.0, 3.0]]))]
            )

            ModalityMaterializer(target, split="train").write(
                dataset_factory=_StoreDatasetFactory(source, root),
                provider_factory=_ASRProviderFactory(),
                devices="cpu",
            )
            sample = _read_sample(target, root)

            self.assertEqual(set(sample), {(Role.DEFAULT, Modality.TEXT)})
            self.assertEqual(
                sample[Role.DEFAULT, Modality.TEXT].views[TextView.TEXT],
                "sum=6",
            )
            self.assertEqual(sample[Role.DEFAULT, Modality.TEXT].meta, {})

    def test_modality_materializer_rejects_existing_output_modality(self):
        sample = {
            (Role.DEFAULT, Modality.TEXT): TextItem(views={TextView.TEXT: "hello"}),
            (Role.DEFAULT, Modality.AUDIO): AudioItem(
                views={AudioView.WAVEFORM: (torch.tensor([[1.0]]), 4)}
            ),
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "already has output modality"):
                ModalityMaterializer(Path(tmpdir) / "target").write(
                    dataset_factory=_DatasetFactory((sample,)),
                    provider_factory=_TTSProviderFactory(),
                    devices="cpu",
                )

    def test_modality_materializer_rejects_ambiguous_input_modality(self):
        sample = {
            (Role.DEFAULT, Modality.TEXT): TextItem(views={TextView.TEXT: "hello"}),
            (Role.DEFAULT, Modality.IMAGE): ImageItem(
                views={ImageView.PIXEL: [[1, 2], [3, 4]]}
            ),
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "exactly one input modality"):
                ModalityMaterializer(Path(tmpdir) / "target").write(
                    dataset_factory=_DatasetFactory((sample,)),
                    provider_factory=_TTSProviderFactory(),
                    devices="cpu",
                )

    def test_materializer_output_is_standalone_store(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source"
            target = root / "target"
            waveform = torch.tensor([[1.0, 2.0]])
            DatasetWriter(source, dataset_id="toy-audio", split="train").write(
                [
                    {
                        (Role.DEFAULT, Modality.AUDIO): AudioItem(
                            views={AudioView.WAVEFORM: (waveform, 4)}
                        ),
                        (Role.DEFAULT, Modality.TEXT): TextItem(
                            views={TextView.TEXT: "hello"},
                            meta={TextMeta.LANG: Lang.EN},
                        ),
                    }
                ]
            )

            ViewMaterializer(target, split="train").write(
                dataset_factory=_StoreDatasetFactory(source, root),
                provider_factory=_ProviderFactory(offset=10),
                devices="cpu",
            )
            sample = _store_dataset(target, root)[0]

        audio = sample[Role.DEFAULT, Modality.AUDIO]
        self.assertEqual(set(audio.views), {AudioView.LONGCAT})
        self.assertTrue(
            torch.equal(
                audio.views[AudioView.LONGCAT]["semantic_codes"],
                torch.tensor([[11, 12]]),
            )
        )

    def test_materializer_output_keeps_explicit_input_fields(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source"
            target = root / "target"
            waveform = torch.tensor([[1.0, 2.0]])
            DatasetWriter(source, dataset_id="toy-audio", split="train").write(
                [
                    {
                        (Role.DEFAULT, Modality.AUDIO): AudioItem(
                            views={AudioView.WAVEFORM: (waveform, 4)}
                        ),
                        (Role.DEFAULT, Modality.TEXT): TextItem(
                            views={TextView.TEXT: "hello"},
                            meta={TextMeta.LANG: Lang.EN},
                        ),
                    }
                ]
            )

            ViewMaterializer(
                target,
                split="train",
                keep_schema={
                    (Role.DEFAULT, Modality.AUDIO): AudioReq(
                        views=frozenset({AudioView.WAVEFORM})
                    ),
                    (Role.DEFAULT, Modality.TEXT): TextReq(
                        views=frozenset({TextView.TEXT}),
                        meta=frozenset({TextMeta.LANG}),
                    ),
                },
            ).write(
                dataset_factory=_StoreDatasetFactory(source, root),
                provider_factory=_ProviderFactory(offset=10),
                devices="cpu",
            )
            sample = _store_dataset(target, root)[0]

        audio = sample[Role.DEFAULT, Modality.AUDIO]
        text = sample[Role.DEFAULT, Modality.TEXT]
        self.assertEqual(set(audio.views), {AudioView.WAVEFORM, AudioView.LONGCAT})
        self.assertTrue(torch.equal(audio.views[AudioView.WAVEFORM][0], waveform))
        self.assertTrue(
            torch.equal(
                audio.views[AudioView.LONGCAT]["semantic_codes"],
                torch.tensor([[11, 12]]),
            )
        )
        self.assertEqual(text.views[TextView.TEXT], "hello")
        self.assertEqual(text.meta[TextMeta.LANG], Lang.EN)

    def test_iter_shard_uses_map_style_indexes(self):
        dataset = [_audio_sample(torch.tensor([[float(index)]])) for index in range(5)]

        self.assertEqual(
            [index for index, _ in iter_shard(dataset, 2, 1)],
            [1, 3],
        )

    def test_materializer_default_fragment_commit_readable_store(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source"
            target = root / "target"
            samples = [
                _audio_sample(torch.tensor([[float(index)]])) for index in range(4)
            ]
            DatasetWriter(source, dataset_id="toy-audio", split="train").write(samples)
            dataset = _store_dataset(source, root)
            materializer = ViewMaterializer(
                target,
                split="train",
            )

            materializer.write(
                dataset_factory=_DatasetFactory(dataset),
                provider_factory=_ProviderFactory(offset=10),
                devices=("cpu:0", "cpu:1"),
            )

            stored = read_store_dataset(target)
            indexes = [entry.sample_index for entry in read_samples_manifest(target)]
            view = (Role.DEFAULT, Modality.AUDIO, AudioView.LONGCAT)
            shards = {entry.shard for entry in read_view_manifest(target, view)}

            self.assertEqual(len(stored), 4)
            self.assertEqual(indexes, [0, 1, 2, 3])
            self.assertTrue(shards)
            self.assertFalse((root / ".target.resume").exists())
            for index in range(4):
                sample = stored[index]
                self.assertTrue(
                    torch.equal(
                        sample[Role.DEFAULT, Modality.AUDIO].views[AudioView.LONGCAT][
                            "semantic_codes"
                        ],
                        torch.tensor([[index + 10]]),
                    )
                )

    def test_materializer_parallel_write_uses_devices_and_logs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            home = root / "home"
            target = root / "target"
            samples = tuple(_text_sample(f"text-{index}") for index in range(4))

            with mock.patch.dict(os.environ, {"ANYDATASET_HOME": str(home)}):
                ViewMaterializer(target, split="train").write(
                    dataset_factory=_DatasetFactory(samples),
                    provider_factory=_ParallelTextProviderFactory(),
                    devices=("cpu:0", "cpu:1"),
                )
                events = _events(home)

            stored = read_store_dataset(target)
            logs = _materializer_logs(home)
            self.assertEqual(len(stored), 4)
            self.assertEqual(
                [path.name for path in logs], ["part-00000.log", "part-00001.log"]
            )
            self.assertIn("cpu:0", logs[0].read_text(encoding="utf-8"))
            self.assertIn("cpu:1", logs[1].read_text(encoding="utf-8"))
            self.assertIn(
                f"worker log: {logs[0]}",
                logs[0].read_text(encoding="utf-8"),
            )
            self.assertIn(
                "loading provider on cpu:0", logs[0].read_text(encoding="utf-8")
            )
            self.assertIn(
                "loaded provider on cpu:0", logs[0].read_text(encoding="utf-8")
            )
            self.assertIn(
                "starting materialization on cpu:0",
                logs[0].read_text(encoding="utf-8"),
            )
            self.assertEqual(
                stored[0][Role.DEFAULT, Modality.TEXT].views[TextView.TEXT],
                "cpu0:text-0",
            )
            self.assertEqual(
                stored[1][Role.DEFAULT, Modality.TEXT].views[TextView.TEXT],
                "cpu1:text-1",
            )
            workers = [
                entry["fields"]
                for entry in events
                if entry["event"] == "materializer_worker_summary"
            ]
            self.assertEqual(len(workers), 2)
            self.assertEqual(sum(item["processed_samples"] for item in workers), 4)
            self.assertTrue(
                all(item["provider"] == "_TextProvider" for item in workers)
            )
            self.assertTrue(
                all(item["provider_load_seconds"] >= 0.0 for item in workers)
            )
            self.assertTrue(all(item["provider_calls"] > 0 for item in workers))

            run = [
                entry["fields"]
                for entry in events
                if entry["event"] == "materializer_run_summary"
            ][-1]
            self.assertEqual(run["operation"], "write")
            self.assertEqual(run["worker_count"], 2)
            self.assertEqual(run["target_samples"], 4)
            self.assertEqual(run["provider_samples"], 4)
            self.assertEqual(run["writer_samples"], 4)
            self.assertGreaterEqual(run["provider_load_seconds_max"], 0.0)
            self.assertGreaterEqual(run["provider_service_samples_per_second"], 0.0)
            self.assertGreaterEqual(run["wall_clock_samples_per_second"], 0.0)

            committed = [
                entry["fields"]
                for entry in events
                if entry["event"] == "materializer_committed"
            ][-1]
            self.assertGreaterEqual(committed["commit_seconds"], 0.0)

    def test_materializer_three_devices_do_not_initialize_distributed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target"
            samples = tuple(_text_sample(f"text-{index}") for index in range(5))
            provenance = {
                "input_id": "parallel-input-v1",
                "provider_id": "parallel-provider-v1",
            }

            ViewMaterializer(
                target,
                split="train",
                input_id=provenance["input_id"],
                provider_id=provenance["provider_id"],
            ).write(
                dataset_factory=_DatasetFactory(samples),
                provider_factory=_IndependentTextProviderFactory(),
                devices=("cpu:0", "cpu:1", "cpu:2"),
            )

            stored = read_store_dataset(target)
            self.assertEqual(len(stored), 5)
            self.assertEqual(dict(stored.manifest.provenance), provenance)
            for index in range(5):
                self.assertEqual(
                    stored[index][Role.DEFAULT, Modality.TEXT].views[TextView.TEXT],
                    f"cpu:{index % 3}:text-{index}",
                )

    def test_materializer_single_device_loader_workers_cover_all_samples(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target"
            samples = tuple(_text_sample(f"text-{index}") for index in range(6))

            ViewMaterializer(target, split="train", num_workers=2).write(
                dataset_factory=_DatasetFactory(samples),
                provider_factory=_TextProviderFactory(prefix="worker"),
                devices="cpu",
            )

            stored = read_store_dataset(target)
            self.assertEqual(len(stored), 6)
            for index in range(6):
                self.assertEqual(
                    stored[index][Role.DEFAULT, Modality.TEXT].views[TextView.TEXT],
                    f"worker:text-{index}",
                )

    def test_materializer_loader_workers_use_dataset_factory_not_dataset_pickle(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target"

            ViewMaterializer(target, split="train", num_workers=2).write(
                dataset_factory=_UnpicklableTextDatasetFactory(6),
                provider_factory=_TextProviderFactory(prefix="worker"),
                devices="cpu",
            )

            stored = read_store_dataset(target)
            self.assertEqual(len(stored), 6)
            for index in range(6):
                self.assertEqual(
                    stored[index][Role.DEFAULT, Modality.TEXT].views[TextView.TEXT],
                    f"worker:text-{index}",
                )

    def test_materializer_parallel_loader_workers_cover_all_samples(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            home = root / "home"
            target = root / "target"
            samples = tuple(_text_sample(f"text-{index}") for index in range(8))

            with mock.patch.dict(os.environ, {"ANYDATASET_HOME": str(home)}):
                ViewMaterializer(target, split="train", num_workers=2).write(
                    dataset_factory=_DatasetFactory(samples),
                    provider_factory=_ParallelTextProviderFactory(),
                    devices=("cpu:0", "cpu:1"),
                )

            stored = read_store_dataset(target)
            logs = _materializer_logs(home)
            self.assertEqual(len(stored), 8)
            self.assertEqual(
                [path.name for path in logs], ["part-00000.log", "part-00001.log"]
            )
            for index in range(8):
                prefix = "cpu1" if index % 2 else "cpu0"
                self.assertEqual(
                    stored[index][Role.DEFAULT, Modality.TEXT].views[TextView.TEXT],
                    f"{prefix}:text-{index}",
                )

    def test_modality_materializer_parallel_write_uses_modality_mode(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            home = root / "home"
            target = root / "target"
            samples = tuple(
                {
                    (Role.DEFAULT, Modality.TEXT): TextItem(
                        views={TextView.TEXT: "x" * (index + 1)}
                    )
                }
                for index in range(4)
            )

            with mock.patch.dict(os.environ, {"ANYDATASET_HOME": str(home)}):
                ModalityMaterializer(target, split="train").write(
                    dataset_factory=_DatasetFactory(samples),
                    provider_factory=_ParallelTTSProviderFactory(),
                    devices=("cpu:0", "cpu:1"),
                )

            stored = read_store_dataset(target)
            logs = _materializer_logs(home)
            self.assertEqual(len(stored), 4)
            self.assertEqual(
                [path.name for path in logs], ["part-00000.log", "part-00001.log"]
            )
            self.assertTrue(
                torch.equal(
                    stored[0][Role.DEFAULT, Modality.AUDIO].views[AudioView.WAVEFORM][
                        0
                    ],
                    torch.tensor([[1.0]]),
                )
            )
            self.assertTrue(
                torch.equal(
                    stored[1][Role.DEFAULT, Modality.AUDIO].views[AudioView.WAVEFORM][
                        0
                    ],
                    torch.tensor([[102.0]]),
                )
            )

    def test_resolve_devices_auto_falls_back_to_cpu(self):
        from anydataset.store.materialize.materializer import resolve_devices

        self.assertTrue(resolve_devices("auto"))

    def test_materializer_rejects_unpicklable_parallel_factory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            with self.assertRaises(TypeError):
                ViewMaterializer(root / "target").write(
                    dataset_factory=lambda: (),
                    provider_factory=_ParallelProviderFactory(),
                    devices=("cpu:0", "cpu:1"),
                )

    def test_materializer_resume_continues_from_completed_batches(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target"
            calls = root / "calls.txt"
            reads = root / "reads.txt"
            samples = tuple(
                _audio_sample(torch.tensor([[float(index)]])) for index in range(4)
            )
            factory = _ReadTrackingDatasetFactory(samples, reads)

            with self.assertRaisesRegex(RuntimeError, "stop after first batch"):
                ViewMaterializer(
                    target,
                    split="train",
                    batch_size=2,
                    shuffle=False,
                    fragment_samples=2,
                ).write(
                    dataset_factory=factory,
                    provider_factory=_FailOnceBatchProviderFactory(calls),
                    devices="cpu",
                )

            self.assertFalse(target.exists())
            self.assertEqual(
                calls.read_text(encoding="utf-8").splitlines(),
                ["0,1", "2,3"],
            )

            ViewMaterializer(
                target,
                split="train",
                batch_size=2,
                shuffle=False,
                fragment_samples=2,
            ).write(
                dataset_factory=factory,
                provider_factory=_FailOnceBatchProviderFactory(calls),
                devices="cpu",
            )

            stored = read_store_dataset(target)
            self.assertEqual(
                calls.read_text(encoding="utf-8").splitlines(),
                ["0,1", "2,3", "2,3"],
            )
            self.assertEqual(
                reads.read_text(encoding="utf-8").splitlines(),
                ["0", "1", "2", "3", "2", "3"],
            )
            self.assertFalse((root / ".target.resume").exists())
            for index in range(4):
                self.assertTrue(
                    torch.equal(
                        stored[index][Role.DEFAULT, Modality.AUDIO].views[
                            AudioView.LONGCAT
                        ]["semantic_codes"],
                        torch.tensor([[index]]),
                    )
                )

    def test_materializer_stages_max_new_samples_then_finalizes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target"
            samples = tuple(
                _audio_sample(torch.tensor([[float(index)]])) for index in range(5)
            )
            dataset_factory = _DatasetFactory(samples)
            provider_factory = _ProviderFactory()
            materializer = ViewMaterializer(
                target,
                split="train",
                fragment_samples=2,
            )

            first = materializer.write(
                dataset_factory=dataset_factory,
                provider_factory=provider_factory,
                devices="cpu",
                max_new_samples=2,
                finalize=False,
            )
            self.assertIsInstance(first, MaterializationStatus)
            self.assertEqual(first.completed_samples, 2)
            self.assertEqual(first.expected_samples, 5)
            self.assertEqual(first.pending_samples, 3)
            self.assertFalse(target.exists())

            second = materializer.write(
                dataset_factory=dataset_factory,
                provider_factory=provider_factory,
                devices="cpu",
                max_new_samples=2,
                finalize=False,
            )
            self.assertIsInstance(second, MaterializationStatus)
            self.assertEqual(second.completed_samples, 4)
            self.assertEqual(second.pending_samples, 1)

            output = materializer.write(
                dataset_factory=dataset_factory,
                provider_factory=provider_factory,
                devices="cpu",
            )
            self.assertEqual(output, target)
            self.assertEqual(len(read_store_dataset(target)), 5)
            self.assertFalse((root / ".target.resume").exists())

    def test_materializer_stages_explicit_sample_indexes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target"
            samples = tuple(
                _audio_sample(torch.tensor([[float(index)]])) for index in range(5)
            )
            dataset_factory = _DatasetFactory(samples)
            provider_factory = _ProviderFactory()
            materializer = ViewMaterializer(target, split="train")

            status = materializer.write(
                dataset_factory=dataset_factory,
                provider_factory=provider_factory,
                devices="cpu",
                sample_indexes=(1, 3),
                finalize=False,
            )
            self.assertIsInstance(status, MaterializationStatus)
            self.assertEqual(status.completed_samples, 2)

            materializer.write(
                dataset_factory=dataset_factory,
                provider_factory=provider_factory,
                devices="cpu",
            )
            self.assertEqual(
                [entry.sample_index for entry in read_samples_manifest(target)],
                list(range(5)),
            )

    def test_materializer_preview_publishes_dense_prefix(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target"
            preview = root / "preview"
            samples = tuple(
                _audio_sample(torch.tensor([[float(index)]])) for index in range(5)
            )
            dataset_factory = _DatasetFactory(samples)
            provider_factory = _ProviderFactory()
            materializer = ViewMaterializer(target, split="train")

            materializer.write(
                dataset_factory=dataset_factory,
                provider_factory=provider_factory,
                devices="cpu",
                max_new_samples=2,
                finalize=False,
            )
            materializer.preview(
                preview,
                dataset_factory=dataset_factory,
                provider_factory=provider_factory,
            )

            self.assertFalse(target.exists())
            self.assertEqual(len(read_store_dataset(preview)), 2)
            self.assertTrue((root / ".target.resume").exists())

            materializer.write(
                dataset_factory=dataset_factory,
                provider_factory=provider_factory,
                devices="cpu",
            )
            self.assertEqual(len(read_store_dataset(target)), 5)
            self.assertEqual(len(read_store_dataset(preview)), 2)

    def test_materializer_preview_rejects_sparse_completion(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target"
            samples = tuple(
                _audio_sample(torch.tensor([[float(index)]])) for index in range(4)
            )
            dataset_factory = _DatasetFactory(samples)
            provider_factory = _ProviderFactory()
            materializer = ViewMaterializer(target, split="train")

            materializer.write(
                dataset_factory=dataset_factory,
                provider_factory=provider_factory,
                devices="cpu",
                sample_indexes=(1, 3),
                finalize=False,
            )

            with self.assertRaisesRegex(ValueError, "dense completed prefix"):
                materializer.preview(
                    root / "preview",
                    dataset_factory=dataset_factory,
                    provider_factory=provider_factory,
                )

    def test_sample_materializer_writes_complete_samples(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target"
            samples = tuple(_text_sample(f"text-{index}") for index in range(3))

            SampleMaterializer(target, split="train", batch_size=2).write(
                dataset_factory=_DatasetFactory(samples),
                provider_factory=_SampleProviderFactory(),
                devices="cpu",
            )

            stored = read_store_dataset(target)
            self.assertEqual(len(stored), 3)
            self.assertEqual(
                stored[1][Role.DEFAULT, Modality.TEXT].views[TextView.TEXT],
                "text-1",
            )
            self.assertTrue(
                torch.equal(
                    stored[1][Role.DEFAULT, Modality.AUDIO].views[AudioView.WAVEFORM][
                        0
                    ],
                    torch.tensor([[1.0]]),
                )
            )

    def test_sample_materializer_previews_complete_dense_prefix(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target"
            preview = root / "preview"
            samples = tuple(_text_sample(f"text-{index}") for index in range(4))
            dataset_factory = _DatasetFactory(samples)
            provider_factory = _SampleProviderFactory()
            materializer = SampleMaterializer(
                target,
                split="train",
                fragment_samples=2,
            )

            status = materializer.write(
                dataset_factory=dataset_factory,
                provider_factory=provider_factory,
                devices="cpu",
                max_new_samples=2,
                finalize=False,
            )
            self.assertIsInstance(status, MaterializationStatus)
            materializer.preview(
                preview,
                dataset_factory=dataset_factory,
                provider_factory=provider_factory,
            )

            self.assertEqual(len(read_store_dataset(preview)), 2)
            self.assertFalse(target.exists())

            materializer.write(
                dataset_factory=dataset_factory,
                provider_factory=provider_factory,
                devices="cpu",
            )
            self.assertEqual(len(read_store_dataset(target)), 4)

    def test_sample_materializer_rolls_encoded_files_by_byte_size(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "target"
            samples = tuple(_text_sample(f"text-{index}") for index in range(2))
            view = (Role.DEFAULT, Modality.AUDIO, AudioView.FILE)

            SampleMaterializer(
                target,
                split="train",
                max_shard_bytes=10_240,
                fragment_samples=1,
            ).write(
                dataset_factory=_DatasetFactory(samples),
                provider_factory=_FileSampleProviderFactory(),
                devices="cpu",
            )

            entries = tuple(read_view_manifest(target, view))
            self.assertEqual(
                [entry.shard for entry in entries],
                ["part-00000-000000.tar", "part-00000-000001.tar"],
            )
            stored = read_store_dataset(target, file_mode="bytes")
            self.assertEqual(
                stored[1][Role.DEFAULT, Modality.AUDIO].views[AudioView.FILE],
                FileBytes(bytes([1]) * 6000, ".flac"),
            )

    def test_materializer_rejects_bounded_finalization(self):
        materializer = ViewMaterializer("target")

        with self.assertRaisesRegex(ValueError, "require finalize=False"):
            materializer.write(
                dataset_factory=_DatasetFactory(()),
                provider_factory=_ProviderFactory(),
                devices="cpu",
                max_new_samples=1,
            )

    def test_materializer_stages_parallel_work_then_finalizes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target"
            dataset_factory = _UnpicklableDatasetFactory(4)
            provider_factory = _ParallelProviderFactory()
            materializer = ViewMaterializer(
                target,
                split="train",
                fragment_samples=1,
                max_shard_bytes=10_240,
            )

            status = materializer.write(
                dataset_factory=dataset_factory,
                provider_factory=provider_factory,
                devices=("cpu:0", "cpu:1"),
                max_new_samples=2,
                finalize=False,
            )
            self.assertIsInstance(status, MaterializationStatus)
            self.assertEqual(status.completed_samples, 2)

            materializer.write(
                dataset_factory=dataset_factory,
                provider_factory=provider_factory,
                devices=("cpu:0", "cpu:1"),
            )
            self.assertEqual(len(read_store_dataset(target)), 4)
            self.assertFalse((root / ".target.resume").exists())

    def test_modality_materializer_resume_continues_from_completed_batches(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target"
            calls = root / "tts-calls.txt"
            samples = tuple(
                {
                    (Role.DEFAULT, Modality.TEXT): TextItem(
                        views={TextView.TEXT: "x" * (index + 1)}
                    )
                }
                for index in range(3)
            )

            with self.assertRaisesRegex(RuntimeError, "stop after first batch"):
                ModalityMaterializer(
                    target,
                    split="train",
                    batch_size=2,
                    fragment_samples=2,
                ).write(
                    dataset_factory=_DatasetFactory(samples),
                    provider_factory=_FailOnceTTSBatchProviderFactory(calls),
                    devices="cpu",
                )

            ModalityMaterializer(
                target,
                split="train",
                batch_size=2,
                fragment_samples=2,
            ).write(
                dataset_factory=_DatasetFactory(samples),
                provider_factory=_FailOnceTTSBatchProviderFactory(calls),
                devices="cpu",
            )

            stored = read_store_dataset(target)
            self.assertEqual(
                calls.read_text(encoding="utf-8").splitlines(),
                ["1,2", "3", "3"],
            )
            for index in range(3):
                waveform, sample_rate = stored[index][
                    Role.DEFAULT, Modality.AUDIO
                ].views[AudioView.WAVEFORM]
                self.assertTrue(
                    torch.equal(waveform, torch.tensor([[float(index + 1)]]))
                )
                self.assertEqual(sample_rate, 16000)

    def test_materializer_default_resume_commits_coarser_than_provider_batches(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target"
            calls = root / "calls.txt"
            samples = tuple(
                _audio_sample(torch.tensor([[float(index)]])) for index in range(4)
            )

            with self.assertRaisesRegex(RuntimeError, "stop after first batch"):
                ViewMaterializer(target, split="train", batch_size=2).write(
                    dataset_factory=_DatasetFactory(samples),
                    provider_factory=_FailOnceBatchProviderFactory(calls),
                    devices="cpu",
                )

            self.assertFalse(target.exists())

            ViewMaterializer(target, split="train", batch_size=2).write(
                dataset_factory=_DatasetFactory(samples),
                provider_factory=_FailOnceBatchProviderFactory(calls),
                devices="cpu",
            )

            stored = read_store_dataset(target)
            self.assertEqual(
                calls.read_text(encoding="utf-8").splitlines(),
                ["0,1", "2,3", "0,1", "2,3"],
            )
            self.assertEqual(len(stored), 4)

    def test_materializer_resume_metadata_quarantines_corrupt_resume_json(self):
        cases = {
            "target-invalid-json": "{",
            "target-non-mapping": "[]",
        }
        for target_name, contents in cases.items():
            with self.subTest(target_name=target_name):
                with tempfile.TemporaryDirectory() as tmpdir:
                    root = Path(tmpdir)
                    target = root / target_name
                    fragments = resume_dir(target, "fragments")
                    fragments.mkdir(parents=True)
                    (fragments / "resume.json").write_text(
                        contents,
                        encoding="utf-8",
                    )

                    ViewMaterializer(target, split="train").write(
                        dataset_factory=_DatasetFactory(
                            (_audio_sample(torch.tensor([[1.0]])),),
                        ),
                        provider_factory=_ProviderFactory(),
                        devices="cpu",
                    )

                    self.assertEqual(len(read_store_dataset(target)), 1)
                    stale = list(root.glob(f".{target.name}.resume.stale-*"))
                    self.assertEqual(len(stale), 1)
                    self.assertEqual(
                        (stale[0] / "fragments" / "resume.json").read_text(
                            encoding="utf-8",
                        ),
                        contents,
                    )

    def test_materializer_resume_metadata_propagates_io_errors(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target"
            fragments = resume_dir(target, "fragments")
            fragments.mkdir(parents=True)
            (fragments / "resume.json").write_text("{}", encoding="utf-8")

            with (
                mock.patch(
                    "anydataset.store.materialize.resume.read_json",
                    side_effect=PermissionError("resume metadata is unreadable"),
                ),
                self.assertRaisesRegex(PermissionError, "unreadable"),
            ):
                prepare_materializer_resume_dir(target, {"schema_version": 8})

            self.assertTrue(fragments.is_dir())
            self.assertEqual(tuple(root.glob(".target.resume.stale-*")), ())

    def test_materializer_resume_metadata_quarantines_corrupt_growth_state(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target"
            fragments = resume_dir(target, "fragments")
            fragments.mkdir(parents=True)
            (fragments / "resume.json").write_text("{", encoding="utf-8")

            prepared = prepare_materializer_resume_dir(
                target,
                {"schema_version": 8},
                allow_input_growth=True,
                allow_output_contents=True,
            )

            self.assertEqual(prepared, fragments)
            stale = tuple(root.glob(".target.resume.stale-*"))
            self.assertEqual(len(stale), 1)
            self.assertEqual(
                (stale[0] / "fragments" / "resume.json").read_text(
                    encoding="utf-8",
                ),
                "{",
            )
            self.assertEqual(
                read_json(fragments / "resume.json"),
                {"schema_version": 8},
            )

    def test_materializer_resume_metadata_rebuilds_when_provider_changes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target"
            calls = root / "calls.txt"
            samples = tuple(
                _audio_sample(torch.tensor([[float(index)]])) for index in range(4)
            )

            with self.assertRaisesRegex(RuntimeError, "stop after first batch"):
                ViewMaterializer(
                    target,
                    split="train",
                    batch_size=2,
                    shuffle=False,
                    fragment_samples=2,
                ).write(
                    dataset_factory=_DatasetFactory(samples),
                    provider_factory=_FailOnceBatchProviderFactory(calls),
                    devices="cpu",
                )

            ViewMaterializer(
                target,
                split="train",
                batch_size=2,
                shuffle=False,
                fragment_samples=2,
            ).write(
                dataset_factory=_DatasetFactory(samples),
                provider_factory=_BatchProviderFactory(offset=100),
                devices="cpu",
            )

            stored = read_store_dataset(target)
            self.assertEqual(len(stored), 4)
            for index in range(4):
                self.assertTrue(
                    torch.equal(
                        stored[index][Role.DEFAULT, Modality.AUDIO].views[
                            AudioView.LONGCAT
                        ]["semantic_codes"],
                        torch.tensor([[index + 100]]),
                    )
                )
            stale = list(root.glob(".target.resume.stale-*"))
            self.assertEqual(len(stale), 1)
            self.assertTrue((stale[0] / "fragments" / "resume.json").is_file())

    def test_materializer_resume_metadata_rebuilds_when_store_provenance_changes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source"
            target = root / "target"
            calls = root / "calls.txt"
            samples = tuple(
                _audio_sample(torch.tensor([[float(index)]])) for index in range(4)
            )
            DatasetWriter(
                source,
                dataset_id="toy-audio",
                split="train",
                provenance={"input_id": "v1"},
            ).write(samples)
            dataset_factory = _StoreDatasetFactory(source, root)

            with self.assertRaisesRegex(RuntimeError, "stop after first batch"):
                ViewMaterializer(
                    target,
                    split="train",
                    batch_size=2,
                    shuffle=False,
                    fragment_samples=2,
                ).write(
                    dataset_factory=dataset_factory,
                    provider_factory=_FailOnceBatchProviderFactory(calls),
                    devices="cpu",
                )

            manifest = read_json(source / "dataset.json")
            manifest["provenance"] = {"input_id": "v2"}
            write_json(source / "dataset.json", manifest)

            ViewMaterializer(
                target,
                split="train",
                batch_size=2,
                shuffle=False,
                fragment_samples=2,
            ).write(
                dataset_factory=dataset_factory,
                provider_factory=_FailOnceBatchProviderFactory(calls),
                devices="cpu",
            )

            stored = read_store_dataset(target)
            self.assertEqual(len(stored), 4)
            self.assertEqual(
                calls.read_text(encoding="utf-8").splitlines(),
                ["0,1", "2,3", "0,1", "2,3"],
            )
            for index in range(4):
                self.assertTrue(
                    torch.equal(
                        stored[index][Role.DEFAULT, Modality.AUDIO].views[
                            AudioView.LONGCAT
                        ]["semantic_codes"],
                        torch.tensor([[index]]),
                    )
                )
            stale = list(root.glob(".target.resume.stale-*"))
            self.assertEqual(len(stale), 1)
            resume = read_json(stale[0] / "fragments" / "resume.json")
            self.assertEqual(
                resume["input"]["store"]["provenance"],
                {"input_id": "v1"},
            )


def _source_dataset(path: Path, root: Path, samples):
    DatasetWriter(path, dataset_id="toy-audio", split="train").write(samples)
    return _store_dataset(path, root)


def _store_dataset(path: Path, root: Path):
    return AnyDataset(
        Spec(source=Source.STORE, path=str(path), split="train"),
    )


def _read_sample(path: Path, root: Path):
    dataset = AnyDataset(
        Spec(source=Source.STORE, path=str(path), split="train"),
    )
    return dataset[0]


def _audio_sample(waveform: torch.Tensor):
    return {
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={AudioView.WAVEFORM: (waveform, 4)},
        )
    }


def _factory_identity_target(value: int, *, option: str):
    return value, option


def _text_sample(text: str):
    return {
        (Role.DEFAULT, Modality.TEXT): TextItem(
            views={TextView.TEXT: text},
        )
    }


def _role_audio_sample(
    *,
    source_waveform: torch.Tensor,
    target_waveform: torch.Tensor,
):
    return {
        (Role.SOURCE, Modality.AUDIO): AudioItem(
            views={AudioView.WAVEFORM: (source_waveform, 4)},
        ),
        (Role.TARGET, Modality.AUDIO): AudioItem(
            views={AudioView.WAVEFORM: (target_waveform, 4)},
        ),
    }


def _role_text_sample(
    *,
    source_text: str,
    target_text: str,
):
    return {
        (Role.SOURCE, Modality.TEXT): TextItem(
            views={TextView.TEXT: source_text},
        ),
        (Role.TARGET, Modality.TEXT): TextItem(
            views={TextView.TEXT: target_text},
        ),
    }


class _Provider:
    output = AudioView.LONGCAT

    def __init__(self, *, offset=0):
        self.offset = offset

    def __call__(self, views):
        waveform, _ = views[AudioView.WAVEFORM]
        return {"semantic_codes": waveform.to(torch.int64) + int(self.offset)}


class _TextProvider:
    output = TextView.TEXT

    def __init__(self, *, prefix: str):
        self.prefix = prefix

    def __call__(self, views):
        return f"{self.prefix}:{views[TextView.TEXT]}"


class _TextBatchProvider(_TextProvider):
    def call_batch(self, batch):
        ref = (Role.DEFAULT, Modality.TEXT)
        return [
            f"{self.prefix}:{text}" for text in batch.sample[ref].views[TextView.TEXT]
        ]


class _BatchProvider(_Provider):
    def __init__(self, *, offset=0):
        super().__init__(offset=offset)
        self.batch_shapes: list[tuple[int, ...]] = []
        self.single_calls = 0

    def __call__(self, views):
        self.single_calls += 1
        return super().__call__(views)

    def call_batch(self, batch):
        ref = (Role.DEFAULT, Modality.AUDIO)
        waveform, _ = batch.sample[ref].views[AudioView.WAVEFORM]
        self.batch_shapes.append(tuple(waveform.shape))
        lengths = batch.lengths(FieldRef(ref, FieldGroup.VIEWS, AudioView.WAVEFORM))
        return [
            {
                "semantic_codes": (
                    waveform[index, :, : int(length.item())].to(torch.int64)
                    + int(self.offset)
                )
            }
            for index, length in enumerate(lengths)
        ]


class _MultiRoleBatchProvider(_Provider):
    def __init__(self):
        super().__init__()
        self.batch_refs: list[tuple[tuple[Role, Modality], ...]] = []

    def call_batch(self, batch):
        refs = tuple(batch.sample)
        self.batch_refs.append(refs)
        return {ref: _batch_codes(batch, ref) for ref in refs}


class _BadBatchProvider(_Provider):
    def call_batch(self, batch):
        return [{"semantic_codes": torch.tensor([[1]])}]


class _StringBatchProvider(_Provider):
    def call_batch(self, batch):
        return "ab"


class _StringRefBatchProvider(_Provider):
    def call_batch(self, batch):
        return {
            ("default", "audio"): [
                {"semantic_codes": torch.tensor([[1]])},
                {"semantic_codes": torch.tensor([[2]])},
            ]
        }


class _SplitOnOomBatchProvider(_BatchProvider):
    def call_batch(self, batch):
        ref = (Role.DEFAULT, Modality.AUDIO)
        waveform, _ = batch.sample[ref].views[AudioView.WAVEFORM]
        self.batch_shapes.append(tuple(waveform.shape))
        if waveform.shape[0] > 1:
            raise torch.OutOfMemoryError("CUDA out of memory")
        lengths = batch.lengths(FieldRef(ref, FieldGroup.VIEWS, AudioView.WAVEFORM))
        return [
            {"semantic_codes": waveform[index, :, : int(length.item())].to(torch.int64)}
            for index, length in enumerate(lengths)
        ]


class _NonOomBatchProvider(_BatchProvider):
    def call_batch(self, batch):
        ref = (Role.DEFAULT, Modality.AUDIO)
        waveform, _ = batch.sample[ref].views[AudioView.WAVEFORM]
        self.batch_shapes.append(tuple(waveform.shape))
        raise RuntimeError("bad batch")


def _batch_codes(batch, ref):
    waveform, _ = batch.sample[ref].views[AudioView.WAVEFORM]
    lengths = batch.lengths(FieldRef(ref, FieldGroup.VIEWS, AudioView.WAVEFORM))
    return [
        {"semantic_codes": waveform[index, :, : int(length.item())].to(torch.int64)}
        for index, length in enumerate(lengths)
    ]


class _TTSProvider:
    output = AudioView.WAVEFORM

    def __init__(self, *, offset=0):
        self.offset = offset

    def __call__(self, views):
        return torch.tensor([[float(len(views[TextView.TEXT]) + self.offset)]]), 16000


class _BatchOnlyTTSProvider:
    output = AudioView.WAVEFORM
    batch_only = True

    def __call__(self, views):
        raise AssertionError("batch_only provider should use call_batch")

    def call_batch(self, batch):
        ref = (Role.DEFAULT, Modality.TEXT)
        speakers = batch.sample[ref].views[TextView.SPEAKERS]
        return [
            AudioItem(
                views={AudioView.WAVEFORM: (torch.tensor([[1.0, 2.0]]), 16000)},
                meta={AudioMeta.SPEAKER_ID: speaker},
            )
            for speaker in speakers
        ]


class _MultiRoleTTSProvider(_TTSProvider):
    def __init__(self):
        super().__init__()
        self.batch_refs: list[tuple[tuple[Role, Modality], ...]] = []

    def call_batch(self, batch):
        refs = tuple(batch.sample)
        self.batch_refs.append(refs)
        return {
            ref: [
                (torch.tensor([[float(len(text))]]), 16000)
                for text in batch.sample[ref].views[TextView.TEXT]
            ]
            for ref in refs
        }


class _ReferenceTTSProvider(_TTSProvider):
    def __init__(self, *, reference_role):
        super().__init__()
        self.reference_role = reference_role
        self.calls = []

    def __call__(self, views):
        waveform, _ = views[AudioView.WAVEFORM]
        self.calls.append((views[TextView.TEXT], float(waveform.sum().item())))
        return super().__call__(views)


class _BadMultiRoleTTSProvider(_TTSProvider):
    def call_batch(self, batch):
        return {
            (Role.DEFAULT, Modality.TEXT): [
                (torch.tensor([[0.0]]), 16000)
                for _ in batch.sample[Role.SOURCE, Modality.TEXT].views[TextView.TEXT]
            ]
        }


class _ASRProvider:
    output = TextView.TEXT

    def __call__(self, views):
        waveform, _ = views[AudioView.WAVEFORM]
        return f"sum={int(waveform.sum().item())}"


class _SampleProvider:
    def __call__(self, sample):
        text = sample[Role.DEFAULT, Modality.TEXT].views[TextView.TEXT]
        index = int(text.rsplit("-", 1)[-1])
        return {
            **sample,
            (Role.DEFAULT, Modality.AUDIO): AudioItem(
                views={AudioView.WAVEFORM: (torch.tensor([[float(index)]]), 16000)},
            ),
        }

    def call_batch(self, samples):
        return [self(sample) for sample in samples]


class _FileSampleProvider:
    def __call__(self, sample):
        text = sample[Role.DEFAULT, Modality.TEXT].views[TextView.TEXT]
        index = int(text.rsplit("-", 1)[-1])
        return {
            **sample,
            (Role.DEFAULT, Modality.AUDIO): AudioItem(
                views={AudioView.FILE: FileBytes(bytes([index]) * 6000, ".flac")},
            ),
        }

    def call_batch(self, samples):
        return [self(sample) for sample in samples]


@dataclass(frozen=True)
class _DatasetFactory:
    dataset: object

    def __call__(self):
        return self.dataset


@dataclass(frozen=True)
class _ExecutionDatasetFactory:
    dataset: object
    cache: Path

    def __call__(self):
        return self.dataset


@dataclass(frozen=True)
class _StoreDatasetFactory:
    path: Path
    root: Path

    def __call__(self):
        return _store_dataset(self.path, self.root)


@dataclass(frozen=True)
class _DirectStoreDatasetFactory:
    path: Path

    def __call__(self):
        return read_store_dataset(self.path, legacy_policy="allow")


@dataclass(frozen=True)
class _ProviderFactory:
    offset: int = 0

    def __call__(self, device: str):
        return _Provider(offset=self.offset)


@dataclass(frozen=True)
class _TextProviderFactory:
    prefix: str

    def __call__(self, device: str):
        return _TextProvider(prefix=self.prefix)


class _UnpicklableDataset:
    def __init__(self, count: int):
        self.count = count

    def __len__(self):
        return self.count

    def __getitem__(self, index: int):
        return _audio_sample(torch.tensor([[float(index)]]))

    def __getstate__(self):
        raise TypeError("dataset instance must not be pickled")


class _UnpicklableTextDataset:
    def __init__(self, count: int):
        self.count = count

    def __len__(self):
        return self.count

    def __getitem__(self, index: int):
        return _text_sample(f"text-{index}")

    def __getstate__(self):
        raise TypeError("dataset instance must not be pickled")


class _ReadTrackingDataset:
    def __init__(self, samples, calls: Path):
        self.samples = samples
        self.calls = calls

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):
        _append_call(self.calls, str(index))
        return self.samples[index]


class _PrefixDataset:
    def __init__(self, visible: int) -> None:
        self.visible = visible

    def __len__(self) -> int:
        return self.visible

    def __getitem__(self, index: int) -> int:
        if index < 0 or index >= self.visible:
            raise IndexError("prefix dataset index out of range")
        return index


class _GrowingPrefixDataset(_PrefixDataset):
    follows_segment_growth = True

    def __init__(self, visible: int) -> None:
        super().__init__(visible)
        self.waits: list[int] = []

    def wait_until(self, count: int) -> None:
        self.waits.append(count)
        self.visible = count


class _PrefixWrapper:
    def __init__(self, dataset: _PrefixDataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)


@dataclass(frozen=True)
class _GrowingPrefixDatasetFactory:
    visible: int

    def __call__(self) -> _GrowingPrefixDataset:
        return _GrowingPrefixDataset(self.visible)


class _SourceShuffledAudioDataset:
    def __init__(self, count: int) -> None:
        self.count = count
        self.shuffle_calls: list[tuple[bool, int, int, int, int]] = []

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int):
        return _audio_sample(torch.tensor([[float(index)]]))

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ):
        self.shuffle_calls.append((shuffle, seed, epoch, num_replicas, rank))
        yield (5, 1, 3)
        yield (0, 4, 2)


@dataclass(frozen=True)
class _ReadTrackingDatasetFactory:
    samples: object
    calls: Path

    def __call__(self):
        return _ReadTrackingDataset(self.samples, self.calls)


@dataclass(frozen=True)
class _UnpicklableDatasetFactory:
    count: int

    def __call__(self):
        return _UnpicklableDataset(self.count)


@dataclass(frozen=True)
class _UnpicklableTextDatasetFactory:
    count: int

    def __call__(self):
        return _UnpicklableTextDataset(self.count)


@dataclass(frozen=True)
class _StaticProviderFactory:
    provider: object

    def __call__(self, device: str):
        return self.provider


@dataclass(frozen=True)
class _BatchProviderFactory:
    offset: int = 0

    def __call__(self, device: str):
        return _BatchProvider(offset=self.offset)


@dataclass(frozen=True)
class _TextBatchProviderFactory:
    prefix: str

    def __call__(self, device: str):
        return _TextBatchProvider(prefix=self.prefix)


@dataclass(frozen=True)
class _TTSProviderFactory:
    def __call__(self, device: str):
        return _TTSProvider()


@dataclass(frozen=True)
class _ASRProviderFactory:
    def __call__(self, device: str):
        return _ASRProvider()


@dataclass(frozen=True)
class _SampleProviderFactory:
    def __call__(self, device: str):
        return _SampleProvider()


@dataclass(frozen=True)
class _FileSampleProviderFactory:
    def __call__(self, device: str):
        return _FileSampleProvider()


@dataclass(frozen=True)
class _ParallelProviderFactory:
    def __call__(self, device: str):
        return _Provider(offset=100 if device.endswith(":1") else 0)


@dataclass(frozen=True)
class _ParallelTextProviderFactory:
    def __call__(self, device: str):
        if multiprocessing.current_process().daemon:
            raise RuntimeError("materializer device process must not be daemonic")
        return _TextProvider(prefix="cpu1" if device.endswith(":1") else "cpu0")


@dataclass(frozen=True)
class _IndependentTextProviderFactory:
    def __call__(self, device: str):
        from torch import distributed as dist

        if dist.is_initialized():
            raise RuntimeError("materializer initialized torch.distributed")
        return _TextProvider(prefix=device)


@dataclass(frozen=True)
class _ParallelTTSProviderFactory:
    def __call__(self, device: str):
        return _TTSProvider(offset=100 if device.endswith(":1") else 0)


class _FailOnceBatchProvider(_BatchProvider):
    def __init__(self, calls: Path):
        super().__init__()
        self.calls = calls

    def call_batch(self, batch):
        ref = (Role.DEFAULT, Modality.AUDIO)
        waveform, _ = batch.sample[ref].views[AudioView.WAVEFORM]
        indexes = [str(int(value.item())) for value in waveform[:, 0, 0]]
        _append_call(self.calls, ",".join(indexes))
        if len(self.calls.read_text(encoding="utf-8").splitlines()) == 2:
            raise RuntimeError("stop after first batch")
        return super().call_batch(batch)


@dataclass(frozen=True)
class _FailOnceBatchProviderFactory:
    calls: Path

    def __call__(self, device: str):
        return _FailOnceBatchProvider(self.calls)


class _FailOnceTTSBatchProvider(_TTSProvider):
    def __init__(self, calls: Path):
        super().__init__()
        self.calls = calls

    def call_batch(self, batch):
        ref = (Role.DEFAULT, Modality.TEXT)
        values = [len(text) for text in batch.sample[ref].views[TextView.TEXT]]
        _append_call(self.calls, ",".join(str(value) for value in values))
        outputs = [(torch.tensor([[float(value)]]), 16000) for value in values]
        if len(self.calls.read_text(encoding="utf-8").splitlines()) == 2:
            raise RuntimeError("stop after first batch")
        return outputs


@dataclass(frozen=True)
class _FailOnceTTSBatchProviderFactory:
    calls: Path

    def __call__(self, device: str):
        return _FailOnceTTSBatchProvider(self.calls)


def _append_call(path: Path, text: str) -> None:
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    path.write_text(existing + text + "\n", encoding="utf-8")


def _materializer_logs(home: Path) -> list[Path]:
    logs = sorted((home / "logs").glob("*/materializer/part-*.log"))
    if len(logs) != 2:
        raise AssertionError(f"expected two materializer logs, found: {logs}")
    return logs


def _events(home: Path) -> list[dict[str, object]]:
    logs = sorted((home / "logs").glob("*/events.jsonl"))
    rows: list[dict[str, object]] = []
    for path in logs:
        rows.extend(
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        )
    return rows


if __name__ == "__main__":
    unittest.main()


class _TerminalOomProvider(_BatchProvider):
    def __init__(self):
        super().__init__()
        self.fail = True
        self.values = []

    def __call__(self, views):
        waveform, _ = views[AudioView.WAVEFORM]
        value = int(waveform[0, 0])
        self.values.append(value)
        if self.fail and value == 3:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return {"semantic_codes": waveform.to(torch.int64)}

    def call_batch(self, batch):
        waveform, _ = batch.sample[Role.DEFAULT, Modality.AUDIO].views[
            AudioView.WAVEFORM
        ]
        return [self({AudioView.WAVEFORM: (row, 4)}) for row in waveform]


def test_terminal_oom_identifies_sample_and_resumes(tmp_path, monkeypatch):
    import pytest

    home = tmp_path / "home"
    monkeypatch.setenv("ANYDATASET_HOME", str(home))
    for batch_size in (1, 2, 4):
        root = tmp_path / str(batch_size)
        dataset = _source_dataset(
            root / "source",
            root,
            [_audio_sample(torch.tensor([[float(i)]])) for i in range(1, 5)],
        )
        provider = _TerminalOomProvider()
        materializer = ViewMaterializer(
            root / "output",
            batch_size=batch_size,
            fragment_samples=2,
            num_workers=0,
            write_workers=0,
            provider_id="terminal-oom-v1",
            input_id="terminal-input-v1",
        )
        with pytest.raises(torch.OutOfMemoryError) as error:
            materializer.write(
                dataset_factory=_DatasetFactory(dataset),
                provider_factory=_StaticProviderFactory(provider),
                devices="cpu",
            )
        notes = "\n".join(error.value.__notes__)
        assert "sample_index=2" in notes
        assert dataset.sample_id(2) in notes
        assert "remain resumable" in notes
        events = [
            event
            for event in _events(home)
            if event["event"] == "materializer_singleton_oom"
        ]
        assert events[-1]["fields"]["sample_index"] == 2
        assert events[-1]["fields"]["sample_id"] == dataset.sample_id(2)
        assert not (root / "output" / ".ready").exists()
        provider.fail = False
        provider.values.clear()
        materializer.write(
            dataset_factory=_DatasetFactory(dataset),
            provider_factory=_StaticProviderFactory(provider),
            devices="cpu",
        )
        if batch_size < 4:
            assert provider.values == [3, 4]
        with read_store_dataset(root / "output") as result:
            assert len(result) == 4
            assert result.sample_id(2) == dataset.sample_id(2)
