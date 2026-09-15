from __future__ import annotations

import errno
import os
import stat
import tarfile
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest import mock

import torch

from anydataset.permissions import WritePermissions
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    FileBytes,
    ImageItem,
    ImageView,
    Modality,
    Role,
    TextItem,
    TextView,
)
from anydataset.store import DatasetWriter
from anydataset.store.part import commit as store_parts
from anydataset.store.part.commit import (
    commit_fragment_part,
    commit_store_fragments,
    commit_store_parts,
    compact_completed_fragment_indexes,
    store_fragments,
)
from anydataset.store.part.writer import DatasetFragmentWriter, DatasetPartWriter
from anydataset.store.config import DEFAULT_MAX_SHARD_SAMPLES
from anydataset.store.jsonio import read_json, write_json
from anydataset.store.manifest.schema import (
    DatasetManifest,
    SampleManifestEntry,
    ViewManifestEntry,
)
from anydataset.store.manifest.io import (
    read_samples_manifest,
    read_view_manifest,
    write_samples_manifest,
    write_view_manifest,
)
from anydataset.store.paths import (
    dataset_json_path,
    dataset_ready_path,
    payload_groups_path,
    samples_parquet_path,
    view_dir,
    view_manifest_parquet_path,
    view_ready_path,
    view_shard_path,
    view_shard_index_path,
)
from anydataset.store.reader import read_store_dataset, read_store_manifest


class DatasetWriterTest(unittest.TestCase):
    def test_writer_permissions_respect_umask_for_single_and_parallel_writes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            permissions = WritePermissions(file=0o664, directory=0o775)
            umask = 0o027
            previous_umask = os.umask(umask)
            try:
                for num_shards in (1, 2):
                    output = root / f"dataset-{num_shards}"
                    writer = DatasetWriter(
                        output,
                        dataset_id="permission-test",
                        num_shards=num_shards,
                        permissions=permissions,
                    )
                    if num_shards == 1:
                        writer.write(_permission_dataset_factory())
                    else:
                        writer.write(dataset_factory=_permission_dataset_factory)
                    _assert_tree_modes(self, output, permissions, umask=umask)
            finally:
                os.umask(previous_umask)

    def test_writer_minimum_owner_permissions_support_single_and_parallel_writes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            permissions = WritePermissions(file=0o600, directory=0o700)
            umask = 0o077
            previous_umask = os.umask(umask)
            try:
                for num_shards in (1, 2):
                    output = root / f"private-dataset-{num_shards}"
                    writer = DatasetWriter(
                        output,
                        dataset_id="private-dataset",
                        num_shards=num_shards,
                        permissions=permissions,
                    )
                    if num_shards == 1:
                        writer.write(_permission_dataset_factory())
                    else:
                        writer.write(dataset_factory=_permission_dataset_factory)
                    _assert_tree_modes(self, output, permissions, umask=umask)
            finally:
                os.umask(previous_umask)

    def test_fragment_id_rejects_platform_path_separators(self):
        for fragment_id in ("parent/child", "parent\\child"):
            with self.subTest(fragment_id=fragment_id):
                with self.assertRaisesRegex(ValueError, "path separators"):
                    DatasetFragmentWriter(
                        "unused",
                        dataset_id="toy-audio",
                        fragment_id=fragment_id,
                    )

    def test_writer_writes_waveform_view_dataset(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "dataset"
            waveform = torch.tensor([[1.0, 2.0, 3.0]])
            sample = audio_sample(
                waveform=waveform,
                sample_rate=4,
                label="speech",
                text="hello",
            )
            view = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM)

            written = DatasetWriter(
                output,
                dataset_id="toy-audio",
                split="train",
            ).write([sample])

            dataset_json = read_json(dataset_json_path(output))
            DatasetManifest(**dataset_json)
            sample_entry = next(read_samples_manifest(output))
            view_entry = next(read_view_manifest(output, view))

            self.assertEqual(written, output)
            self.assertEqual(
                set(dataset_json),
                {
                    "dataset_id",
                    "sample_count",
                    "schema_version",
                    "split",
                    "provenance",
                },
            )
            self.assertTrue(dataset_ready_path(output).exists())
            self.assertTrue(view_ready_path(output, view).exists())
            self.assertTrue(samples_parquet_path(output).is_file())
            self.assertTrue(view_manifest_parquet_path(output, view).is_file())
            self.assertFalse((view_dir(output, view) / "view.json").exists())
            self.assertEqual(sample_entry.sample_index, view_entry.sample_index)
            audio_entry = sample_entry.item((Role.DEFAULT, Modality.AUDIO))
            self.assertEqual(audio_entry[1]["label"], "speech")
            self.assertEqual(
                set(view_entry.__dict__),
                {
                    "role",
                    "modality",
                    "view",
                    "sample_index",
                    "shard",
                    "key",
                },
            )

            with tarfile.open(
                view_shard_path(output, view, view_entry.shard), "r"
            ) as tar:
                payload = tar.extractfile(view_entry.key).read()
            loaded_waveform, loaded_sample_rate = torch.load(BytesIO(payload))
            self.assertTrue(torch.equal(loaded_waveform, waveform))
            self.assertEqual(loaded_sample_rate, 4)

    def test_writer_copies_file_view_payload(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "source.wav"
            source.write_bytes(b"RIFF-data")
            output = Path(tmpdir) / "dataset"
            view = (Role.DEFAULT, Modality.AUDIO, AudioView.FILE)

            DatasetWriter(output, dataset_id="file-audio").write(
                [audio_sample(file=str(source), sample_rate=16000)]
            )
            view_entry = next(read_view_manifest(output, view))

            self.assertEqual(Path(view_entry.key).suffix, ".wav")
            with tarfile.open(
                view_shard_path(output, view, view_entry.shard), "r"
            ) as tar:
                self.assertEqual(tar.extractfile(view_entry.key).read(), b"RIFF-data")

    def test_writer_rolls_shards_by_sample_count(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "dataset"
            view = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM)
            samples = [
                audio_sample(waveform=torch.tensor([[float(index)]]), sample_rate=4)
                for index in range(3)
            ]

            DatasetWriter(
                output,
                dataset_id="toy-audio",
                max_shard_samples=1,
            ).write(samples)

            entries = list(read_view_manifest(output, view))

            self.assertEqual(
                [entry.shard for entry in entries],
                ["000000.tar", "000001.tar", "000002.tar"],
            )

    def test_writer_rolls_file_payloads_by_closed_tar_size(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "dataset"
            view = (Role.DEFAULT, Modality.AUDIO, AudioView.FILE)
            samples = [
                audio_sample(
                    file=FileBytes(bytes([index]) * 6000, ".flac"),
                    sample_rate=16000,
                )
                for index in range(2)
            ]

            DatasetWriter(
                output,
                dataset_id="file-audio",
                max_shard_bytes=10_240,
            ).write(samples)

            entries = tuple(read_view_manifest(output, view))
            self.assertEqual(
                [entry.shard for entry in entries],
                ["000000.tar", "000001.tar"],
            )
            for entry in entries:
                self.assertLessEqual(
                    view_shard_path(output, view, entry.shard).stat().st_size,
                    10_240,
                )

    def test_writer_defaults_to_100k_samples_per_shard(self):
        writer = DatasetWriter("unused", dataset_id="toy")

        self.assertEqual(writer.max_shard_samples, 100_000)
        self.assertEqual(DEFAULT_MAX_SHARD_SAMPLES, 100_000)

    def test_explicit_views_are_strictly_validated(self):
        view = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM)
        cases = (
            ([view], TypeError, "views must be a tuple"),
            ((view[:2],), TypeError, "views entries"),
            ((("default", Modality.AUDIO, AudioView.WAVEFORM),), TypeError, "role"),
            (((Role.DEFAULT, "audio", AudioView.WAVEFORM),), TypeError, "modality"),
            (
                ((Role.DEFAULT, Modality.AUDIO, TextView.TEXT),),
                TypeError,
                "AudioView",
            ),
        )

        for views, error, message in cases:
            with self.subTest(views=views):
                with self.assertRaisesRegex(error, message):
                    DatasetWriter("unused", dataset_id="toy", views=views)

    def test_writers_reject_duplicate_explicit_views(self):
        view = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM)

        with self.assertRaisesRegex(ValueError, "Duplicate store view"):
            DatasetWriter("unused", dataset_id="toy", views=(view, view))
        with self.assertRaisesRegex(ValueError, "Duplicate store view"):
            DatasetPartWriter(
                "unused",
                dataset_id="toy",
                shard_id=0,
                num_shards=1,
                views=(view, view),
            )

    def test_explicit_view_must_exist_on_each_sample(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "dataset"
            missing = Path(tmpdir) / "missing.wav"
            writer = DatasetWriter(
                output,
                dataset_id="toy",
                views=((Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM),),
            )

            with self.assertRaisesRegex(KeyError, "missing view"):
                writer.write([audio_sample(file=str(missing), sample_rate=16000)])

            self.assertFalse(output.exists())

    def test_writer_round_trips_none_generic_payload_with_inferred_views(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "dataset"
            sample = {
                (Role.DEFAULT, Modality.IMAGE): ImageItem(views={ImageView.PIXEL: None})
            }

            DatasetWriter(output, dataset_id="none-payload").write([sample])

            with read_store_dataset(output) as dataset:
                value = dataset[0][Role.DEFAULT, Modality.IMAGE].views[ImageView.PIXEL]
            self.assertIsNone(value)

    def test_writer_round_trips_none_generic_payload_with_explicit_views(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "dataset"
            view = (Role.DEFAULT, Modality.IMAGE, ImageView.PIXEL)
            sample = {
                (Role.DEFAULT, Modality.IMAGE): ImageItem(views={ImageView.PIXEL: None})
            }

            DatasetWriter(
                output,
                dataset_id="none-payload",
                views=(view,),
            ).write([sample])

            with read_store_dataset(output) as dataset:
                value = dataset[0][Role.DEFAULT, Modality.IMAGE].views[ImageView.PIXEL]
            self.assertIsNone(value)

    def test_writer_safely_round_trips_bicodec_semantic_and_global_view(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "dataset"
            semantic = torch.tensor([[1], [2]])
            global_codes = torch.tensor([[10], [11]])
            sample = {
                (Role.DEFAULT, Modality.AUDIO): AudioItem(
                    views={
                        AudioView.BICODEC: {
                            "semantic": semantic,
                            "global": global_codes,
                        }
                    }
                )
            }

            DatasetWriter(output, dataset_id="bicodec").write([sample])

            with read_store_dataset(
                output,
                unsafe_pickle_payloads=False,
            ) as dataset:
                value = dataset[0][Role.DEFAULT, Modality.AUDIO].views[
                    AudioView.BICODEC
                ]

            self.assertEqual(set(value), {"semantic", "global"})
            self.assertTrue(torch.equal(value["semantic"], semantic))
            self.assertTrue(torch.equal(value["global"], global_codes))

    def test_writer_rejects_sample_without_views(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "dataset"

            with self.assertRaises(ValueError):
                DatasetWriter(output, dataset_id="toy").write(
                    [audio_sample(sample_rate=16000)]
                )

            self.assertFalse(output.exists())

    def test_writer_rejects_inconsistent_item_view_sets(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "dataset"
            source = Path(tmpdir) / "source.wav"
            source.write_bytes(b"RIFF-data")

            with self.assertRaises(ValueError):
                DatasetWriter(output, dataset_id="toy-audio").write(
                    [
                        audio_sample(
                            waveform=torch.tensor([[1.0]]),
                            file=str(source),
                            sample_rate=4,
                        ),
                        audio_sample(
                            waveform=torch.tensor([[2.0]]),
                            sample_rate=4,
                        ),
                    ]
                )

            self.assertFalse(output.exists())

    def test_fragment_writer_commits_batch_fragments(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fragments = root / "fragments"
            output = root / "dataset"
            samples = [
                audio_sample(
                    waveform=torch.tensor([[float(index)]]),
                    sample_rate=4,
                    text=f"text-{index}",
                )
                for index in range(3)
            ]

            DatasetFragmentWriter(
                fragments / "batch-000000000000-000000000001-a",
                dataset_id="toy-audio",
                split="train",
                fragment_id="batch-000000000000-000000000001-a",
            ).write([(0, samples[0]), (1, samples[1])])
            DatasetFragmentWriter(
                fragments / "batch-000000000002-000000000002-b",
                dataset_id="toy-audio",
                split="train",
                fragment_id="batch-000000000002-000000000002-b",
            ).write([(2, samples[2])])

            self.assertEqual(
                frozenset(
                    compact_completed_fragment_indexes(
                        fragments,
                        dataset_id="toy-audio",
                        split="train",
                        expected=3,
                    )
                ),
                frozenset({0, 1, 2}),
            )

            with mock.patch.object(
                store_parts,
                "read_samples_manifest",
                wraps=read_samples_manifest,
            ) as read_samples:
                commit_store_fragments(
                    output,
                    fragments,
                    dataset_id="toy-audio",
                    split="train",
                    expected_sample_count=3,
                )

            merged_scans = [
                call
                for call in read_samples.call_args_list
                if Path(call.args[0]).parent == root
            ]
            # One scan writes the canonical sample manifest and one fresh
            # scan supplies the view indexes.  View-index scans are kept
            # per-view so no all-refs run table is retained in memory.
            self.assertEqual(len(merged_scans), 2)

            indexes = [entry.sample_index for entry in read_samples_manifest(output)]
            self.assertEqual(indexes, [0, 1, 2])
            self.assertTrue(dataset_ready_path(output).exists())

    def test_fragment_listing_validates_only_assigned_shard(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fragments = Path(tmpdir) / "fragments"
            names = []
            for index in range(4):
                name = f"batch-{index:012d}-{index:012d}-{index}"
                names.append(name)
                DatasetFragmentWriter(
                    fragments / name,
                    dataset_id="toy-audio",
                    fragment_id=name,
                ).write(
                    [
                        (
                            index,
                            audio_sample(
                                waveform=torch.tensor([[float(index)]]),
                                sample_rate=4,
                            ),
                        )
                    ]
                )

            with mock.patch.object(
                store_parts,
                "_read_fragment_info",
                wraps=store_parts._read_fragment_info,
            ) as read_info:
                assigned = store_fragments(
                    fragments,
                    dataset_id="toy-audio",
                    shard_id=1,
                    num_shards=2,
                )

            self.assertEqual([path.name for path in assigned], names[1::2])
            self.assertEqual(read_info.call_count, 2)

    def test_fragment_listing_preserves_metadata_order_for_custom_ids(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fragments = Path(tmpdir) / "fragments"
            for name, index in (("z-fragment", 0), ("a-fragment", 1)):
                DatasetFragmentWriter(
                    fragments / name,
                    dataset_id="toy-audio",
                    fragment_id=name,
                ).write(
                    [
                        (
                            index,
                            audio_sample(
                                waveform=torch.tensor([[float(index)]]),
                                sample_rate=4,
                            ),
                        )
                    ]
                )

            assigned = store_fragments(
                fragments,
                dataset_id="toy-audio",
                shard_id=0,
                num_shards=2,
            )

            self.assertEqual([path.name for path in assigned], ["z-fragment"])

    def test_fragment_metadata_rejects_boolean_integer_fields(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fragments = root / "fragments"
            fragment = fragments / "batch-000000000000-000000000000-a"
            DatasetFragmentWriter(
                fragment,
                dataset_id="toy-audio",
                fragment_id=fragment.name,
            ).write(
                [
                    (
                        0,
                        audio_sample(
                            waveform=torch.tensor([[1.0]]),
                            sample_rate=4,
                        ),
                    )
                ]
            )
            metadata_path = fragment / "fragment.json"
            original = read_json(metadata_path)
            for field, value, message in (
                (
                    "sample_indexes",
                    [True],
                    "sample_indexes entries must be integers",
                ),
                ("sample_count", True, "sample_count must be an integer"),
                ("sample_count", 1.0, "sample_count must be an integer"),
            ):
                with self.subTest(field=field, value=value):
                    metadata = dict(original)
                    metadata[field] = value
                    write_json(metadata_path, metadata)

                    with self.assertRaisesRegex(ValueError, message):
                        compact_completed_fragment_indexes(
                            fragments,
                            dataset_id="toy-audio",
                            expected=1,
                        )

    def test_fragment_metadata_rejects_empty_sample_indexes_with_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fragments = Path(tmpdir) / "fragments"
            fragment = fragments / "batch-000000000000-000000000000-a"
            DatasetPartWriter(
                fragment,
                dataset_id="toy-audio",
                shard_id=0,
                num_shards=1,
            ).write(())
            write_json(
                fragment / "fragment.json",
                {
                    "dataset_id": "toy-audio",
                    "split": None,
                    "fragment_id": fragment.name,
                    "sample_count": 0,
                    "sample_indexes": [],
                },
            )

            with self.assertRaisesRegex(
                ValueError,
                "sample_indexes must not be empty",
            ) as raised:
                compact_completed_fragment_indexes(
                    fragments,
                    dataset_id="toy-audio",
                    expected=0,
                )

            self.assertIn(str(fragment), str(raised.exception))

    def test_compact_fragment_indexes_validates_fragment_index_range(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fragments = Path(tmpdir) / "fragments"
            fragment = fragments / "batch-000000000000-000000000000-a"
            DatasetFragmentWriter(
                fragment,
                dataset_id="toy-audio",
                fragment_id=fragment.name,
            ).write(
                [
                    (
                        0,
                        audio_sample(
                            waveform=torch.tensor([[1.0]]),
                            sample_rate=4,
                        ),
                    )
                ]
            )
            self.assertEqual(
                frozenset(
                    compact_completed_fragment_indexes(
                        fragments,
                        dataset_id="toy-audio",
                        expected=1,
                    )
                ),
                frozenset({0}),
            )

            metadata_path = fragment / "fragment.json"
            metadata = dict(read_json(metadata_path))
            metadata["sample_indexes"] = [1]
            write_json(metadata_path, metadata)
            with self.assertRaisesRegex(
                ValueError,
                "Completed fragment index is outside dataset",
            ):
                compact_completed_fragment_indexes(
                    fragments,
                    dataset_id="toy-audio",
                    expected=1,
                )

    def test_fragment_validation_certificate_reuses_immutable_fragment(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fragments = Path(tmpdir) / "fragments"
            fragment = fragments / "batch-000000000000-000000000000-a"
            DatasetFragmentWriter(
                fragment,
                dataset_id="toy-audio",
                fragment_id=fragment.name,
            ).write(
                [
                    (
                        0,
                        audio_sample(
                            waveform=torch.tensor([[1.0]]),
                            sample_rate=4,
                        ),
                    )
                ]
            )

            with (
                mock.patch.object(
                    store_parts,
                    "validate_store_payloads",
                    wraps=store_parts.validate_store_payloads,
                ) as validate,
                mock.patch.object(
                    store_parts,
                    "_read_fragment_info",
                    wraps=store_parts._read_fragment_info,
                ) as read_info,
            ):
                commit_store_fragments(
                    Path(tmpdir) / "output-cold",
                    fragments,
                    dataset_id="toy-audio",
                    expected_sample_count=1,
                    max_shard_samples=2,
                )
                self.assertEqual(validate.call_count, 1)
                cold_read_count = read_info.call_count
                self.assertGreater(cold_read_count, 0)

                certificate_path = store_parts._fragment_validation_path(fragment)
                certificate = read_json(certificate_path)
                self.assertEqual(certificate["version"], 3)
                self.assertEqual(
                    set(certificate),
                    {
                        "version",
                        "fragment_id",
                        "dataset_id",
                        "split",
                        "sample_count",
                        "minimum",
                        "maximum",
                        "provenance",
                        "index_digest",
                        "record_id",
                    },
                )
                self.assertEqual(certificate["fragment_id"], fragment.name)
                self.assertEqual(certificate["sample_count"], 1)
                self.assertEqual(certificate["minimum"], 0)
                self.assertEqual(certificate["maximum"], 0)

                with mock.patch.object(
                    store_parts.Path,
                    "rglob",
                    side_effect=AssertionError("warm certificate hit must not scan"),
                ):
                    commit_store_fragments(
                        Path(tmpdir) / "output-warm",
                        fragments,
                        dataset_id="toy-audio",
                        expected_sample_count=1,
                        max_shard_samples=2,
                    )
                self.assertEqual(validate.call_count, 1)
                self.assertEqual(read_info.call_count, cold_read_count)

                certificate_path.write_text(
                    "not json",
                    encoding="utf-8",
                )
                commit_store_fragments(
                    Path(tmpdir) / "output-corrupt-cache",
                    fragments,
                    dataset_id="toy-audio",
                    expected_sample_count=1,
                    max_shard_samples=2,
                )
                self.assertEqual(validate.call_count, 2)

                extra = fragment / "extra.bin"
                extra.write_bytes(b"extra")
                commit_store_fragments(
                    Path(tmpdir) / "output-extra-warm",
                    fragments,
                    dataset_id="toy-audio",
                    expected_sample_count=1,
                    max_shard_samples=2,
                )
                self.assertEqual(validate.call_count, 2)
                extra.unlink()

                view = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM)
                entry = next(read_view_manifest(fragment, view))
                view_shard_path(fragment, view, entry.shard).write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "valid tar archive"):
                    store_parts.validate_store_payloads((fragment,))
                self.assertEqual(validate.call_count, 3)

                replacement = Path(tmpdir) / "replacement"
                DatasetFragmentWriter(
                    replacement,
                    dataset_id="toy-audio",
                    fragment_id=fragment.name,
                ).write(
                    [
                        (
                            0,
                            audio_sample(
                                waveform=torch.tensor([[2.0]]),
                                sample_rate=4,
                            ),
                        )
                    ]
                )
                fragment.replace(Path(tmpdir) / "retired-fragment")
                replacement.replace(fragment)
                self.assertFalse(certificate_path.exists())

                commit_store_fragments(
                    Path(tmpdir) / "output-replaced",
                    fragments,
                    dataset_id="toy-audio",
                    expected_sample_count=1,
                    max_shard_samples=2,
                )
                self.assertEqual(validate.call_count, 4)

    def test_fragment_validation_certificate_strictly_checks_changed_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fragments = Path(tmpdir) / "fragments"
            fragment = fragments / "batch-000000000000-000000000000-a"
            DatasetFragmentWriter(
                fragment,
                dataset_id="toy-audio",
                fragment_id=fragment.name,
            ).write(
                [
                    (
                        0,
                        audio_sample(
                            waveform=torch.tensor([[1.0]]),
                            sample_rate=4,
                        ),
                    )
                ]
            )
            commit_store_fragments(
                Path(tmpdir) / "output-valid",
                fragments,
                dataset_id="toy-audio",
                expected_sample_count=1,
                max_shard_samples=2,
            )
            self.assertTrue(store_parts._fragment_validation_path(fragment).is_file())

            metadata_path = fragment / "fragment.json"
            metadata = dict(read_json(metadata_path))
            metadata["sample_indexes"] = [1]
            write_json(metadata_path, metadata)

            with self.assertRaisesRegex(
                ValueError,
                "sample indexes do not match its metadata",
            ):
                commit_store_fragments(
                    Path(tmpdir) / "output-changed-metadata",
                    fragments,
                    dataset_id="toy-audio",
                    expected_sample_count=1,
                    max_shard_samples=2,
                    validate_manifests=True,
                )

    def test_fragment_validation_certificate_survives_default_publication(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fragments = root / "fragments"
            fragment = fragments / "batch-000000000000-000000000000-a"
            DatasetFragmentWriter(
                fragment,
                dataset_id="toy-audio",
                fragment_id=fragment.name,
            ).write(
                [
                    (
                        0,
                        audio_sample(
                            waveform=torch.tensor([[1.0]]),
                            sample_rate=4,
                        ),
                    )
                ]
            )

            with mock.patch.object(
                store_parts,
                "validate_store_payloads",
                wraps=store_parts.validate_store_payloads,
            ) as validate:
                for run in range(2):
                    commit_store_fragments(
                        root / f"output-{run}",
                        fragments,
                        dataset_id="toy-audio",
                        expected_sample_count=1,
                    )

            self.assertEqual(validate.call_count, 1)

    def test_commit_selected_fragments_does_not_discover_siblings(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fragments = root / "fragments"
            selected = fragments / "selected"
            sibling = fragments / "sibling"
            for path, index in ((selected, 1), (sibling, 0)):
                DatasetFragmentWriter(
                    path,
                    dataset_id="toy-audio",
                    fragment_id=path.name,
                ).write(
                    [
                        (
                            index,
                            audio_sample(
                                waveform=torch.tensor([[float(index)]]),
                                sample_rate=4,
                            ),
                        )
                    ]
                )

            with mock.patch.object(
                store_parts,
                "fragment_paths",
                side_effect=AssertionError(
                    "selected commit must not discover siblings"
                ),
            ):
                commit_store_fragments(
                    root / "output",
                    fragments,
                    dataset_id="toy-audio",
                    expected_sample_count=1,
                    sample_start=1,
                    fragment_paths=(selected,),
                )

            self.assertTrue(store_parts._fragment_validation_path(selected).is_file())
            self.assertFalse(store_parts._fragment_validation_path(sibling).exists())
            self.assertEqual(
                [
                    entry.sample_index
                    for entry in read_samples_manifest(root / "output")
                ],
                [0],
            )

    def test_commit_selected_fragments_accepts_supported_path_forms(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fragments = root / "fragments"
            selected = fragments / "selected"
            DatasetFragmentWriter(
                selected,
                dataset_id="toy-audio",
                fragment_id=selected.name,
            ).write(
                [
                    (
                        0,
                        audio_sample(
                            waveform=torch.tensor([[0.0]]),
                            sample_rate=4,
                        ),
                    )
                ]
            )

            relative_root = Path(os.path.relpath(fragments, Path.cwd()))
            relative_selected = Path(os.path.relpath(selected, Path.cwd()))
            cases = (
                (fragments, Path("selected")),
                (fragments, Path("fragments") / "selected"),
                (fragments, selected),
                (relative_root, relative_selected),
            )
            for run, (fragments_dir, fragment_path) in enumerate(cases):
                with self.subTest(fragment_path=fragment_path):
                    commit_store_fragments(
                        root / f"output-{run}",
                        fragments_dir,
                        dataset_id="toy-audio",
                        expected_sample_count=1,
                        fragment_paths=(fragment_path,),
                    )

            with self.assertRaisesRegex(ValueError, "Duplicate fragment path"):
                commit_store_fragments(
                    root / "output-duplicate",
                    fragments,
                    dataset_id="toy-audio",
                    expected_sample_count=1,
                    fragment_paths=("selected", selected),
                )

    def test_commit_selected_fragments_rejects_paths_outside_root(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fragments = root / "fragments"
            fragments.mkdir()
            outside = root / "outside"
            DatasetFragmentWriter(
                outside,
                dataset_id="toy-audio",
                fragment_id=outside.name,
            ).write(
                [
                    (
                        0,
                        audio_sample(
                            waveform=torch.tensor([[0.0]]),
                            sample_rate=4,
                        ),
                    )
                ]
            )

            with self.assertRaisesRegex(ValueError, "direct child"):
                commit_store_fragments(
                    root / "output",
                    fragments,
                    dataset_id="toy-audio",
                    fragment_paths=(outside,),
                )

    def test_fragment_manifest_merge_reads_one_row_per_store_lazily(self):
        stores = (Path("fragment-a"), Path("fragment-b"))
        consumed = {store: 0 for store in stores}

        def entries(store, indexes):
            for index in indexes:
                consumed[store] += 1
                yield SampleManifestEntry(
                    sample_id=f"sample-{index}",
                    sample_index=index,
                    items=(),
                )

        manifests = {
            stores[0]: entries(stores[0], (0, 2)),
            stores[1]: entries(stores[1], (1, 3)),
        }
        with mock.patch.object(
            store_parts,
            "read_samples_manifest",
            side_effect=lambda store, **_kwargs: manifests[store],
        ):
            merged = store_parts._merged_sample_entries(stores)

            self.assertEqual(next(merged).sample_index, 0)

        self.assertEqual(consumed, {stores[0]: 1, stores[1]: 1})

    def test_manifest_merge_keeps_every_active_parquet_handle_open(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            view = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM)
            store_count = 17
            rows_per_store = 4097
            total = store_count * rows_per_store
            stores = tuple(root / f"store-{index:02d}" for index in range(store_count))

            for store_index, store in enumerate(stores):
                write_samples_manifest(
                    store,
                    (
                        SampleManifestEntry(
                            sample_id=f"sample-{index}",
                            sample_index=index,
                            items=(),
                        )
                        for index in range(store_index, total, store_count)
                    ),
                )
                write_view_manifest(
                    store,
                    view,
                    (
                        ViewManifestEntry(
                            role=Role.DEFAULT,
                            modality=Modality.AUDIO,
                            view=AudioView.WAVEFORM,
                            sample_index=index,
                            shard=f"{store_index:06d}.tar",
                            key=f"sample-{index}.pt",
                        )
                        for index in range(store_index, total, store_count)
                    ),
                )
                view_ready_path(store, view).touch()

            self.assertEqual(
                [
                    entry.sample_index
                    for entry in store_parts._merged_sample_entries(stores)
                ],
                list(range(total)),
            )
            self.assertEqual(
                [
                    entry.sample_index
                    for entry in store_parts._merged_view_entries(stores, view)
                ],
                list(range(total)),
            )

    def test_sample_indexes_for_ref_streams_and_closes_reader(self):
        ref = (Role.DEFAULT, Modality.AUDIO)
        entries = (
            SampleManifestEntry(
                sample_id="sample-0",
                sample_index=0,
                items=((ref, {}),),
            ),
            SampleManifestEntry(
                sample_id="sample-1",
                sample_index=1,
                items=(),
            ),
        )
        consumed: list[int] = []
        closed: list[bool] = []

        def rows():
            try:
                for entry in entries:
                    consumed.append(entry.sample_index)
                    yield entry
            finally:
                closed.append(True)

        with mock.patch.object(
            store_parts,
            "read_samples_manifest",
            side_effect=lambda _root: rows(),
        ):
            indexes = store_parts._sample_indexes_for_ref(Path("root"), ref)
            self.assertEqual(next(indexes), 0)
            self.assertEqual(consumed, [0])
            indexes.close()

        self.assertEqual(closed, [True])

    def test_fixed_fragment_strict_validation_keeps_dense_range(self):
        path = Path("fixed-fragment")
        metadata = {
            "dataset_id": "toy-audio",
            "split": None,
            "fragment_id": path.name,
            "sample_start": 10,
            "sample_count": 3,
        }
        manifest = DatasetManifest(
            dataset_id="toy-audio",
            sample_count=3,
            schema_version=store_parts.STORE_SCHEMA_VERSION,
        )

        with (
            mock.patch.object(
                store_parts,
                "read_store_manifest",
                return_value=manifest,
            ),
            mock.patch.object(store_parts, "_validate_manifest_sample_count"),
            mock.patch.object(
                store_parts,
                "_validate_fragment_sample_manifest",
            ) as validate_manifest,
        ):
            info = store_parts._read_fixed_fragment_info(
                path,
                metadata,
                dataset_id="toy-audio",
                split=None,
                validate_manifest=True,
            )

        self.assertIsInstance(info.indexes, range)
        self.assertEqual(info.indexes, range(10, 13))
        validate_manifest.assert_called_once_with(path, range(10, 13))

    def test_fragment_commit_bounds_manifest_merge_fan_in(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fragments = root / "fragments"
            output = root / "dataset"
            view = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM)
            provenance = {"input_id": "source-v1", "provider_id": "codec-v1"}
            for index in range(5):
                fragment = fragments / f"batch-{index:012d}-{index:012d}-a"
                DatasetFragmentWriter(
                    fragment,
                    dataset_id="toy-audio",
                    fragment_id=fragment.name,
                    provenance=provenance,
                ).write(
                    [
                        (
                            index,
                            audio_sample(
                                waveform=torch.tensor([[float(index)]]),
                                sample_rate=4,
                            ),
                        )
                    ]
                )

            intermediate_provenance = []
            commit_roots = store_parts._commit_roots_to_tmp

            def capture_provenance(*args, **kwargs):
                merged = commit_roots(*args, **kwargs)
                if kwargs.get("dense") is False:
                    intermediate_provenance.append(
                        dict(read_store_manifest(merged).provenance)
                    )
                return merged

            with (
                mock.patch.object(store_parts, "_MERGE_FAN_IN", 2),
                mock.patch.object(
                    store_parts,
                    "_commit_roots_to_tmp",
                    side_effect=capture_provenance,
                ),
            ):
                commit_store_fragments(
                    output,
                    fragments,
                    dataset_id="toy-audio",
                    expected_sample_count=5,
                )

            self.assertEqual(
                [entry.sample_index for entry in read_samples_manifest(output)],
                list(range(5)),
            )
            self.assertEqual(
                [entry.sample_index for entry in read_view_manifest(output, view)],
                list(range(5)),
            )
            self.assertTrue(intermediate_provenance)
            self.assertTrue(all(item == provenance for item in intermediate_provenance))
            self.assertEqual(dict(read_store_manifest(output).provenance), provenance)
            self.assertFalse(any(root.glob(".dataset-merge-*")))

    def test_fragment_commit_keeps_result_when_merge_cleanup_is_busy(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fragments, _ = _audio_fragments(root, ({},) * 5)
            output = root / "dataset"

            with (
                mock.patch.object(store_parts, "_MERGE_FAN_IN", 2),
                mock.patch.object(
                    store_parts,
                    "cleanup_dir",
                    side_effect=OSError(errno.EBUSY, "merge still busy"),
                ),
                mock.patch.object(store_parts, "write_warning") as warning,
            ):
                commit_store_fragments(
                    output,
                    fragments,
                    dataset_id="toy-audio",
                    expected_sample_count=5,
                )

            self.assertTrue(dataset_ready_path(output).exists())
            warning.assert_called_once()

    def test_fragment_commit_progress_counts_only_final_manifests(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fragments, _ = _audio_fragments(root, ({},) * 5)
            counts = {}

            def progress(stage, count):
                counts[stage] = counts.get(stage, 0) + count

            with mock.patch.object(store_parts, "_MERGE_FAN_IN", 2):
                commit_store_fragments(
                    root / "dataset",
                    fragments,
                    dataset_id="toy-audio",
                    expected_sample_count=5,
                    progress=progress,
                )

            self.assertEqual(counts["merge-runs"], 10)
            self.assertEqual(counts["merge-samples"], 5)
            self.assertEqual(counts["merge-views"], 5)
            self.assertEqual(counts["publish-payloads"], 5)
            self.assertNotIn("link-shards", counts)

    def test_fragment_commit_bounds_merge_to_requested_sample_range(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fragments = root / "fragments"
            output = root / "dataset"
            for index in range(5):
                fragment = fragments / f"batch-{index:012d}-{index:012d}-a"
                DatasetFragmentWriter(
                    fragment,
                    dataset_id="toy-audio",
                    fragment_id=fragment.name,
                ).write(
                    [
                        (
                            index,
                            audio_sample(
                                waveform=torch.tensor([[float(index)]]),
                                sample_rate=4,
                            ),
                        )
                    ]
                )

            intermediate_merges = 0
            commit_roots = store_parts._commit_roots_to_tmp

            def capture_merges(*args, **kwargs):
                nonlocal intermediate_merges
                if kwargs.get("dense") is False:
                    intermediate_merges += 1
                return commit_roots(*args, **kwargs)

            with (
                mock.patch.object(store_parts, "_MERGE_FAN_IN", 2),
                mock.patch.object(
                    store_parts,
                    "_commit_roots_to_tmp",
                    side_effect=capture_merges,
                ),
            ):
                commit_store_fragments(
                    output,
                    fragments,
                    dataset_id="toy-audio",
                    expected_sample_count=2,
                    sample_start=2,
                )

            self.assertEqual(intermediate_merges, 0)
            self.assertEqual(
                [entry.sample_id for entry in read_samples_manifest(output)],
                [
                    "000000000002-toy-audio",
                    "000000000003-toy-audio",
                ],
            )

    def test_fragment_commit_repacks_a_partial_fragment_range(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fragments = root / "fragments"
            fragment = fragments / "batch-000000000000-000000000001-a"
            DatasetFragmentWriter(
                fragment,
                dataset_id="toy-audio",
                fragment_id=fragment.name,
            ).write(
                [
                    (
                        index,
                        audio_sample(
                            waveform=torch.tensor([[float(index)]]),
                            sample_rate=4,
                        ),
                    )
                    for index in range(2)
                ]
            )
            output = root / "dataset"
            counts = {}

            def progress(stage, count):
                counts[stage] = counts.get(stage, 0) + count

            commit_store_fragments(
                output,
                fragments,
                dataset_id="toy-audio",
                sample_start=1,
                expected_sample_count=1,
                copy_payloads=False,
                repack_payloads=False,
                progress=progress,
            )

            store_parts.validate_store_payloads((output,))
            self.assertEqual(
                [entry.sample_index for entry in read_samples_manifest(output)],
                [0],
            )
            output_entry = next(
                read_view_manifest(
                    output,
                    (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM),
                )
            )
            self.assertEqual(output_entry.shard, "part-00000-000000.tar")
            self.assertEqual(counts["merge-samples"], 1)
            self.assertEqual(counts["merge-views"], 1)
            self.assertEqual(counts["publish-payloads"], 1)

    def test_commit_parts_derives_matching_input_provenance(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            provenance = {"input_id": "source-v1", "provider_id": "codec-v1"}
            parts = _audio_parts(root, (provenance, provenance))
            output = root / "dataset"

            commit_store_parts(output, parts, dataset_id="toy-audio")

            self.assertEqual(dict(read_store_manifest(output).provenance), provenance)

    def test_commit_parts_reads_each_part_metadata_once(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            parts = _audio_parts(root, ({}, {}))

            with mock.patch.object(
                store_parts,
                "read_json",
                wraps=read_json,
            ) as read_metadata:
                commit_store_parts(
                    root / "dataset",
                    parts,
                    dataset_id="toy-audio",
                )

            part_reads = [
                Path(call.args[0])
                for call in read_metadata.call_args_list
                if Path(call.args[0]).name == "part.json"
            ]
            self.assertCountEqual(
                part_reads,
                [
                    parts / "part-00000" / "part.json",
                    parts / "part-00001" / "part.json",
                ],
            )

    def test_commit_parts_rejects_provenance_conflicts(self):
        first = {"input_id": "source-v1"}
        second = {"input_id": "source-v2"}
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            conflicting = _audio_parts(root / "conflicting", (first, second))
            matching = _audio_parts(root / "matching", (first, first))

            with self.subTest(conflict="inputs"):
                with self.assertRaisesRegex(ValueError, "provenance does not match"):
                    commit_store_parts(
                        root / "input-conflict",
                        conflicting,
                        dataset_id="toy-audio",
                    )
            with self.subTest(conflict="explicit"):
                with self.assertRaisesRegex(
                    ValueError,
                    "Explicit commit provenance",
                ):
                    commit_store_parts(
                        root / "explicit-conflict",
                        matching,
                        dataset_id="toy-audio",
                        provenance=second,
                    )

    def test_fragment_commits_derive_matching_input_provenance(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            provenance = {"input_id": "source-v1", "provider_id": "codec-v1"}
            fragments_dir, fragments = _audio_fragments(
                root,
                (provenance, provenance),
            )
            output = root / "dataset"
            part = root / "part"

            commit_store_fragments(
                output,
                fragments_dir,
                dataset_id="toy-audio",
                expected_sample_count=2,
            )
            commit_fragment_part(
                part,
                fragments,
                dataset_id="toy-audio",
                shard_id=0,
                num_shards=1,
            )

            self.assertEqual(dict(read_store_manifest(output).provenance), provenance)
            self.assertEqual(dict(read_store_manifest(part).provenance), provenance)

    def test_fragment_commits_reject_provenance_conflicts(self):
        first = {"provider_id": "codec-v1"}
        second = {"provider_id": "codec-v2"}
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            conflicting_dir, conflicting = _audio_fragments(
                root / "conflicting",
                (first, second),
            )
            matching_dir, matching = _audio_fragments(
                root / "matching",
                (first, first),
            )

            with self.subTest(entrypoint="commit_store_fragments", conflict="inputs"):
                with self.assertRaisesRegex(ValueError, "provenance does not match"):
                    commit_store_fragments(
                        root / "fragment-input-conflict",
                        conflicting_dir,
                        dataset_id="toy-audio",
                        expected_sample_count=2,
                    )
            with self.subTest(entrypoint="commit_fragment_part", conflict="inputs"):
                with self.assertRaisesRegex(ValueError, "provenance does not match"):
                    commit_fragment_part(
                        root / "part-input-conflict",
                        conflicting,
                        dataset_id="toy-audio",
                        shard_id=0,
                        num_shards=1,
                    )
            with self.subTest(
                entrypoint="commit_store_fragments",
                conflict="explicit",
            ):
                with self.assertRaisesRegex(
                    ValueError,
                    "Explicit commit provenance",
                ):
                    commit_store_fragments(
                        root / "fragment-explicit-conflict",
                        matching_dir,
                        dataset_id="toy-audio",
                        expected_sample_count=2,
                        provenance=second,
                    )
            with self.subTest(entrypoint="commit_fragment_part", conflict="explicit"):
                with self.assertRaisesRegex(
                    ValueError,
                    "Explicit commit provenance",
                ):
                    commit_fragment_part(
                        root / "part-explicit-conflict",
                        matching,
                        dataset_id="toy-audio",
                        shard_id=0,
                        num_shards=1,
                        provenance=second,
                    )

    def test_empty_fragment_part_preserves_explicit_provenance(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "part"
            provenance = {"input_id": "source-v1", "provider_id": "codec-v1"}

            commit_fragment_part(
                output,
                (),
                dataset_id="toy-audio",
                shard_id=1,
                num_shards=2,
                provenance=provenance,
            )

            manifest = read_store_manifest(output)
            self.assertEqual(manifest.sample_count, 0)
            self.assertEqual(dict(manifest.provenance), provenance)

    def test_fragment_commits_preserve_views_from_all_fragments(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fragments = root / "fragments"
            output = root / "dataset"
            part = root / "part"
            source_view = (Role.SOURCE, Modality.AUDIO, AudioView.WAVEFORM)
            target_view = (Role.TARGET, Modality.AUDIO, AudioView.WAVEFORM)
            source_fragment = fragments / "batch-000000000000-000000000000-a"
            target_fragment = fragments / "batch-000000000001-000000000001-b"

            DatasetFragmentWriter(
                source_fragment,
                dataset_id="paired-audio",
                fragment_id=source_fragment.name,
            ).write(
                [
                    (
                        0,
                        {
                            (Role.SOURCE, Modality.AUDIO): AudioItem(
                                views={AudioView.WAVEFORM: (torch.tensor([[1.0]]), 4)}
                            )
                        },
                    )
                ]
            )
            DatasetFragmentWriter(
                target_fragment,
                dataset_id="paired-audio",
                fragment_id=target_fragment.name,
            ).write(
                [
                    (
                        1,
                        {
                            (Role.TARGET, Modality.AUDIO): AudioItem(
                                views={AudioView.WAVEFORM: (torch.tensor([[2.0]]), 4)}
                            )
                        },
                    )
                ]
            )

            commit_store_fragments(
                output,
                fragments,
                dataset_id="paired-audio",
                expected_sample_count=2,
            )
            commit_fragment_part(
                part,
                (source_fragment, target_fragment),
                dataset_id="paired-audio",
                shard_id=0,
                num_shards=1,
            )

            for store in (output, part):
                self.assertEqual(
                    [
                        entry.sample_index
                        for entry in read_view_manifest(store, source_view)
                    ],
                    [0],
                )
                self.assertEqual(
                    [
                        entry.sample_index
                        for entry in read_view_manifest(store, target_view)
                    ],
                    [1],
                )

    def test_fragment_part_allows_sparse_indexes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fragments = root / "fragments"
            part = root / "part"
            sample = audio_sample(waveform=torch.tensor([[1.0]]), sample_rate=4)
            fragment = fragments / "batch-000000000001-000000000001-a"
            DatasetFragmentWriter(
                fragment,
                dataset_id="toy-audio",
                fragment_id=fragment.name,
            ).write([(1, sample)])

            commit_fragment_part(
                part,
                (fragment,),
                dataset_id="toy-audio",
                shard_id=1,
                num_shards=2,
            )

            self.assertEqual(
                [entry.sample_index for entry in read_samples_manifest(part)],
                [1],
            )

    def test_commit_fragments_rejects_legacy_schema_v2_fragment(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fragments = root / "fragments"
            fragment = fragments / "batch-000000000000-000000000000-a"
            sample = audio_sample(waveform=torch.tensor([[1.0]]), sample_rate=4)
            DatasetFragmentWriter(
                fragment,
                dataset_id="toy-audio",
                fragment_id=fragment.name,
            ).write([(0, sample)])
            manifest = read_json(dataset_json_path(fragment))
            manifest["schema_version"] = 2
            del manifest["provenance"]
            write_json(dataset_json_path(fragment), manifest)

            with self.subTest(entrypoint="commit_store_fragments"):
                with self.assertRaisesRegex(ValueError, "schema_version 2 is legacy"):
                    commit_store_fragments(
                        root / "dataset",
                        fragments,
                        dataset_id="toy-audio",
                        expected_sample_count=1,
                    )
            with self.subTest(entrypoint="commit_fragment_part"):
                with self.assertRaisesRegex(ValueError, "schema_version 2 is legacy"):
                    commit_fragment_part(
                        root / "part",
                        (fragment,),
                        dataset_id="toy-audio",
                        shard_id=0,
                        num_shards=1,
                    )

    def test_commit_parts_allows_views_for_partial_item_coverage(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            parts = root / "parts"
            output = root / "dataset"
            audio_view = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM)
            text_view = (Role.DEFAULT, Modality.TEXT, TextView.TEXT)

            DatasetPartWriter(
                parts / "part-00000",
                dataset_id="toy-mixed",
                split="train",
                shard_id=0,
                num_shards=1,
            ).write(
                [
                    (
                        0,
                        audio_sample(
                            waveform=torch.tensor([[1.0]]),
                            sample_rate=4,
                            text="hello",
                        ),
                    ),
                    (
                        1,
                        {
                            (Role.DEFAULT, Modality.TEXT): TextItem(
                                views={TextView.TEXT: "text only"}
                            )
                        },
                    ),
                ]
            )

            commit_store_parts(
                output,
                parts,
                dataset_id="toy-mixed",
                split="train",
            )

            self.assertEqual(len(list(read_view_manifest(output, audio_view))), 1)
            self.assertEqual(len(list(read_view_manifest(output, text_view))), 2)

    def test_part_writer_requires_increasing_sample_indexes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            samples = [
                audio_sample(
                    waveform=torch.tensor([[float(index)]]),
                    sample_rate=4,
                )
                for index in range(2)
            ]

            with self.assertRaisesRegex(ValueError, "indexes must be increasing"):
                DatasetPartWriter(
                    root / "part-00000",
                    dataset_id="toy-audio",
                    split="train",
                    shard_id=0,
                    num_shards=1,
                ).write([(1, samples[1]), (0, samples[0])])

    def test_commit_fragments_copies_view_shards(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fragments = root / "fragments"
            output = root / "dataset"
            view = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM)
            sample = audio_sample(
                waveform=torch.tensor([[1.0]]),
                sample_rate=4,
            )

            DatasetFragmentWriter(
                fragments / "batch-000000000000-000000000000-a",
                dataset_id="toy-audio",
                split="train",
                fragment_id="batch-000000000000-000000000000-a",
            ).write([(0, sample)])

            fragment = next(fragments.iterdir())
            fragment_entry = next(read_view_manifest(fragment, view))
            fragment_shard = view_shard_path(fragment, view, fragment_entry.shard)
            commit_store_fragments(
                output,
                fragments,
                dataset_id="toy-audio",
                split="train",
                expected_sample_count=1,
            )
            output_entry = next(read_view_manifest(output, view))
            output_shard = view_shard_path(output, view, output_entry.shard)

            self.assertNotEqual(
                os.stat(fragment_shard).st_ino,
                os.stat(output_shard).st_ino,
            )
            self.assertEqual(fragment_shard.read_bytes(), output_shard.read_bytes())

    def test_fragment_commit_repacks_to_target_shard_size(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fragments = root / "fragments"
            output = root / "dataset"
            view = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM)
            for index in range(5):
                name = f"batch-{index:012d}-{index:012d}-{index}"
                DatasetFragmentWriter(
                    fragments / name,
                    dataset_id="toy-audio",
                    split="train",
                    fragment_id=name,
                ).write(
                    [
                        (
                            index,
                            audio_sample(
                                waveform=torch.tensor([[float(index)]]),
                                sample_rate=4,
                            ),
                        )
                    ]
                )

            commit_store_fragments(
                output,
                fragments,
                dataset_id="toy-audio",
                split="train",
                expected_sample_count=5,
                max_shard_samples=3,
            )

            entries = tuple(read_view_manifest(output, view))
            self.assertEqual(
                [entry.shard for entry in entries],
                [
                    "part-00000-000000.tar",
                    "part-00000-000000.tar",
                    "part-00000-000000.tar",
                    "part-00000-000001.tar",
                    "part-00000-000001.tar",
                ],
            )
            for shard, expected in (
                ("part-00000-000000.tar", 3),
                ("part-00000-000001.tar", 2),
            ):
                with tarfile.open(view_shard_path(output, view, shard), "r") as archive:
                    self.assertEqual(
                        sum(member.isfile() for member in archive),
                        expected,
                    )
                self.assertTrue(view_shard_index_path(output, view, shard).is_file())

            dataset = read_store_dataset(output)
            for index in range(5):
                waveform, sample_rate = dataset[index][
                    Role.DEFAULT, Modality.AUDIO
                ].views[AudioView.WAVEFORM]
                self.assertTrue(torch.equal(waveform, torch.tensor([[float(index)]])))
                self.assertEqual(sample_rate, 4)

    def test_fragment_commit_repacks_to_target_byte_size(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fragments = root / "fragments"
            output = root / "dataset"
            view = (Role.DEFAULT, Modality.AUDIO, AudioView.FILE)
            for index in range(2):
                name = f"batch-{index:012d}-{index:012d}-{index}"
                DatasetFragmentWriter(
                    fragments / name,
                    dataset_id="file-audio",
                    fragment_id=name,
                ).write(
                    [
                        (
                            index,
                            audio_sample(
                                file=FileBytes(bytes([index]) * 6000, ".flac"),
                                sample_rate=16000,
                            ),
                        )
                    ]
                )

            commit_store_fragments(
                output,
                fragments,
                dataset_id="file-audio",
                expected_sample_count=2,
                max_shard_bytes=10_240,
            )

            entries = tuple(read_view_manifest(output, view))
            self.assertEqual(
                [entry.shard for entry in entries],
                ["part-00000-000000.tar", "part-00000-000001.tar"],
            )
            for entry in entries:
                self.assertLessEqual(
                    view_shard_path(output, view, entry.shard).stat().st_size,
                    10_240,
                )

    def test_fragment_parts_repack_with_distinct_shard_prefixes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fragments = root / "fragments"
            parts = root / "parts"
            output = root / "dataset"
            view = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM)
            for index in range(6):
                name = f"batch-{index:012d}-{index:012d}-{index}"
                DatasetFragmentWriter(
                    fragments / name,
                    dataset_id="toy-audio",
                    fragment_id=name,
                ).write(
                    [
                        (
                            index,
                            audio_sample(
                                waveform=torch.tensor([[float(index)]]),
                                sample_rate=4,
                            ),
                        )
                    ]
                )

            for shard_id in range(2):
                assigned = store_fragments(
                    fragments,
                    dataset_id="toy-audio",
                    shard_id=shard_id,
                    num_shards=2,
                )
                commit_fragment_part(
                    parts / f"part-{shard_id:05d}",
                    assigned,
                    dataset_id="toy-audio",
                    shard_id=shard_id,
                    num_shards=2,
                    max_shard_samples=2,
                )
            commit_store_parts(output, parts, dataset_id="toy-audio")

            entries = tuple(read_view_manifest(output, view))
            self.assertEqual(
                {entry.shard for entry in entries},
                {
                    "part-00000-000000.tar",
                    "part-00000-000001.tar",
                    "part-00001-000000.tar",
                    "part-00001-000001.tar",
                },
            )
            self.assertEqual(
                [entry.sample_index for entry in entries],
                list(range(6)),
            )

    def test_commit_fragments_preserves_order_for_unsorted_fragment_batch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fragments = root / "fragments"
            output = root / "dataset"
            samples = [
                audio_sample(
                    waveform=torch.tensor([[float(index)]]),
                    sample_rate=4,
                )
                for index in range(3)
            ]

            DatasetFragmentWriter(
                fragments / "batch-000000000000-000000000002-a",
                dataset_id="toy-audio",
                split="train",
                fragment_id="batch-000000000000-000000000002-a",
            ).write([(2, samples[2]), (0, samples[0])])
            DatasetFragmentWriter(
                fragments / "batch-000000000001-000000000001-b",
                dataset_id="toy-audio",
                split="train",
                fragment_id="batch-000000000001-000000000001-b",
            ).write([(1, samples[1])])

            commit_store_fragments(
                output,
                fragments,
                dataset_id="toy-audio",
                split="train",
                expected_sample_count=3,
            )

            entries = list(read_samples_manifest(output))
            self.assertEqual([entry.sample_index for entry in entries], [0, 1, 2])
            self.assertEqual(
                [entry.sample_id for entry in entries],
                [
                    "000000000000-toy-audio",
                    "000000000001-toy-audio",
                    "000000000002-toy-audio",
                ],
            )

    def test_commit_parts_rejects_view_entry_for_wrong_sample_item(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            parts = root / "parts"
            output = root / "dataset"
            view = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM)

            DatasetPartWriter(
                parts / "part-00000",
                dataset_id="toy-mixed",
                split="train",
                shard_id=0,
                num_shards=1,
            ).write(
                [
                    (
                        0,
                        audio_sample(
                            waveform=torch.tensor([[1.0]]),
                            sample_rate=4,
                        ),
                    ),
                    (
                        1,
                        {
                            (Role.DEFAULT, Modality.TEXT): TextItem(
                                views={TextView.TEXT: "text only"}
                            )
                        },
                    ),
                ]
            )
            entries = list(read_view_manifest(parts / "part-00000", view))
            write_view_manifest(
                parts / "part-00000",
                view,
                [
                    ViewManifestEntry(
                        role=entry.role,
                        modality=entry.modality,
                        view=entry.view,
                        sample_index=1,
                        shard=entry.shard,
                        key=entry.key,
                    )
                    for entry in entries
                ],
            )

            with self.assertRaisesRegex(ValueError, "sample_index"):
                commit_store_parts(
                    output,
                    parts,
                    dataset_id="toy-mixed",
                    split="train",
                )

    def test_commit_parts_rejects_part_without_store_schema_version(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            parts = root / "parts"
            part = parts / "part-00000"
            DatasetPartWriter(
                part,
                dataset_id="toy-audio",
                shard_id=0,
                num_shards=1,
            ).write(
                [
                    (
                        0,
                        audio_sample(
                            waveform=torch.tensor([[1.0]]),
                            sample_rate=4,
                        ),
                    )
                ]
            )
            manifest = read_json(dataset_json_path(part))
            del manifest["schema_version"]
            write_json(dataset_json_path(part), manifest)

            with self.assertRaisesRegex(
                ValueError,
                "Unsupported store schema_version: None; expected 2 or 3",
            ):
                commit_store_parts(
                    root / "output",
                    parts,
                    dataset_id="toy-audio",
                )

    def test_commit_parts_rejects_legacy_store_schema_version(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            parts, part, _view, _entry = _single_audio_part(root)
            manifest = read_json(dataset_json_path(part))
            manifest["schema_version"] = 2
            del manifest["provenance"]
            write_json(dataset_json_path(part), manifest)

            with self.assertRaisesRegex(ValueError, "schema_version 2 is legacy"):
                commit_store_parts(
                    root / "output",
                    parts,
                    dataset_id="toy-audio",
                )

    def test_commit_parts_rejects_non_integer_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            parts, part, _view, _entry = _single_audio_part(root)
            metadata_path = part / "part.json"
            original = read_json(metadata_path)

            for field, value in (
                ("num_shards", "1"),
                ("num_shards", 1.0),
                ("num_shards", True),
                ("shard_id", "0"),
                ("shard_id", "invalid"),
                ("shard_id", 0.0),
                ("shard_id", False),
                ("sample_count", True),
                ("sample_count", 1.0),
            ):
                with self.subTest(field=field, value=value):
                    metadata = dict(original)
                    metadata[field] = value
                    write_json(metadata_path, metadata)

                    with self.assertRaisesRegex(
                        ValueError,
                        rf"Part {field} must be an integer",
                    ):
                        commit_store_parts(
                            root / "output",
                            parts,
                            dataset_id="toy-audio",
                        )

            metadata = dict(original)
            del metadata["shard_id"]
            write_json(metadata_path, metadata)
            with self.assertRaisesRegex(
                ValueError,
                "Part shard_id must be an integer",
            ):
                commit_store_parts(
                    root / "output",
                    parts,
                    dataset_id="toy-audio",
                )

    def test_commit_parts_rejects_declared_sample_count_mismatch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            parts = root / "parts"
            part = parts / "part-00000"
            DatasetPartWriter(
                part,
                dataset_id="toy-audio",
                shard_id=0,
                num_shards=1,
            ).write(
                [
                    (
                        0,
                        audio_sample(
                            waveform=torch.tensor([[1.0]]),
                            sample_rate=4,
                        ),
                    )
                ]
            )
            for path in (dataset_json_path(part), part / "part.json"):
                data = read_json(path)
                data["sample_count"] = 2
                write_json(path, data)

            with self.assertRaisesRegex(ValueError, "sample manifest row count"):
                commit_store_parts(
                    root / "output",
                    parts,
                    dataset_id="toy-audio",
                )

    def test_commit_parts_rejects_missing_view_shard(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            parts, part, view, entry = _single_audio_part(root)
            view_shard_path(part, view, entry.shard).unlink()

            with self.assertRaisesRegex(FileNotFoundError, "missing referenced shard"):
                commit_store_parts(
                    root / "output",
                    parts,
                    dataset_id="toy-audio",
                )

            self.assertFalse((root / "output").exists())

    def test_commit_parts_rejects_missing_view_payload(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            parts, part, view, entry = _single_audio_part(root)
            with tarfile.open(view_shard_path(part, view, entry.shard), "w"):
                pass

            with self.assertRaisesRegex(ValueError, "missing payload"):
                commit_store_parts(
                    root / "output",
                    parts,
                    dataset_id="toy-audio",
                )

            self.assertFalse((root / "output").exists())

    def test_link_or_copy_falls_back_to_copy(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source.tar"
            target = root / "target.tar"
            source.write_bytes(b"payload")

            with mock.patch.object(store_parts.os, "link", side_effect=OSError):
                store_parts._link_or_copy(source, target)

            self.assertEqual(target.read_bytes(), b"payload")

    def test_fragment_commit_reuses_payload_shards_when_requested(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fragments = root / "fragments"
            fragment = fragments / "fragment-0"
            DatasetFragmentWriter(
                fragment,
                dataset_id="toy-audio",
                fragment_id=fragment.name,
            ).write(
                [
                    (
                        0,
                        audio_sample(
                            waveform=torch.tensor([[1.0]]),
                            sample_rate=4,
                        ),
                    )
                ]
            )

            source_entry = next(
                read_view_manifest(
                    fragment,
                    (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM),
                )
            )
            source_shard = view_shard_path(
                fragment,
                (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM),
                source_entry.shard,
            )
            output = root / "output"
            commit_store_fragments(
                output,
                fragments,
                dataset_id="toy-audio",
                expected_sample_count=1,
                copy_payloads=False,
            )

            output_entry = next(
                read_view_manifest(
                    output,
                    (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM),
                )
            )
            target_shard = view_shard_path(
                output,
                (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM),
                output_entry.shard,
            )
            self.assertEqual(source_shard.stat().st_ino, target_shard.stat().st_ino)

    def test_fragment_commit_copy_payloads_requires_boolean(self):
        with self.assertRaisesRegex(TypeError, "copy_payloads must be a boolean"):
            commit_store_fragments(
                Path("unused-output"),
                Path("unused-fragments"),
                dataset_id="toy-audio",
                copy_payloads=1,
            )

    def test_copy_view_shards_scans_only_the_source_shards(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _parts, part, view, entry = _single_audio_part(root)
            target = root / "target"
            shards = {entry.shard: 7}
            shards.update({f"absent-{index:06d}.tar": 1 for index in range(100)})
            events = []

            with mock.patch.object(
                store_parts,
                "view_shard_path",
                wraps=store_parts.view_shard_path,
            ) as shard_path:
                store_parts._copy_view_shards(
                    part,
                    target,
                    view,
                    shards=shards,
                    progress=lambda stage, count: events.append((stage, count)),
                    copy_payloads=False,
                )

            source_lookups = [
                call for call in shard_path.call_args_list if Path(call.args[0]) == part
            ]
            self.assertEqual(source_lookups, [])
            self.assertTrue(view_shard_path(target, view, entry.shard).is_file())
            self.assertEqual(events, [("publish-payloads", 7)])

    def test_commit_parts_rebuilds_payload_index_after_copy(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            parts, part, view, entry = _single_audio_part(root)
            view_shard_index_path(part, view, entry.shard).unlink()
            output = root / "output"

            with mock.patch.object(store_parts.os, "link", side_effect=OSError):
                commit_store_parts(output, parts, dataset_id="toy-audio")

            self.assertTrue(view_shard_index_path(output, view, entry.shard).is_file())
            dataset = read_store_dataset(output)
            with mock.patch.object(
                tarfile.TarFile,
                "getmembers",
                side_effect=AssertionError("rebuilt payload index was ignored"),
            ):
                waveform, sample_rate = dataset[0][Role.DEFAULT, Modality.AUDIO].views[
                    AudioView.WAVEFORM
                ]

            self.assertTrue(torch.equal(waveform, torch.tensor([[1.0]])))
            self.assertEqual(sample_rate, 4)

    def test_commit_parts_reuses_existing_payload_index(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            parts, _part, view, entry = _single_audio_part(root)
            output = root / "output"

            with mock.patch.object(
                store_parts,
                "write_payload_index",
                side_effect=AssertionError("payload index was rebuilt"),
            ):
                commit_store_parts(output, parts, dataset_id="toy-audio")

            dataset = read_store_dataset(output)
            with mock.patch.object(
                tarfile.TarFile,
                "getmembers",
                side_effect=AssertionError("copied payload index was ignored"),
            ):
                waveform, sample_rate = dataset[0][Role.DEFAULT, Modality.AUDIO].views[
                    AudioView.WAVEFORM
                ]

            self.assertTrue(torch.equal(waveform, torch.tensor([[1.0]])))
            self.assertEqual(sample_rate, 4)
            self.assertTrue(view_shard_index_path(output, view, entry.shard).is_file())

    def test_commit_parts_compresses_interleaved_payload_groups(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            parts = root / "parts"
            sample_count = 40
            for shard_id in range(4):
                DatasetPartWriter(
                    parts / f"part-{shard_id:05d}",
                    dataset_id="toy-audio",
                    shard_id=shard_id,
                    num_shards=4,
                    max_shard_samples=sample_count,
                ).write(
                    (
                        (
                            index,
                            audio_sample(
                                waveform=torch.tensor([[float(index)]]),
                                sample_rate=4,
                            ),
                        )
                        for index in range(shard_id, sample_count, 4)
                    )
                )

            output = root / "output"
            commit_store_parts(output, parts, dataset_id="toy-audio")
            sidecar = read_json(payload_groups_path(output))

            self.assertEqual(sidecar["version"], 2)
            self.assertEqual(len(sidecar["groups"]), 4)
            self.assertEqual(
                sum(len(bucket) for bucket in sidecar["groups"]),
                4,
            )
            dataset = read_store_dataset(output)
            with mock.patch(
                "anydataset.store.payload.groups.scan_payload_groups",
                side_effect=AssertionError("compressed sidecar was ignored"),
            ):
                shuffled = list(
                    dataset._shuffle(
                        shuffle=True,
                        seed=7,
                        epoch=0,
                        num_replicas=1,
                        rank=0,
                    )
                )
                ordered = list(
                    dataset._shuffle(
                        shuffle=False,
                        seed=7,
                        epoch=0,
                        num_replicas=1,
                        rank=0,
                    )
                )

            self.assertEqual(
                sorted(index for group in shuffled for index in group),
                list(range(sample_count)),
            )
            self.assertEqual(
                [index for group in ordered for index in group],
                list(range(sample_count)),
            )

            rank_sets = []
            for epoch in (0, 1):
                for rank in range(4):
                    rank_groups = list(
                        dataset._shuffle(
                            shuffle=True,
                            seed=7,
                            epoch=epoch,
                            num_replicas=4,
                            rank=rank,
                        )
                    )
                    indexes = {index for group in rank_groups for index in group}
                    rank_sets.append(indexes)
                self.assertEqual(
                    rank_sets[-4:],
                    [
                        set(range(start, min(start + 10, sample_count)))
                        for start in (0, 10, 20, 30)
                    ],
                )

    def test_commit_parts_groups_interleaved_multi_view_payloads(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            parts = root / "parts"
            for shard_id in range(2):
                DatasetPartWriter(
                    parts / f"part-{shard_id:05d}",
                    dataset_id="multi-view",
                    shard_id=shard_id,
                    num_shards=2,
                    max_shard_samples=8,
                ).write(
                    (
                        (
                            index,
                            audio_sample(
                                waveform=torch.tensor([[float(index)]]),
                                sample_rate=4,
                                text=(
                                    f"text-{index}" if index % 4 == shard_id else None
                                ),
                            ),
                        )
                        for index in range(shard_id, 8, 2)
                    )
                )

            output = root / "output"
            commit_store_parts(output, parts, dataset_id="multi-view")
            dataset = read_store_dataset(output)

            with mock.patch(
                "anydataset.store.payload.groups.scan_payload_groups",
                side_effect=AssertionError("multi-view sidecar was ignored"),
            ):
                groups = list(
                    dataset._shuffle(
                        shuffle=True,
                        seed=7,
                        epoch=0,
                        num_replicas=1,
                        rank=0,
                    )
                )

            self.assertEqual(
                sorted(sorted(group) for group in groups),
                [[0, 4], [1, 5], [2, 6], [3, 7]],
            )


def _audio_parts(root: Path, provenances):
    parts = root / "parts"
    num_shards = len(provenances)
    for shard_id, provenance in enumerate(provenances):
        DatasetPartWriter(
            parts / f"part-{shard_id:05d}",
            dataset_id="toy-audio",
            shard_id=shard_id,
            num_shards=num_shards,
            provenance=provenance,
        ).write(
            [
                (
                    shard_id,
                    audio_sample(
                        waveform=torch.tensor([[float(shard_id)]]),
                        sample_rate=4,
                    ),
                )
            ]
        )
    return parts


def _audio_fragments(root: Path, provenances):
    fragments = root / "fragments"
    paths = []
    for index, provenance in enumerate(provenances):
        name = f"batch-{index:012d}-{index:012d}-{index}"
        path = fragments / name
        DatasetFragmentWriter(
            path,
            dataset_id="toy-audio",
            fragment_id=name,
            provenance=provenance,
        ).write(
            [
                (
                    index,
                    audio_sample(
                        waveform=torch.tensor([[float(index)]]),
                        sample_rate=4,
                    ),
                )
            ]
        )
        paths.append(path)
    return fragments, tuple(paths)


def _single_audio_part(root: Path):
    parts = root / "parts"
    part = parts / "part-00000"
    view = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM)
    DatasetPartWriter(
        part,
        dataset_id="toy-audio",
        shard_id=0,
        num_shards=1,
    ).write(
        [
            (
                0,
                audio_sample(
                    waveform=torch.tensor([[1.0]]),
                    sample_rate=4,
                ),
            )
        ]
    )
    return parts, part, view, next(read_view_manifest(part, view))


def audio_sample(
    *,
    waveform=None,
    file=None,
    longcat=None,
    sample_rate: int,
    label=None,
    text: str | None = None,
):
    views = {}
    if waveform is not None:
        views[AudioView.WAVEFORM] = (waveform, sample_rate)
    if file is not None:
        views[AudioView.FILE] = file
    if longcat is not None:
        views[AudioView.LONGCAT] = longcat
    meta = {}
    if label is not None:
        meta[AudioMeta.LABEL] = label
    sample = {
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views=views,
            meta=meta,
        )
    }
    if text is not None:
        sample[(Role.DEFAULT, Modality.TEXT)] = TextItem(views={TextView.TEXT: text})
    return sample


def _permission_dataset_factory():
    return (
        audio_sample(
            waveform=torch.tensor([[1.0]]),
            sample_rate=4,
            text="permission test",
        ),
    )


def _assert_tree_modes(
    test: unittest.TestCase,
    root: Path,
    permissions: WritePermissions,
    *,
    umask: int,
) -> None:
    for path in (root, *root.rglob("*")):
        if path.is_symlink():
            continue
        requested = permissions.directory if path.is_dir() else permissions.file
        test.assertEqual(
            stat.S_IMODE(path.stat().st_mode),
            requested & ~umask,
            str(path),
        )


if __name__ == "__main__":
    unittest.main()
