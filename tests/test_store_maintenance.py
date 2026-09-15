from __future__ import annotations

import gc
import io
import multiprocessing
import os
import pickle
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
import warnings
from contextlib import redirect_stdout
from io import BytesIO
from pathlib import Path
from unittest import mock

import torch

from anydataset._io.files import stat_fingerprint
from anydataset.permissions import WritePermissions
from anydataset.store import (
    DatasetWriter,
    migrate_store,
    rebuild_store_payload_indexes,
)
from anydataset.store.maintenance import main as maintenance_main
from anydataset.store.jsonio import read_json, write_json
from anydataset.store.manifest.schema import STORE_SCHEMA_VERSION, ViewManifestEntry
from anydataset.store.manifest.io import read_sample_manifest_index
from anydataset.store.paths import (
    view_manifest_parquet_path,
    view_shard_index_path,
    view_shard_path,
)
from anydataset.store.payload.archive import _read_payload_index
from anydataset.store.payload.files import (
    StoreFilesLease,
    StoreFilesInUseError,
    cleanup_store_files,
    files_dir,
    lease_store_files,
    lease_path,
)
from anydataset.store.payload import integrity as store_integrity
from anydataset.store.payload.integrity import (
    validate_store_payloads,
    validate_store_view_payloads,
)
from anydataset.store.reader import read_store_dataset
from anydataset.types import (
    AudioItem,
    AudioView,
    Modality,
    Role,
    TextItem,
    TextView,
)


class StoreMigrationTest(unittest.TestCase):
    def test_migrate_store_converts_v1_to_independent_v3_store(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "v1"
            output = root / "v3"
            _write_v1_store(source)
            opened = []

            def read_tracked_store(*args, **kwargs):
                dataset = read_store_dataset(*args, **kwargs)
                opened.append(dataset)
                return dataset

            with mock.patch(
                "anydataset.store.manifest.migration.read_store_dataset",
                side_effect=read_tracked_store,
            ):
                migrated = migrate_store(source, output)
            with read_store_dataset(migrated, preload=True) as dataset:
                first = dataset[0]
                second = dataset[1]

            self.assertEqual(len(opened), 1)
            self.assertTrue(opened[0].closed)
            self.assertEqual(migrated, output.resolve())
            self.assertEqual(read_json(output / "dataset.json")["schema_version"], 3)
            self.assertNotIn("schema_version", read_json(source / "dataset.json"))
            self.assertEqual(
                first[Role.DEFAULT, Modality.TEXT].views[TextView.TEXT],
                "first",
            )
            self.assertTrue(
                torch.equal(
                    second[Role.DEFAULT, Modality.AUDIO].views[AudioView.WAVEFORM][0],
                    torch.tensor([[2.0]]),
                )
            )

            view = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM)
            source_shard = view_shard_path(source, view, "000000.tar")
            output_shard = view_shard_path(output, view, "000000.tar")
            self.assertNotEqual(source_shard.stat().st_ino, output_shard.stat().st_ino)
            source_shard.write_bytes(b"changed-after-migration")
            self.assertTrue(
                torch.equal(
                    read_store_dataset(output)[0][Role.DEFAULT, Modality.AUDIO].views[
                        AudioView.WAVEFORM
                    ][0],
                    torch.tensor([[1.0]]),
                )
            )

    def test_migrate_store_applies_explicit_permissions(self):
        permissions = WritePermissions(file=0o640, directory=0o750)
        cache_permissions = WritePermissions(file=0o600, directory=0o700)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "v1"
            output = root / "v3"
            _write_v1_store(source)
            view = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM)
            source_shard = view_shard_path(source, view, "000000.tar")
            source_shard.chmod(0o600)

            previous_umask = os.umask(0o027)
            try:
                migrate_store(
                    source,
                    output,
                    permissions=permissions,
                    cache_permissions=cache_permissions,
                )
            finally:
                os.umask(previous_umask)

            self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o750)
            for path in output.rglob("*"):
                expected = 0o750 if path.is_dir() else 0o640
                self.assertEqual(
                    stat.S_IMODE(path.stat().st_mode),
                    expected,
                    path,
                )
            output_shard = view_shard_path(output, view, "000000.tar")
            self.assertEqual(stat.S_IMODE(source_shard.stat().st_mode), 0o600)
            self.assertIsNotNone(
                _read_payload_index(
                    output_shard,
                    stat_fingerprint(output_shard.stat()),
                )
            )
            _assert_tree_modes(
                self,
                Path(os.environ["ANYDATASET_HOME"]) / "cache",
                cache_permissions,
                umask=0o027,
            )

    def test_migrate_store_rejects_invalid_permissions_before_io(self):
        with self.assertRaisesRegex(TypeError, "permissions must be"):
            migrate_store(
                "missing",
                "output",
                permissions=object(),  # type: ignore[arg-type]
            )
        with self.assertRaisesRegex(TypeError, "permissions must be"):
            migrate_store(
                "missing",
                "output",
                cache_permissions=object(),  # type: ignore[arg-type]
            )

    def test_reader_rejects_v1_store_without_explicit_migration(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "v1"
            _write_v1_store(source)

            with self.assertRaisesRegex(ValueError, "migrate_store"):
                read_store_dataset(source, preload=True)
            self.assertNotIn("schema_version", read_json(source / "dataset.json"))

            manifest = read_json(source / "dataset.json")
            manifest["schema_version"] = 1
            write_json(source / "dataset.json", manifest)
            with self.assertRaisesRegex(ValueError, "migrate_store"):
                read_store_dataset(source, preload=True)

    def test_migrate_store_accepts_explicit_v1_version(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "v1"
            output = Path(tmpdir) / "v3"
            _write_v1_store(source)
            manifest = read_json(source / "dataset.json")
            manifest["schema_version"] = 1
            write_json(source / "dataset.json", manifest)

            migrate_store(source, output)

            self.assertEqual(
                read_store_dataset(output).manifest.schema_version,
                STORE_SCHEMA_VERSION,
            )

    def test_migrate_store_does_not_publish_invalid_v1_store(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "v1"
            output = Path(tmpdir) / "v3"
            _write_v1_store(source)
            view = (Role.DEFAULT, Modality.TEXT, TextView.TEXT)
            _replace_first_sample_id(source, view, "unknown")

            with self.assertRaisesRegex(ValueError, "unknown sample_id 'unknown'"):
                migrate_store(source, output)

            self.assertFalse(output.exists())

    def test_migrate_store_rejects_current_store(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "v3"
            output = Path(tmpdir) / "output"
            _write_store(source)

            with self.assertRaisesRegex(ValueError, "already uses schema_version 3"):
                migrate_store(source, output)

    def test_migrate_store_rejects_boolean_schema_version(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "v1"
            output = Path(tmpdir) / "output"
            _write_v1_store(source)
            manifest = read_json(source / "dataset.json")
            manifest["schema_version"] = True
            write_json(source / "dataset.json", manifest)

            with self.assertRaisesRegex(
                ValueError,
                "Unsupported source store schema_version: True",
            ):
                migrate_store(source, output)

    def test_migrate_store_rejects_non_portable_v1_path_segments(self):
        view = (Role.DEFAULT, Modality.TEXT, TextView.TEXT)
        for column, value, message in (
            ("shard", "nested\\000000.tar", "invalid shard name"),
            ("key", "nested\\payload.txt", "invalid payload key"),
        ):
            with self.subTest(column=column), tempfile.TemporaryDirectory() as tmpdir:
                source = Path(tmpdir) / "v1"
                output = Path(tmpdir) / "output"
                _write_v1_store(source)
                _replace_first_view_value(source, view, column, value)

                with self.assertRaisesRegex(ValueError, message):
                    migrate_store(source, output)

                self.assertFalse(output.exists())


class StoreIntegrityTest(unittest.TestCase):
    def test_integrity_spills_large_expected_key_sets(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "store"
            _write_store(root)

            with mock.patch.object(
                store_integrity,
                "_EXPECTED_KEYS_MEMORY_LIMIT",
                1,
            ):
                validate_store_payloads((root,), level="full")

    def test_integrity_levels_validate_increasing_payload_detail(self):
        view = (Role.DEFAULT, Modality.TEXT, TextView.TEXT)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "store"
            _write_store(root)
            shard = view_shard_path(root, view, "000000.tar")

            validate_store_payloads((root,), level="full")
            shard.write_bytes(b"not a tar archive")
            validate_store_view_payloads(root, view, level="fast")
            with self.assertRaisesRegex(ValueError, "not a valid tar archive"):
                validate_store_view_payloads(root, view, level="normal")

            with tarfile.open(shard, "w"):
                pass
            validate_store_view_payloads(root, view, level="normal")
            with self.assertRaisesRegex(ValueError, "missing payload"):
                validate_store_view_payloads(root, view, level="full")

    def test_integrity_rejects_unknown_level(self):
        with self.assertRaisesRegex(ValueError, "integrity level"):
            validate_store_payloads((), level="unknown")  # type: ignore[arg-type]

    def test_fast_integrity_rejects_non_portable_manifest_payload_keys(self):
        view = (Role.DEFAULT, Modality.TEXT, TextView.TEXT)
        for key in ("", ".", "..", "nested/payload.txt", "nested\\payload.txt"):
            entry = ViewManifestEntry(*view, 0, "000000.tar", key)
            with (
                self.subTest(key=key),
                mock.patch(
                    "anydataset.store.payload.integrity.read_view_manifest",
                    return_value=iter((entry,)),
                ),
            ):
                with self.assertRaisesRegex(ValueError, "invalid payload key"):
                    validate_store_view_payloads(Path("unused"), view, level="fast")

    def test_integrity_rejects_duplicate_tar_payload_members(self):
        view = (Role.DEFAULT, Modality.TEXT, TextView.TEXT)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "store"
            _write_store(root)
            shard = view_shard_path(root, view, "000000.tar")
            with tarfile.open(shard, "w") as archive:
                _add_tar_member(archive, "000000000000.txt")
                _add_tar_member(archive, "000000000000.txt")

            validate_store_view_payloads(root, view, level="fast")
            for level in ("normal", "full"):
                with self.subTest(level=level):
                    with self.assertRaisesRegex(ValueError, "duplicate payload key"):
                        validate_store_view_payloads(root, view, level=level)

    def test_full_integrity_rejects_extra_tar_payload_member(self):
        view = (Role.DEFAULT, Modality.TEXT, TextView.TEXT)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "store"
            _write_store(root)
            shard = view_shard_path(root, view, "000000.tar")
            with tarfile.open(shard, "a") as archive:
                _add_tar_member(archive, "999999999999.txt")

            validate_store_view_payloads(root, view, level="normal")
            with self.assertRaisesRegex(ValueError, "extra payload"):
                validate_store_view_payloads(root, view, level="full")

    def test_full_integrity_does_not_read_extra_payload_body(self):
        view = (Role.DEFAULT, Modality.TEXT, TextView.TEXT)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "store"
            _write_store(root)
            shard = view_shard_path(root, view, "000000.tar")
            with tarfile.open(shard, "a") as archive:
                _add_tar_member(archive, "999999999999.txt")

            with mock.patch(
                "tarfile.ExFileObject.read",
                side_effect=OSError("extra payload should not be read"),
            ):
                with self.assertRaisesRegex(ValueError, "extra payload"):
                    validate_store_view_payloads(root, view, level="full")

    def test_full_integrity_reads_payload_body(self):
        view = (Role.DEFAULT, Modality.TEXT, TextView.TEXT)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "store"
            _write_store(root)

            validate_store_view_payloads(root, view, level="normal")
            with mock.patch(
                "tarfile.ExFileObject.read",
                side_effect=OSError("payload read failed"),
            ):
                with self.assertRaisesRegex(ValueError, "payload could not be read"):
                    validate_store_view_payloads(root, view, level="full")

    def test_integrity_ignores_non_file_member_with_payload_name(self):
        view = (Role.DEFAULT, Modality.TEXT, TextView.TEXT)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "store"
            _write_store(root)
            shard = view_shard_path(root, view, "000000.tar")
            with tarfile.open(shard, "w") as archive:
                _add_tar_member(archive, "000000000000.txt")
                _add_tar_member(archive, "000000000001.txt")
                directory = tarfile.TarInfo("000000000000.txt")
                directory.type = tarfile.DIRTYPE
                archive.addfile(directory)

            for level in ("normal", "full"):
                with self.subTest(level=level):
                    validate_store_view_payloads(root, view, level=level)

    def test_integrity_rejects_non_portable_tar_payload_keys(self):
        view = (Role.DEFAULT, Modality.TEXT, TextView.TEXT)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "store"
            _write_store(root)
            shard = view_shard_path(root, view, "000000.tar")
            with tarfile.open(shard, "w") as archive:
                _add_tar_member(archive, "nested\\payload.txt")

            validate_store_view_payloads(root, view, level="fast")
            for level in ("normal", "full"):
                with self.subTest(level=level):
                    with self.assertRaisesRegex(ValueError, "invalid payload key"):
                        validate_store_view_payloads(root, view, level=level)


class StorePayloadIndexMaintenanceTest(unittest.TestCase):
    def test_rebuild_store_payload_indexes_repairs_legacy_sidecars(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "store"
            _write_store(root)
            view = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM)
            shard = view_shard_path(root, view, "000000.tar")
            index = view_shard_index_path(root, view, "000000.tar")
            legacy = read_json(index)
            legacy.pop("portable_fingerprint")
            legacy["fingerprint"] = [0] * len(legacy["fingerprint"])
            write_json(index, legacy)

            self.assertIsNone(
                _read_payload_index(shard, stat_fingerprint(shard.stat()))
            )

            rebuilt = rebuild_store_payload_indexes(root)

            self.assertEqual(len(rebuilt), 2)
            self.assertIn(index, rebuilt)
            self.assertIn("portable_fingerprint", read_json(index))
            self.assertIsNotNone(
                _read_payload_index(shard, stat_fingerprint(shard.stat()))
            )

    def test_rebuild_store_payload_indexes_applies_file_permissions_only(self):
        permissions = WritePermissions(file=0o640, directory=0o750)
        cache_permissions = WritePermissions(file=0o600, directory=0o700)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "store"
            _write_file_store(root, Path(tmpdir) / "source.wav")
            view = (Role.DEFAULT, Modality.AUDIO, AudioView.FILE)
            shard = view_shard_path(root, view, "000000.tar")
            shard.parent.chmod(0o710)
            shard.chmod(0o600)

            previous_umask = os.umask(0o027)
            try:
                rebuilt = rebuild_store_payload_indexes(
                    root,
                    permissions=permissions,
                    cache_permissions=cache_permissions,
                )
            finally:
                os.umask(previous_umask)

            self.assertTrue(rebuilt)
            self.assertTrue(
                all(stat.S_IMODE(path.stat().st_mode) == 0o640 for path in rebuilt)
            )
            self.assertEqual(stat.S_IMODE(shard.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(shard.parent.stat().st_mode), 0o710)
            # Validation is opt-in on the reader; exercise it explicitly here
            # before checking the requested cache permissions.
            with read_store_dataset(
                root, preload=True, cache_permissions=cache_permissions
            ):
                pass
            cache = Path(os.environ["ANYDATASET_HOME"]) / "cache"
            self.assertFalse((cache / "store-file-leases").exists())
            _assert_tree_modes(self, cache, cache_permissions, umask=0o027)

    def test_rebuild_store_payload_indexes_rejects_invalid_permissions_before_io(self):
        with self.assertRaisesRegex(TypeError, "permissions must be"):
            rebuild_store_payload_indexes(
                "missing",
                permissions=object(),  # type: ignore[arg-type]
            )
        with self.assertRaisesRegex(TypeError, "permissions must be"):
            rebuild_store_payload_indexes(
                "missing",
                cache_permissions=object(),  # type: ignore[arg-type]
            )

    def test_reindex_payloads_command_reports_rebuilt_index_count(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "store"
            _write_store(root)
            output = io.StringIO()

            with redirect_stdout(output):
                status = maintenance_main(["reindex-payloads", str(root)])

            self.assertEqual(status, 0)
            self.assertEqual(output.getvalue().strip(), "2")

    def test_maintenance_commands_parse_octal_permissions(self):
        migrate_permissions = WritePermissions(file=0o640, directory=0o2750)
        migrate_cache_permissions = WritePermissions(file=0o600, directory=0o700)
        with (
            mock.patch(
                "anydataset.store.maintenance.migrate_store",
                return_value=Path("output"),
            ) as migrate,
            redirect_stdout(io.StringIO()),
        ):
            status = maintenance_main(
                [
                    "migrate",
                    "source",
                    "output",
                    "--file-mode",
                    "640",
                    "--directory-mode",
                    "0o2750",
                    "--cache-file-mode",
                    "600",
                    "--cache-directory-mode",
                    "700",
                ]
            )
        self.assertEqual(status, 0)
        migrate.assert_called_once_with(
            "source",
            "output",
            permissions=migrate_permissions,
            cache_permissions=migrate_cache_permissions,
        )

        reindex_permissions = WritePermissions(file=0o600, directory=0o700)
        with (
            mock.patch(
                "anydataset.store.maintenance.rebuild_store_payload_indexes",
                return_value=(),
            ) as reindex,
            redirect_stdout(io.StringIO()),
        ):
            status = maintenance_main(
                [
                    "reindex-payloads",
                    "store",
                    "--file-mode",
                    "600",
                    "--directory-mode",
                    "700",
                ]
            )
        self.assertEqual(status, 0)
        reindex.assert_called_once_with(
            "store",
            permissions=reindex_permissions,
            cache_permissions=None,
        )

        cache_permissions = WritePermissions(file=0o640, directory=0o750)
        with (
            mock.patch(
                "anydataset.store.maintenance.rebuild_store_payload_indexes",
                return_value=(),
            ) as reindex,
            redirect_stdout(io.StringIO()),
        ):
            status = maintenance_main(
                [
                    "reindex-payloads",
                    "store",
                    "--cache-file-mode",
                    "640",
                    "--cache-directory-mode",
                    "750",
                ]
            )
        self.assertEqual(status, 0)
        reindex.assert_called_once_with(
            "store",
            permissions=None,
            cache_permissions=cache_permissions,
        )

        cleanup_permissions = WritePermissions(file=0o660, directory=0o770)
        with (
            mock.patch(
                "anydataset.store.maintenance.cleanup_store_files",
                return_value=False,
            ) as cleanup,
            redirect_stdout(io.StringIO()),
        ):
            status = maintenance_main(
                [
                    "cleanup-files",
                    "store",
                    "--cache-file-mode",
                    "660",
                    "--cache-directory-mode",
                    "770",
                ]
            )
        self.assertEqual(status, 0)
        cleanup.assert_called_once_with(
            "store",
            cache_permissions=cleanup_permissions,
        )

        pack_permissions = WritePermissions(file=0o640, directory=0o750)
        pack_cache_permissions = WritePermissions(file=0o600, directory=0o700)
        with (
            mock.patch(
                "anydataset.store.maintenance.pack_materialization_segments",
                return_value=Path("packed"),
            ) as pack,
            redirect_stdout(io.StringIO()),
        ):
            status = maintenance_main(
                [
                    "pack-materialization",
                    "segments",
                    "source",
                    "output",
                    "--group-size",
                    "4",
                    "--target-segment-samples",
                    "2048",
                    "--payload-mode",
                    "reuse",
                    "--cleanup-source",
                    "--file-mode",
                    "640",
                    "--directory-mode",
                    "750",
                    "--cache-file-mode",
                    "600",
                    "--cache-directory-mode",
                    "700",
                ]
            )
        self.assertEqual(status, 0)
        pack.assert_called_once_with(
            "source",
            "output",
            group_size=4,
            target_segment_samples=2048,
            max_shard_samples=None,
            max_shard_bytes=None,
            payload_mode="reuse",
            permissions=pack_permissions,
            cache_permissions=pack_cache_permissions,
            cleanup_source=True,
        )

    def test_maintenance_commands_require_valid_permission_pairs(self):
        cases = (
            (
                ["migrate", "source", "output", "--file-mode", "640"],
                "must be provided together",
            ),
            (
                ["reindex-payloads", "store", "--directory-mode", "750"],
                "must be provided together",
            ),
            (
                ["cleanup-files", "store", "--cache-file-mode", "640"],
                "must be provided together",
            ),
            (
                ["migrate", "source", "output", "--cache-file-mode", "640"],
                "must be provided together",
            ),
            (
                [
                    "migrate",
                    "source",
                    "output",
                    "--file-mode",
                    "888",
                    "--directory-mode",
                    "750",
                ],
                "must be an octal integer",
            ),
            (
                [
                    "reindex-payloads",
                    "store",
                    "--file-mode",
                    "1000",
                    "--directory-mode",
                    "750",
                ],
                "must be between 0 and 0o777",
            ),
            (
                [
                    "reindex-payloads",
                    "store",
                    "--file-mode",
                    "640",
                    "--directory-mode",
                    "10000",
                ],
                "must be between 0 and 0o7777",
            ),
            (
                [
                    "reindex-payloads",
                    "store",
                    "--file-mode",
                    "400",
                    "--directory-mode",
                    "700",
                ],
                "must include owner permissions 0o600",
            ),
            (
                [
                    "cleanup-files",
                    "store",
                    "--cache-file-mode",
                    "600",
                    "--cache-directory-mode",
                    "500",
                ],
                "must include owner permissions 0o700",
            ),
        )
        for argv, message in cases:
            with (
                self.subTest(argv=argv),
                mock.patch(
                    "sys.stderr",
                    new_callable=io.StringIO,
                ) as stderr,
                self.assertRaises(SystemExit) as raised,
            ):
                maintenance_main(argv)
            self.assertEqual(raised.exception.code, 2)
            self.assertIn(message, stderr.getvalue())


class StoreFilesCleanupTest(unittest.TestCase):
    def test_lease_pickle_state_is_explicit_and_versioned(self):
        permissions = WritePermissions(file=0o640, directory=0o750)
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            mock.patch(
                "anydataset.store.payload.files.anydataset_home",
                return_value=Path(tmpdir) / "home",
            ),
        ):
            root = Path(tmpdir) / "store"
            lease = lease_store_files(root, cache_permissions=permissions)
            try:
                state = lease.__getstate__()
            finally:
                lease.close()

        self.assertEqual(
            state,
            {
                "pickle_schema_version": 2,
                "root": root.resolve(),
                "active": True,
                "cache_permissions": permissions,
            },
        )

    def test_lease_migrates_v1_and_derives_runtime_paths_from_root(self):
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            mock.patch(
                "anydataset.store.payload.files.anydataset_home",
                return_value=Path(tmpdir) / "home",
            ),
        ):
            root = (Path(tmpdir) / "store").resolve()
            restored = StoreFilesLease.__new__(StoreFilesLease)
            restored.__setstate__(
                {
                    "pickle_schema_version": 1,
                    "root": root,
                    "active": False,
                }
            )

            self.assertEqual(restored.root, root)
            self.assertEqual(restored.cache_path, files_dir(root))
            self.assertEqual(restored.lock_path, lease_path(root))
            self.assertIsNone(restored.cache_permissions)
            self.assertFalse(restored.active)

    def test_existing_lease_lock_permissions_are_not_changed(self):
        permissions = WritePermissions(file=0o640, directory=0o750)
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            mock.patch(
                "anydataset.store.payload.files.anydataset_home",
                return_value=Path(tmpdir) / "home",
            ),
        ):
            root = Path(tmpdir) / "store"
            original = lease_store_files(root)
            lock = original.lock_path
            original.close()
            lock.chmod(0o600)

            lease = lease_store_files(root, cache_permissions=permissions)
            lease.close()
            self.assertEqual(stat.S_IMODE(lock.stat().st_mode), 0o600)

            self.assertFalse(cleanup_store_files(root, cache_permissions=permissions))
            self.assertEqual(stat.S_IMODE(lock.stat().st_mode), 0o600)

    def test_lease_rejects_invalid_current_pickle_state(self):
        root = Path("store").resolve()
        cases = (
            ([], TypeError, "Invalid StoreFilesLease pickle state"),
            (
                {
                    "pickle_schema_version": 3,
                    "root": root,
                    "active": False,
                    "cache_permissions": None,
                },
                ValueError,
                "Unsupported StoreFilesLease pickle_schema_version 3",
            ),
            (
                {"pickle_schema_version": 0, "root": root, "active": False},
                ValueError,
                "Unsupported StoreFilesLease pickle_schema_version 0",
            ),
            (
                {"pickle_schema_version": True, "root": root, "active": False},
                TypeError,
                "pickle_schema_version must be an integer",
            ),
            (
                {
                    "pickle_schema_version": 2,
                    "active": False,
                    "cache_permissions": None,
                },
                ValueError,
                "missing required field 'root'",
            ),
            (
                {
                    "pickle_schema_version": 2,
                    "root": root,
                    "active": False,
                    "cache_permissions": None,
                    "extra": None,
                },
                ValueError,
                "unsupported field 'extra'",
            ),
            (
                {
                    "pickle_schema_version": 2,
                    "root": str(root),
                    "active": False,
                    "cache_permissions": None,
                },
                TypeError,
                "field 'root' must be a Path",
            ),
            (
                {
                    "pickle_schema_version": 2,
                    "root": root,
                    "active": 1,
                    "cache_permissions": None,
                },
                TypeError,
                "field 'active' must be a boolean",
            ),
        )
        for state, error, message in cases:
            with self.subTest(state=state):
                restored = StoreFilesLease.__new__(StoreFilesLease)
                with self.assertRaisesRegex(error, message):
                    restored.__setstate__(state)

    def test_lease_migrates_consistent_legacy_pickle_state(self):
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            mock.patch(
                "anydataset.store.payload.files.anydataset_home",
                return_value=Path(tmpdir) / "home",
            ),
        ):
            root = Path(tmpdir) / "store"
            original = lease_store_files(root)
            legacy = {
                "root": original.root,
                "cache_path": original.cache_path,
                "lock_path": original.lock_path,
                "active": True,
            }
            original.close()

            restored = StoreFilesLease.__new__(StoreFilesLease)
            restored.__setstate__(legacy)
            try:
                self.assertEqual(restored.root, root.resolve())
                self.assertEqual(restored.cache_path, legacy["cache_path"])
                self.assertEqual(restored.lock_path, legacy["lock_path"])
                self.assertIsNone(restored.cache_permissions)
                self.assertTrue(restored.active)
            finally:
                restored.close()

    def test_lease_rejects_invalid_legacy_pickle_state_before_acquire(self):
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            mock.patch(
                "anydataset.store.payload.files.anydataset_home",
                return_value=Path(tmpdir) / "home",
            ),
        ):
            root = Path(tmpdir) / "store"
            original = lease_store_files(root)
            legacy = {
                "root": original.root,
                "cache_path": original.cache_path,
                "lock_path": original.lock_path,
                "active": True,
            }
            original.close()

            cases = (
                (
                    {**legacy, "cache_path": Path(tmpdir) / "other-cache"},
                    ValueError,
                    "cache_path must match root",
                ),
                (
                    {**legacy, "lock_path": Path(tmpdir) / "other.lock"},
                    ValueError,
                    "lock_path must match root",
                ),
                (
                    {**legacy, "cache_path": str(legacy["cache_path"])},
                    TypeError,
                    "field 'cache_path' must be a Path",
                ),
                (
                    {**legacy, "active": 1},
                    TypeError,
                    "field 'active' must be a boolean",
                ),
                (
                    {key: value for key, value in legacy.items() if key != "lock_path"},
                    ValueError,
                    "missing required field 'lock_path'",
                ),
                (
                    {**legacy, "extra": None},
                    ValueError,
                    "unsupported field 'extra'",
                ),
            )
            for state, error, message in cases:
                with (
                    self.subTest(state=state),
                    mock.patch.object(
                        StoreFilesLease,
                        "_acquire",
                    ) as acquire,
                ):
                    restored = StoreFilesLease.__new__(StoreFilesLease)
                    with self.assertRaisesRegex(error, message):
                        restored.__setstate__(state)
                    acquire.assert_not_called()

    def test_reader_and_explicit_lease_preserve_retained_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            audio = root / "source.wav"
            audio.write_bytes(b"RIFF-data")
            store = root / "store"
            DatasetWriter(store, dataset_id="files").write(
                [
                    {
                        (Role.DEFAULT, Modality.AUDIO): AudioItem(
                            views={AudioView.FILE: audio}
                        )
                    }
                ]
            )
            dataset = read_store_dataset(store, file_mode="path")
            retained = Path(
                dataset[0][Role.DEFAULT, Modality.AUDIO].views[AudioView.FILE]
            )

            with self.assertRaises(StoreFilesInUseError):
                cleanup_store_files(store)
            self.assertEqual(retained.read_bytes(), b"RIFF-data")
            result = _cleanup_in_subprocess(store)
            self.assertEqual(result.returncode, 0, result.stderr)

            lease = lease_store_files(store)
            del dataset
            gc.collect()
            with self.assertRaises(StoreFilesInUseError):
                cleanup_store_files(store)
            self.assertEqual(retained.read_bytes(), b"RIFF-data")

            lease.close()
            self.assertTrue(cleanup_store_files(store))
            self.assertFalse(retained.exists())
            self.assertFalse(cleanup_store_files(store))

            restored_dataset = read_store_dataset(store, file_mode="path")
            restored = Path(
                restored_dataset[0][Role.DEFAULT, Modality.AUDIO].views[AudioView.FILE]
            )
            self.assertEqual(restored, retained)
            self.assertEqual(restored.read_bytes(), b"RIFF-data")

    def test_reader_lease_is_reacquired_when_unpickled(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            audio = root / "source.wav"
            audio.write_bytes(b"RIFF-data")
            store = root / "store"
            DatasetWriter(store, dataset_id="files").write(
                [
                    {
                        (Role.DEFAULT, Modality.AUDIO): AudioItem(
                            views={AudioView.FILE: audio}
                        )
                    }
                ]
            )
            dataset = read_store_dataset(store, file_mode="path")

            restored = pickle.loads(pickle.dumps(dataset))
            del dataset
            gc.collect()

            with self.assertRaises(StoreFilesInUseError):
                cleanup_store_files(store)

            del restored
            gc.collect()
            self.assertFalse(cleanup_store_files(store))

    @unittest.skipUnless(
        "fork" in multiprocessing.get_all_start_methods(), "requires fork"
    )
    def test_fork_child_close_does_not_release_parent_reader_lease(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            store = root / "store"
            _write_file_store(store, root / "source.wav")
            dataset = read_store_dataset(store, file_mode="path")
            context = multiprocessing.get_context("fork")
            closed = context.Event()
            process = context.Process(
                target=_close_store_files_lease,
                args=(dataset, closed),
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                process.start()
            self.assertTrue(closed.wait(timeout=5))
            process.join(timeout=5)
            self.assertEqual(process.exitcode, 0)

            result = _cleanup_in_subprocess(store)
            self.assertEqual(result.returncode, 0, result.stderr)

            del dataset
            gc.collect()
            self.assertFalse(cleanup_store_files(store))

    @unittest.skipUnless(
        "fork" in multiprocessing.get_all_start_methods(), "requires fork"
    )
    def test_fork_parent_close_does_not_release_child_reader_lease(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            store = root / "store"
            _write_file_store(store, root / "source.wav")
            dataset = read_store_dataset(store, file_mode="path")
            context = multiprocessing.get_context("fork")
            ready = context.Event()
            release = context.Event()
            process = context.Process(
                target=_use_store_files_after_release,
                args=(dataset, ready, release),
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                process.start()
            self.assertTrue(ready.wait(timeout=5))

            del dataset
            gc.collect()
            result = _cleanup_in_subprocess(store)
            self.assertEqual(result.returncode, 0, result.stderr)

            release.set()
            process.join(timeout=5)
            self.assertEqual(process.exitcode, 0)
            self.assertTrue(cleanup_store_files(store))


def _write_v1_store(path: Path) -> None:
    _write_store(path)
    manifest = read_json(path / "dataset.json")
    del manifest["schema_version"]
    del manifest["provenance"]
    write_json(path / "dataset.json", manifest)
    for view in (
        (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM),
        (Role.DEFAULT, Modality.TEXT, TextView.TEXT),
    ):
        _rewrite_view_manifest_as_v1(path, view)


def _write_store(path: Path) -> None:
    DatasetWriter(path, dataset_id="migration", split="train").write(
        [
            {
                (Role.DEFAULT, Modality.AUDIO): AudioItem(
                    views={AudioView.WAVEFORM: (torch.tensor([[1.0]]), 16_000)}
                ),
                (Role.DEFAULT, Modality.TEXT): TextItem(views={TextView.TEXT: "first"}),
            },
            {
                (Role.DEFAULT, Modality.AUDIO): AudioItem(
                    views={AudioView.WAVEFORM: (torch.tensor([[2.0]]), 16_000)}
                ),
                (Role.DEFAULT, Modality.TEXT): TextItem(
                    views={TextView.TEXT: "second"}
                ),
            },
        ]
    )


def _write_file_store(store: Path, audio: Path) -> None:
    audio.write_bytes(b"RIFF-data")
    DatasetWriter(store, dataset_id="files").write(
        [{(Role.DEFAULT, Modality.AUDIO): AudioItem(views={AudioView.FILE: audio})}]
    )


def _close_store_files_lease(dataset, closed) -> None:
    dataset._file_lease.close()
    closed.set()


def _use_store_files_after_release(dataset, ready, release) -> None:
    ready.set()
    if not release.wait(timeout=5):
        raise TimeoutError("store files lease was not released")
    path = Path(dataset[0][Role.DEFAULT, Modality.AUDIO].views[AudioView.FILE])
    if path.read_bytes() != b"RIFF-data":
        raise AssertionError("forked Store reader returned the wrong payload")


def _rewrite_view_manifest_as_v1(root: Path, view) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = view_manifest_parquet_path(root, view)
    table = pq.read_table(path)
    sample_ids = dict(read_sample_manifest_index(root))
    indexes = table["sample_index"].to_pylist()
    columns = {
        "modality": table["modality"],
        "role": table["role"],
        "view": table["view"],
        "sample_id": pa.array([sample_ids[index] for index in indexes]),
        "shard": table["shard"],
        "key": table["key"],
    }
    schema = pa.schema(
        [
            ("modality", pa.string()),
            ("role", pa.string()),
            ("view", pa.string()),
            ("sample_id", pa.string()),
            ("shard", pa.string()),
            ("key", pa.string()),
        ]
    )
    pq.write_table(pa.Table.from_pydict(columns, schema=schema), path)


def _replace_first_sample_id(root: Path, view, sample_id: str) -> None:
    _replace_first_view_value(root, view, "sample_id", sample_id)


def _replace_first_view_value(
    root: Path,
    view,
    column_name: str,
    value: str,
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = view_manifest_parquet_path(root, view)
    table = pq.read_table(path)
    column = table.schema.get_field_index(column_name)
    values = table[column_name].to_pylist()
    values[0] = value
    pq.write_table(
        table.set_column(column, column_name, pa.array(values)),
        path,
    )


def _cleanup_in_subprocess(store: Path) -> subprocess.CompletedProcess[str]:
    source = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        value for value in (source, env.get("PYTHONPATH", "")) if value
    )
    code = """
import sys
from anydataset.store.payload.files import StoreFilesInUseError, cleanup_store_files

try:
    cleanup_store_files(sys.argv[1])
except StoreFilesInUseError:
    raise SystemExit(0)
raise SystemExit(1)
"""
    return subprocess.run(
        [sys.executable, "-c", code, str(store)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )


def _add_tar_member(archive: tarfile.TarFile, name: str) -> None:
    data = b"payload"
    info = tarfile.TarInfo(name)
    info.size = len(data)
    archive.addfile(info, BytesIO(data))


def _assert_tree_modes(
    test: unittest.TestCase,
    root: Path,
    permissions: WritePermissions,
    *,
    umask: int,
) -> None:
    test.assertTrue(root.is_dir())
    for path in (root, *root.rglob("*")):
        requested = permissions.directory if path.is_dir() else permissions.file
        expected = requested & ~umask
        test.assertEqual(stat.S_IMODE(path.stat().st_mode), expected, str(path))


if __name__ == "__main__":
    unittest.main()
