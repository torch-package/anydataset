from __future__ import annotations

import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from anydataset._io.files import atomic_write_bytes
from anydataset._io.permissions import (
    create_file,
    make_directory,
    use_permissions,
)
from anydataset._translation.catalog import CatalogStore
from anydataset.permissions import WritePermissions
from anydataset.store.materialize.segments import SegmentCatalog, write_catalog
from anydataset.store.manifest.io import read_view_manifest
from anydataset.store.part.commit import commit_store_parts
from anydataset.store.part.writer import DatasetPartWriter
from anydataset.store.paths import view_shard_index_path, view_shard_path
from anydataset.types import AudioItem, AudioView, Modality, Role


class WritePermissionsIOTest(unittest.TestCase):
    def test_materialized_catalog_explicit_permissions_follow_umask(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "materialized"
            permissions = WritePermissions(file=0o664, directory=0o775)
            umask = 0o027
            previous_umask = os.umask(umask)
            try:
                write_catalog(
                    root,
                    SegmentCatalog("toy", None, {}),
                    permissions=permissions,
                )
            finally:
                os.umask(previous_umask)

            self.assertEqual(_mode(root), permissions.directory & ~umask)
            self.assertEqual(
                _mode(root / "catalog.json"),
                permissions.file & ~umask,
            )

    def test_translation_catalog_explicit_permissions_follow_umask(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            translation = Path(tmpdir) / "translation"
            permissions = WritePermissions(file=0o640, directory=0o750)
            umask = 0o027
            try:
                previous_umask = os.umask(umask)
                CatalogStore(translation, "toy", permissions).add_source("source")
            finally:
                os.umask(previous_umask)

            self.assertEqual(_mode(translation), permissions.directory & ~umask)
            self.assertEqual(
                _mode(translation / ".sources.lock"),
                permissions.file & ~umask,
            )
            self.assertEqual(
                _mode(translation / "sources.json"),
                permissions.file & ~umask,
            )

    def test_catalog_without_permissions_still_follows_umask(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "materialized"
            translation = Path(tmpdir) / "translation"
            previous_umask = os.umask(0o002)
            try:
                write_catalog(root, SegmentCatalog("toy", None, {}))
                CatalogStore(translation, "toy").add_source("source")
            finally:
                os.umask(previous_umask)

            self.assertEqual(_mode(root), 0o775)
            self.assertEqual(_mode(root / "catalog.json"), 0o664)
            self.assertEqual(_mode(translation), 0o775)
            self.assertEqual(_mode(translation / ".sources.lock"), 0o664)
            self.assertEqual(_mode(translation / "sources.json"), 0o664)

    def test_creation_modes_are_filtered_by_umask_without_chmod(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            permissions = WritePermissions(file=0o664, directory=0o775)
            directory = root / "directory"
            value = root / "value"
            previous_umask = os.umask(0o027)
            try:
                with (
                    use_permissions(permissions),
                    mock.patch(
                        "anydataset._io.permissions.os.chmod",
                        side_effect=AssertionError("creation called chmod"),
                    ),
                    mock.patch(
                        "anydataset._io.permissions.os.fchmod",
                        side_effect=AssertionError("creation called fchmod"),
                    ),
                ):
                    make_directory(directory)
                    create_file(value, "value")
            finally:
                os.umask(previous_umask)

            self.assertEqual(_mode(directory), 0o750)
            self.assertEqual(_mode(value), 0o640)

    def test_restrictive_umask_is_not_overridden(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            directory = root / "directory"
            value = root / "value"
            permissions = WritePermissions(file=0o600, directory=0o700)
            previous_umask = os.umask(0o777)
            try:
                with use_permissions(permissions):
                    make_directory(directory)
                    create_file(value)
            finally:
                os.umask(previous_umask)

            self.assertEqual(_mode(directory), 0o000)
            self.assertEqual(_mode(value), 0o000)
            directory.chmod(0o700)
            value.chmod(0o600)

    def test_atomic_replacement_uses_requested_mode_filtered_by_umask(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "value"
            target.write_bytes(b"old")
            original_inode = target.stat().st_ino
            previous_umask = os.umask(0o027)
            try:
                with use_permissions(WritePermissions(file=0o664, directory=0o775)):
                    atomic_write_bytes(target, b"new")
            finally:
                os.umask(previous_umask)

            self.assertEqual(target.read_bytes(), b"new")
            self.assertNotEqual(target.stat().st_ino, original_inode)
            self.assertEqual(_mode(target), 0o640)

    def test_commit_permissions_copy_payloads_without_changing_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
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
                        {
                            (Role.DEFAULT, Modality.AUDIO): AudioItem(
                                views={
                                    AudioView.WAVEFORM: (
                                        torch.tensor([[1.0]]),
                                        4,
                                    )
                                }
                            )
                        },
                    )
                ]
            )
            entry = next(read_view_manifest(part, view))
            source_shard = view_shard_path(part, view, entry.shard)
            source_index = view_shard_index_path(part, view, entry.shard)
            source_shard.chmod(0o600)
            source_index.chmod(0o640)
            source_modes = {
                source_shard: _mode(source_shard),
                source_index: _mode(source_index),
            }

            output = root / "output"
            permissions = WritePermissions(file=0o664, directory=0o775)
            previous_umask = os.umask(0o027)
            try:
                with (
                    use_permissions(permissions),
                    mock.patch(
                        "anydataset.store.part.commit.os.link",
                        side_effect=AssertionError(
                            "explicit permissions used hardlink"
                        ),
                    ),
                ):
                    commit_store_parts(output, parts, dataset_id="toy-audio")
            finally:
                os.umask(previous_umask)

            output_entry = next(read_view_manifest(output, view))
            target_shard = view_shard_path(output, view, output_entry.shard)
            target_index = view_shard_index_path(output, view, output_entry.shard)
            self.assertNotEqual(source_shard.stat().st_ino, target_shard.stat().st_ino)
            self.assertNotEqual(source_index.stat().st_ino, target_index.stat().st_ino)
            self.assertEqual(
                {path: _mode(path) for path in source_modes},
                source_modes,
            )
            for path in output.rglob("*"):
                requested = permissions.directory if path.is_dir() else permissions.file
                expected = requested & ~0o027
                self.assertEqual(_mode(path), expected, path)
            self.assertEqual(_mode(output), permissions.directory & ~0o027)


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


if __name__ == "__main__":
    unittest.main()


def test_mmap_metadata_creation_respects_permissions_and_umask(tmp_path):
    from anydataset.dataset.metadata import Field
    from anydataset.store import DatasetWriter
    from anydataset.types import TextItem, TextView

    key = (Role.DEFAULT, Modality.TEXT, TextView.TEXT, "num_chars")
    permissions = WritePermissions(file=0o664, directory=0o775)
    previous_umask = os.umask(0o027)
    try:
        root = DatasetWriter(tmp_path / "store", permissions=permissions).write(
            [{(Role.DEFAULT, Modality.TEXT): TextItem(views={TextView.TEXT: "abc"})}],
            metadata_fields=(Field(key),),
            metadata_fn=lambda sample: {key: 3},
        )
    finally:
        os.umask(previous_umask)
    for path in (root / "metadata").rglob("*"):
        assert _mode(path) == (0o750 if path.is_dir() else 0o640)
