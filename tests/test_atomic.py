from __future__ import annotations

import errno
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from anydataset._io.atomic import cleanup_dir, replace_dir
from anydataset._io.files import atomic_write_bytes


class AtomicDirectoryTest(unittest.TestCase):
    def test_cleanup_dir_retries_transient_shared_filesystem_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "target"
            target.mkdir()
            (target / "value.txt").write_text("value", encoding="utf-8")
            real_rmtree = shutil.rmtree
            calls = 0

            def transient_rmtree(path: Path) -> None:
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise OSError(errno.ENOTEMPTY, "directory not empty")
                real_rmtree(path)

            with (
                mock.patch(
                    "anydataset._io.atomic.shutil.rmtree",
                    side_effect=transient_rmtree,
                ),
                mock.patch("anydataset._io.atomic.time.sleep") as sleep,
            ):
                cleanup_dir(target)

            self.assertEqual(calls, 2)
            sleep.assert_called_once()
            self.assertFalse(target.exists())

    def test_replace_dir_keeps_empty_target_until_atomic_replace(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target"
            target.mkdir()
            real_replace = os.replace

            def checked_replace(src: str | Path, dst: str | Path) -> None:
                self.assertTrue(Path(dst).exists())
                real_replace(src, dst)

            def write(path: Path) -> None:
                (path / "value.txt").write_text("new", encoding="utf-8")

            with mock.patch(
                "anydataset._io.atomic.os.replace",
                side_effect=checked_replace,
            ) as replace:
                replaced = replace_dir(target, write)

            self.assertEqual(replaced, target)
            self.assertEqual(
                (target / "value.txt").read_text(encoding="utf-8"),
                "new",
            )
            self.assertEqual(replace.call_count, 1)

    def test_replace_dir_preserves_empty_target_when_replace_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target"
            target.mkdir()

            def write(path: Path) -> None:
                (path / "value.txt").write_text("new", encoding="utf-8")

            with mock.patch(
                "anydataset._io.atomic.os.replace",
                side_effect=OSError("replace failed"),
            ):
                with self.assertRaisesRegex(OSError, "replace failed"):
                    replace_dir(target, write)

            self.assertTrue(target.is_dir())
            self.assertEqual(tuple(target.iterdir()), ())
            self.assertEqual({path.name for path in root.iterdir()}, {"target"})


class AtomicFileTest(unittest.TestCase):
    def test_atomic_write_bytes_applies_requested_file_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "metadata.json"

            atomic_write_bytes(target, b"{}\n", file_mode=0o644)

            self.assertEqual(os.stat(target).st_mode & 0o7777, 0o644)

    def test_atomic_write_bytes_rejects_invalid_file_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "metadata.json"

            with self.assertRaises(ValueError):
                atomic_write_bytes(target, b"{}\n", file_mode=0o10000)


if __name__ == "__main__":
    unittest.main()
