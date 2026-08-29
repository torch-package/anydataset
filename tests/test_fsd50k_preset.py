from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

from anydataset.presets.fsd50k import FSD50K


class FSD50KPresetTest(unittest.TestCase):
    def test_cold_file_dataset_reads_fail_before_hub_listing(self):
        from anydataset.dataset.source import hf_files as module

        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = module._HuggingFaceFilesDataset(
                repo_id="org/audio",
                revision="main",
                repo_type="dataset",
                path_prefix="clips/dev",
                suffixes=(".wav",),
                cache_path=Path(tmpdir) / "anydataset",
            )
            with mock.patch.object(module, "_list_files") as list_files:
                with self.assertRaisesRegex(RuntimeError, r"prepare\(\) first"):
                    _ = dataset.files
                with self.assertRaisesRegex(RuntimeError, r"prepare\(\) first"):
                    _ = len(dataset)
                with self.assertRaisesRegex(RuntimeError, r"prepare\(\) first"):
                    _ = dataset[0]
                with self.assertRaisesRegex(RuntimeError, r"prepare\(\) first"):
                    list(dataset.iter_shard(1, 0))

            list_files.assert_not_called()

    def test_prepared_file_dataset_reads_remain_available(self):
        from anydataset.dataset.source import hf_files as module

        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = module._HuggingFaceFilesDataset(
                repo_id="org/audio",
                revision="main",
                repo_type="dataset",
                path_prefix="clips/dev",
                suffixes=(".wav",),
                cache_path=Path(tmpdir) / "anydataset",
            )
            with mock.patch.object(
                module,
                "_list_files",
                return_value=["clips/dev/example.wav"],
            ) as list_files:
                dataset.prepare()

            self.assertEqual(dataset.files, ("clips/dev/example.wav",))
            self.assertEqual(len(dataset), 1)
            with mock.patch.object(
                module,
                "_download_file",
                return_value="/tmp/example.wav",
            ) as download:
                self.assertEqual(dataset[0]["path"], "clips/dev/example.wav")
                self.assertEqual(
                    list(dataset.iter_shard(1, 0)),
                    [
                        (
                            0,
                            {
                                "repo_id": "org/audio",
                                "revision": "main",
                                "repo_type": "dataset",
                                "path": "clips/dev/example.wav",
                                "local_path": "/tmp/example.wav",
                            },
                        )
                    ],
                )

            self.assertEqual(download.call_count, 2)

            list_files.assert_called_once_with(
                "org/audio",
                "clips/dev",
                "main",
                "dataset",
            )

    def test_download_uses_hf_home_for_hub_files(self):
        from anydataset.dataset.source.hf_files import (
            _HuggingFaceFilesDataset,
            _download_file,
        )

        calls = []
        fake_hub = types.ModuleType("huggingface_hub")

        def hf_hub_download(**kwargs):
            calls.append(kwargs)
            return "/tmp/example.wav"

        fake_hub.hf_hub_download = hf_hub_download
        with tempfile.TemporaryDirectory() as tmpdir:
            hf_home = os.path.join(tmpdir, "hf_home")
            dataset = _HuggingFaceFilesDataset(
                repo_id="org/audio",
                revision="main",
                repo_type="dataset",
                path_prefix="clips/dev",
                suffixes=(".wav",),
                cache_path=Path(tmpdir) / "anydataset",
            )
            with (
                mock.patch.dict(
                    "os.environ",
                    {"HF_HOME": hf_home},
                    clear=True,
                ),
                mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}),
            ):
                _download_file(dataset, "clips/dev/example.wav")

        self.assertEqual(calls[0]["cache_dir"], os.path.join(hf_home, "hub"))

    def test_revision_is_part_of_listing_and_cache_identity(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = FSD50K(revision="refs/convert/parquet")

            with (
                mock.patch.dict("os.environ", {"ANYDATASET_HOME": tmpdir}),
                mock.patch(
                    "anydataset.dataset.source.hf_files._list_files",
                    return_value=["clips/dev/example.wav"],
                ) as list_files,
            ):
                state = dataset.prepare()

        self.assertEqual(dataset.spec.version, "refs/convert/parquet")
        self.assertEqual(state.revision, "refs/convert/parquet")
        list_files.assert_called_once_with(
            "Fhrozen/FSD50k",
            "clips/dev",
            "refs/convert/parquet",
            "dataset",
        )

    def test_rejects_unknown_load_options(self):
        with self.assertRaisesRegex(TypeError, "Unexpected FSD50K load option"):
            FSD50K(streaming=True)

    def test_rejects_empty_revision(self):
        with self.assertRaisesRegex(ValueError, "revision"):
            FSD50K(revision="")

    def test_rejects_invalid_split_at_construction(self):
        with self.assertRaisesRegex(ValueError, "split"):
            FSD50K(split="train")

    def test_rejects_invalid_cached_file_manifest(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = FSD50K()
            with mock.patch.dict("os.environ", {"ANYDATASET_HOME": tmpdir}):
                cache = dataset.cache_manager.prepare(dataset.spec)
                (cache.cache_path / "files.json").write_text(
                    (
                        '{"schema_version": 1, "listed_complete": true, '
                        '"path_prefix": "clips/dev", "suffixes": [".wav"], '
                        '"files": []}\n'
                    ),
                    encoding="utf-8",
                )

                with self.assertRaisesRegex(ValueError, "non-empty list"):
                    dataset.prepare()

    def test_rejects_legacy_list_manifest_and_rebuilds(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = FSD50K()
            with (
                mock.patch.dict("os.environ", {"ANYDATASET_HOME": tmpdir}),
                mock.patch(
                    "anydataset.dataset.source.hf_files._list_files",
                    return_value=["clips/dev/example.wav"],
                ) as list_files,
            ):
                cache = dataset.cache_manager.prepare(dataset.spec)
                (cache.cache_path / "files.json").write_text(
                    '["clips/dev/example.wav"]\n',
                    encoding="utf-8",
                )
                state = dataset.prepare()

            self.assertEqual(state.files, ("clips/dev/example.wav",))
            list_files.assert_called_once()

    def test_rejects_full_hub_page_without_next_link(self):
        from anydataset.dataset.source import hf_files as module

        rows = [
            {"type": "file", "path": f"clips/dev/{index:04d}.wav"}
            for index in range(module._HUB_PAGE_LIMIT)
        ]
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = json.dumps(rows).encode("utf-8")
        response.headers = {}

        with mock.patch(
            "anydataset.dataset.source.hf_files.urlopen", return_value=response
        ):
            with self.assertRaisesRegex(RuntimeError, "full page without next Link"):
                module._list_files("Fhrozen/FSD50k", "clips/dev", "main", "dataset")

    def test_rejects_malformed_hub_next_link(self):
        from anydataset.dataset.source import hf_files as module

        with self.assertRaisesRegex(ValueError, "Link header next URL is malformed"):
            module._next_link_url('rel="next"', "https://huggingface.co")

    def test_rejects_hub_file_entry_without_string_path(self):
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = b'[{"type": "file", "path": 1}]'
        response.headers = {}

        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = FSD50K()
            with (
                mock.patch.dict("os.environ", {"ANYDATASET_HOME": tmpdir}),
                mock.patch(
                    "anydataset.dataset.source.hf_files.urlopen",
                    return_value=response,
                ),
            ):
                with self.assertRaisesRegex(ValueError, "must contain a path"):
                    dataset.prepare()

    def test_concurrent_prepare_lists_files_once(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            first = FSD50K()
            second = FSD50K()
            entered = threading.Event()
            release = threading.Event()
            repeated = threading.Event()
            calls = 0
            calls_lock = threading.Lock()
            errors = []

            def list_files(_repo_id, _prefix, _revision, _repo_type):
                nonlocal calls
                with calls_lock:
                    calls += 1
                    current = calls
                if current == 1:
                    entered.set()
                    release.wait(timeout=2)
                else:
                    repeated.set()
                return ["clips/dev/example.wav"]

            def prepare(dataset):
                try:
                    dataset.prepare()
                except Exception as exc:
                    errors.append(exc)

            with (
                mock.patch.dict("os.environ", {"ANYDATASET_HOME": tmpdir}),
                mock.patch(
                    "anydataset.dataset.source.hf_files._list_files",
                    side_effect=list_files,
                ),
            ):
                first_thread = threading.Thread(target=prepare, args=(first,))
                second_thread = threading.Thread(target=prepare, args=(second,))
                first_thread.start()
                self.assertTrue(entered.wait(timeout=1))
                second_thread.start()
                self.assertFalse(repeated.wait(timeout=0.1))
                release.set()
                first_thread.join(timeout=2)
                second_thread.join(timeout=2)

            self.assertFalse(first_thread.is_alive())
            self.assertFalse(second_thread.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(calls, 1)

    def test_fsd50k_is_not_public_source_export(self):
        import anydataset.dataset.source as source

        self.assertFalse(hasattr(source, "FSD50KSource"))
        self.assertFalse(hasattr(source, "FSD50KDataset"))
        self.assertNotIn("FSD50KSource", source.__all__)
        self.assertNotIn("FSD50KDataset", source.__all__)


if __name__ == "__main__":
    unittest.main()
