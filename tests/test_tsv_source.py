from pathlib import Path
import json
import os
import stat
import tempfile
import unittest
from unittest import mock

import anydataset.dataset.source._tabular_parquet as tabular_parquet

from anydataset import (
    AnyDataset,
    Spec,
    resolve_spec,
)
from anydataset.dataset.source.registry import source_exists
from anydataset.dataset.source.tsv import _TsvDataset
from anydataset.permissions import WritePermissions


class TsvSourceTest(unittest.TestCase):
    def test_cold_private_reader_requires_prepare(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = _TsvDataset(Path(tmpdir) / "train.tsv")

            with self.assertRaisesRegex(RuntimeError, r"prepare\(\) first"):
                len(dataset)
            with self.assertRaisesRegex(RuntimeError, r"prepare\(\) first"):
                dataset[0]
            with self.assertRaisesRegex(RuntimeError, r"prepare\(\) first"):
                list(dataset.iter_index_groups())
            with self.assertRaisesRegex(RuntimeError, r"prepare\(\) first"):
                list(dataset.iter_shard(1, 0))

    def test_registered_as_builtin_source(self):
        self.assertTrue(source_exists("tsv"))

    def test_resolves_registered_source_shorthand(self):
        spec = resolve_spec("tsv:///tmp/data:train")

        self.assertEqual(
            (spec.source, spec.path, spec.split),
            (
                "tsv",
                "/tmp/data",
                "train",
            ),
        )

    def test_reads_split_tsv(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "train.tsv").write_text(
                "path\tsentence\na.mp3\thello\nb.mp3\ttea\n",
                encoding="utf-8",
            )

            dataset = AnyDataset(
                Spec(source="tsv", path=tmpdir, split="train"),
                parse_fn=lambda row: row["sentence"],
            )

            self.assertEqual(len(dataset), 2)
            self.assertEqual(dataset[0], "hello")
            self.assertEqual(dataset[1], "tea")
            self.assertEqual(list(dataset), ["hello", "tea"])

    def test_reads_quoted_newlines_in_tsv_values(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "train.tsv").write_text(
                'path\tsentence\na.mp3\t"hello\nworld"\n',
                encoding="utf-8",
            )

            dataset = AnyDataset(
                Spec(source="tsv", path=tmpdir, split="train"),
                parse_fn=lambda row: row["sentence"],
            )

            self.assertEqual(list(dataset), ["hello\nworld"])

    def test_rejects_unknown_load_options(self):
        dataset = AnyDataset(
            Spec(
                source="tsv",
                path="unused",
                load_options={"unknown": True},
            )
        )

        with self.assertRaisesRegex(TypeError, "Unexpected TSV load option: unknown"):
            dataset.prepare()

    def test_rejects_non_string_encoding(self):
        dataset = AnyDataset(
            Spec(
                source="tsv",
                path="unused",
                load_options={"encoding": None},
            )
        )

        with self.assertRaisesRegex(TypeError, "TSV encoding must be a string"):
            dataset.prepare()

    def test_rejects_split_for_file_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "train.tsv"
            path.write_text("sentence\nhello\n", encoding="utf-8")
            dataset = AnyDataset(Spec(source="tsv", path=str(path), split="train"))

            with self.assertRaisesRegex(ValueError, "only supported for directory"):
                dataset.prepare()

    def test_rejects_unsafe_split(self):
        for split in ("../train", "nested/train", ".."):
            with self.subTest(split=split), tempfile.TemporaryDirectory() as tmpdir:
                dataset = AnyDataset(Spec(source="tsv", path=tmpdir, split=split))

                with self.assertRaisesRegex(ValueError, "TSV split"):
                    dataset.prepare()

    def test_rejects_unsafe_subdirs(self):
        for subdir in ("../en", "nested/en", ".."):
            with self.subTest(subdir=subdir), tempfile.TemporaryDirectory() as tmpdir:
                dataset = AnyDataset(
                    Spec(
                        source="tsv",
                        path=tmpdir,
                        split="train",
                        load_options={"subdirs": (subdir,)},
                    )
                )

                with self.assertRaisesRegex(ValueError, "TSV subdir"):
                    dataset.prepare()

    def test_reads_split_tsv_subdirs_in_order(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            en = root / "en"
            zh = root / "zh-CN"
            en.mkdir()
            zh.mkdir()
            en.joinpath("train.tsv").write_text(
                "path\tsentence\nen.mp3\thello\n",
                encoding="utf-8",
            )
            zh.joinpath("train.tsv").write_text(
                "path\tsentence\nzh.mp3\tni hao\n",
                encoding="utf-8",
            )

            dataset = AnyDataset(
                Spec(
                    source="tsv",
                    path=tmpdir,
                    split="train",
                    load_options={
                        "subdirs": ("en", "zh-CN"),
                        "root_field": "root",
                        "prepare_workers": 0,
                    },
                ),
                parse_fn=lambda row: (row["sentence"], row["root"]),
            )

            self.assertEqual(
                list(dataset),
                [
                    ("hello", str(en)),
                    ("ni hao", str(zh)),
                ],
            )
            self.assertEqual(dataset[1], ("ni hao", str(zh)))

    def test_iter_shard_uses_native_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "train.tsv").write_text(
                "path\tsentence\na.mp3\tzero\nb.mp3\tone\nc.mp3\ttwo\n",
                encoding="utf-8",
            )

            dataset = AnyDataset(
                Spec(source="tsv", path=tmpdir, split="train"),
                parse_fn=lambda row: row["sentence"],
            )
            prepared = dataset.dataset

            self.assertEqual(
                [(index, row["sentence"]) for index, row in prepared.iter_shard(2, 1)],
                [(1, "one")],
            )
            self.assertEqual(list(dataset.iter_shard(2, 1)), [(1, "one")])

    def test_reuses_prepared_parquet_cache(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data = root / "data"
            home = root / "home"
            data.mkdir()
            home.mkdir()
            (data / "train.tsv").write_text(
                "sentence\nhello\ntea\n",
                encoding="utf-8",
            )
            spec = Spec(source="tsv", path=str(data), split="train")
            with mock.patch.dict(os.environ, {"ANYDATASET_HOME": str(home)}):
                first = AnyDataset(spec, parse_fn=lambda row: row["sentence"])
                self.assertEqual(list(first), ["hello", "tea"])
                manifests = list(first.cache_manager.root.rglob("tsv_parquet.json"))
                self.assertEqual(len(manifests), 1)
                manifest = manifests[0]
                data = json.loads(manifest.read_text(encoding="utf-8"))
                for record in data["files"]:
                    record["device"] = -1
                    record["inode"] = -1
                manifest.write_text(json.dumps(data), encoding="utf-8")

                second = AnyDataset(spec, parse_fn=lambda row: row["sentence"])
                with mock.patch.object(
                    tabular_parquet,
                    "convert_file_job",
                ) as convert:
                    self.assertEqual(list(second), ["hello", "tea"])
                convert.assert_not_called()

    def test_prepared_cache_permissions_respect_umask(self):
        permissions = WritePermissions(file=0o640, directory=0o750)
        umask = 0o077
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data = root / "data"
            home = root / "home"
            data.mkdir()
            (data / "train.tsv").write_text(
                "sentence\nhello\n",
                encoding="utf-8",
            )
            previous_umask = os.umask(umask)
            try:
                with mock.patch.dict(os.environ, {"ANYDATASET_HOME": str(home)}):
                    dataset = AnyDataset(
                        Spec(
                            source="tsv",
                            path=str(data),
                            split="train",
                            load_options={"prepare_workers": 0},
                        ),
                        cache_permissions=permissions,
                    )
                    self.assertEqual(len(dataset), 1)
            finally:
                os.umask(previous_umask)

            for path in (
                dataset.cache_manager.root,
                *dataset.cache_manager.root.rglob("*"),
            ):
                requested = permissions.directory if path.is_dir() else permissions.file
                self.assertEqual(
                    stat.S_IMODE(path.stat().st_mode),
                    requested & ~umask,
                    str(path),
                )

    def test_root_field_is_physical_identity(self):
        base = Spec(source="tsv", path="/data/common_voice", split="train")
        with_root = Spec(
            source="tsv",
            path="/data/common_voice",
            split="train",
            load_options={"root_field": "root"},
        )
        other_root = Spec(
            source="tsv",
            path="/data/common_voice",
            split="train",
            load_options={"root_field": "language_root"},
        )

        self.assertNotEqual(base.id, with_root.id)
        self.assertNotEqual(with_root.id, other_root.id)
        self.assertNotEqual(base.cache_relpath, with_root.cache_relpath)
        self.assertEqual(
            with_root.to_dict()["load_options"]["root_field"],
            "root",
        )


if __name__ == "__main__":
    unittest.main()
