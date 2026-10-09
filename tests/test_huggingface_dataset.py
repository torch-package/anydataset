import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import MappingProxyType
from unittest import mock

from anydataset import AnyDataset, IterableAnyDataset, Source, Spec


class HuggingFaceDatasetTest(unittest.TestCase):
    def test_prepare_uses_per_spec_source_cache_for_dataset_downloads(self):
        calls = []
        fake_datasets = types.ModuleType("datasets")

        def load_dataset(*args, **kwargs):
            calls.append((args, kwargs))
            return [{"value": 1}]

        fake_datasets.load_dataset = load_dataset
        with tempfile.TemporaryDirectory() as tmpdir:
            anydataset_home = Path(tmpdir) / "anydataset"
            with mock.patch.dict(
                "os.environ",
                {
                    "ANYDATASET_HOME": str(anydataset_home),
                    "HF_HOME": str(Path(tmpdir) / "hf_home"),
                },
                clear=True,
            ):
                dataset = AnyDataset(
                    Spec(
                        source=Source.HF,
                        path="org/audio",
                        split="train",
                    ),
                )
                with mock.patch.dict(sys.modules, {"datasets": fake_datasets}):
                    dataset.prepare()

        self.assertEqual(
            calls[0][1]["cache_dir"],
            str(anydataset_home / "cache" / "sources" / dataset.spec.cache_relpath),
        )

    def test_prepare_ignores_global_hf_datasets_cache(self):
        calls = []
        fake_datasets = types.ModuleType("datasets")

        def load_dataset(*args, **kwargs):
            calls.append((args, kwargs))
            return [{"value": 1}]

        fake_datasets.load_dataset = load_dataset
        with tempfile.TemporaryDirectory() as tmpdir:
            datasets_cache = Path(tmpdir) / "datasets-cache"
            anydataset_home = Path(tmpdir) / "anydataset"
            with mock.patch.dict(
                "os.environ",
                {
                    "ANYDATASET_HOME": str(anydataset_home),
                    "HF_HOME": str(Path(tmpdir) / "hf_home"),
                    "HF_DATASETS_CACHE": str(datasets_cache),
                },
                clear=True,
            ):
                dataset = AnyDataset(
                    Spec(source=Source.HF, path="org/audio", split="train")
                )
                with mock.patch.dict(sys.modules, {"datasets": fake_datasets}):
                    dataset.prepare()

        self.assertEqual(
            calls[0][1]["cache_dir"],
            str(anydataset_home / "cache" / "sources" / dataset.spec.cache_relpath),
        )

    def test_prepare_maps_config_name_to_load_dataset_name(self):
        calls = []
        fake_datasets = types.ModuleType("datasets")

        def load_dataset(*args, **kwargs):
            calls.append((args, kwargs))
            return [{"value": 1}]

        fake_datasets.load_dataset = load_dataset
        with tempfile.TemporaryDirectory():
            dataset = AnyDataset(
                Spec(
                    source=Source.HF,
                    path="org/audio",
                    split="train",
                    load_options={
                        "config_name": "clean",
                    },
                ),
            )
            with mock.patch.dict(sys.modules, {"datasets": fake_datasets}):
                prepared = dataset.prepare()

        self.assertEqual(prepared, [{"value": 1}])
        self.assertEqual(calls[0][0], ("org/audio",))
        self.assertEqual(calls[0][1]["split"], "train")
        self.assertEqual(calls[0][1]["name"], "clean")
        self.assertNotIn("streaming", calls[0][1])

    def test_prepare_materializes_nested_load_option_mappings(self):
        calls = []
        fake_datasets = types.ModuleType("datasets")

        def load_dataset(*args, **kwargs):
            calls.append((args, kwargs))
            return [{"value": 1}]

        fake_datasets.load_dataset = load_dataset
        spec = Spec(
            source=Source.HF,
            path="org/audio",
            split="train",
            load_options={"data_files": {"train": ["audio/*.tar"]}},
        )
        with tempfile.TemporaryDirectory():
            dataset = AnyDataset(spec)
            with mock.patch.dict(sys.modules, {"datasets": fake_datasets}):
                prepared = dataset.prepare()

        data_files = calls[0][1]["data_files"]
        self.assertEqual(prepared, [{"value": 1}])
        self.assertIs(type(data_files), dict)
        self.assertEqual(data_files, {"train": ["audio/*.tar"]})
        self.assertIs(type(data_files["train"]), list)
        self.assertIsInstance(spec.load_options["data_files"], MappingProxyType)

    def test_prepare_accepts_explicit_streaming(self):
        calls = []

        fake_datasets = types.ModuleType("datasets")

        class FakeStream:
            def __iter__(self):
                return iter(({"value": 1},))

        def load_dataset(*args, **kwargs):
            calls.append((args, kwargs))
            return FakeStream()

        fake_datasets.load_dataset = load_dataset
        with tempfile.TemporaryDirectory():
            dataset = IterableAnyDataset(
                Spec(
                    source=Source.HF,
                    path="org/audio",
                    split="train",
                    load_options={"streaming": True},
                ),
                parse_fn=lambda row: row["value"],
            )
            with mock.patch.dict(sys.modules, {"datasets": fake_datasets}):
                prepared = dataset.prepare()

        assert list(prepared) == [{"value": 1}]
        self.assertTrue(calls[0][1]["streaming"])

    def test_streaming_is_operational_and_does_not_change_source_identity(self):
        plain = Spec(source=Source.HF, path="org/audio", split="train")
        streaming = Spec(
            source=Source.HF,
            path="org/audio",
            split="train",
            load_options={"streaming": True},
        )

        self.assertEqual(plain.id, streaming.id)

    def test_prepare_rejects_non_boolean_streaming(self):
        fake_datasets = types.ModuleType("datasets")
        fake_datasets.load_dataset = lambda *args, **kwargs: []
        for streaming in (1, 0, "true", None):
            with self.subTest(streaming=streaming):
                with tempfile.TemporaryDirectory():
                    dataset = AnyDataset(
                        Spec(
                            source=Source.HF,
                            path="org/audio",
                            split="train",
                            load_options={"streaming": streaming},
                        ),
                    )
                    with mock.patch.dict(sys.modules, {"datasets": fake_datasets}):
                        with self.assertRaisesRegex(
                            TypeError,
                            "streaming must be a boolean",
                        ):
                            dataset.prepare()

    def test_streaming_source_rejects_non_native_shards(self):
        fake_datasets = types.ModuleType("datasets")

        class FakeStream:
            def __iter__(self):
                return iter({"value": index} for index in (0, 1, 2, 6, 7, 8))

            def shard(self, num_shards, index, contiguous=False):
                raise AssertionError(
                    "Hugging Face streaming shard must not be treated as native"
                )

        fake_datasets.load_dataset = lambda *args, **kwargs: FakeStream()
        with tempfile.TemporaryDirectory():
            dataset = IterableAnyDataset(
                Spec(
                    source=Source.HF,
                    path="org/audio",
                    split="train",
                    load_options={"streaming": True},
                ),
                parse_fn=lambda row: row["value"],
            )
            with mock.patch.dict(sys.modules, {"datasets": fake_datasets}):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "requires a source-native shard",
                ):
                    list(dataset.iter_shard(3, 1))

    def test_streaming_source_explicit_scan_fallback_preserves_global_indexes(self):
        fake_datasets = types.ModuleType("datasets")

        class FakeStream:
            def __iter__(self):
                return iter({"value": index} for index in (0, 1, 2, 6, 7, 8))

            def shard(self, *args, **kwargs):
                raise AssertionError(
                    "Hugging Face streaming shard must not be treated as native"
                )

        fake_datasets.load_dataset = lambda *args, **kwargs: FakeStream()
        with tempfile.TemporaryDirectory():
            dataset = IterableAnyDataset(
                Spec(
                    source=Source.HF,
                    path="org/audio",
                    split="train",
                    load_options={"streaming": True},
                ),
                parse_fn=lambda row: row["value"],
            )
            with mock.patch.dict(sys.modules, {"datasets": fake_datasets}):
                self.assertEqual(
                    list(dataset.iter_shard(3, 1, allow_scan_fallback=True)),
                    [(1, 1), (4, 7)],
                )

    def test_prepare_accepts_explicit_streaming_false(self):
        calls = []
        fake_datasets = types.ModuleType("datasets")

        def load_dataset(*args, **kwargs):
            calls.append((args, kwargs))
            return [{"value": 1}]

        fake_datasets.load_dataset = load_dataset
        with tempfile.TemporaryDirectory():
            dataset = AnyDataset(
                Spec(
                    source=Source.HF,
                    path="org/audio",
                    split="train",
                    load_options={"streaming": False},
                ),
            )
            with mock.patch.dict(sys.modules, {"datasets": fake_datasets}):
                prepared = dataset.prepare()

        self.assertEqual(prepared, [{"value": 1}])
        self.assertNotIn("streaming", calls[0][1])

    def test_prepare_requires_split(self):
        fake_datasets = types.ModuleType("datasets")
        fake_datasets.load_dataset = lambda *args, **kwargs: []
        with tempfile.TemporaryDirectory():
            dataset = AnyDataset(Spec(source=Source.HF, path="org/audio"))
            with mock.patch.dict(sys.modules, {"datasets": fake_datasets}):
                with self.assertRaisesRegex(ValueError, "requires Spec.split"):
                    dataset.prepare()

    def test_prepare_loads_dataset_from_disk_split(self):
        fake_datasets = types.ModuleType("datasets")

        class DatasetDict(dict):
            pass

        fake_datasets.DatasetDict = DatasetDict
        fake_datasets.load_from_disk = lambda *args, **kwargs: DatasetDict(
            train=[{"value": 1}],
            validation=[{"value": 2}],
        )
        with tempfile.TemporaryDirectory():
            dataset = AnyDataset(
                Spec(
                    source=Source.HF_DISK,
                    path="/tmp/saved_dataset",
                    split="validation",
                    load_options={"keep_in_memory": True},
                ),
            )
            with mock.patch.dict(sys.modules, {"datasets": fake_datasets}):
                prepared = dataset.prepare()

        self.assertEqual(prepared, [{"value": 2}])

    def test_disk_source_supports_native_global_index_sharding(self):
        fake_datasets = types.ModuleType("datasets")

        class DatasetDict(dict):
            pass

        fake_datasets.DatasetDict = DatasetDict
        fake_datasets.load_from_disk = lambda *args, **kwargs: [
            {"value": index} for index in range(5)
        ]
        with tempfile.TemporaryDirectory():
            dataset = IterableAnyDataset(
                Spec(source=Source.HF_DISK, path="/tmp/saved_dataset"),
                parse_fn=lambda row: row["value"],
            )
            with mock.patch.dict(sys.modules, {"datasets": fake_datasets}):
                rows = list(dataset.iter_shard(2, 1))

        self.assertEqual(rows, [(1, 1), (3, 3)])

    def test_prepare_rejects_split_for_single_disk_dataset(self):
        fake_datasets = types.ModuleType("datasets")

        class DatasetDict(dict):
            pass

        fake_datasets.DatasetDict = DatasetDict
        fake_datasets.load_from_disk = lambda *args, **kwargs: [{"value": 1}]
        with tempfile.TemporaryDirectory():
            dataset = AnyDataset(
                Spec(
                    source=Source.HF_DISK,
                    path="/tmp/saved_dataset",
                    split="validation",
                ),
            )
            with mock.patch.dict(sys.modules, {"datasets": fake_datasets}):
                with self.assertRaisesRegex(ValueError, "DatasetDict"):
                    dataset.prepare()

    def test_prepare_requires_split_for_dataset_dict(self):
        fake_datasets = types.ModuleType("datasets")

        class DatasetDict(dict):
            pass

        fake_datasets.DatasetDict = DatasetDict
        fake_datasets.load_from_disk = lambda *args, **kwargs: DatasetDict(
            train=[{"value": 1}],
        )
        with tempfile.TemporaryDirectory():
            dataset = AnyDataset(
                Spec(source=Source.HF_DISK, path="/tmp/saved_dataset"),
            )
            with mock.patch.dict(sys.modules, {"datasets": fake_datasets}):
                with self.assertRaises(ValueError):
                    dataset.prepare()


if __name__ == "__main__":
    unittest.main()
