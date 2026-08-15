import base64
import json
import inspect
import pickle
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
from unittest import mock

from anydataset import (
    AnyDataset,
    Source,
    Spec,
    register_source,
    resolve_spec,
)
import anydataset.dataset.source as source_module
from anydataset.dataset.source.registry import create_source, source_exists
from anydataset.dataset.source.store import StoreSource
from anydataset.dataset.source import DirectDatasetSource


class ListSource:
    def prepare(self, spec: Spec, cache_path: Path):
        return [{"path": spec.path, "cache_path": str(cache_path)}]


class DirectListSource:
    def open(self, spec: Spec):
        return [{"path": spec.path}]


class SourceRegistryTest(unittest.TestCase):
    def test_registers_custom_source_for_dataset_prepare(self):
        register_source("unit_test_list", ListSource)
        with tempfile.TemporaryDirectory():
            spec = Spec(source="unit_test_list", path="/tmp/custom")
            dataset = AnyDataset(spec)
            metadata_path = (
                dataset.cache_manager.root
                / "sources"
                / spec.cache_relpath
                / "metadata.json"
            )

            self.assertEqual(dataset[0]["path"], "/tmp/custom")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        self.assertEqual(metadata["source"], "unit_test_list")

    def test_direct_source_opens_without_creating_prepare_cache(self):
        register_source("unit_test_direct_list", DirectListSource)
        with tempfile.TemporaryDirectory() as tmpdir:
            home = Path(tmpdir) / "missing-anydataset-home"
            with mock.patch.dict(
                "os.environ",
                {"ANYDATASET_HOME": str(home)},
            ):
                dataset = AnyDataset(
                    Spec(source="unit_test_direct_list", path="/tmp/custom")
                )

                self.assertEqual(dataset[0], {"path": "/tmp/custom"})
            self.assertFalse(home.exists())
            self.assertIsInstance(dataset.source, DirectDatasetSource)

    def test_resolves_registered_source_shorthand(self):
        register_source("unit_test_shorthand", ListSource)

        spec = resolve_spec("unit_test_shorthand:///tmp/custom:train")

        self.assertEqual(
            (spec.source, spec.path, spec.split),
            (
                "unit_test_shorthand",
                "/tmp/custom",
                "train",
            ),
        )
        self.assertTrue(source_exists(spec.source))

    def test_rejects_duplicate_source_registration(self):
        register_source("unit_test_duplicate", ListSource)

        with self.assertRaises(ValueError):
            register_source("unit_test_duplicate", ListSource)

    def test_rejects_non_callable_source_factory(self):
        with self.assertRaisesRegex(TypeError, "factory must be callable"):
            register_source("unit_test_invalid_factory", None)

    def test_custom_source_declares_operational_identity_options(self):
        register_source(
            "unit_test_operational_options",
            ListSource,
            operational_load_options=("worker_count",),
        )

        base = Spec(source="unit_test_operational_options", path="/tmp/custom")
        operational = Spec(
            source="unit_test_operational_options",
            path="/tmp/custom",
            load_options={"worker_count": 4},
        )
        physical = Spec(
            source="unit_test_operational_options",
            path="/tmp/custom",
            load_options={"format": "jsonl"},
        )

        self.assertEqual(base.id, operational.id)
        self.assertNotEqual(base.id, physical.id)
        self.assertNotIn("worker_count", operational.to_dict()["load_options"])
        self.assertEqual(physical.to_dict()["load_options"]["format"], "jsonl")

    def test_prepare_workers_remains_globally_operational(self):
        for source in (*Source, "unit_test_unregistered_identity"):
            with self.subTest(source=source):
                base = Spec(source=source, path="/tmp/custom")
                with_workers = Spec(
                    source=source,
                    path="/tmp/custom",
                    load_options={"prepare_workers": 4},
                )

                self.assertEqual(base.id, with_workers.id)
                self.assertNotIn(
                    "prepare_workers",
                    with_workers.to_dict()["load_options"],
                )

    def test_source_identity_policy_must_be_registered_before_spec(self):
        source = "unit_test_late_identity_registration"
        Spec(
            source=source,
            path="/tmp/custom",
            load_options={"worker_count": 4},
        )

        with self.assertRaisesRegex(RuntimeError, "before constructing its Spec"):
            register_source(
                source,
                ListSource,
                operational_load_options=("worker_count",),
            )

    def test_spec_pickle_preserves_frozen_identity_without_public_override(self):
        source = "unit_test_pickle_identity"
        register_source(
            source,
            ListSource,
            operational_load_options=("worker_count",),
        )
        spec = Spec(
            source=source,
            path="/tmp/custom",
            load_options={"worker_count": 4, "format": "jsonl"},
        )

        restored = pickle.loads(pickle.dumps(spec))

        self.assertNotIn("_identity_load_options", inspect.signature(Spec).parameters)
        self.assertEqual(restored, spec)
        self.assertEqual(restored.id, spec.id)
        self.assertNotIn("worker_count", restored.to_dict()["load_options"])

    def test_spec_pickle_can_be_registered_after_fresh_process_restore(self):
        source = "unit_test_pickle_fresh_identity"
        spec = Spec(
            source=source,
            path="/tmp/custom",
            load_options={"worker_count": 4},
        )
        payload = base64.b64encode(pickle.dumps(spec)).decode("ascii")
        code = f"""
import base64
import pickle
from pathlib import Path

from anydataset import register_source


class FreshSource:
    def prepare(self, spec, cache_path):
        return []


pickle.loads(base64.b64decode({payload!r}))
register_source(
    {source!r},
    FreshSource,
    operational_load_options=("worker_count",),
)
print("ok")
"""

        output = subprocess.check_output([sys.executable, "-c", code], text=True)
        self.assertEqual(output.strip(), "ok")

    def test_spec_rejects_identity_override_keyword(self):
        with self.assertRaisesRegex(TypeError, "_identity_load_options"):
            Spec(
                source="unit_test_identity_override",
                path="/tmp/custom",
                _identity_load_options={},
            )

    def test_rejects_factory_that_does_not_return_source(self):
        source = "unit_test_invalid_factory_result"
        register_source(source, lambda: object())

        with self.assertRaisesRegex(
            TypeError,
            "must return a DatasetSource or DirectDatasetSource",
        ):
            create_source(source)

    def test_rejects_invalid_operational_identity_options(self):
        with self.assertRaisesRegex(TypeError, "collection of strings"):
            register_source(
                "unit_test_string_operational_options",
                ListSource,
                operational_load_options="worker_count",
            )
        with self.assertRaisesRegex(ValueError, "empty strings"):
            register_source(
                "unit_test_empty_operational_option",
                ListSource,
                operational_load_options=("",),
            )

    def test_unknown_source_fails_when_resolved(self):
        with self.assertRaises(KeyError):
            create_source("unit_test_missing")

    def test_source_exports_only_extension_contracts(self):
        self.assertEqual(
            source_module.__all__,
            [
                "DatasetSource",
                "DirectDatasetSource",
                "ShardingSource",
                "register_source",
            ],
        )
        self.assertIn("ShardingSource", source_module.__all__)
        self.assertIn("DirectDatasetSource", source_module.__all__)
        for name in (
            "HuggingFaceDiskSource",
            "HuggingFaceFilesSource",
            "HuggingFaceSource",
            "ShardedCsvSource",
            "StoreSource",
            "TsvSource",
        ):
            self.assertFalse(hasattr(source_module, name))
        self.assertNotIn("FSD50KSource", source_module.__all__)
        self.assertNotIn("FSD50KDataset", source_module.__all__)
        self.assertNotIn("ShardedCsvDataset", source_module.__all__)
        self.assertNotIn("TsvDataset", source_module.__all__)
        self.assertNotIn("SourceFactory", source_module.__all__)
        self.assertNotIn("prepare_hf", source_module.__all__)
        self.assertNotIn("prepare_hf_disk", source_module.__all__)
        self.assertNotIn("for_source", source_module.__all__)
        self.assertNotIn("has_source", source_module.__all__)
        self.assertFalse(hasattr(source_module, "FSD50KSource"))
        self.assertFalse(hasattr(source_module, "FSD50KDataset"))
        self.assertFalse(hasattr(source_module, "ShardedCsvDataset"))
        self.assertFalse(hasattr(source_module, "TsvDataset"))
        self.assertFalse(hasattr(source_module, "SourceFactory"))
        self.assertFalse(hasattr(source_module, "prepare_hf"))
        self.assertFalse(hasattr(source_module, "prepare_hf_disk"))
        self.assertFalse(hasattr(source_module, "for_source"))
        self.assertFalse(hasattr(source_module, "has_source"))

    def test_store_source_rejects_unknown_load_options_before_io(self):
        spec = Spec(
            source=Source.STORE,
            path="missing-store",
            load_options={"unknown": True},
        )

        with self.assertRaisesRegex(TypeError, "Unexpected store load option: unknown"):
            StoreSource().prepare(spec, Path("unused-cache"))


if __name__ == "__main__":
    unittest.main()
