from __future__ import annotations

import unittest
from unittest.mock import patch

from anydataset.runtime import Runtime, resolve_devices


class RuntimeTest(unittest.TestCase):
    def test_resolve_devices_freezes_auto_to_visible_cuda_devices(self):
        with patch("anydataset._runtime.devices._cuda_device_count", return_value=2):
            self.assertEqual(resolve_devices("auto"), ("cuda:0", "cuda:1"))

    def test_resolve_devices_auto_falls_back_to_cpu(self):
        with patch("anydataset._runtime.devices._cuda_device_count", return_value=0):
            self.assertEqual(resolve_devices("auto"), ("cpu",))

    def test_auto_start_methods_keep_local_spawn(self):
        runtime = Runtime()

        self.assertEqual(runtime.reader_worker_start_method, "spawn")
        self.assertEqual(runtime.writer_worker_start_method, "spawn")

    def test_auto_start_methods_use_server_spawn(self):
        runtime = Runtime(server_start_method="spawn")

        self.assertEqual(runtime.reader_worker_start_method, "spawn")
        self.assertEqual(runtime.writer_worker_start_method, "spawn")

    def test_explicit_start_methods_override_auto(self):
        runtime = Runtime(
            server_start_method="spawn",
            reader_start_method="fork",
            writer_start_method="fork",
        )

        self.assertEqual(runtime.reader_worker_start_method, "fork")
        self.assertEqual(runtime.writer_worker_start_method, "fork")

    def test_rejects_invalid_start_methods_at_construction(self):
        cases = (
            {"process_start_method": "auto"},
            {"server_start_method": "auto"},
            {"reader_start_method": "invalid"},
            {"writer_start_method": "invalid"},
        )

        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, "must be one of"):
                    Runtime(**kwargs)


if __name__ == "__main__":
    unittest.main()
