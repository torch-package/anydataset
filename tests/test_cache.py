import io
import json
import os
import stat
import tempfile
import unittest
from collections.abc import Sequence
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from anydataset import Source, Spec, anydataset_cost_home, anydataset_home
from anydataset._runtime.logging import (
    _MAX_JSON_ITEMS,
    _MAX_JSON_STRING_CHARS,
    _MAX_JSON_STRING_LENGTH,
    _json_value,
    run_logs_dir,
    worker_logger,
    write_event,
    write_info,
    write_report,
    write_warning,
)
import anydataset._runtime.logging as runtime_logging
from anydataset._io.locking import FileLock, FileLockError
from anydataset.cache import CacheManager
from anydataset.permissions import WritePermissions


class CacheManagerTest(unittest.TestCase):
    def test_anydataset_cost_home_has_independent_override(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source_home = os.path.join(tmpdir, "source")
            cost_home = os.path.join(tmpdir, "cost")
            with mock.patch.dict(
                os.environ,
                {
                    "ANYDATASET_HOME": source_home,
                    "ANYDATASET_COST_HOME": cost_home,
                },
            ):
                self.assertEqual(anydataset_home(), Path(source_home))
                self.assertEqual(anydataset_cost_home(), Path(cost_home))

            with mock.patch.dict(
                os.environ,
                {"ANYDATASET_HOME": source_home},
                clear=True,
            ):
                self.assertEqual(
                    anydataset_cost_home(),
                    Path(source_home) / "cache" / "costs",
                )

    def test_file_lock_rejects_invalid_timing_options(self):
        path = Path("unused.lock")
        cases = (
            ({"wait_timeout": float("nan")}, ValueError, "finite"),
            ({"wait_timeout": True}, TypeError, "number"),
            ({"poll_interval": float("inf")}, ValueError, "finite"),
            ({"poll_interval": 0}, ValueError, "positive"),
        )

        for kwargs, error, message in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(error, message):
                    FileLock(path, **kwargs)

    def test_file_lock_fails_fast_when_held_in_process(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "work.lock"

            with FileLock(path):
                with self.assertRaisesRegex(
                    FileLockError,
                    f"File lock is already held: {path}",
                ):
                    with FileLock(path):
                        self.fail("nested lock unexpectedly succeeded")

            with FileLock(path):
                pass

    def test_file_lock_reports_external_contention(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "work.lock"

            with mock.patch(
                "anydataset._io.locking.fcntl.flock",
                side_effect=BlockingIOError,
            ):
                with self.assertRaisesRegex(
                    FileLockError,
                    f"File lock is already held: {path}",
                ):
                    with FileLock(path):
                        self.fail("contended lock unexpectedly succeeded")

            with FileLock(path):
                pass

    def test_file_lock_wait_timeout_is_explicit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "work.lock"

            with FileLock(path):
                with self.assertRaisesRegex(TimeoutError, "Timed out waiting"):
                    with FileLock(
                        path,
                        wait_timeout=0.01,
                        poll_interval=0.001,
                    ):
                        self.fail("contended lock unexpectedly succeeded")

    def test_prepare_creates_stable_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch.dict(os.environ, {"ANYDATASET_HOME": tmpdir}):
                manager = CacheManager()
                spec = Spec(
                    source=Source.HF,
                    path="ylecun/mnist",
                    split="train",
                )

                first = manager.prepare(spec)
                second = manager.prepare(spec)

            self.assertEqual(first.cache_path, second.cache_path)
            self.assertEqual(
                first.cache_path,
                Path(tmpdir) / "cache" / "sources" / spec.cache_relpath,
            )
            self.assertTrue(first.metadata_path.exists())
            metadata = json.loads(Path(first.metadata_path).read_text(encoding="utf-8"))
            self.assertEqual(metadata["source"], "hf")
            self.assertEqual(metadata["path"], "ylecun/mnist")
            self.assertEqual(metadata["split"], "train")
            self.assertEqual(metadata["id"], spec.id)

    def test_cache_manager_permissions_respect_umask(self):
        permissions = WritePermissions(file=0o640, directory=0o750)
        umask = 0o077
        with tempfile.TemporaryDirectory() as tmpdir:
            home = Path(tmpdir) / "home"
            previous_umask = os.umask(umask)
            try:
                with mock.patch.dict(os.environ, {"ANYDATASET_HOME": str(home)}):
                    manager = CacheManager(cache_permissions=permissions)
                    cache = manager.prepare(
                        Spec(source=Source.HF, path="ylecun/mnist", split="train")
                    )
                    with manager.prepare_lock(cache):
                        pass
                    manager.mark_ready(cache)
            finally:
                os.umask(previous_umask)

            for path in (manager.root, *manager.root.rglob("*")):
                requested = permissions.directory if path.is_dir() else permissions.file
                self.assertEqual(
                    stat.S_IMODE(path.stat().st_mode),
                    requested & ~umask,
                    str(path),
                )

    def test_cache_path_uses_physical_spec_identity(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch.dict(os.environ, {"ANYDATASET_HOME": tmpdir}):
                manager = CacheManager()
                first = Spec(
                    source=Source.HF,
                    path="google/fleurs",
                    split="train",
                    load_options={"config_name": "en_us"},
                )
                second = Spec(
                    source=Source.HF,
                    path="google/fleurs",
                    split="train",
                    load_options={"config_name": "en_us"},
                )

                self.assertEqual(
                    manager.prepare(first).cache_path,
                    manager.prepare(second).cache_path,
                )

    def test_anydataset_home_uses_environment_at_call_time(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch.dict(
                os.environ,
                {"ANYDATASET_HOME": tmpdir},
            ):
                self.assertEqual(anydataset_home(), Path(tmpdir))

    def test_run_logs_dir_uses_anydataset_home(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            home = Path(tmpdir)
            with mock.patch.dict(os.environ, {"ANYDATASET_HOME": str(home)}):
                first = run_logs_dir()
                second = run_logs_dir()

            self.assertEqual(first, second)
            self.assertEqual(first.parent, home / "logs")
            self.assertRegex(first.name, r"^\d{8}-\d{6}-\d+$")
            metadata = json.loads((first / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["run_id"], first.name)
            self.assertEqual(metadata["anydataset_home"], str(home))
            self.assertEqual(metadata["pid"], os.getpid())
            self.assertIn("version", metadata)

    def test_write_event_writes_structured_jsonl_in_run_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            home = Path(tmpdir)
            with mock.patch.dict(os.environ, {"ANYDATASET_HOME": str(home)}):
                write_event(
                    "source",
                    "cache_miss",
                    {"path": Path("cache"), "items": {2, 1}},
                )

            events = list((home / "logs").glob("*/events.jsonl"))
            self.assertEqual(len(events), 1)
            entry = json.loads(events[0].read_text(encoding="utf-8"))

        self.assertEqual(entry["source"], "source")
        self.assertEqual(entry["event"], "cache_miss")
        self.assertEqual(entry["level"], "INFO")
        self.assertEqual(entry["fields"]["path"], "cache")
        self.assertEqual(entry["fields"]["items"], [1, 2])

    def test_json_value_bounds_untrusted_containers_and_handles_cycles(self):
        values: list[object] = []
        values.append(values)
        converted = _json_value(
            {
                "cycle": values,
                "items": list(range(_MAX_JSON_ITEMS + 100)),
                "text": "x" * (_MAX_JSON_STRING_CHARS * 2),
            }
        )

        self.assertEqual(converted["cycle"], ["<cycle>"])
        self.assertLessEqual(len(converted["items"]), _MAX_JSON_ITEMS + 1)
        self.assertIn("<truncated>", converted["items"])
        self.assertLessEqual(len(converted["text"]), _MAX_JSON_STRING_LENGTH)
        self.assertLessEqual(len(converted["text"]), _MAX_JSON_STRING_CHARS)

    def test_json_value_does_not_call_opaque_repr(self):
        class ExplosiveRepr:
            def __repr__(self):
                raise AssertionError("repr must not be called")

        self.assertEqual(_json_value(ExplosiveRepr()), "<ExplosiveRepr>")

    def test_json_value_bounds_one_pass_sequence(self):
        class EndlessSequence(Sequence[int]):
            def __getitem__(self, _index):
                return 1

            def __len__(self):
                return 2**63 - 1

        converted = _json_value(EndlessSequence())

        self.assertLessEqual(len(converted), _MAX_JSON_ITEMS + 1)
        self.assertEqual(converted[-1], "<truncated>")

    def test_write_warning_writes_source_log_in_run_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            home = Path(tmpdir)
            with mock.patch.dict(os.environ, {"ANYDATASET_HOME": str(home)}):
                write_warning("source", "careful")

            logs = list((home / "logs").glob("*/source.log"))
            self.assertEqual(len(logs), 1)
            self.assertIn("WARNING careful", logs[0].read_text(encoding="utf-8"))

    def test_write_warning_mirrors_into_run_severity_log(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            home = Path(tmpdir)
            with mock.patch.dict(os.environ, {"ANYDATASET_HOME": str(home)}):
                write_info("source", "routine")
                write_warning("other", "careful")
                write_event(
                    "cost",
                    "streaming_cost_access_history_error",
                    {"error_type": "OSError"},
                    level="WARNING",
                )

            severity_logs = list((home / "logs").glob("*/warnings.log"))
            self.assertEqual(len(severity_logs), 1)
            lines = severity_logs[0].read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertIn("WARNING other careful", lines[0])
            self.assertIn("WARNING cost streaming_cost_access_history_error", lines[1])

    def test_runtime_logs_rotate_with_bounded_retention(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            home = Path(tmpdir)
            with (
                mock.patch.dict(os.environ, {"ANYDATASET_HOME": str(home)}),
                mock.patch.object(runtime_logging, "_MAX_LOG_FILE_BYTES", 128),
                mock.patch.object(runtime_logging, "_MAX_LOG_FILE_GENERATIONS", 2),
            ):
                for index in range(12):
                    write_event(
                        "source", "cost_wait", {"index": index, "text": "x" * 40}
                    )
                    write_warning("source", "warning-" + ("x" * 40))

            run_dir = next((home / "logs").iterdir())
            event_files = tuple(run_dir.glob("events.jsonl*"))
            source_files = tuple(run_dir.glob("source.log*"))
            self.assertLessEqual(len(event_files), 3)
            self.assertLessEqual(len(source_files), 3)
            self.assertTrue(
                all(path.stat().st_size <= 128 + 1024 for path in event_files)
            )
            self.assertTrue(
                all(path.stat().st_size <= 128 + 1024 for path in source_files)
            )

    def test_reports_prune_count_after_write(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            home = Path(tmpdir)
            with (
                mock.patch.dict(os.environ, {"ANYDATASET_HOME": str(home)}),
                mock.patch.object(runtime_logging, "_MAX_REPORT_FILES", 2),
                mock.patch.object(runtime_logging, "_MAX_REPORT_BYTES", 1024 * 1024),
            ):
                paths = [
                    write_report("materializer", "summary", {"index": index})
                    for index in range(5)
                ]

            reports = tuple((paths[-1].parent).glob("*.json"))
            self.assertLessEqual(len(reports), 2)
            self.assertTrue(paths[-1].exists())

    def test_reports_prune_preexisting_backlog(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            home = Path(tmpdir)
            with (
                mock.patch.dict(os.environ, {"ANYDATASET_HOME": str(home)}),
                mock.patch.object(runtime_logging, "_MAX_REPORT_FILES", 2),
                mock.patch.object(runtime_logging, "_MAX_REPORT_BYTES", 1024 * 1024),
            ):
                run_dir = runtime_logging.run_logs_dir()
                reports_dir = run_dir / "reports"
                reports_dir.mkdir()
                old_reports = []
                for index in range(12):
                    path = reports_dir / f"old-{index:02d}.json"
                    path.write_text("{}\n", encoding="utf-8")
                    old_reports.append(path)
                newest = write_report("materializer", "summary", {"index": 99})

            reports = tuple(reports_dir.glob("*.json"))
            self.assertLessEqual(len(reports), 2)
            self.assertTrue(newest.exists())
            self.assertLessEqual(sum(path.exists() for path in old_reports), 1)

    def test_worker_logger_writes_rank_zero_to_file_and_stdout(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logs_dir = Path(tmpdir)
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                logger = worker_logger("filter", logs_dir, 0)
                logger.info("started")
            for handler in logger.handlers:
                handler.close()
            logger.handlers.clear()

            text = (logs_dir / "part-00000.log").read_text(encoding="utf-8")

        self.assertIn("worker log:", text)
        self.assertIn("started", text)
        self.assertIn("worker log:", stdout.getvalue())
        self.assertIn("started", stdout.getvalue())

    def test_worker_logger_closes_handlers_before_replacing_them(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logs_dir = Path(tmpdir)
            logger = worker_logger("replacement-test", logs_dir, 1)
            old_handler = logger.handlers[0]

            with mock.patch.object(
                old_handler,
                "close",
                wraps=old_handler.close,
            ) as close:
                replacement = worker_logger("replacement-test", logs_dir, 1)

            close.assert_called_once_with()
            self.assertNotIn(old_handler, replacement.handlers)
            for handler in replacement.handlers:
                handler.close()
            replacement.handlers.clear()


if __name__ == "__main__":
    unittest.main()
