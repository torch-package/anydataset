from __future__ import annotations

import json
import logging
from unittest import mock

import pytest
import torch

from anydataset import AnyDataset
from anydataset._io import timing
from anydataset.store import DatasetWriter
from anydataset.types import AudioItem, AudioView, Modality, Role, TextItem, TextView


def samples(count):
    for index in range(count):
        yield {
            (Role.DEFAULT, Modality.AUDIO): AudioItem(
                views={AudioView.WAVEFORM: (torch.arange(400 + index)[None], 16000)}
            ),
            (Role.DEFAULT, Modality.TEXT): TextItem(
                views={TextView.TEXT: f"row-{index}"}
            ),
        }


def reports(caplog):
    return [
        json.loads(record.getMessage().split("writer timing: ", 1)[1])
        for record in caplog.records
        if record.name == "anydataset.store.writer"
        and record.getMessage().startswith("writer timing: ")
    ]


def compare_stores(left, right):
    names = {path.relative_to(left) for path in left.rglob("*") if path.is_file()}
    assert names == {
        path.relative_to(right) for path in right.rglob("*") if path.is_file()
    }
    for name in names:
        a, b = left / name, right / name
        if name.suffix == ".json":
            a_value, b_value = json.loads(a.read_text()), json.loads(b.read_text())
            for key in (
                "fingerprint",
                "portable_fingerprint",
                "fingerprints",
                "portable_fingerprints",
            ):
                a_value.pop(key, None)
                b_value.pop(key, None)
            assert a_value == b_value, name
        else:
            assert a.read_bytes() == b.read_bytes(), name


@pytest.mark.parametrize("count", [0, 1, 7])
def test_profile_preserves_artifacts_and_identity(tmp_path, caplog, count):
    caplog.set_level(logging.INFO, logger="anydataset.store.writer")
    outputs = [tmp_path / "off", tmp_path / "on"]
    for root, enabled in zip(outputs, [False, True]):
        writer = DatasetWriter(root, dataset_id="same", max_shard_samples=2)
        before = writer.__getstate__()
        assert writer.write(samples(count), profile=enabled) == root
        assert writer.__getstate__() == before
    compare_stores(*outputs)
    with (
        AnyDataset.from_store(outputs[0]) as left,
        AnyDataset.from_store(outputs[1]) as right,
    ):
        assert left.universe_id() == right.universe_id()
        assert left.sample_ids(range(count)) == right.sample_ids(range(count))
    (report,) = reports(caplog)
    assert report["status"] == "ok"
    assert report["complete"] is True
    spans = report["spans"]
    assert spans["write/records/source_next"]["calls"] == count + 1
    assert spans["write/records/source_next"]["errors"] == 0
    if count:
        assert spans["write/records/serialize"]["calls"] == 2 * count
        assert spans["write/records/tar_append"]["calls"] == 2 * count
        assert spans["write/records/payload_index"]["calls"] == 2 * ((count + 1) // 2)
    assert all(value["self_seconds"] >= 0 for value in spans.values())
    assert sum(value["self_seconds"] for value in spans.values()) == pytest.approx(
        spans["write"]["seconds"]
    )
    assert timing._ACTIVE.get() is None


def test_disabled_reads_no_clock_or_log(tmp_path, caplog):
    with mock.patch.object(
        timing.time, "perf_counter", side_effect=AssertionError("clock")
    ):
        DatasetWriter(tmp_path / "off").write(samples(2))
    assert not reports(caplog)


def test_nested_spans_and_yield_gap():
    now = [0.0]

    def source():
        now[0] += 2
        yield 1
        now[0] += 3

    with mock.patch.object(timing.time, "perf_counter", side_effect=lambda: now[0]):
        with timing.collect(True) as collector:
            with timing.measure("write"):
                iterator = timing.iterate(source())
                assert next(iterator) == 1
                now[0] += 100
                with pytest.raises(StopIteration):
                    next(iterator)
        assert collector.stats["write/source_next"].seconds == 5
        assert collector.stats["write"].seconds == 105
        assert collector.stats["write"].self_seconds == 100


def test_early_iterator_close_does_not_keep_span_open():
    with timing.collect(True) as collector:
        with timing.measure("write"):
            iterator = timing.iterate([1, 2])
            assert next(iterator) == 1
            assert collector.current.path == "write"
            iterator.close()
    assert collector.current is None
    assert collector.stats["write/source_next"].calls == 1


@pytest.mark.parametrize("enabled", [False, True])
def test_nested_writer_restores_outer_context(tmp_path, enabled):
    with timing.collect(True) as outer:
        with timing.measure("outer"):
            DatasetWriter(tmp_path / "nested").write(samples(1), profile=enabled)
            assert timing._ACTIVE.get() is outer
            assert outer.current.path == "outer"
    assert set(outer.stats) == {"outer"}
    assert timing._ACTIVE.get() is None


@pytest.mark.parametrize("kwargs", [{"num_shards": 2}, {"num_workers": 1}])
def test_parallel_profile_fails_before_io(tmp_path, kwargs):
    factory = mock.Mock(side_effect=AssertionError("source accessed"))
    with pytest.raises(ValueError, match="profiling requires"):
        DatasetWriter(tmp_path / "invalid", **kwargs).write(
            dataset_factory=factory, profile=True
        )
    factory.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "target",
    [
        "anydataset.store.part.viewwriter.payload_for_view",
        "anydataset.store.part.viewwriter.add_payload",
        "anydataset.store.part.viewwriter.write_payload_index",
        "anydataset._io.files.os.fsync",
    ],
)
def test_failure_reports_error_and_preserves_exception(tmp_path, caplog, target):
    caplog.set_level(logging.INFO, logger="anydataset.store.writer")
    error = OSError("injected")
    with mock.patch(target, side_effect=error):
        with pytest.raises(OSError) as raised:
            DatasetWriter(tmp_path / "bad").write(samples(2), profile=True)
    assert raised.value is error
    assert not list(tmp_path.iterdir())
    (report,) = reports(caplog)
    assert report["status"] == "error"
    assert report["complete"] is True
    assert report["error_type"] == "OSError"
    assert report["spans"]["write"]["errors"] == 1
    assert timing._ACTIVE.get() is None


def test_logging_failure_does_not_change_write_outcome(tmp_path):
    with mock.patch(
        "anydataset.store.writer.LOG.info", side_effect=RuntimeError("log failed")
    ):
        output = tmp_path / "ok"
        assert DatasetWriter(output).write(samples(1), profile=True) == output
        error = ValueError("bad source")

        def broken():
            raise error

        with pytest.raises(ValueError) as raised:
            DatasetWriter(tmp_path / "bad").write(dataset_factory=broken, profile=True)
        assert raised.value is error
    assert timing._ACTIVE.get() is None


def test_parquet_batch_flushes_and_factory_span(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="anydataset.store.writer")

    def text_rows():
        for index in range(4097):
            yield {
                (Role.DEFAULT, Modality.TEXT): TextItem(
                    views={TextView.TEXT: str(index)}
                )
            }

    DatasetWriter(tmp_path / "batch").write(dataset_factory=text_rows, profile=True)
    (report,) = reports(caplog)
    spans = report["spans"]
    assert spans["write/source_factory"]["calls"] == 1
    for kind in ("sample", "view"):
        for phase in ("write", "close"):
            assert (
                spans[f"write/records/{kind}_manifest_{phase}/parquet_flush"]["calls"]
                == 1
            )


def test_summary_runs_after_context_reset(tmp_path):
    def log(*args):
        assert timing._ACTIVE.get() is None

    with mock.patch("anydataset.store.writer.LOG.info", side_effect=log) as logger:
        DatasetWriter(tmp_path / "data").write(samples(1), profile=True)
    logger.assert_called_once()


def test_unclosed_span_is_incomplete():
    with timing.collect(True) as collector:
        span = timing.measure("open")
        span.__enter__()
        assert not collector.complete
        span.__exit__(None, None, None)
        assert collector.complete
