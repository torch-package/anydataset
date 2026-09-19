from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from torch.utils.data import default_collate
from cost_helpers import CostValues

from anydataset.dataset import MapStyleABC
from anydataset.dataset.loading import LoadingPlan
from anydataset.dataset.reader_session import ReaderSession


class Rows(MapStyleABC):
    def __len__(self):
        return 9

    def __getitem__(self, index):
        return torch.tensor(index)


@dataclass(frozen=True)
class Factory:
    root: str
    offset: int = 0
    fail: str = ""

    def __call__(self):
        if self.fail == "open":
            raise ValueError("fixture open failed")
        return FileReader(self)


class FileReader:
    def __init__(self, factory):
        self.factory = factory
        self.file = (Path(factory.root) / "payload").open()

    def __len__(self):
        if self.factory.fail == "rows":
            return 8
        return 9

    def __getitem__(self, index):
        raise AssertionError("must use native batch reads")

    def __getitems__(self, indices):
        if self.factory.fail == "fetch":
            raise ValueError("fixture fetch failed")
        if self.factory.fail == "timeout":
            time.sleep(10)
        if self.factory.fail == "death":
            os._exit(23)
        # Delay alternate batches: completion order must not change consumption.
        if indices[0] % 2:
            time.sleep(0.01)
        assert not self.file.closed
        return [torch.tensor(index + self.factory.offset) for index in indices]

    def close(self):
        if self.factory.fail == "close":
            raise ValueError("fixture close failed")
        self.file.close()
        (Path(self.factory.root) / f"closed-{os.getpid()}").touch()


def factory(tmp_path, offset=0, fail=""):
    tmp_path.mkdir()
    (tmp_path / "payload").write_text("fixture")
    return Factory(str(tmp_path), offset, fail)


def plan():
    return (
        LoadingPlan.create(Rows(), preset="cost_aware")
        .costs(CostValues(list(range(1, 10))), max_batch_memory=18)
        .batching(
            max_batch_samples=3,
            shuffle=True,
            seed=42,
            planning_window=6,
            cost_aggregation="padded_max",
            max_padding_ratio=0.2,
        )
        .runtime(num_workers=0, generator=torch.Generator().manual_seed(42))
    )


def test_generations_preserve_plans_reuse_pids_and_close_files(tmp_path):
    with ReaderSession(workers=2, prefetch=2) as session:
        assert session.pids == ()  # Construction/import does not start workers.
        saved_pids = None
        for epoch in range(3):
            source = factory(tmp_path / str(epoch), offset=epoch * 100)
            baseline = plan().build()
            actual = plan().build(session=session, reader_factory=source)
            baseline.set_epoch(epoch)
            actual.set_epoch(epoch)
            try:
                expected = list(baseline)
                results = list(actual)
                assert len(results) == len(expected)
                for a, b in zip(results, expected, strict=True):
                    torch.testing.assert_close(a, b + epoch * 100)
                if saved_pids is not None:
                    assert session.pids == saved_pids
                saved_pids = session.pids
                assert not list(Path(source.root).glob("closed-*"))
            finally:
                actual.close()
                baseline.close()
            assert len(list(Path(source.root).glob("closed-*"))) == 2
            (Path(source.root) / "payload").unlink()
    assert session.pids == ()


def test_early_close_drains_prefetch_and_prevents_stale_delivery(tmp_path):
    planned = []
    closed = []

    def indices():
        try:
            for i in range(9):
                planned.append(i)
                yield [i]
        finally:
            closed.append(True)

    with ReaderSession(workers=2, prefetch=2) as session:
        source = factory(tmp_path / "first")
        it = session.batches(
            source, indices(), collate=default_collate, rows=9, seed=42
        )
        assert next(it).item() == 0
        assert len(planned) == session.workers * session.prefetch
        with pytest.raises(RuntimeError, match="active"):
            session.batches(source, [], collate=default_collate, rows=9, seed=42)
        it.close()
        assert closed == [True] and len(planned) == 4
        assert len(list(Path(source.root).glob("closed-*"))) == 2
        next_source = factory(tmp_path / "next", 100)
        other = session.batches(
            next_source, [[0]], collate=default_collate, rows=9, seed=42
        )
        assert next(other).item() == 100
        other.close()
        assert list(it) == []


@pytest.mark.parametrize(
    "failure", ["open", "fetch", "close", "rows", "death", "timeout"]
)
def test_failure_poisoning_stops_all_owned_processes(tmp_path, failure):
    source = factory(tmp_path / "source", fail=failure)
    session = ReaderSession(workers=1, timeout=30)
    try:
        with pytest.raises(
            (RuntimeError, TimeoutError, EOFError, ConnectionError)
        ) as error:
            it = session.batches(
                source, [[0], [1]], collate=default_collate, rows=9, seed=42
            )
            if failure == "timeout":
                # Avoid treating spawn startup as the intentionally timed-out read.
                session.timeout = 0.2
            next(it)
            it.close()
        if failure in {"open", "fetch", "close"}:
            assert f"fixture {failure} failed" in str(error.value)
        elif failure == "rows":
            assert "row count differs" in str(error.value)
        elif failure == "timeout":
            assert isinstance(error.value, TimeoutError)
        assert session.pids == ()
        with pytest.raises(RuntimeError, match="closed"):
            session.batches(source, [], collate=default_collate, rows=9, seed=42)
    finally:
        session.close()


def test_unsupported_runtime_fails_before_worker_start(tmp_path):
    with ReaderSession(workers=1) as session:
        source = factory(tmp_path / "source")
        with pytest.raises(ValueError, match="num_workers"):
            plan().runtime(num_workers=2).build(session=session, reader_factory=source)
        with pytest.raises(ValueError, match="runtime kwargs"):
            plan().runtime(worker_init_fn=str).build(
                session=session, reader_factory=source
            )
        assert session.pids == ()


def test_failed_termination_cannot_be_hidden_by_repeated_close(tmp_path, monkeypatch):
    session = ReaderSession(workers=1)
    source = factory(tmp_path / "source", fail="close")
    it = session.batches(source, [], collate=default_collate, rows=9, seed=42)

    def failed_join(worker):
        raise RuntimeError("termination not confirmed")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(session, "_join", failed_join)
            for _ in range(2):
                with pytest.raises(RuntimeError, match="termination not confirmed"):
                    it.close()
                assert session.pids
        it.close()
        assert session.pids == ()
    finally:
        session.close()


def test_fetch_failure_closes_metadata_iteration(tmp_path):
    closed = []

    def indices():
        try:
            for i in range(9):
                yield [i]
        finally:
            closed.append(True)

    with ReaderSession(workers=1) as session:
        it = session.batches(
            factory(tmp_path / "source", fail="fetch"), indices(),
            collate=default_collate, rows=9, seed=42,
        )
        with pytest.raises(RuntimeError, match="fixture fetch failed"):
            next(it)
        assert closed == [True]
        assert not it.pending and session.pids == ()
