from __future__ import annotations

import multiprocessing
from pathlib import Path

from anydataset._io.locking import FileLease, writer_active


def _hold_writer(path, connection):
    with FileLease(path, mode="exclusive"):
        connection.send("locked")
        connection.recv()


def test_probe_does_not_create_files_or_mistake_readers_for_writers(tmp_path: Path):
    path = tmp_path / "missing" / "writer.lock"
    assert not writer_active(path)
    assert not path.parent.exists()
    with FileLease(path, mode="shared"):
        assert not writer_active(path)
        with FileLease(path, mode="shared"):
            assert not writer_active(path)
    path.chmod(0o444)
    assert not writer_active(path)


def test_probe_observes_process_lock_and_crash_release(tmp_path: Path):
    path = tmp_path / "writer.lock"
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_hold_writer, args=(path, child))
    process.start()
    child.close()
    try:
        assert parent.poll(15)
        assert parent.recv() == "locked"
        assert writer_active(path)
        assert writer_active(path)
        process.kill()
        process.join(10)
        assert process.exitcode is not None
        assert path.exists()
        assert not writer_active(path)
        with FileLease(path, mode="exclusive"):
            assert writer_active(path)
        assert not writer_active(path)
    finally:
        if process.is_alive():
            process.kill()
            process.join(10)
        parent.close()
