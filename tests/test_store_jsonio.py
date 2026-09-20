import os
import stat

from anydataset.store.jsonio import read_json, write_json


def test_write_json_defaults_to_shared_readable(tmp_path) -> None:
    previous = os.umask(0)
    try:
        path = tmp_path / "dataset.json"
        write_json(path, {"ok": True})

        assert stat.S_IMODE(path.stat().st_mode) == 0o666
        assert read_json(path) == {"ok": True}
    finally:
        os.umask(previous)


def test_write_json_caller_can_narrow_the_mode(tmp_path) -> None:
    previous = os.umask(0)
    try:
        path = tmp_path / "resume.json"
        write_json(path, {"ok": True}, default_mode=0o600)

        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    finally:
        os.umask(previous)
