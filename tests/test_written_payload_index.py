from __future__ import annotations

import tarfile
from io import BytesIO
from unittest import mock

import pytest

from anydataset.store.part.viewwriter import ViewWriter
from anydataset.store.paths import (
    view_ready_path,
    view_shard_index_path,
    view_shard_path,
)
from anydataset.store.payload import archive as module
from anydataset.types import AudioView, Modality, Role


VIEW = (Role.DEFAULT, Modality.AUDIO, AudioView.FILE)
SHARD = "000000.tar"


def closed_archive(root, keys, *, format=tarfile.PAX_FORMAT):
    path = view_shard_path(root, VIEW, SHARD)
    path.parent.mkdir(parents=True)
    with tarfile.open(path, "w", format=format) as archive:
        for index, key in enumerate(keys):
            module.add_payload(archive, module.Payload(key, b"x" * (index * 513)))
    return path, archive.members


@pytest.mark.parametrize("format", [tarfile.PAX_FORMAT, tarfile.GNU_FORMAT])
@pytest.mark.parametrize("keys", [[], ["a"], ["a", "b", "c"], ["x" * 180, "中文" * 60]])
def test_recorded_index_is_byte_identical_to_scan(tmp_path, format, keys):
    path, members = closed_archive(tmp_path, keys, format=format)
    with tarfile.open(path, "r:") as archive:
        actual = list(archive)
    assert [(m.offset, m.offset_data) for m in members] == [
        (m.offset, m.offset_data) for m in actual
    ]
    index = module.write_payload_index(tmp_path, VIEW, SHARD)
    expected = index.read_bytes()
    module.write_payload_index(tmp_path, VIEW, SHARD, written_members=members)
    assert index.read_bytes() == expected


def test_fractional_mtime_extended_header(tmp_path):
    original = module._payload_info

    def info(payload):
        result = original(payload)
        result.mtime = 1.25
        return result

    with mock.patch.object(module, "_payload_info", side_effect=info):
        _, members = closed_archive(tmp_path, ["a", "b"])
    index = module.write_payload_index(tmp_path, VIEW, SHARD)
    expected = index.read_bytes()
    module.write_payload_index(tmp_path, VIEW, SHARD, written_members=members)
    assert index.read_bytes() == expected


@pytest.mark.parametrize("damage", ["truncate", "append", "header", "padding"])
def test_damaged_closed_tar_cannot_publish(tmp_path, damage):
    path, members = closed_archive(tmp_path, ["a", "b"])
    with path.open("r+b") as target:
        if damage == "truncate":
            target.truncate(path.stat().st_size - 1)
        elif damage == "append":
            target.seek(0, 2)
            target.write(b"\0" * tarfile.RECORDSIZE)
        else:
            target.seek(0 if damage == "header" else path.stat().st_size - 1)
            target.write(b"!")
    with pytest.raises((ValueError, tarfile.TarError)):
        module.write_payload_index(tmp_path, VIEW, SHARD, written_members=members)
    assert not view_shard_index_path(tmp_path, VIEW, SHARD).exists()


@pytest.mark.parametrize(
    "damage", ["missing", "extra", "reordered", "size", "offset", "name"]
)
def test_record_mismatch_cannot_publish(tmp_path, damage):
    _, members = closed_archive(tmp_path, ["a", "b"])
    if damage == "missing":
        members.pop()
    elif damage == "extra":
        members.append(tarfile.TarInfo("c"))
    elif damage == "reordered":
        members.reverse()
    elif damage == "size":
        members[0].size += 1
    elif damage == "offset":
        members[0].offset_data += 512
    else:
        members[0].name = "different"
    with pytest.raises(ValueError, match="written members"):
        module.write_payload_index(tmp_path, VIEW, SHARD, written_members=members)
    assert not view_shard_index_path(tmp_path, VIEW, SHARD).exists()


def test_duplicate_names_rejected(tmp_path):
    _, members = closed_archive(tmp_path, ["same", "same"])
    with pytest.raises(ValueError, match="duplicate"):
        module.write_payload_index(tmp_path, VIEW, SHARD, written_members=members)


def test_header_verification_reads_bounded_bytes(tmp_path):
    path = view_shard_path(tmp_path, VIEW, SHARD)
    path.parent.mkdir(parents=True)
    with tarfile.open(path, "w") as archive:
        for index in range(3):
            module.add_payload(archive, module.Payload(str(index), b"x" * 2**20))

    class CountingIO(BytesIO):
        bytes_read = 0

        def read(self, size=-1):
            value = super().read(size)
            self.bytes_read += len(value)
            return value

    raw = CountingIO(path.read_bytes())
    with tarfile.open(fileobj=raw, mode="r:") as reader:
        list(
            module._verified_written_members(
                reader, archive.members, path.stat().st_size
            )
        )
    assert raw.bytes_read < 2 * tarfile.RECORDSIZE
    scanned = CountingIO(path.read_bytes())
    with tarfile.open(fileobj=scanned, mode="r|") as reader:
        list(reader)
    assert scanned.bytes_read > 3 * 2**20


def test_shard_change_during_verification_retries_once(tmp_path):
    # A network filesystem can refresh shard metadata between the two stats
    # of one indexing pass without any logical write (production: job 82570
    # died once in ~230k samples this way).  The index is disposable
    # metadata, so one retry on the now-closed file settles it.
    _, members = closed_archive(tmp_path, ["a"])
    with mock.patch.object(
        module, "_stat_fingerprint", side_effect=[(1,), (2,), (1,), (1,)]
    ):
        index = module.write_payload_index(
            tmp_path, VIEW, SHARD, written_members=members
        )
    assert view_shard_index_path(tmp_path, VIEW, SHARD).exists()
    assert index == view_shard_index_path(tmp_path, VIEW, SHARD)


def test_shard_change_across_retries_cannot_publish(tmp_path):
    # A shard that keeps changing — a genuinely concurrent writer — still
    # fails after the retry.
    _, members = closed_archive(tmp_path, ["a"])
    with (
        mock.patch.object(
            module, "_stat_fingerprint", side_effect=[(1,), (2,), (1,), (2,)]
        ),
        pytest.raises(ValueError, match="changed while indexing"),
    ):
        module.write_payload_index(tmp_path, VIEW, SHARD, written_members=members)
    assert not view_shard_index_path(tmp_path, VIEW, SHARD).exists()


def test_rollover_reuses_current_tar_member_list(tmp_path):
    writer = ViewWriter(tmp_path, VIEW, max_shard_samples=1)
    with mock.patch(
        "anydataset.store.part.viewwriter.write_payload_index",
        wraps=module.write_payload_index,
    ) as index:
        writer.write(0, b"a")
        first = writer.tar.members
        writer.write(1, b"b")
        assert index.call_args.kwargs["written_members"] is first
        second = writer.tar.members
        assert second is not first
        writer.close()
        assert index.call_args.kwargs["written_members"] is second
    assert index.call_count == 2


def test_close_failure_never_indexes_or_marks_ready(tmp_path):
    writer = ViewWriter(tmp_path, VIEW, max_shard_samples=1)
    writer.write(0, b"a")
    with (
        mock.patch.object(writer.tar, "close", side_effect=OSError("close failed")),
        mock.patch("anydataset.store.part.viewwriter.write_payload_index") as index,
        pytest.raises(OSError, match="close failed"),
    ):
        writer.close()
    index.assert_not_called()
    assert not view_ready_path(tmp_path, VIEW).exists()
    writer.abort()


def test_failed_append_does_not_record_member(tmp_path):
    path, _ = closed_archive(tmp_path, [])
    with tarfile.open(path, "w") as archive:
        with (
            mock.patch.object(archive, "addfile", side_effect=OSError("append failed")),
            pytest.raises(OSError, match="append failed"),
        ):
            module.add_payload(archive, module.Payload("a", b"data"))
        assert not archive.members
